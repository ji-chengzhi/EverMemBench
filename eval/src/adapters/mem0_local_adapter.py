"""
Local (open-source) Mem0 Adapter for multi-person group chat evaluation.

Unlike `mem0_adapter.py` (which uses the hosted platform client
`AsyncMemoryClient`), this adapter runs the **open-source Mem0** entirely
in-process via `mem0.AsyncMemory`. No external Mem0 service / Docker is needed.

Backend wiring (configured in eval/config/mem0_local.yaml, `oss` section):
- LLM       : OpenAI-compatible gateway (e.g. OpenRouter) for fact extraction
- Embedder  : local HuggingFace SentenceTransformer (offline, no API key)
- Vector DB : in-process FAISS (persisted under output_dir)

Group-chat handling mirrors the platform adapter:
- messages sent with role="user" and `name=<speaker>` for speaker attribution
- run_id = f"{user_id}_{group_id}" identifies each group session
- timestamp is prefixed into content ("[<iso>] <text>") because the OSS
  add() API has no per-message timestamp field.
"""
import asyncio
import re
from datetime import timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import time

from eval.src.adapters.base import BaseAdapter
from eval.src.core.data_models import Dataset, GroupChatMessage, AddResult, SearchResult
from eval.src.utils.logger import get_console, print_success, print_warning


class Mem0LocalAdapter(BaseAdapter):
    """
    Open-source Mem0 adapter (in-process AsyncMemory).

    Config example (eval/config/mem0_local.yaml):
    ```yaml
    name: "mem0_local"
    batch_size: 20
    max_retries: 3
    search: { top_k: 10 }
    oss:
      version: "v1.1"
      llm: { provider: openai, config: { model: "openai/gpt-4.1-mini", openai_base_url: "...", api_key: "..." } }
      embedder: { provider: huggingface, config: { model: "sentence-transformers/all-MiniLM-L6-v2" } }
      vector_store: { provider: faiss, config: { path: "...", embedding_model_dims: 384 } }
    ```
    """

    def __init__(self, config: Dict[str, Any], output_dir: Optional[Path] = None):
        super().__init__(config, output_dir)

        # Import the open-source AsyncMemory class.
        try:
            from mem0 import AsyncMemory
        except ImportError as e:
            raise ImportError(
                "Open-source mem0 not installed. Install the local source:\n"
                "  pip install -e ./systems/mem0\n"
                "  pip install faiss-cpu sentence-transformers\n"
                f"(original error: {e})"
            )

        oss_cfg = config.get("oss")
        if not oss_cfg:
            raise ValueError("mem0_local config requires an 'oss' section (llm/embedder/vector_store).")

        # Ensure FAISS persistence dir exists (path comes from yaml).
        try:
            vs_path = oss_cfg.get("vector_store", {}).get("config", {}).get("path")
            if vs_path:
                Path(vs_path).mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        # Build the in-process memory instance from the OSS config dict.
        self.memory = AsyncMemory.from_config(oss_cfg)

        # Batch / retry configuration
        self.batch_size = config.get("batch_size", 20)
        self.max_retries = config.get("max_retries", 3)
        self.add_interval = config.get("add_interval", 0.0)

        # Search configuration
        self.search_config = config.get("search", {})

        self.console = get_console()
        self.console.print("✅ Mem0LocalAdapter initialized (open-source, in-process)", style="bold green")
        self.console.print(f"   LLM: {oss_cfg.get('llm', {}).get('config', {}).get('model', '?')}")
        self.console.print(f"   Embedder: {oss_cfg.get('embedder', {}).get('config', {}).get('model', '?')}")
        self.console.print(f"   Vector store: {oss_cfg.get('vector_store', {}).get('provider', '?')}")
        self.console.print(f"   Batch Size: {self.batch_size}")

    def _make_run_id(self, user_id: str, group_name: str) -> str:
        """Build a stable run_id `${user_id}_${groupId}` (e.g. 01_1)."""
        m = re.match(r"^\s*Group\s*(\d+)\s*$", group_name, flags=re.IGNORECASE)
        group_id = m.group(1) if m else re.sub(r"\s+", "_", group_name.strip()) or "group"
        return f"{user_id}_{group_id}"

    def _format_message(self, msg: GroupChatMessage) -> Dict[str, Any]:
        """
        Format a GroupChatMessage for mem0 OSS add().

        OSS add() has no timestamp field, so we prefix the time into content
        to retain temporal info for time-based questions.
        """
        ts = msg.timestamp
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        iso = ts.isoformat()
        return {"role": "user", "name": msg.speaker, "content": f"[{iso}] {msg.content}"}

    def _split_into_batches(self, messages: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        return [messages[i:i + self.batch_size] for i in range(0, len(messages), self.batch_size)]

    async def add(
        self,
        dataset: Dataset,
        user_id: str,
        days_to_process: Optional[List[str]] = None,
        **kwargs,
    ) -> AddResult:
        self.console.print(f"\n{'='*60}", style="bold cyan")
        self.console.print("Stage: Add (Mem0 local / OSS)", style="bold cyan")
        self.console.print(f"{'='*60}", style="bold cyan")
        self.console.print(f"User ID: {user_id}")
        self.console.print(f"Dataset: {dataset.name}")

        if days_to_process:
            days = [d for d in dataset.days if d.date in days_to_process]
        else:
            days = dataset.days

        self.console.print(f"Days to process: {len(days)}")

        total_messages = 0
        total_errors: List[str] = []

        for day in days:
            self.console.print(f"\n📅 Processing {day.date}...", style="dim")

            for group_name, messages in day.groups.items():
                if not messages:
                    continue
                self.console.print(f"   👥 Group: {group_name}", style="dim")
                run_id = self._make_run_id(user_id=user_id, group_name=group_name)

                group_messages = [self._format_message(m) for m in messages]
                batches = self._split_into_batches(group_messages)
                self.console.print(f"      Messages: {len(group_messages)} | Batches: {len(batches)}")

                for batch_idx, batch in enumerate(batches):
                    try:
                        await self._add_batch(batch, user_id=user_id, run_id=run_id,
                                              metadata={"group": group_name, "date": day.date})
                        total_messages += len(batch)
                        self.console.print(
                            f"      ✅ Batch {batch_idx + 1}/{len(batches)} added ({len(batch)} msgs)",
                            style="dim green",
                        )
                    except Exception as e:
                        error_msg = f"[{day.date}][{group_name}] Batch {batch_idx + 1} failed: {e}"
                        total_errors.append(error_msg)
                        self.console.print(f"      ❌ {error_msg}", style="red")

                    if self.add_interval and self.add_interval > 0:
                        await asyncio.sleep(self.add_interval)

        success = len(total_errors) == 0
        self.console.print(f"\n{'='*60}", style="bold cyan")
        if success:
            print_success(f"Add completed: {total_messages} messages sent")
        else:
            print_warning(f"Add completed with errors: {total_messages} messages, {len(total_errors)} errors")

        return AddResult(
            success=success,
            days_processed=len(days),
            messages_sent=total_messages,
            errors=total_errors,
            metadata={"user_id": user_id, "dataset": dataset.name},
        )

    async def _add_batch(self, messages: List[Dict[str, Any]], user_id: str, run_id: str,
                         metadata: Dict[str, Any]):
        """Add a batch of messages to the in-process mem0 store, with retries."""
        for attempt in range(self.max_retries):
            try:
                await self.memory.add(
                    messages=messages,
                    user_id=user_id,
                    run_id=run_id,
                    metadata=metadata,
                    infer=True,
                )
                return
            except Exception as e:
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    self.console.print(
                        f"      ⚠️  Add retry {attempt + 1}/{self.max_retries} in {wait_time}s: {e}",
                        style="yellow",
                    )
                    await asyncio.sleep(wait_time)
                else:
                    raise

    async def search(
        self,
        query: str,
        user_id: str,
        top_k: int = 10,
        **kwargs,
    ) -> SearchResult:
        """
        Search memories in the in-process mem0 store.

        Filters by user_id so memories from all of the user's group sessions are
        retrieved together (run_id is `${user_id}_${group}`).
        """
        start_time = time.time()
        effective_top_k = top_k if top_k is not None else self.search_config.get("top_k", 10)

        last_error = None
        for attempt in range(self.max_retries):
            try:
                res = await self.memory.search(
                    query=query,
                    top_k=effective_top_k,
                    filters={"user_id": user_id},
                )

                memories = []
                memory_details = []
                for m in res.get("results", []):
                    text = m.get("memory", "")
                    if not text:
                        continue
                    memories.append(text)
                    memory_details.append({
                        "memory": text,
                        "score": round(m.get("score", 0) or 0, 4),
                        "metadata": m.get("metadata", {}),
                    })

                context = self._format_search_context(memories)
                duration_ms = (time.time() - start_time) * 1000

                return SearchResult(
                    question_id=kwargs.get("question_id", ""),
                    query=query,
                    retrieved_memories=memories,
                    context=context,
                    search_duration_ms=duration_ms,
                    metadata={"memory_details": memory_details, "count": len(memories)},
                )
            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait_time = 2 ** attempt
                    self.console.print(
                        f"      ⚠️  Search retry {attempt + 1}/{self.max_retries} in {wait_time}s: {e}",
                        style="yellow",
                    )
                    await asyncio.sleep(wait_time)
                else:
                    raise last_error

    def _format_search_context(self, memories: List[str]) -> str:
        """Format retrieved memories into a context string for the LLM."""
        if not memories:
            return "(No memories retrieved)"
        return "\n".join(f"- {mem}" for mem in memories if mem)

    async def close(self):
        """No explicit cleanup needed for in-process FAISS."""
        pass
