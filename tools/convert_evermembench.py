#!/usr/bin/env python3
"""
Convert EverMemBench-Dynamic canonical topics (01..05) into the JSON layout
expected by this benchmark's loaders, and (optionally) emit a smoke QA subset.

Canonical HF layout (NOT directly loadable):
  <src>/<topic>/dialogue.json : list of rows
      {"topic_id","date","dialogues": {"Group N": [{speaker,time,dialogue,message_index}, ...]}}
  <src>/<topic>/qa_<topic>.json : list of
      {"topic_id","id","Q","A","R":[{date,group,message_index}],"options": null|{A,B,C,D}}

Loader-compatible output (this repo):
  <out>/<topic>/dialogue.json : {"dialogues": {date: {group: [msgs]}}}   (loaders.load_groupchat_dataset)
  <out>/<topic>/qa.json       : {"qars": [...]}                          (qa_loader._parse_qars_item)
  <out>/<topic>/qa_smoke.json : {"qars": [...]}  filtered so every R[].date
                                falls within the first --smoke-days dates
                                (so a partial 'add' can still answer them).

Usage:
  python tools/convert_evermembench.py --topic 01 \
      --src dataset/EverMemBench-Dynamic \
      --out dataset/EverMemBench-Dynamic/converted --smoke-days 30
"""
import argparse
import json
from pathlib import Path


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def convert_dialogue(rows):
    """list[{date, dialogues}] -> {"dialogues": {date: {group: [...]}}} (sorted by date)."""
    dialogues = {}
    for row in rows:
        date = row.get("date")
        if not date:
            continue
        dialogues[date] = row.get("dialogues", {})
    ordered = {d: dialogues[d] for d in sorted(dialogues.keys())}
    return {"dialogues": ordered}, sorted(dialogues.keys())


def build_smoke_qa(qa_list, allowed_dates):
    """Keep QAs whose every reference date is within `allowed_dates` (a set)."""
    smoke = []
    for q in qa_list:
        refs = q.get("R") or []
        ref_dates = [r.get("date") for r in refs if r.get("date")]
        # Keep if it has refs and all of them are covered by the added window.
        if ref_dates and all(d in allowed_dates for d in ref_dates):
            smoke.append(q)
    return smoke


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="Topic id, e.g. 01")
    ap.add_argument("--src", default="dataset/EverMemBench-Dynamic", help="Source dataset root")
    ap.add_argument("--out", default="dataset/EverMemBench-Dynamic/converted", help="Output root")
    ap.add_argument("--smoke-days", type=int, default=30,
                    help="Build qa_smoke.json answerable within first N dates (0 = skip)")
    args = ap.parse_args()

    src_dir = Path(args.src) / args.topic
    dialogue_in = src_dir / "dialogue.json"
    qa_in = src_dir / f"qa_{args.topic}.json"
    if not dialogue_in.exists():
        raise FileNotFoundError(f"Not found: {dialogue_in}")
    if not qa_in.exists():
        raise FileNotFoundError(f"Not found: {qa_in}")

    out_dir = Path(args.out) / args.topic
    print(f"Converting topic {args.topic}")
    print(f"  dialogue: {dialogue_in}")
    print(f"  qa:       {qa_in}")

    # --- dialogue ---
    rows = load_json(dialogue_in)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list in {dialogue_in}, got {type(rows)}")
    dialogue_obj, sorted_dates = convert_dialogue(rows)
    dump_json(dialogue_obj, out_dir / "dialogue.json")
    total_msgs = sum(
        len(msgs) for day in dialogue_obj["dialogues"].values()
        for msgs in day.values() if isinstance(msgs, list)
    )
    print(f"  -> {out_dir/'dialogue.json'} ({len(sorted_dates)} dates, {total_msgs} messages)")

    # --- qa (full) ---
    qa_list = load_json(qa_in)
    if not isinstance(qa_list, list):
        raise ValueError(f"Expected list in {qa_in}, got {type(qa_list)}")
    dump_json({"qars": qa_list}, out_dir / "qa.json")
    n_mc = sum(1 for q in qa_list if q.get("options"))
    print(f"  -> {out_dir/'qa.json'} ({len(qa_list)} qars; MC={n_mc}, open={len(qa_list)-n_mc})")

    # --- qa smoke subset ---
    if args.smoke_days and args.smoke_days > 0:
        allowed = set(sorted_dates[:args.smoke_days])
        smoke = build_smoke_qa(qa_list, allowed)
        dump_json({"qars": smoke}, out_dir / "qa_smoke.json")
        last_date = sorted_dates[min(args.smoke_days, len(sorted_dates)) - 1] if sorted_dates else "?"
        print(f"  -> {out_dir/'qa_smoke.json'} ({len(smoke)} qars answerable within "
              f"first {args.smoke_days} dates, up to {last_date})")

    print("Done.")


if __name__ == "__main__":
    main()
