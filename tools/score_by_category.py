#!/usr/bin/env python3
"""
Post-hoc per-category scoring aligned with the EverMemBench paper (Table 4).

Maps each question to one of the paper's 9 fine-grained dimensions via the
question_id prefix, then reports accuracy per dimension, per group, and the
macro-average (mean of the 9 dimension accuracies) used as the paper's
"Average" column.

ID prefix -> (group, dimension):
  F_SH_*    Fine-Grained Recall / Single   (single-hop)
  F_MH_*    Fine-Grained Recall / Multi    (multi-hop)
  F_TP_*    Fine-Grained Recall / Temp     (temporal)
  MA_C_*    Memory Awareness   / Const     (constraint)
  MA_P_*    Memory Awareness   / Proact    (proactive)
  MA_U_*    Memory Awareness   / Update
  P_Style_* Profile Understanding / Style
  P_Skill_* Profile Understanding / Skill
  P_Title_* Profile Understanding / Role

Usage:
  python tools/score_by_category.py eval/results/mem0_local/evaluation_results_01full.json
"""
import json
import sys

# Ordered prefix -> (group, dimension). Longer/more specific prefixes first.
PREFIX_MAP = [
    ("F_SH_",    ("Fine-Grained Recall", "Single")),
    ("F_MH_",    ("Fine-Grained Recall", "Multi")),
    ("F_TP_",    ("Fine-Grained Recall", "Temp")),
    ("MA_C_",    ("Memory Awareness",    "Const")),
    ("MA_P_",    ("Memory Awareness",    "Proact")),
    ("MA_U_",    ("Memory Awareness",    "Update")),
    ("P_Style_", ("Profile Understanding", "Style")),
    ("P_Skill_", ("Profile Understanding", "Skill")),
    ("P_Title_", ("Profile Understanding", "Role")),
]
DIM_ORDER = ["Single", "Multi", "Temp", "Const", "Proact", "Update", "Style", "Skill", "Role"]


def classify(question_id: str):
    for prefix, gd in PREFIX_MAP:
        if question_id.startswith(prefix):
            return gd
    return ("Unknown", "Unknown")


def as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() == "true"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    path = sys.argv[1]
    ev = json.load(open(path, encoding="utf-8"))
    rows = ev.get("detailed_results", [])

    # dim -> [correct, total]
    stat = {d: [0, 0] for d in DIM_ORDER}
    stat["Unknown"] = [0, 0]
    for r in rows:
        qid = r.get("question_id", "")
        _, dim = classify(qid)
        ok = as_bool(r.get("is_correct"))
        if dim not in stat:
            stat[dim] = [0, 0]
        stat[dim][1] += 1
        if ok:
            stat[dim][0] += 1

    print(f"\nResults: {path}")
    print(f"Total questions evaluated: {len(rows)}")
    print("\n%-8s %-22s %8s %8s %9s" % ("Dim", "Group", "Correct", "Total", "Acc%"))
    print("-" * 60)

    group_of = {dim: grp for _, (grp, dim) in PREFIX_MAP}
    accs = []
    for dim in DIM_ORDER:
        c, t = stat[dim]
        acc = (c / t * 100) if t else 0.0
        if t:
            accs.append(acc)
        print("%-8s %-22s %8d %8d %9.2f" % (dim, group_of.get(dim, ""), c, t, acc))

    if stat["Unknown"][1]:
        c, t = stat["Unknown"]
        print("%-8s %-22s %8d %8d %9.2f" % ("Unknown", "(unmapped id)", c, t, c / t * 100))

    # Group-level (micro within group)
    print("-" * 60)
    groups = {}
    for dim in DIM_ORDER:
        grp = group_of[dim]
        g = groups.setdefault(grp, [0, 0])
        g[0] += stat[dim][0]
        g[1] += stat[dim][1]
    for grp, (c, t) in groups.items():
        print("%-31s %8d %8d %9.2f" % (grp + " (micro)", c, t, (c / t * 100) if t else 0))

    # Overall
    tot_c = sum(stat[d][0] for d in DIM_ORDER)
    tot_t = sum(stat[d][1] for d in DIM_ORDER)
    macro = sum(accs) / len(accs) if accs else 0.0
    print("-" * 60)
    print("%-31s %8d %8d %9.2f" % ("Overall (micro)", tot_c, tot_t, (tot_c / tot_t * 100) if tot_t else 0))
    print("%-31s %26.2f" % ("Average (macro over 9 dims)", macro))
    print("  ^ compare this 'Average (macro)' to the paper's Average column.\n")


if __name__ == "__main__":
    main()
