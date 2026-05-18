#!/usr/bin/env bash
# CheckSessionStatus.sh — tell me which of the 5 sessions still has work.
#
# Each label in every project has a designated owner session (S1..S5). This
# script walks every owned label, checks the relevant evidence files
# (PerExampleResults.jsonl, BenchmarkSummary.json, BenchmarkSummary512.json),
# and reports the session number(s) that are NOT YET FINISHED.
#
# Usage:
#   bash CheckSessionStatus.sh                       # uses /scratch/kc5511 by default
#   bash CheckSessionStatus.sh /scratch/$USER         # override scratch root
#   bash CheckSessionStatus.sh /scratch/kc5511 brief  # one-line-per-session summary, no detail
#
# Runs anywhere with Python 3 — no GPU, no Singularity, no torch needed.
# Exit code 0 iff every session is fully done; 1 otherwise.

set -euo pipefail

SCRATCH="${1:-/scratch/kc5511}"
MODE="${2:-detailed}"  # detailed | brief

if [[ ! -d "${SCRATCH}" ]]; then
  echo "ERROR: scratch directory not found: ${SCRATCH}" >&2
  exit 2
fi

python3 - "${SCRATCH}" "${MODE}" <<'PY'
import json
import sys
from pathlib import Path

scratch = Path(sys.argv[1])
mode    = sys.argv[2]
MF = scratch / "Qwen3MultiFamilyPruning_HPC"
TF = scratch / "Qwen3PruningTestFinalProject"
TP = scratch / "Qwen3Pruning10PctFamilyOnly"

EXPECTED_EVAL = 360


# ─── Atomic file checks ─────────────────────────────────────────────────────
def count_jsonl_rows(path: Path) -> int:
    if not path.exists():
        return 0
    try:
        with path.open("r", encoding="utf-8") as fp:
            return sum(1 for ln in fp if ln.strip())
    except Exception:
        return -1


def bench_ok(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)
        return isinstance(data.get("mean_latency_sec"), (int, float))
    except Exception:
        return False


def check_label(project_dir: Path, label: str, need_eval: bool, need_b64: bool, need_b512: bool):
    """Return list of issue strings; empty list = label fully satisfies this session's requirements."""
    d = project_dir / "Results" / label
    issues = []
    if need_eval:
        n = count_jsonl_rows(d / "PerExampleResults.jsonl")
        if n < EXPECTED_EVAL:
            issues.append(f"eval={n}/{EXPECTED_EVAL}")
    if need_b64:
        if not bench_ok(d / "BenchmarkSummary.json"):
            issues.append("bench64=MISSING")
    if need_b512:
        if not bench_ok(d / "BenchmarkSummary512.json"):
            issues.append("bench512=MISSING")
    return issues


# ─── Label enumerators (per project spec module) ────────────────────────────
def mf_labels_for_stems(wanted_stems):
    """Return labels (base, p10, p20) for MultiFamily specs whose label_stem is in wanted_stems."""
    sys.path.insert(0, str(MF / "Scripts"))
    try:
        from ModelRegistry import all_model_specs  # type: ignore
        out = []
        for s in all_model_specs():
            if s.label_stem in wanted_stems:
                out.extend([s.base_label, s.pruned_label(0.10), s.pruned_label(0.20)])
        return out
    finally:
        try: sys.path.remove(str(MF / "Scripts"))
        except ValueError: pass


def tf_labels_for_specs(wanted_spec_names):
    """Return TF labels (base, p20, p30) for TF MODEL_SPECS whose name is in wanted_spec_names (None=all)."""
    sys.path.insert(0, str(TF / "Scripts"))
    try:
        from RunQwen3Experiments import MODEL_SPECS  # type: ignore
        out = []
        for sp in MODEL_SPECS:
            if wanted_spec_names is None or sp.name in wanted_spec_names:
                for m in sp.eval_modes:
                    for v in ("base", "p20", "p30"):
                        out.append(f"{m.label_family}_{v}")
        return out
    finally:
        try: sys.path.remove(str(TF / "Scripts"))
        except ValueError: pass


def tp_labels_all():
    """Return all 16 10Pct labels."""
    sys.path.insert(0, str(TP / "Scripts"))
    try:
        from RunQwen3Experiments10Pct import MODEL_SPECS  # type: ignore
        out = []
        for sp in MODEL_SPECS:
            for m in sp.eval_modes:
                for v in ("base", "p10"):
                    out.append(f"{m.label_family}_{v}")
        return out
    finally:
        try: sys.path.remove(str(TP / "Scripts"))
        except ValueError: pass


# ─── Build per-session "checks" lists ───────────────────────────────────────
# Each entry: (project_dir, project_name, label, need_eval, need_b64, need_b512)
def build_sessions():
    # Session 1 — Llama complete pipeline (eval + bench64 + bench512 for 6 labels)
    s1 = [
        (MF, "MultiFamily", lab, True, True, True)
        for lab in mf_labels_for_stems({"llama_3_1_8b_nemotron_reasoning", "llama_3_1_8b_instruct"})
    ]

    # Session 2 — TF 8B+14B eval top-up + ALL 30 TF labels 512-bench
    s2 = [
        (TF, "TestFinal", lab, True, False, False)
        for lab in tf_labels_for_specs({"qwen3_8b_family", "qwen3_14b_family"})
    ] + [
        (TF, "TestFinal", lab, False, False, True)
        for lab in tf_labels_for_specs(None)
    ]

    # Session 3 PART A — TF qwen3_4b_thinking_2507 eval (3 labels)
    # Session 3 PART B — MF phi4_mini_reasoning + smollm3_3b_think eval + 512-bench (6 labels)
    s3 = [
        (TF, "TestFinal", lab, True, False, False)
        for lab in tf_labels_for_specs({"qwen3_4b_thinking_2507"})
    ] + [
        (MF, "MultiFamily", lab, True, False, True)
        for lab in mf_labels_for_stems({"phi4_mini_reasoning", "smollm3_3b_think"})
    ]

    # Session 4 — MF qwen25_math_7b_reasoning + qwen3_4b_thinking_2507 eval + 512-bench (6 labels)
    s4 = [
        (MF, "MultiFamily", lab, True, False, True)
        for lab in mf_labels_for_stems({"qwen25_math_7b_reasoning", "qwen3_4b_thinking_2507"})
    ]

    # Session 5 — MF medium+light eval + 512-bench (18 labels) + 10Pct 512-bench (16) + final summary
    s5_mf_stems = {
        "qwen25_math_7b_instruct",
        "qwen25_math_1_5b_reasoning",
        "qwen25_math_1_5b_instruct",
        "phi4_mini_instruct",
        "smollm3_3b_no_think",
        "qwen3_4b_instruct_2507",
    }
    s5 = [
        (MF, "MultiFamily", lab, True, False, True)
        for lab in mf_labels_for_stems(s5_mf_stems)
    ] + [
        (TP, "10Pct", lab, False, False, True)
        for lab in tp_labels_all()
    ]

    return {
        1: ("Llama complete pipeline (MF)",                                     s1),
        2: ("TF 8B+14B eval top-up + all 30 TF 512-bench",                       s2),
        3: ("TF 4B-thinking-2507 + MF phi4_reasoning + smollm3_think (+512-bench)", s3),
        4: ("MF 7B-reasoning + 4B-thinking-2507 (eval + 512-bench)",             s4),
        5: ("MF medium+light + 10Pct 512-bench + final summary",                 s5),
    }


def check_session_5_summary():
    """Session 5 also runs the final summarize phase for all 3 projects."""
    out_issues = []
    summary_files = [
        (MF, "MultiFamily AccuracySummary",        MF / "Summaries" / "AccuracySummary.csv"),
        (MF, "MultiFamily EfficiencySummary",      MF / "Summaries" / "EfficiencySummary.csv"),
        (TF, "TestFinal AccuracySummary",          TF / "Summaries" / "AccuracySummary.csv"),
        (TF, "TestFinal EfficiencySummary",        TF / "Summaries" / "EfficiencySummary.csv"),
        (TP, "10Pct AccuracySummary",              TP / "Summaries" / "AccuracySummary.csv"),
        (TP, "10Pct EfficiencySummary",            TP / "Summaries" / "EfficiencySummary.csv"),
    ]
    for proj_dir, desc, path in summary_files:
        if not proj_dir.exists():
            continue
        if not path.exists() or path.stat().st_size == 0:
            out_issues.append(f"final summary {desc} MISSING ({path.name})")
    return out_issues


# ─── Run all checks ─────────────────────────────────────────────────────────
sessions = build_sessions()
results = {}
for sid, (desc, checks) in sessions.items():
    issues_per_label = []
    for proj_dir, proj_name, label, ne, nb64, nb512 in checks:
        if not proj_dir.exists():
            issues_per_label.append((proj_name, label, ["project_dir_missing"]))
            continue
        iss = check_label(proj_dir, label, ne, nb64, nb512)
        if iss:
            issues_per_label.append((proj_name, label, iss))
    extra = []
    if sid == 5:
        extra = check_session_5_summary()
    results[sid] = (desc, issues_per_label, extra)


# ─── Output ─────────────────────────────────────────────────────────────────
unfinished = [sid for sid, (_, iss, extra) in results.items() if iss or extra]
finished   = [sid for sid in sorted(results) if sid not in unfinished]

print()
print("=" * 80)
print("  Session-level completion status")
print("=" * 80)
for sid in sorted(results):
    desc, iss, extra = results[sid]
    n_total = len(sessions[sid][1])
    n_problem_labels = len(iss)
    if not iss and not extra:
        mark = "✓ DONE    "
        detail = f"all {n_total} owned items complete"
    else:
        mark = "✗ NOT DONE"
        bits = []
        if n_problem_labels:
            bits.append(f"{n_problem_labels}/{n_total} labels incomplete")
        if extra:
            bits.append(f"{len(extra)} summary file(s) missing")
        detail = "; ".join(bits)
    print(f"  Session {sid}: {mark}  — {desc}")
    print(f"             {detail}")

print()
print("=" * 80)
if unfinished:
    print(f"  Sessions NOT yet finished: {', '.join(str(s) for s in unfinished)}")
else:
    print(f"  All 5 sessions FINISHED. ✓")
if finished:
    print(f"  Sessions complete:         {', '.join(str(s) for s in finished)}")
print("=" * 80)

if mode == "detailed" and unfinished:
    print()
    print("─" * 80)
    print("  Per-incomplete-session detail")
    print("─" * 80)
    for sid in unfinished:
        desc, iss, extra = results[sid]
        print()
        print(f"  Session {sid} ({desc}):")
        if iss:
            print(f"    {len(iss)} label(s) still need work:")
            for proj_name, label, problems in iss:
                print(f"      [{proj_name:11s}] {label:48s}  {', '.join(problems)}")
        if extra:
            print(f"    Extra Session-5-only checks:")
            for e in extra:
                print(f"      {e}")
    print()

sys.exit(1 if unfinished else 0)
PY
