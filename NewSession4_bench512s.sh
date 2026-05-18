#!/usr/bin/env bash
# NewSession4_bench512s.sh — 12 bench512 runs only.
#
# One-liner from the OUTER Jupyter terminal of a fresh A100 Burst session:
#   bash /scratch/kc5511/Sessions/NewSession4_bench512s.sh
#
# Env: overlay-10pct-family.ext3 + qwen3prune_10pct  (same as the old failed
# NS4; NS1/NS2/NS3 are still holding their MF overlays).
#
# PYTHONNOUSERSITE=1 is baked in from the very start, fixing the
# OSError(libtorch_global_deps.so) crash from the previous attempt.
#
# Bench512 labels (12):
#   phi4_mini_reasoning_{base,p10,p20}
#   smollm3_3b_think_{base,p10,p20}
#   qwen3_4b_thinking_2507_{base,p10,p20}
#   qwen25_math_7b_reasoning_{base,p10,p20}
#
# Estimate: ~60-90 minutes.
set -uo pipefail

# Critical: disable user-site (~/.local/...) so Python skips the broken torch.
export PYTHONNOUSERSITE=1
unset PYTHONPATH 2>/dev/null || true

NETID="${NETID:-kc5511}"
SCRATCH="/scratch/${NETID}"
MF="${SCRATCH}/Qwen3MultiFamilyPruning_HPC"
OVERLAY="${SCRATCH}/overlay-10pct-family.ext3"
IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
CONDA_ENV_NAME="qwen3prune_10pct"

# All 12 bench512 labels. Tuple: label|hf_id|pruned_dir_or_blank
declare -a BENCH512_TARGETS=(
  "phi4_mini_reasoning_base|microsoft/Phi-4-mini-reasoning|"
  "phi4_mini_reasoning_p10|microsoft/Phi-4-mini-reasoning|PrunedModels/phi4_mini_reasoning_p10"
  "phi4_mini_reasoning_p20|microsoft/Phi-4-mini-reasoning|PrunedModels/phi4_mini_reasoning_p20"
  "smollm3_3b_think_base|HuggingFaceTB/SmolLM3-3B|"
  "smollm3_3b_think_p10|HuggingFaceTB/SmolLM3-3B|PrunedModels/smollm3_3b_think_p10"
  "smollm3_3b_think_p20|HuggingFaceTB/SmolLM3-3B|PrunedModels/smollm3_3b_think_p20"
  "qwen3_4b_thinking_2507_base|Qwen/Qwen3-4B-Thinking-2507|"
  "qwen3_4b_thinking_2507_p10|Qwen/Qwen3-4B-Thinking-2507|PrunedModels/qwen3_4b_thinking_2507_p10"
  "qwen3_4b_thinking_2507_p20|Qwen/Qwen3-4B-Thinking-2507|PrunedModels/qwen3_4b_thinking_2507_p20"
  "qwen25_math_7b_reasoning_base|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|"
  "qwen25_math_7b_reasoning_p10|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|PrunedModels/qwen25_math_7b_reasoning_p10"
  "qwen25_math_7b_reasoning_p20|deepseek-ai/DeepSeek-R1-Distill-Qwen-7B|PrunedModels/qwen25_math_7b_reasoning_p20"
)

# ─── Auto-enter Singularity from outer terminal ──────────────────────────────
if [[ ! -d /ext3 ]]; then
  [[ -f "${OVERLAY}" ]] || { echo "ERROR: overlay missing: ${OVERLAY}" >&2; exit 2; }
  [[ -d "${MF}"      ]] || { echo "ERROR: project missing: ${MF}"     >&2; exit 3; }
  [[ -f "${IMAGE}"   ]] || { echo "ERROR: image missing: ${IMAGE}"    >&2; exit 4; }
  echo "═══════════════════════════════════════════════════════════════════════"
  echo "  NewSession 4 — entering Singularity"
  echo "    Overlay:   ${OVERLAY}"
  echo "    Conda env: ${CONDA_ENV_NAME}"
  echo "    Work:      all 12 bench512s"
  echo "═══════════════════════════════════════════════════════════════════════"
  SELF="$(realpath "$0")"
  exec singularity exec --nv \
      --bind /scratch:/scratch \
      --overlay "${OVERLAY}:rw" \
      "${IMAGE}" \
      /bin/bash -lc "
        export PYTHONNOUSERSITE=1
        unset PYTHONPATH 2>/dev/null || true
        source /ext3/miniconda3/etc/profile.d/conda.sh
        conda activate '${CONDA_ENV_NAME}'
        export CONDA_ENV_NAME='${CONDA_ENV_NAME}'
        export TOKENIZERS_PARALLELISM=false
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        bash '${SELF}'
      "
fi

# ─── Inside Singularity now ──────────────────────────────────────────────────
cd "${MF}"
LOGS_DIR="Logs/NewSession4_bench512s"
mkdir -p "${LOGS_DIR}"

python - <<'PY'
import sys, os, torch
print("python =", sys.executable)
print("env    =", os.environ.get("CONDA_DEFAULT_ENV"))
print("torch  =", torch.__version__, "cuda=", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available — wrong env?"
PY

echo
echo "═══════════════════════════════════════════════════════════════════════"
echo "  12 bench512 runs  (uses patched BenchmarkSpeed512.py)"
echo "═══════════════════════════════════════════════════════════════════════"

n_done=0; n_skip=0; n_fail=0; failed=()

for entry in "${BENCH512_TARGETS[@]}"; do
  IFS='|' read -r LABEL HF_ID CKPT_DIR <<< "${entry}"
  SUMMARY="Results/${LABEL}/BenchmarkSummary512.json"
  LOG="${LOGS_DIR}/bench512_${LABEL}.log"
  if [[ -f "${SUMMARY}" ]]; then
    echo "[skip] ${LABEL} (BenchmarkSummary512.json exists)"
    n_skip=$((n_skip+1))
    continue
  fi
  EXTRA=()
  if [[ -n "${CKPT_DIR}" ]]; then
    if [[ ! -f "${CKPT_DIR}/pruned_state_dict.pt" ]]; then
      echo "[FAIL] ${LABEL}: missing ${CKPT_DIR}/pruned_state_dict.pt" >&2
      n_fail=$((n_fail+1)); failed+=("${LABEL} (missing ckpt)")
      continue
    fi
    EXTRA=("--pruned_checkpoint_dir" "${CKPT_DIR}")
  fi
  echo
  echo "─────────────────────────────────────────────────────────────────────"
  echo "[bench512] ${LABEL}    log=${LOG}"
  echo "─────────────────────────────────────────────────────────────────────"
  python -u Scripts/BenchmarkSpeed512.py \
      --base_model "${HF_ID}" \
      --output_dir Results \
      --model_label "${LABEL}" \
      --generate_tokens 512 \
      --warmup_runs 1 --measure_runs 3 \
      "${EXTRA[@]}" \
      2>&1 | tee "${LOG}"
  rc="${PIPESTATUS[0]}"
  if [[ "${rc}" -eq 0 && -f "${SUMMARY}" ]]; then
    echo "[ok]   ${LABEL}"; n_done=$((n_done+1))
  else
    echo "[FAIL] ${LABEL}: exit=${rc} — see ${LOG}" >&2
    n_fail=$((n_fail+1)); failed+=("${LABEL} (exit ${rc})")
  fi
done

echo
echo "═══════════════════════════════════════════════════════════════════════"
echo "  NewSession 4 summary"
echo "    done:    ${n_done}"
echo "    skipped: ${n_skip}"
echo "    failed:  ${n_fail}"
if (( n_fail > 0 )); then
  echo
  echo "  Failures:"
  for f in "${failed[@]}"; do echo "    - ${f}"; done
fi
echo "═══════════════════════════════════════════════════════════════════════"
exit "${n_fail}"
