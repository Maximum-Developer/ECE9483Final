#!/usr/bin/env bash
# NewSession5_math7b_p20_eval.sh — qwen25_math_7b_reasoning_p20 eval ONLY.
#
# One-liner from the OUTER Jupyter terminal of a fresh A100 Burst session:
#   bash /scratch/kc5511/Sessions/NewSession5_math7b_p20_eval.sh
#
# Env: overlay-Qwen3PruningTestFinalProject.ext3 + qwen3clean — the unused
# 5th environment (it was the TF project's env from Session 2; the original
# user-of-record is now done, so the overlay is free for reuse).
#
# Work: top up qwen25_math_7b_reasoning_p20 eval from 36/360 to 360
#       (324 examples, deepseek-ai/DeepSeek-R1-Distill-Qwen-7B as base, ~90-120 min).
#
# DEFENSIVE PRE-STEP
#   qwen3clean is the env where we previously hit the older-format
#   tokenizer_config.json AttributeError (qwen3_0_6b_family_p20). To
#   pre-empt that on MF's math7b_p20 pruned dir, the script re-saves
#   the tokenizer from the HF base model into the pruned dir before
#   EvaluateQwen3.py runs. Safe — that's tokenizer files only, not the
#   pruned weights, and other concurrent sessions don't read tokenizer
#   from this dir (NS4's BenchmarkSpeed512.py is already patched to load
#   tokenizer from base_model, not from the pruned dir).
set -uo pipefail

# Critical: disable user-site (~/.local/...) so Python skips the broken torch.
export PYTHONNOUSERSITE=1
unset PYTHONPATH 2>/dev/null || true

NETID="${NETID:-kc5511}"
SCRATCH="/scratch/${NETID}"
MF="${SCRATCH}/Qwen3MultiFamilyPruning_HPC"
OVERLAY="${SCRATCH}/overlay-Qwen3PruningTestFinalProject.ext3"
IMAGE="/share/apps/images/cuda12.1.1-cudnn8.9.0-devel-ubuntu22.04.2.sif"
CONDA_ENV_NAME="qwen3clean"
LABEL="qwen25_math_7b_reasoning_p20"
HF_ID="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"

# ─── Auto-enter Singularity from outer terminal ──────────────────────────────
if [[ ! -d /ext3 ]]; then
  [[ -f "${OVERLAY}" ]] || { echo "ERROR: overlay missing: ${OVERLAY}" >&2; exit 2; }
  [[ -d "${MF}"      ]] || { echo "ERROR: project missing: ${MF}"     >&2; exit 3; }
  [[ -f "${IMAGE}"   ]] || { echo "ERROR: image missing: ${IMAGE}"    >&2; exit 4; }
  echo "═══════════════════════════════════════════════════════════════════════"
  echo "  NewSession 5 — entering Singularity"
  echo "    Overlay:   ${OVERLAY}"
  echo "    Conda env: ${CONDA_ENV_NAME}    (the unused 5th env)"
  echo "    Work:      ${LABEL} eval 36→360"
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
LOGS_DIR="Logs/NewSession5_${LABEL}"
mkdir -p "${LOGS_DIR}"

python - <<'PY'
import sys, os, torch
print("python =", sys.executable)
print("env    =", os.environ.get("CONDA_DEFAULT_ENV"))
print("torch  =", torch.__version__, "cuda=", torch.cuda.is_available())
assert torch.cuda.is_available(), "CUDA not available — wrong env?"
PY

CKPT_DIR="PrunedModels/${LABEL}"
[[ -f "${CKPT_DIR}/pruned_state_dict.pt" ]] || { echo "ERROR: missing ${CKPT_DIR}" >&2; exit 5; }
[[ -f "Data/Prepared/Eval_All_360_Seed42.jsonl" ]] || { echo "ERROR: eval file missing" >&2; exit 6; }

rows=$(wc -l < "Results/${LABEL}/PerExampleResults.jsonl" 2>/dev/null || echo 0)
if [[ "${rows}" -ge 360 ]]; then
  echo "Already complete: ${LABEL} has ${rows} rows. Exiting."
  exit 0
fi
echo "Starting from ${rows}/360 rows."

# ─── Defensive pre-step: refresh tokenizer files in pruned dir ──────────────
echo
echo "─────────────────────────────────────────────────────────────────────"
echo "  Pre-step — refresh tokenizer files from HF base model into ${CKPT_DIR}"
echo "  (prevents the qwen3clean AttributeError seen earlier on stale configs)"
echo "─────────────────────────────────────────────────────────────────────"
python -u - "${HF_ID}" "${CKPT_DIR}" <<'PY'
import sys, shutil
from pathlib import Path
hf_id = sys.argv[1]
target = Path(sys.argv[2])
print(f"Loading tokenizer from HF: {hf_id}")
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(hf_id)
# Back up any existing tokenizer files first.
backup = target / "_tokenizer_backup"
backup.mkdir(exist_ok=True)
for fname in ("tokenizer.json","tokenizer_config.json","special_tokens_map.json","vocab.json","merges.txt","added_tokens.json"):
    src = target / fname
    if src.exists():
        shutil.copy2(src, backup / fname)
print(f"Backed up any prior tokenizer files to {backup}")
tok.save_pretrained(target)
print(f"Saved fresh tokenizer to {target}")
PY
pre_rc=$?
if [[ "${pre_rc}" -ne 0 ]]; then
  echo "ERROR: tokenizer pre-refresh failed (exit ${pre_rc}). Aborting before eval." >&2
  exit 7
fi

# ─── Main eval ──────────────────────────────────────────────────────────────
echo
echo "─────────────────────────────────────────────────────────────────────"
echo "[eval] ${LABEL}    log=${LOGS_DIR}/eval.log"
echo "─────────────────────────────────────────────────────────────────────"
python -u Scripts/EvaluateQwen3.py \
    --base_model "${HF_ID}" \
    --eval_file Data/Prepared/Eval_All_360_Seed42.jsonl \
    --output_dir Results \
    --model_label "${LABEL}" \
    --pruned_checkpoint_dir "${CKPT_DIR}" \
    --logs_dir "${LOGS_DIR}" \
    --seed 42 --dtype bfloat16 --device cuda --attn_implementation eager \
    2>&1 | tee "${LOGS_DIR}/eval.log"
rc="${PIPESTATUS[0]}"

final_rows=$(wc -l < "Results/${LABEL}/PerExampleResults.jsonl" 2>/dev/null || echo 0)
echo
if [[ "${rc}" -eq 0 && "${final_rows}" -ge 360 ]]; then
  echo "═══════════════════════════════════════════════════════════════════════"
  echo "  NewSession 5 DONE — ${LABEL}: ${final_rows} rows"
  echo "═══════════════════════════════════════════════════════════════════════"
else
  echo "═══════════════════════════════════════════════════════════════════════"
  echo "  NewSession 5 FAILED — exit ${rc}, rows=${final_rows}"
  echo "  Full log: ${LOGS_DIR}/eval.log"
  echo "═══════════════════════════════════════════════════════════════════════" >&2
fi
exit "${rc}"
