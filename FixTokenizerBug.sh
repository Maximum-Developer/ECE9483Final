#!/usr/bin/env bash
# FixTokenizerBug.sh — fix the AttributeError that crashes 512-token bench
# when loading PRUNED checkpoints in the qwen3clean env.
#
# ROOT CAUSE
#   The pruned ckpt dir's tokenizer_config.json was saved by an older
#   transformers version with `extra_special_tokens` serialized as a LIST.
#   The newer transformers (>=4.51) in qwen3clean calls
#       self.SPECIAL_TOKENS_ATTRIBUTES + list(special_tokens.keys())
#   on it, which fails because lists have no .keys(). The protobuf
#   ImportError in the trace is just an exception-during-exception artifact
#   because TF's Requirements.txt doesn't list `protobuf`; it is NOT the
#   underlying cause and installing protobuf does not fix it.
#
# FIX
#   In Scripts/BenchmarkSpeed512.py (TF + MF only), replace the call to
#   load_pruned_checkpoint(...) with inline logic that:
#     * loads the TOKENIZER from args.base_model (HF cache; well-formed)
#     * loads the MODEL from args.base_model, applies prune_spec, loads
#       pruned_state_dict.pt (same as load_pruned_checkpoint).
#   Pruning here is attention-head/dim pruning; vocab is untouched, so
#   loading tokenizer from base_model is functionally identical.
#
# WHAT THIS SCRIPT DOES NOT TOUCH
#   * Qwen3PruningUtils.py            ← shared with EvaluateQwen3.py
#   * Any pruned ckpt directory
#   * Any Results/ / Summaries/ / HF cache
#   * Any conda env's installed packages
#   * Any currently-running Python process (in-memory module copies are
#     unaffected by file-on-disk changes; only the NEXT per-label python
#     invocation picks up the patched file)
#
# USAGE
#   bash FixTokenizerBug.sh                                  # apply patch (default)
#   bash FixTokenizerBug.sh apply
#   bash FixTokenizerBug.sh inspect <label> [project_root]   # dump the offending tokenizer_config.json
#       e.g. bash FixTokenizerBug.sh inspect qwen3_0_6b_no_think_p20
#   bash FixTokenizerBug.sh test <label> [project_root]      # run ONE label live with the patched script
#       e.g. bash FixTokenizerBug.sh test qwen3_0_6b_no_think_p20
#
set -uo pipefail

SCRATCH="${SCRATCH:-/scratch/kc5511}"
TF="${SCRATCH}/Qwen3PruningTestFinalProject"
MF="${SCRATCH}/Qwen3MultiFamilyPruning_HPC"

ACTION="${1:-apply}"

# ─── helper: resolve pruned-dir name for a TF label ─────────────────────────
resolve_tf_label() {
  local label="$1"
  python3 - "${label}" <<'PY'
import sys
sys.path.insert(0, "Scripts")
from RunQwen3Experiments import MODEL_SPECS
wanted = sys.argv[1]
for spec in MODEL_SPECS:
    for mode_obj in spec.eval_modes:
        for variant in ("base", "p20", "p30"):
            lab = f"{mode_obj.label_family}_{variant}"
            if lab == wanted:
                pruned_fam = (spec.prune_label_family + "_" + variant) if variant != "base" else ""
                print(f"{variant}\t{spec.base_model}\t{mode_obj.thinking_mode}\t{mode_obj.sampling_profile}\t{pruned_fam}")
                sys.exit(0)
sys.exit(1)
PY
}

# ─── Mode: inspect ──────────────────────────────────────────────────────────
if [[ "${ACTION}" == "inspect" ]]; then
  LABEL="${2:-}"
  PROJ_ROOT="${3:-${TF}}"
  if [[ -z "${LABEL}" ]]; then
    echo "usage: bash FixTokenizerBug.sh inspect <label> [project_root]" >&2
    exit 2
  fi
  cd "${PROJ_ROOT}" || { echo "ERROR: ${PROJ_ROOT} missing" >&2; exit 3; }
  meta="$(resolve_tf_label "${LABEL}")" || { echo "ERROR: label ${LABEL} not found in MODEL_SPECS." >&2; exit 4; }
  IFS=$'\t' read -r VARIANT BASE_MODEL THINK SAMP PRUNED_FAM <<< "${meta}"
  if [[ -z "${PRUNED_FAM}" ]]; then
    echo "Label ${LABEL} is a base variant — its tokenizer is loaded from HF, not from disk. There is nothing to inspect on disk."
    exit 0
  fi
  CFG="${PROJ_ROOT}/PrunedModels/${PRUNED_FAM}/tokenizer_config.json"
  if [[ ! -f "${CFG}" ]]; then
    echo "ERROR: tokenizer_config.json missing: ${CFG}" >&2; exit 5
  fi
  echo "═══════════════════════════════════════════════════════════════════"
  echo "  Inspecting:  ${CFG}"
  echo "═══════════════════════════════════════════════════════════════════"
  echo
  echo "Look for the line  \"extra_special_tokens\": [ ... ]  (LIST = bug)"
  echo "                vs \"extra_special_tokens\": { ... }  (DICT = OK)"
  echo
  python3 - "${CFG}" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
val = data.get("extra_special_tokens", None)
if val is None:
    print("Result: field NOT PRESENT — would default to {} dict. No bug from this field.")
else:
    t = type(val).__name__
    print(f"Result: extra_special_tokens is a {t.upper()}.")
    if t == "list":
        print("→ This is the BUG. transformers >=4.51 calls .keys() on it.")
    elif t == "dict":
        print("→ This field is fine. The bug must be elsewhere.")
    print()
    print("Value:", json.dumps(val, indent=2))
PY
  exit 0
fi

# ─── Mode: test ─────────────────────────────────────────────────────────────
if [[ "${ACTION}" == "test" ]]; then
  LABEL="${2:-}"
  PROJ_ROOT="${3:-${TF}}"
  if [[ -z "${LABEL}" ]]; then
    echo "usage: bash FixTokenizerBug.sh test <label> [project_root]" >&2
    exit 2
  fi
  cd "${PROJ_ROOT}" || { echo "ERROR: ${PROJ_ROOT} missing" >&2; exit 3; }
  meta="$(resolve_tf_label "${LABEL}")" || { echo "ERROR: label ${LABEL} not found." >&2; exit 4; }
  IFS=$'\t' read -r VARIANT BASE_MODEL THINK SAMP PRUNED_FAM <<< "${meta}"
  EXTRA=()
  if [[ "${VARIANT}" != "base" ]]; then
    CKPT="PrunedModels/${PRUNED_FAM}/pruned_state_dict.pt"
    if [[ ! -f "${CKPT}" ]]; then echo "ERROR: pruned ckpt missing: ${CKPT}" >&2; exit 5; fi
    EXTRA=("--pruned_checkpoint_dir" "PrunedModels/${PRUNED_FAM}")
  fi
  echo "═══════════════════════════════════════════════════════════════════"
  echo "  Live test, label: ${LABEL}"
  echo "  base_model=${BASE_MODEL}  variant=${VARIANT}  thinking=${THINK}  sampling=${SAMP}"
  echo "═══════════════════════════════════════════════════════════════════"
  exec python -u Scripts/BenchmarkSpeed512.py \
      --base_model "${BASE_MODEL}" \
      --output_dir "Results" \
      --model_label "${LABEL}" \
      --generate_tokens 512 \
      --warmup_runs 1 \
      --measure_runs 3 \
      --thinking_mode "${THINK}" \
      --sampling_profile "${SAMP}" \
      "${EXTRA[@]}"
fi

# ─── Mode: apply ────────────────────────────────────────────────────────────
if [[ "${ACTION}" != "apply" ]]; then
  echo "usage: bash FixTokenizerBug.sh [apply|inspect <label>|test <label>]" >&2
  exit 2
fi

for proj_root in "${TF}" "${MF}"; do
  if [[ ! -f "${proj_root}/Scripts/BenchmarkSpeed512.py" ]]; then
    echo "ERROR: ${proj_root}/Scripts/BenchmarkSpeed512.py missing." >&2
    exit 6
  fi
done

ts="$(date +%Y%m%d_%H%M%S)"

# ─── In-place surgical patch via Python text-edit ───────────────────────────
patch_file() {
  local f="$1"
  local proj_name="$2"
  python3 - "$f" "$proj_name" <<'PY'
import sys, re, pathlib
path = pathlib.Path(sys.argv[1])
proj_name = sys.argv[2]
src = path.read_text()
if "Patched by FixTokenizerBug.sh" in src:
    print(f"[skip] {path} already patched.")
    sys.exit(0)

# The block we're replacing (TF and MF have slightly different shapes — try TF first).
tf_old = (
"    if args.pruned_checkpoint_dir:\n"
"        model, tokenizer, _ = load_pruned_checkpoint(\n"
"            base_model_name=args.base_model,\n"
"            checkpoint_dir=args.pruned_checkpoint_dir,\n"
"            torch_dtype=torch_dtype,\n"
"            device=args.device,\n"
"            attn_implementation=args.attn_implementation,\n"
"            local_files_only=args.local_files_only,\n"
"        )\n"
)
tf_new = (
"    if args.pruned_checkpoint_dir:\n"
"        # Patched by FixTokenizerBug.sh: load tokenizer from base_model (HF cache)\n"
"        # to bypass an AttributeError in transformers>=4.51 caused by older\n"
"        # tokenizer_config.json files inside pruned ckpt dirs that serialize\n"
"        # `extra_special_tokens` as a list rather than a dict. Pruning here\n"
"        # is attention-head/dim pruning; the vocab is unchanged, so loading\n"
"        # tokenizer from base_model is functionally identical.\n"
"        from Qwen3PruningUtils import apply_prune_spec, load_json\n"
"        from pathlib import Path as _Path\n"
"        tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)\n"
"        _ckpt_dir = _Path(args.pruned_checkpoint_dir)\n"
"        _prune_spec = load_json(_ckpt_dir / 'prune_spec.json')\n"
"        model = AutoModelForCausalLM.from_pretrained(\n"
"            args.base_model,\n"
"            torch_dtype=torch_dtype,\n"
"            low_cpu_mem_usage=True,\n"
"            attn_implementation=args.attn_implementation,\n"
"            local_files_only=args.local_files_only,\n"
"        )\n"
"        model.to(args.device)\n"
"        apply_prune_spec(model, _prune_spec)\n"
"        _state_dict = torch.load(_ckpt_dir / 'pruned_state_dict.pt', map_location='cpu')\n"
"        _missing, _unexpected = model.load_state_dict(_state_dict, strict=True)\n"
"        if _missing or _unexpected:\n"
"            raise RuntimeError(f'State dict mismatch. Missing={_missing}, unexpected={_unexpected}')\n"
"        model.eval()\n"
)

# The MultiFamily project's BenchmarkSpeed512.py uses positional args + the
# extra trust_remote_code argument from spec.
mf_old = (
"        if args.pruned_checkpoint_dir:\n"
"            model, tokenizer, _ = load_pruned_checkpoint(\n"
"                base_model, args.pruned_checkpoint_dir, torch_dtype, args.device,\n"
"                args.attn_implementation, args.local_files_only, spec.trust_remote_code,\n"
"            )\n"
)
mf_new = (
"        if args.pruned_checkpoint_dir:\n"
"            # Patched by FixTokenizerBug.sh: tokenizer from base_model (HF cache)\n"
"            from Qwen3PruningUtils import apply_prune_spec, load_json\n"
"            from pathlib import Path as _Path\n"
"            tokenizer = AutoTokenizer.from_pretrained(\n"
"                base_model, local_files_only=args.local_files_only,\n"
"                trust_remote_code=spec.trust_remote_code,\n"
"            )\n"
"            _ckpt_dir = _Path(args.pruned_checkpoint_dir)\n"
"            _prune_spec = load_json(_ckpt_dir / 'prune_spec.json')\n"
"            model = AutoModelForCausalLM.from_pretrained(\n"
"                base_model, torch_dtype=torch_dtype, low_cpu_mem_usage=True,\n"
"                attn_implementation=args.attn_implementation,\n"
"                local_files_only=args.local_files_only,\n"
"                trust_remote_code=spec.trust_remote_code,\n"
"            )\n"
"            model.to(args.device)\n"
"            apply_prune_spec(model, _prune_spec)\n"
"            _state_dict = torch.load(_ckpt_dir / 'pruned_state_dict.pt', map_location='cpu')\n"
"            _missing, _unexpected = model.load_state_dict(_state_dict, strict=True)\n"
"            if _missing or _unexpected:\n"
"                raise RuntimeError(f'State dict mismatch. Missing={_missing}, unexpected={_unexpected}')\n"
"            model.eval()\n"
)

new_src = None
if tf_old in src:
    new_src = src.replace(tf_old, tf_new, 1)
    flavor = "TF"
elif mf_old in src:
    new_src = src.replace(mf_old, mf_new, 1)
    flavor = "MF"
else:
    print(f"ERROR: could not locate the exact pruned-load block in {path}. No changes made.")
    print("This means the file is structurally different from what FixTokenizerBug.sh expects.")
    sys.exit(7)

# Also ensure `import torch` is at module scope (TF already has it; just in case).
if "\nimport torch\n" not in new_src and "\nimport torch" not in new_src:
    print(f"WARN: {path} does not import torch at module scope. Adding fallback inside the patched block via local import would be needed.")

path.write_text(new_src)
print(f"[done] patched {flavor} flavor: {path}")
PY
}

for proj_root in "${TF}" "${MF}"; do
  src_file="${proj_root}/Scripts/BenchmarkSpeed512.py"
  cp -a "${src_file}" "${src_file}.bak.${ts}"
  echo "Backup: ${src_file}.bak.${ts}"
  patch_file "${src_file}" "$(basename "${proj_root}")"
done

# Syntax check after patching
echo
echo "─── ast.parse check on patched files ───"
for proj_root in "${TF}" "${MF}"; do
  src_file="${proj_root}/Scripts/BenchmarkSpeed512.py"
  if python3 -c "import ast; ast.parse(open('${src_file}').read())"; then
    echo "OK  ${src_file}"
  else
    echo "FAIL ${src_file} — restoring backup."
    cp -a "${src_file}.bak.${ts}" "${src_file}"
    exit 8
  fi
done

cat <<NOTE

═══════════════════════════════════════════════════════════════════
  Patch applied.

  WHAT TO DO NEXT (Session 2 Singularity shell):

  1. Run ONE label live to confirm the fix works:

       bash $(realpath "$0") test qwen3_0_6b_no_think_p20

     You should see "Wrote Results/qwen3_0_6b_no_think_p20/BenchmarkSummary512.json"
     at the end with no AttributeError.

  2. Once the live test passes, resume the full bench batch:

       cd /scratch/kc5511/Qwen3PruningTestFinalProject
       bash Jobs/Run512BenchmarkAll.sh all

     The fixed driver (from the previous Fix512Bench.sh patch) will
     continue past any failure and print a clean PASS/FAIL summary.

  ROLLBACK (if anything goes wrong):
       cp ${TF}/Scripts/BenchmarkSpeed512.py.bak.${ts}  ${TF}/Scripts/BenchmarkSpeed512.py
       cp ${MF}/Scripts/BenchmarkSpeed512.py.bak.${ts}  ${MF}/Scripts/BenchmarkSpeed512.py

═══════════════════════════════════════════════════════════════════
NOTE
