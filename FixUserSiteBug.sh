#!/usr/bin/env bash
# FixUserSiteBug.sh — fix the OSError(libtorch_global_deps.so) that crashed
# Session 4. Python's user-site (~/.local/lib/python3.10/site-packages/) had
# a partial torch install that shadowed the conda env's torch.
#
# THE FIX
#   Insert "export PYTHONNOUSERSITE=1" and "unset PYTHONPATH" at the top of
#   each NewSession*.sh, right after "set -uo pipefail". When PYTHONNOUSERSITE
#   is set, Python skips ~/.local/... entirely, so torch loads from the
#   activated conda env where it actually works.
#
#   The env var propagates through `singularity exec` (which inherits the
#   parent environment by default on NYU Burst) into /bin/bash -lc, through
#   `conda activate`, and into every python invocation inside the script.
#
# WHY ONLY NS4 FAILED
#   ~/.local torch matched the versions in qwen3multi_hpc{,2,3} envs, so
#   importing it worked there. It was incompatible with the newer torch in
#   qwen3prune_10pct (overlay-10pct-family.ext3), which is missing the
#   global_deps shared lib from your user-site copy.
#
# USAGE (run once from any terminal — no GPU, no Singularity needed):
#   bash /scratch/kc5511/Sessions/FixUserSiteBug.sh
#
# Then re-run NS4 (and any other NewSession you want hardened):
#   bash /scratch/kc5511/Sessions/NewSession4_math7b_p20_AND_bench512s.sh
#
# Idempotent: re-running this patcher prints [skip] for already-patched files.
set -uo pipefail

NETID="${NETID:-kc5511}"
SESS="/scratch/${NETID}/Sessions"

scripts=(
  "NewSession1_smollm3_p10.sh"
  "NewSession2_smollm3_p20.sh"
  "NewSession3_phi4_math7b_p10s.sh"
  "NewSession4_math7b_p20_AND_bench512s.sh"
)

ts="$(date +%Y%m%d_%H%M%S)"
n_patched=0; n_skipped=0; n_missing=0; n_failed=0

echo "═══════════════════════════════════════════════════════════════════════"
echo "  FixUserSiteBug — patching ${#scripts[@]} NewSession script(s) in ${SESS}"
echo "═══════════════════════════════════════════════════════════════════════"

for s in "${scripts[@]}"; do
  f="${SESS}/${s}"
  if [[ ! -f "$f" ]]; then
    echo "[miss] ${s}: file not found at ${f}"
    n_missing=$((n_missing+1))
    continue
  fi
  if grep -q "^export PYTHONNOUSERSITE=" "$f" 2>/dev/null; then
    echo "[skip] ${s}: already patched"
    n_skipped=$((n_skipped+1))
    continue
  fi
  cp -a "$f" "$f.bak.${ts}"
  if python3 - "$f" <<'PY'
import sys
from pathlib import Path
p = Path(sys.argv[1])
src = p.read_text()
marker = "set -uo pipefail"
if marker not in src:
    print(f"  marker 'set -uo pipefail' not found in {p}", file=sys.stderr)
    sys.exit(2)
inject = (
    marker
    + "\n\n"
    + "# Disable user-site (~/.local/...) so Python won't load a broken torch from there.\n"
    + "# Added by FixUserSiteBug.sh.\n"
    + "export PYTHONNOUSERSITE=1\n"
    + "unset PYTHONPATH 2>/dev/null || true\n"
)
# Replace ONLY the first occurrence, which is the top-of-file 'set -uo pipefail'.
new = src.replace(marker, inject, 1)
p.write_text(new)
PY
  then
    if bash -n "$f"; then
      echo "[patched] ${s}    (backup: ${s}.bak.${ts})"
      n_patched=$((n_patched+1))
    else
      echo "[FAIL] ${s}: bash -n failed after patch, restoring backup" >&2
      cp -a "$f.bak.${ts}" "$f"
      n_failed=$((n_failed+1))
    fi
  else
    echo "[FAIL] ${s}: python patch step failed, restoring backup" >&2
    cp -a "$f.bak.${ts}" "$f"
    n_failed=$((n_failed+1))
  fi
done

echo
echo "═══════════════════════════════════════════════════════════════════════"
echo "  Summary"
echo "    patched: ${n_patched}"
echo "    skipped: ${n_skipped}  (already had the fix)"
echo "    missing: ${n_missing}"
echo "    failed:  ${n_failed}"
echo
if (( n_patched > 0 )); then
  echo "  Re-run the failed session(s) now. NS4 was the one that crashed; resume with:"
  echo "    bash ${SESS}/NewSession4_math7b_p20_AND_bench512s.sh"
  echo
  echo "  This will re-attempt all 12 bench512s (none of them wrote a JSON, so they"
  echo "  all retry) and resume math7b_p20 eval from row 36/360."
fi
if (( n_failed > 0 )); then
  echo "  ⚠ Some patches failed and were rolled back. Show me their last 30 lines"
  echo "    and I'll diagnose."
  exit 1
fi
echo "═══════════════════════════════════════════════════════════════════════"
exit 0
