#!/bin/bash
# Mac-only closeout for docs/CLAUDE_TO_CODEX_UI_HANDOFF.md section 4.
# Run from anywhere:  bash ~/Code/budget-beam/scripts/ui_backend_closeout.sh
# Writes a log to ~/bb-data/demo/closeout.log that Claude reads afterwards.
set -o pipefail
cd "$(dirname "$0")/.." || exit 1
export BUDGET_BEAM_DATA="$HOME/bb-data" PYTHONPATH=python
LOG="$BUDGET_BEAM_DATA/demo/closeout.log"
PY=./.venv/bin/python
step() { echo; echo "=== $* ($(date '+%H:%M:%S'))"; }
{
  step "backend tests";   $PY -m pytest demo/tests app/tests -q || exit 1
  for e in msmarco1m msmarco1m_nsg msmarco1m_vamana gist1m; do
    step "groups $e";     $PY -m demo.groups --exp "$e" || exit 1
  done
  step "packages for text"
  $PY -c "import datasets, sentence_transformers" 2>/dev/null || \
    $PY -m pip install -q datasets sentence-transformers || exit 1
  if [ -f "$BUDGET_BEAM_DATA/demo/text/msmarco1m.sqlite" ]; then
    step "text file exists, skipped"
  else
    step "text file";     $PY -m demo.text --bundle msmarco1m --device mps || exit 1
  fi
  step "group fixtures";  $PY -m demo.fixtures || exit 1
  step "live fixtures";   $PY -m demo.fixtures --live msmarco1m 0.95 2193 1624 \
                              --custom "what is the capital of wisconsin" || exit 1
  step "live fixture, no matched baseline"
  $PY -m demo.fixtures --live msmarco1m_vamana 0.9 2193 || exit 1
  step "core tests";      $PY -m pytest tests -q
  step "done"
} 2>&1 | tee "$LOG"
