#!/usr/bin/env bash
# goalloop-codex-driver.sh — drive a goal loop with Codex exec rounds.
#
# Each round: if `goalloop goal` exits 0 the loop is done; otherwise one
# `codex exec` iteration runs, seeded with the regenerated `goalloop handoff`
# prompt. The final `goalloop goal` run sets the driver's exit code:
#   0  goal met (all rows finished, gates green, any configured audit
#      converged)
#   3  structural block (contract or pinned-file drift, empty tracker,
#      pending rows, unconverged audit)
#   *  a failing gate's own exit code, propagated verbatim (e.g. a
#      regressing `clankerprof compare` gate exits 5)
#
# Env knobs:
#   GOALLOOP_ROOT        loop root directory            (default: .)
#   GOALLOOP_MAX_ROUNDS  codex rounds before giving up  (default: 25)
#   GOALLOOP_BIN         goalloop executable            (default: goalloop)
#   CODEX_BIN            codex executable               (default: codex)
#
# The round cap is a harness-side spend guard, NOT the audit's max_rounds:
# the harness meters spend, the loop meters convergence. Never weaken
# charter gates or audit policy to make `goal` pass — that is recorded
# contract drift and blocks the loop until an explicit re-lock
# (docs/GOALLOOP.md).
set -u

ROOT="${GOALLOOP_ROOT:-.}"
MAX_ROUNDS="${GOALLOOP_MAX_ROUNDS:-25}"
BIN="${GOALLOOP_BIN:-goalloop}"
CODEX="${CODEX_BIN:-codex}"

round=1
while [ "$round" -le "$MAX_ROUNDS" ]; do
  if "$BIN" goal --root "$ROOT" > /dev/null 2>&1; then
    printf 'goalloop codex driver: goal met after %s completed round(s).\n' \
      "$((round - 1))" >&2
    exit 0
  fi
  printf 'goalloop codex driver: round %s/%s\n' "$round" "$MAX_ROUNDS" >&2
  "$CODEX" exec --sandbox workspace-write "$("$BIN" handoff --root "$ROOT")"
  round=$((round + 1))
done

# Out of rounds (or the last round just finished the work): the final goal
# check is the verdict, and its exit code is the driver's exit code.
"$BIN" goal --root "$ROOT"
