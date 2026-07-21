#!/usr/bin/env bash
# goalloop-stop-hook.sh — drive a goal loop from a Claude Code Stop hook.
#
# The two halves of the loop glue:
#   exit oracle      — `goalloop goal` exit 0 is the only definition of done
#                      (structural blocks exit 3; a failing gate propagates
#                      its own exit code verbatim, e.g. a regressing
#                      `clankerprof compare` gate exits 5).
#   iteration prompt — `goalloop handoff` regenerates the next-iteration
#                      prompt from the loop files every time.
#
# Wire-up: see settings.snippet.json next to this file and
# examples/goalloop/README.md for the full recipe.
#
# Env knobs:
#   GOALLOOP_ROOT            loop root directory   (default: .)
#   GOALLOOP_MAX_ITERATIONS  runaway-loop cap      (default: 25)
#   GOALLOOP_BIN             goalloop executable   (default: goalloop)
#
# Contract with Claude Code Stop hooks (verified 2026-07): exiting 0 with no
# stdout allows the stop; exiting 0 with {"decision":"block","reason":...} on
# stdout blocks the stop and feeds the reason back to Claude as the next
# prompt. This hook deliberately keeps blocking when the hook input carries
# "stop_hook_active": true — that flag only says a stop hook already
# continued this session, which is true on every iteration of an intentional
# loop; bailing on it would cap the loop at a single continuation. The
# iteration counter below is the runaway guard that keeps the loop finite
# instead (the harness meters spend; the loop meters convergence).
set -u

ROOT="${GOALLOOP_ROOT:-.}"
MAX_ITERATIONS="${GOALLOOP_MAX_ITERATIONS:-25}"
BIN="${GOALLOOP_BIN:-goalloop}"
COUNTER_FILE="$ROOT/.goalloop-hook-iterations"

# Drain the hook's stdin JSON (unused beyond the semantics documented above).
cat > /dev/null

# Harness-side spend guard. This cap is NOT the audit's max_rounds — it
# bounds harness iterations, not adversarial-audit rounds.
count=0
if [ -f "$COUNTER_FILE" ]; then
  count="$(cat "$COUNTER_FILE" 2> /dev/null || printf '0')"
fi
case "$count" in
  '' | *[!0-9]*) count=0 ;;
esac
count=$((count + 1))
printf '%s\n' "$count" > "$COUNTER_FILE"
if [ "$count" -gt "$MAX_ITERATIONS" ]; then
  printf 'goalloop stop-hook: iteration cap (%s) reached without `goalloop goal` exit 0 — allowing stop; escalate to the operator (start from `goalloop status --root %s`).\n' \
    "$MAX_ITERATIONS" "$ROOT" >&2
  exit 0
fi

# The exit oracle: goal met -> reset the counter and allow the stop.
if "$BIN" goal --root "$ROOT" > /dev/null 2>&1; then
  rm -f "$COUNTER_FILE"
  exit 0
fi

# Not done: block the stop, handing back the regenerated iteration prompt.
if ! REASON="$("$BIN" handoff --root "$ROOT" 2> /dev/null)"; then
  REASON="goalloop handoff failed; run \`goalloop status --root $ROOT\` and continue the loop from the tracker."
fi
if command -v jq > /dev/null 2>&1; then
  jq -n --arg reason "$REASON" '{"decision": "block", "reason": $reason}'
else
  REASON="$REASON" python3 -c 'import json, os; print(json.dumps({"decision": "block", "reason": os.environ["REASON"]}))'
fi
exit 0
