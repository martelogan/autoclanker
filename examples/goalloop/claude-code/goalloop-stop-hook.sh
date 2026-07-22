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
#   GOALLOOP_MAX_ITERATIONS  runaway-loop cap      (default: 25; must be a
#                            positive integer — malformed values fail closed)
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
# instead (the harness meters spend; the loop meters convergence). If that
# counter cannot be read or written, the guard fails closed: the hook allows
# the stop with an explanatory stderr message rather than blocking forever
# on a cap it can no longer enforce. A malformed GOALLOOP_MAX_ITERATIONS
# fails closed the same way: the stop is allowed with a message naming the
# bad value — the cap is never silently disabled.
set -u

ROOT="${GOALLOOP_ROOT:-.}"
# No ':-' here: an empty-but-set GOALLOOP_MAX_ITERATIONS is a
# misconfiguration that must fail closed below, not silently take the
# default.
MAX_ITERATIONS="${GOALLOOP_MAX_ITERATIONS-25}"
BIN="${GOALLOOP_BIN:-goalloop}"
COUNTER_FILE="$ROOT/.goalloop-hook-iterations"

# Drain the hook's stdin JSON (unused beyond the semantics documented above).
cat > /dev/null

# Runaway-cap validation. Fail CLOSED on a malformed GOALLOOP_MAX_ITERATIONS
# (typo, empty, zero, negative, non-integer, or out of the shell integer
# range): a cap the hook cannot parse OR cannot compare cannot bound the
# loop, so allow the stop (exit 0, no stdout — the non-blocking decision)
# with an explanatory message naming the bad value, never fall through to
# blocking with the cap silently disabled. The counter is left untouched so
# a corrected cap resumes from the true count.
cap_valid=yes
case "$MAX_ITERATIONS" in
  '' | *[!0-9]*) cap_valid=no ;;
esac
# A digit-only value can still overflow the shell's signed 64-bit integer
# arithmetic (e.g. a 36-digit value), which makes every `[ ... -eq/-gt ... ]`
# below error with "integer expression expected" and fall through to blocking
# with the cap silently disabled. The lexical check above passes such values,
# so bound-check the magnitude here against the 64-bit signed max as a
# string-length + lexical guard (no arithmetic, so it never overflows itself).
# Leading zeros are stripped first so 0-padded in-range values stay valid.
if [ "$cap_valid" = yes ]; then
  _cap_max=9223372036854775807
  _cap_digits="${MAX_ITERATIONS#"${MAX_ITERATIONS%%[!0]*}"}"
  [ -n "$_cap_digits" ] || _cap_digits=0
  if [ "${#_cap_digits}" -gt "${#_cap_max}" ]; then
    cap_valid=no
  elif [ "${#_cap_digits}" -eq "${#_cap_max}" ] && [[ "$_cap_digits" > "$_cap_max" ]]; then
    cap_valid=no
  fi
fi
if [ "$cap_valid" = no ] || [ "$MAX_ITERATIONS" -eq 0 ]; then
  printf 'goalloop stop-hook: GOALLOOP_MAX_ITERATIONS=%s is not a positive integer — the runaway cap cannot bound this loop, so allowing the stop (fail closed); fix GOALLOOP_MAX_ITERATIONS and resume with `goalloop status --root %s`.\n' \
    "$MAX_ITERATIONS" "$ROOT" >&2
  exit 0
fi

# Harness-side spend guard. This cap is NOT the audit's max_rounds — it
# bounds harness iterations, not adversarial-audit rounds.
#
# Fail CLOSED when the counter cannot be read or written: without a
# persisted counter the cap cannot bound the loop, so a broken counter must
# allow the stop (exit 0, no stdout — the non-blocking decision) with an
# explanatory message on stderr, never keep blocking forever from count 1.
count=0
if [ -f "$COUNTER_FILE" ]; then
  if ! count="$(cat "$COUNTER_FILE" 2> /dev/null)"; then
    printf 'goalloop stop-hook: cannot read iteration counter %s — the runaway cap cannot bound this loop, so allowing the stop (fail closed); fix the loop root (%s) permissions and resume with `goalloop status --root %s`.\n' \
      "$COUNTER_FILE" "$ROOT" "$ROOT" >&2
    exit 0
  fi
fi
case "$count" in
  '' | *[!0-9]*) count=0 ;;
esac
count=$((count + 1))
if ! printf '%s\n' "$count" 2> /dev/null > "$COUNTER_FILE"; then
  printf 'goalloop stop-hook: cannot persist iteration counter %s — the runaway cap cannot bound this loop, so allowing the stop (fail closed); fix the loop root (%s) writability and resume with `goalloop status --root %s`.\n' \
    "$COUNTER_FILE" "$ROOT" "$ROOT" >&2
  exit 0
fi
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
