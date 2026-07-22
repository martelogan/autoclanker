# goalloop harness recipes

Shipped, paste-ready glue for driving a goal loop from an agent harness.
Every recipe is built from the same two host-neutral halves:

- **Exit oracle** — `goalloop goal`: exit 0 is the only definition of done
  (every tracker row finished, every charter gate green, any configured
  adversarial audit converged). Structural blocks — contract drift,
  pinned-file drift, a hand-edited locked tracker, empty tracker, pending
  rows, unconverged audit — exit 3; a failing gate propagates its own exit
  code verbatim (a regressing `clankerprof compare` gate exits 5). Branch on
  the JSON `reason` field when you need to know why; treat any nonzero exit
  as not-done.
- **Iteration prompt** — `goalloop handoff`: the loop protocol, current
  progress, pending rows, and the charter body, regenerated from the loop
  files on every call. Feed it verbatim to whatever continues the loop.

| Recipe | File | Harness mechanism |
| --- | --- | --- |
| Claude Code stop hook | [`claude-code/goalloop-stop-hook.sh`](claude-code/goalloop-stop-hook.sh) | `Stop` hook blocks the stop with the handoff prompt until `goalloop goal` exits 0 |
| Claude Code settings snippet | [`claude-code/settings.snippet.json`](claude-code/settings.snippet.json) | the `hooks` block to merge into your settings |
| Codex driver | [`codex/goalloop-codex-driver.sh`](codex/goalloop-codex-driver.sh) | `codex exec` rounds seeded from the handoff prompt until `goalloop goal` exits 0 |

Both scripts are exercised end-to-end against a real scaffolded loop by
`tests/test_goalloop_recipes.py`, so they cannot rot silently. The full loop
contract lives in [`../../docs/GOALLOOP.md`](../../docs/GOALLOOP.md); the
positioning comparison (goalloop vs Codex `/goal` vs Claude Code `/goal`) is
[`../../docs/GOAL_WITH_RECEIPTS.md`](../../docs/GOAL_WITH_RECEIPTS.md).

## Claude Code: the stop-hook loop

Merge the `hooks` block from
[`claude-code/settings.snippet.json`](claude-code/settings.snippet.json) into
your project's `.claude/settings.json` (or `~/.claude/settings.json`):

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "bash examples/goalloop/claude-code/goalloop-stop-hook.sh"
          }
        ]
      }
    ]
  }
}
```

Adjust the script path to your setup: project-relative works when the loop
root is the project root (hook commands run from the project directory);
otherwise make it absolute. Then start a session with the loop's first
prompt (`goalloop handoff` output works). Every time Claude tries to stop,
the hook runs `goalloop goal`:

- exit 0 → the counter file is removed and the stop is allowed: goal met;
- any other exit → the hook blocks the stop with
  `{"decision": "block", "reason": <goalloop handoff output>}`, so the next
  iteration starts from the regenerated prompt.

Env knobs (set them in the hook `command` line or the session environment):

| Variable | Default | Meaning |
| --- | --- | --- |
| `GOALLOOP_ROOT` | `.` | loop root directory |
| `GOALLOOP_MAX_ITERATIONS` | `25` | harness-side runaway cap (see below) |
| `GOALLOOP_BIN` | `goalloop` | goalloop executable (injectable for tests) |

The hook counts iterations in `.goalloop-hook-iterations` at the loop root
(add it to `.gitignore`; it is removed when the goal is met). Past the cap it
allows the stop with an escalation notice on stderr instead of looping
forever — Claude Code's `stop_hook_active` flag is deliberately not used as
the terminator, because it is true on every iteration of an intentional loop;
the counter is the runaway guard. That guard fails closed: if the counter
cannot be read or written (unwritable or mistyped `GOALLOOP_ROOT`), the hook
allows the stop with an explanatory stderr message instead of blocking
forever on a cap it can no longer enforce. A malformed
`GOALLOOP_MAX_ITERATIONS` (typo, empty, zero, negative — anything but a
positive integer) fails closed the same way: the hook allows the stop with a
stderr message naming the bad value instead of silently disabling the cap.

## Codex: the driver script

```bash
GOALLOOP_ROOT=. GOALLOOP_MAX_ROUNDS=25 \
  bash examples/goalloop/codex/goalloop-codex-driver.sh
```

Each round checks `goalloop goal` first (exit 0 ends the driver with 0),
then runs one `codex exec --sandbox workspace-write` iteration whose prompt
is the `goalloop handoff` output. When the rounds are exhausted, a final
`goalloop goal` run sets the driver's exit code — 0 done, 3 structural
block, otherwise the failing gate's own code, verbatim.

Env knobs: `GOALLOOP_ROOT` (default `.`), `GOALLOOP_MAX_ROUNDS` (default
`25`), `GOALLOOP_BIN` (default `goalloop`), `CODEX_BIN` (default `codex`).

## Caveats that keep the loop honest

- **Never weaken gates or audit policy to make `goal` pass.** That is
  contract drift: the charter digest catches it and `goal` blocks (exit 3)
  until an explicit, history-recorded `goalloop lock`. The same goes for
  pinned files — restore the bytes or re-lock, never delete the pin.
- **The harness cap is not the audit's `max_rounds`.** The hook's iteration
  counter and the driver's round cap meter harness spend; the audit's
  `max_rounds` bounds adversarial-audit rounds inside the loop. They
  escalate independently and neither substitutes for the other.
- **Interruptions cost at most one cluster by design.** All loop state is
  plain files; a killed session resumes from the tracker, and the next
  `goalloop handoff` regenerates the prompt from disk.
