# goalloop

Deterministic, host-neutral goal loops for agent harnesses.

`goalloop` turns a long implementation effort into a resumable, auditable
loop that any agent harness — Claude Code, Codex, pi — or a human can drive.
The entire loop state lives in plain files at the loop root, so the loop
survives interruptions, harness switches, and model handoffs:

- `goalloop.charter.md` — the goal definition: YAML frontmatter (name, gates,
  optional per-gate timeout, optional pinned-file hashes, optional
  adversarial-audit policy) plus an Outcome / Evidence / Scope bounds /
  Stop conditions body. The semantic contract is locked behind a digest;
  drift blocks the loop until an explicit re-lock.
- `goalloop.tracker.md` — the single source of execution state: wave-grouped
  requirement rows with a strict status vocabulary.
- `goalloop.audit.md` — an append-only adversarial audit log; confirmed
  findings become new tracker waves, refutations must not be re-litigated.
- `goalloop.history.jsonl` — an append-only, timestamped, actor-attributed
  event stream.

`goalloop goal` is the one deterministic completion check: it exits 0 only
when every tracker row is finished, every charter gate passes (gate exit
codes propagate verbatim), and any configured adversarial audit has converged.

## Install

```bash
pip install goalloop
```

The only third-party dependency is PyYAML.

## Quickstart

```bash
goalloop init --name my-effort --gate './bin/dev check' --auditor 'codex exec'
goalloop lock           # re-lock after intentional charter contract edits
goalloop handoff        # the next-iteration prompt for any harness
goalloop status         # per-wave progress JSON
goalloop goal           # the deterministic completion check
goalloop audit prompt   # charter for an independent auditor
goalloop audit ingest triaged-findings.json
goalloop repair --apply # heal a crash-torn audit ingest
```

Every command is non-interactive, takes `--root` (default `.`), and prints
JSON to stdout (except `handoff` and `audit prompt`, whose text output is the
artifact). Exit codes: 0 success, 1 assert not met, 2 validation error,
3 goal blocked by loop state before any gate ran; gate exit codes propagate
verbatim, and a timed-out gate reports 124.

## Documentation

`goalloop` is developed inside the
[autoclanker monorepo](https://github.com/martelogan/autoclanker). The full
file and CLI contract is documented in
[`docs/GOALLOOP.md`](https://github.com/martelogan/autoclanker/blob/main/docs/GOALLOOP.md),
and the operator workflow ships as the
[`skills/goal-loop`](https://github.com/martelogan/autoclanker/tree/main/skills/goal-loop)
skill pack.

## Versioning

Alpha (`0.1.x`): no API stability promise before `0.2`. The standalone
`goalloop` distribution is versioned in lockstep with the monorepo.

## License

Apache-2.0
