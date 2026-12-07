# Documentation map

This repository separates **current values**, **decisions**, **evidence** and
**work state**. Edit the owning document; do not copy the same fact into every
summary.

| Document | Owns | Does not own |
| --- | --- | --- |
| [`configs/mun_landing.toml`](../configs/mun_landing.toml) | Current machine-readable task values and readiness flags | Rationale, history, raw measurements |
| [`task-spec.md`](task-spec.md) | Normative task semantics and interface contract | Repeated copies of current status |
| [`nominal-task-decisions.md`](nominal-task-decisions.md) | Decision log: date, scope, rationale, accepted value | Current status summaries |
| [`validation.md`](validation.md) | Measured evidence, commands, observed results and limitations | Current readiness or current target values |
| [`status.md`](status.md) | Current phase, readiness, known deviations and blockers | Detailed measurements or decision rationale |
| [`ksp-env.md`](ksp-env.md) | KSP adapter behavior and API details | Task values already owned by the config |
| [`apollo-base-recovery.md`](apollo-base-recovery.md) | Recover or rebuild the local Apollo save and verify it in KSP | Task acceptance or a new craft selection |
| [`todo.md`](todo.md) | Work items and dependencies | Repeated target values or evidence tables |
| [`roadmap.md`](roadmap.md) | Stable development order and acceptance gates | Current completion status |
| [`environment.md`](environment.md) | Environment and acceptance entry points | A second current-status table |
| [`remote-access.md`](remote-access.md) | SSH tunnel access, forwarding-only account restrictions and client setup | Task values or KSP adapter behavior |
| [`proposal.md`](proposal.md) | Historical proposal summary | Current implementation status |
| [`experiment-protocol.md`](experiment-protocol.md) | RQ design and comparison protocol | KSP measurements or current readiness |
| [`../README.md`](../README.md) | Project overview and links | Detailed task status or measurement values |

## Edit rules

- Change a numeric task value in `configs/mun_landing.toml` and record why in
  `nominal-task-decisions.md`.
- Add measured evidence to `validation.md` with a date and command. Do not edit
  old evidence to make it match a new decision; add a new entry.
- Update `status.md` when the phase, readiness or blocking condition changes.
- Update `todo.md` when the work item changes. Link to the owning document
  instead of repeating its numbers.
- Update `README.md`, `environment.md`, `proposal.md` or `roadmap.md` only for
  their own purpose, not to mirror every status change.
- Keep actual KSP saves, craft files, datasets and generated reports outside
  Git. Track their names, hashes and recipes in a local manifest.

## Decision references

A decision entry should identify the affected field, date and evidence. When a
later decision replaces it, keep the old entry and mark it superseded rather
than deleting history.
