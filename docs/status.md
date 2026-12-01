# Current status

Last reviewed: 2026-12-01

This page is the single current-status entry point. It does not replace the
task contract, decision log or validation record. Follow the
[documentation map](doc-map.md) when editing another document.

## Task

- Normative task: [Mun landing](task-spec.md)
- Machine-readable values and readiness flags:
  [`configs/mun_landing.toml`](../configs/mun_landing.toml)
- Recorded target and readiness flags: [`configs/mun_landing.toml`](../configs/mun_landing.toml)

## KSP integration

- Final craft: Apollo-like lander (`阿卡佩罗-登录器`). The two-stage lander is
  retained as a calibration-history candidate, not the task craft.
- Each candidate is tracked with a local descent base snapshot; actual KSP
  saves and craft files are **not** in Git.
- `KSPEnv.reset(initial_state=...)` can load a base save and apply a sampled
  runtime state; the observed state is authoritative. Correction is
  best-effort, and acceptance is based on the declared initial-state envelope
  rather than exact reproduction. The existing fixed-test snapshot path remains
  available; runtime behavior is documented in [ksp-env.md](ksp-env.md).
- KSP load resets vessel angular velocity to zero. Persisted snapshots therefore
  start with effective zero angular velocity; this is a documented KSP-specific
  behavior, not a match to the S3 angular-velocity distribution.
- Observations now use right-handed ENU, contact-patch clearance and the
  configured KSP body reflection; runtime reset remains best-effort and
  unvalidated.
- The Apollo training and deployment workflow exports a calibrated policy and reads it back through the 10 Hz KSP runner. A complete CPU smoke run and fake-transport recording are documented in [validation.md](validation.md).
- Both vector interfaces share the held decision boundary. The adapter can calculate the versioned landing reward, and recorded flights enable it automatically.
- KSP-specific adapter behavior: [ksp-env.md](ksp-env.md)
- Measurements and evidence: [validation.md](validation.md)

## Open blockers

- Restore the selected Apollo descent save or rebuild and measure a candidate on the flight host. The simulator has a calibrated Apollo configuration. Contact, damage detection and the assumed RCS lever arm still need in-game verification. [Base recovery](apollo-base-recovery.md)
- Reset acceptance under the declared initial-state envelope, plus a fixed
  held-out bank; exact requested-state reproduction is not required.
- KSP task-level safe landing under the frozen contract.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
