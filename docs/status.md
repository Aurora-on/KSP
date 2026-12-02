# Current status

Last reviewed: 2026-12-02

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
  configured KSP body reflection; runtime reset remains best-effort.
- The nominal KSP task profile is frozen to the Apollo-like base and
  `normalized_input` RCS semantics. A seed-33, five-state runtime reset pilot
  accepted 5/5 observed states after 2–3 best-effort attempts; the full fixed
  bank and readiness flags remain open.
- A thin `KSPGymEnv` exposes the adapter through Gymnasium's five-tuple API;
  KSP reward remains undefined (`reward_defined=false` unless a callback is
  supplied).
- A task-profile zero-action episode and an external ScriptedController
  episode each held `0.1 s` UT and five physics ticks per step. The zero-action
  run crashed at high speed. Scripted runs from the Apollo base and a fixed
  low-altitude snapshot both reached `safe_landing`; the touchdown limits are
  now applied to the first pre-impact sample. Post-contact transients and
  recontacts are recorded but do not reclassify that touchdown.
- `scripts/probe_task_acceptance.py` now runs scripted episodes from sampled
  runtime initial states. A seed-33, 20-state run reached `20/20`
  `safe_landing` and `20/20` safe-in-target twice with no reset failures. A
  five-state fixed regression bank selected from the same sequence also
  reached `5/5` safe on two runs. These are adapter regression runs, not the
  final fixed bank or training split.
- The episode state now records part count, leg count and broken legs, and
  classifies observed part/leg loss or a broken leg as `crash` with a
  `damage_reason`. A live `55.23 m/s` impact reduced the vessel from 46 to 9
  parts; lower-energy crashes kept all 46 parts. Task semantics are in
  [task-spec.md](task-spec.md).
- Contact calibration now measures a deployed-leg offset of `1.236–1.317 m`.
  In a low-speed scripted landing, grounded legs/`landed` led the unclamped
  clearance crossing by `0.96 s`; in a `19.76 m/s` crash they lagged by
  `0.04/0.06 s`. Raw safe and crash replay archives plus tick traces are
  local calibration data.
- Current wall-clock cost: `env.step` mean `0.141 s` per `0.1 s` task step;
  base/fixed save loads mean `12.47/12.34 s`; corrected in-memory reset
  `26.05 s`. These are adapter measurements, not training results.
- `scripts/probe_parity.py` compares the Apollo simulator and KSP from the same
  observed state. Initial runs found RCS startup/quantization and a consistent
  one-tick main-engine command delay; free-fall contact status agrees. The
  detector now uses the first of clearance crossing, grounded legs or a
  landed/splashed situation and retains the last airborne sample, which removed
  the observed `3 m/s` post-impact touchdown events. Scripted safe landing is
  now verified from the base and a fixed low snapshot; damage integrity is
  recorded and reward integration remains open. Agent training is not yet
  wired to KSP.
- KSP-specific adapter behavior: [ksp-env.md](ksp-env.md)
- Measurements and evidence: [validation.md](validation.md)

## Open blockers

- Final Apollo-like KSP contact calibration: measured deployed-leg offset
  `1.236–1.317 m` and low-speed grounded-leg lead `0.96 s`; leg/terrain
  thresholds and repeatable fixed-bank verification remain. Craft, save and
  loaded-part hashes are recorded. The simulator parameters are recorded in
  `simulator/configs/apollo.json`.
- Action-axis convention is measured; per-craft actuator gains and throttle
  delay remain calibration data.
- Full reset acceptance under the declared initial-state envelope, plus a fixed
  held-out bank; the five-state pilot is not the final bank. Low-altitude
  `Debug.set_position` on Apollo (5–20 m) currently yields a zero-mass vessel;
  kRPC 0.7.0 implements it via game orbit teleport and upstream has no
  low-altitude regression test.
- KSP 10 Hz terminal plumbing and scripted safe landing are verified from the
  base, a fixed low snapshot, a 20-state runtime sample and a five-state fixed
  regression bank. The full runtime/fixed acceptance bank and policy transfer
  remain open. The base craft file, loaded part fingerprint and save hashes are
  recorded locally.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
