# Current status

Last reviewed: 2026-12-02

This page is the single current-status entry point. It does not replace the
task contract, decision log or validation record. Follow the
[documentation map](doc-map.md) when editing another document.

## Task

- Normative task: [Mun landing](task-spec.md)
- Machine-readable values and readiness flags:
  [`configs/mun_landing.toml`](../configs/mun_landing.toml)

## Apollo simulator and agent

- The pure S3 recipe at 2 points/m passed the original three-seed qualification. Its selected policy achieved 300/300 safe in-target on a separate simulator test using 72.30 kg on average. An engineering variant at 1 point/m used additional simulator episodes to calibrate horizontal guidance and achieved 300/300 using 61.96 kg. Applying the same gains to cloning improved its accuracy too. The calibrated policy passed the Fake kRPC transport check. A learned-policy KSP flight remains pending. [Apollo results](validation.md)
- The Apollo S1 world model failed the all-altitude motion criterion. Existing Apollo development replays can be used to locate the 15- and 32-step prediction errors before collecting more game data. [World-model diagnostics](validation.md#2026-12-01--frozen-apollo-world-model-evaluation)
- Four pretraining/imagination combinations have been rehearsed on frozen Mock data. The training and evaluation interfaces track physical interactions, failures and imagined updates separately. The formal KSP comparisons still need a frozen real collection and evaluation bank. [Experiment framework](../agent/docs/OFFLINE_COMPARISON.md)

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
  `normalized_input` RCS semantics. Runtime and persisted starts use the
  observed state recorded after reset.
- The Gymnasium wrapper and vector runner share the held control boundary.
  Recorded episodes compute the versioned reward, log both propellants, and
  separate infrastructure failures from physical outcomes.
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
  `0.04/0.06 s`. The safe and crash calibration archives contain 149 and 56 transitions respectively, with tick traces and undefined rewards. Their hashes are in [the calibration record](validation.md#2026-12-02--contact-calibration-replay-capture-and-wall-clock-cost).
- Current wall-clock cost: `env.step` mean `0.141 s` per `0.1 s` task step;
  base/fixed save loads mean `12.47/12.34 s`; corrected in-memory reset
  `26.05 s`. These are adapter measurements, not training results.
- `scripts/probe_parity.py` compares the Apollo simulator and KSP from the same
  observed state. Initial runs found RCS startup/quantization and a consistent
  one-tick main-engine command delay; free-fall contact status agrees. The
  detector now uses the earliest clearance, grounded-leg or landed/splashed
  signal and retains the last airborne sample. The local runner accepts an
  exported policy and records reward and replay. Its offline checks are
  recorded in [validation.md](validation.md).
- KSP-specific adapter behavior: [ksp-env.md](ksp-env.md)
- Measurements and evidence: [validation.md](validation.md)

## Open blockers

- Running a policy on this machine requires the team's Apollo save or a measured rebuilt candidate. The registered identities cover the craft file, base save and loaded part names. [Base recovery](apollo-base-recovery.md)
- Remaining KSP calibration covers leg/terrain thresholds, damage settings against task outcomes and repeatability on the formal evaluation bank.
- Action-axis convention is measured; per-craft actuator gains and throttle
  delay remain calibration data.
- Full reset acceptance under the declared initial-state envelope, plus a fixed
  held-out bank that is disjoint from the seed-33 regression cases. Low-altitude
  `Debug.set_position` on Apollo (5–20 m) currently yields a zero-mass vessel;
  kRPC 0.7.0 implements it via game orbit teleport and upstream has no
  low-altitude regression test.
- KSP 10 Hz terminal plumbing and scripted safe landing are verified from the
  base, a fixed low snapshot, a 20-state runtime sample and a five-state fixed
  regression bank. Formal bank acceptance and the first learned-policy flight
  remain open.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
