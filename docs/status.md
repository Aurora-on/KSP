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

- The validation-selected Apollo policy uses a 1-point-per-metre imagined first-touch cost and post-training horizontal guidance calibration. On 300 separate initial states it achieved 300 safe landings inside 5 m, averaging 61.96 kg of propellant and 1.24 m error. A pure S3 run at 2 points/m passed the original three-seed qualification and achieved 300/300 on the same additional test, averaging 72.30 kg. The frozen calibrated policy also achieved 300/300 with a 20 ms throttle delay. The Apollo S1 model still failed its all-altitude motion criterion. The learned policy has been exercised through Fake kRPC and awaits a live KSP flight. [Apollo results](validation.md)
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
  `normalized_input` RCS semantics. A seed-33, five-state runtime reset pilot
  accepted 5/5 observed states after 2–3 best-effort attempts; the full fixed
  bank and readiness flags remain open.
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
  runtime initial states. A seed-33, five-state smoke run reached `5/5`
  `safe_landing` and `5/5` safe-in-target, using two or three reset attempts per
  state. This is an adapter smoke run, not the final fixed bank or training
  split.
- `scripts/probe_parity.py` compares the Apollo simulator and KSP from the same
  observed state. Initial runs found RCS startup/quantization and a consistent
  one-tick main-engine command delay; free-fall contact status agrees. The
  detector now uses the unclamped clearance crossing and retains the last
  airborne sample, which removed the observed `3 m/s` post-impact touchdown
  events. Scripted safe landing is now verified from the base and a fixed low
  snapshot. The local runner accepts an exported Apollo policy. Its offline
  training, execution and replay checks are in [validation.md](validation.md).
- KSP-specific adapter behavior: [ksp-env.md](ksp-env.md)
- Measurements and evidence: [validation.md](validation.md)

## Open blockers

- Local game execution requires the team’s Apollo save or a measured rebuilt candidate. [Base recovery](apollo-base-recovery.md)
- Final Apollo-like KSP craft/contact calibration: leg offset, damage
  semantics and repeatable craft/hash verification. The simulator parameters
  are recorded in `simulator/configs/apollo.json`.
- Action-axis convention is measured; per-craft actuator gains and throttle
  delay remain calibration data.
- Full reset acceptance under the declared initial-state envelope, plus a fixed
  held-out bank; the five-state pilot is not the final bank. Low-altitude
  `Debug.set_position` on Apollo (5–20 m) currently yields a zero-mass vessel;
  kRPC 0.7.0 implements it via game orbit teleport and upstream has no
  low-altitude regression test.
- KSP 10 Hz terminal plumbing and scripted safe landing are verified from the
  base, a fixed low snapshot and a five-state runtime smoke sample. The full
  runtime/fixed acceptance bank, damage semantics and policy transfer remain
  open.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
