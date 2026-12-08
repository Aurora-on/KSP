# Current status

Last reviewed: 2026-12-08

This page is the single current-status entry point. It does not replace the
task contract, decision log or validation record. Follow the
[documentation map](doc-map.md) when editing another document.

## Task

- Normative task: [Mun landing](task-spec.md)
- Machine-readable values and readiness flags:
  [`configs/mun_landing.toml`](../configs/mun_landing.toml)

## Apollo simulator and agent

- Apollo S3 at 2 points/m passed the original three-seed qualification. The selected seed-33 round-16 policy and its behavior clone each landed safely within 5 m on all 100 fixed simulator test starts. The policy used 71.92 kg of propellant on average and the clone used 80.68 kg. On a separate 300-start test, the same policy landed safely in target 300 times, averaging 72.30 kg. Both inference exports passed the Fake kRPC transport check and have now completed **45 paired live-KSP flights** across fixed regression (`seed=33`), disjoint unseen 6DOF runtime (`seed=2026`, nonzero ω), and single-axis OOD perturbations (`thrust 0.80×`, `gravity 1.25×`). All three controllers (`s3_online`, `bc_seed33`, `scripted`) landed safely `15/15` (`45/45` total, zero damage); `s3_online` achieved the highest mean return (`84.86`) and lowest total propellant (`69.18 kg` vs `76.15 kg` BC and `77.28 kg` scripted), while both learned policies exhibited an ~8–10 m live-KSP horizontal miss (`1/15` inside 5 m) versus `14/15` (`2.16 m`) for `scripted`. [Live KSP results](validation.md#2026-12-08--live-ksp-apollo-craft-audit-45-flight-zero-shot-and-ood-paired-evaluation)
- On 27 nominal live-KSP flights (`7,585` one-step and `7,478` five-step airborne windows), the calibrated Apollo 6DOF simulator matched real KSP to `0.98 cm` position, `5.48 mm/s` velocity, `0.50 g` fuel, and `0.0168°` attitude at 1 step (`2.38 cm` / `0.368°` at 5 steps). [27-flight parity](validation.md#2026-12-08--27-flight-apollo-6dof-simulator-airborne-replay-parity)
- Cross-seed real-KSP world-model adaptation (`fixed_33` 12 flights / `3,818` transitions → unseen 6DOF `runtime_s2026` 15 flights / `5,226` transitions) showed that zero-shot simulator world models misclassified KSP's landing-leg touchdown transient (`W4 = 1/15`) and drifted in near-ground tilt (`2.13–2.33°` at 15 steps), whereas fine-tuning `S1` with the A1 fallback recipe (`3k`, `lr=3e-4`, `src=0.2`) passed `W2` (`0.162 m/s`, `0.89°`), raised `W4` hits to `15/15`, held `W5 = 15/15`, cut 32-step near-ground tilt error `4.2×` (`12.89° → 3.09°`), and beat matched 3k-update KSP-only scratch training by `2.24×–3.79×`. [Cross-seed world-model study](validation.md#2026-12-08--cross-seed-real-ksp-world-model-pretraining-and-adaptation-study)
- Four pretraining/imagination combinations plus `A2` real-KSP policy adaptation have now been evaluated **live on KSP 1.12.5** on the disjoint unseen 6DOF `seed=2026` panel and single-axis OOD perturbations (**37 additional live flights / 11,423 transitions; 82 cumulative live flights / 25,430 transitions**), trained strictly on the frozen 12-flight `fixed_33` real-KSP set. Both scratch arms (`Arm A`, `Arm B`) crashed `3/3`; replay-only `Arm C` (`9.26 m`, `0/5` in-target) and non-equivariant MLP world-model arms (`arm_D1`, `arm_D2`, `arm_D_pure_a2_u65`) stayed `0/5` in-target. Adding a data-driven 9-parameter yaw-equivariant body-frame actuator-residual layer fitted on `fixed_33` (`-61.4%` 8-step dynamics loss, automatically recovering the craft's asymmetric CoM/engine pitch torque) enabled `arm_D_body_res_u50` to achieve **5/5 (100%) safe-in-target** on unseen 6DOF `seed=2026` (`3.44 m` mean error, `-64.0%` vs zero-shot; `66.20 kg` total fuel, `-21.5%` vs `scripted`; `85.09` return, highest overall) and **4/4 safe** (`4.39 m` mean error, `59.22 kg` fuel, `87.01` return) under live `0.80×` thrust and `1.25×` gravity OOD probes. [Phase 2 live adaptation results](validation.md#2026-12-08--phase-2-live-ksp-22-and-a2-policy-adaptation-37-additional-flights-82-cumulative)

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

- Live-KSP craft identity (`阿卡佩罗-登录器`, 46 parts, part-name SHA-256 `d8c2d16d...`), all 7 registered saves, Phase 1 zero-shot/OOD flights (45 flights), cross-seed world-model adaptation, and Phase 2 live real-KSP `2×2` + `A2` policy adaptation (37 flights; **82 cumulative live flights**, with `arm_D_body_res_u50` reaching `5/5` safe-in-target on unseen 6DOF `seed=2026`) are complete.
- High-RTT batched/pipelined transport and the 9-parameter `BodyResidualWorldModel` adapter currently live in evaluation scripts rather than `ksp_env/` / `agent/src/mun_agent/`; upstreaming them with unit tests and multi-seed evaluation on a larger team-frozen KSP test bank is the next engineering milestone.
- Formal team freeze of the held-out evaluation bank size, interaction budget, and OOD ranges in `configs/mun_landing.toml` remains open; readiness flags (`initial_state_ready`, `success_thresholds_ready`, `reset_step_validated`) remain `false`.
- Low-altitude `Debug.set_position` on Apollo (5–20 m) still yields a zero-mass vessel in kRPC 0.7.0.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
