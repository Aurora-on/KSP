# Current status

Last reviewed on 2026-12-16.

This page is the single current-status entry point. It does not replace the
task contract, decision log or validation record. Follow the
[documentation map](doc-map.md) when editing another document.

## Task

- Normative task: [Mun landing](task-spec.md)
- Machine-readable values and readiness flags:
  [`configs/mun_landing.toml`](../configs/mun_landing.toml)

## Research findings and limits

**Causal memory transfer (`M-Interp`) through December 16.** Root-cause diagnosis traced earlier memory-policy overspeed collapse to a phantom ground-cushion gradient in `contact_features(z)` plus a discrete fixed-`T` contact-index ratchet. Upstreamed Fix-A/B (`mun_agent.safe_descent`) and causal EMA `HistoryPolicy` (`mun_agent.history`, `temporal_version=2`, `β=0.7`) paired with continuous residual interpolation and 4-axis physical DR produced `M-Interp`. In the sealed 58,050-eval blind test, `M-Interp` achieved `900/900` native + `1,800/1,800` R12/R18 hits and `3,576/3,600` (`99.33%`, `0` crashes) on untouched 150-start 4-axis OOD (`+10.50 pp` vs `FCV`, `+41.11 pp` on `inertia 3×`, trading ~`6–8 kg` fuel). In the subsequent 9-slot cross-seed live KSP pilot (`M01–M09`, fresh seeds `261215300–261215308`, `s31/s32/s33`), `M-Interp` achieved **`9/9` safe and within 5 m** (`3/3` nominal `1.720 m`, `3/3` `gravity 1.35×` `3.122 m`, `3/3` `thrust 0.75×` `1.952 m`, `0` damage, `0` interruptions, `0.0` replay error across `2,667` decisions). A post-touchdown single bounce on `M04` (`s32`, `0.80 s / 14.23 cm`) was traced offline to `s32`'s instantaneous sensitivity to post-impact `ωy` rather than EMA divergence; optional `Sq` controls `C01–C03` stayed `HOLD` due to `Sq`'s blind high-gravity overspeed. A 3-flight same-request high-gravity (`1.35×`) paired live control with `FCV` (`F01–F03` vs `M02/M05/M08`, `Δxy ≤ 0.045 mm`) also landed `3/3` safely inside 5 m (`0.0` replay error), confirming the blind-test trade-off across all 3 pairs: `M-Interp` touched down slower (`1.178` vs `1.357 m/s`, `-0.179 m/s`) while `FCV` used less fuel (`76.37` vs `82.95 kg`, `-6.59 kg`), `F03` landed `4.906 m` (`9.4 cm` inside the 5 m limit vs `M08` `3.860 m`), and memoryless `F02` (`s32`) also showed a `0.472` post-touchdown throttle spike and `0.28 s` rebound. See [December 16 memory transfer report](apollo-memory-transfer-20261216.md) and [validation ledger](validation.md).

**D transfer development through December 15.** Three pilots yielded 86 verified evaluations on 88 scheduled slots, with two exhausted. The other 12 flights are training data only. On five common requests Dlong reduced D’s mean miss from 9.91 m to 1.76 m. Sq, FCV and Reuse120 each landed safely in target on 6/6 efficiency requests. The separate 300-reset nominal test exposed a large native versus calibrated discrepancy and one Sq crash. Keep existing references, repeat on fresh requests and do not use the 300 resets as fresh evidence again. See the [December 15 results](apollo-d-results-20261215.md), [validation ledger](validation.md) and [December 14 snapshot](apollo-d-pause.md).

**Retain P1 as the precision baseline.** On the same five new requested
starts, the seed-32 P1 policy landed closest to the target each time.
MSmix used less fuel on all five flights, saving 1.52 kg on average at a
cost of 0.48 m more mean miss. MSanchor led the three-seed simulator
comparison, but most of its gain came from seed 33. Only seed 32 flew
in this pilot. MSmix was an exploratory comparison added after simulator
testing. [Paired KSP flights](validation.md#ksp-pilot-on-five-new-requested-starts)
and [simulator comparisons](validation.md#matched-simulator-results)

The [flight audit](validation.md#cumulative-live-flight-audit-through-13-december)
covers **134 completed KSP flights** across all controllers, including training
data, failures and perturbations. Two results use different denominators.

| Comparison | Safe within 5 m | What varied |
| --- | ---: | --- |
| One P1 checkpoint, seed 32 | 14/15 | 15 distinct nominal starts across two batches |
| Earlier adaptation study | 15/15 | Three training seeds on the same five starts |

Five flights appear in both rows. The seed-32 checkpoint landed safely
on all 15 starts, with 2.17 m mean miss. The rows cannot be pooled.

| Question | Evidence | Remaining uncertainty |
| --- | --- | --- |
| RQ1 · Data efficiency | Under the small KSP budget, both pretrained arms landed safely while scratch stayed `0%`. Stage 4 P1 (`0/3/6/9/12` KSP flights, fresh `n=1,800` R12+R18, fixed `u240`) scaled `D` (Pretrain + Adapted-WM Imagine) from `3.06% → 63.67% → 91.28% → 97.44% → 97.89%` (`+80.89 pp` vs replay `C` at `6` flights / `1,929` transitions), and Stage 7 live KSP confirmed **`3/3` vs `0/3`** (`2.12 m` vs `6.57 m`, `−4.45 m`) at `6` flights on nominal paired starts. | The 12 historical flights span `4` distinct initial states in one fixed nesting order; alternative sampling orders and exact population-level minimum budgets remain unestimated. |
| RQ2 · Imagination | Strict matched-budget 5-arm offline ablation (3 seeds, `N_KSP=3,818`, `240` policy/value and `480` WM updates) gave `0.0%` safe for `A/B`, `8.11%` (`9.94%` on fresh Stage 4 Panel A) for `C` replay-only, `1.17%` for frozen source WM, and **`98.00%`** (`97.89%` on fresh Panel A) for `D` imagination on 12-flight adapted WM (`+89.89 pp` vs `C`, `+96.83 pp` vs frozen WM). | Memoryless `D_adapted` over-specializes (`899/900 → 0/900` native), resolved by causal EMA `M-Interp`; offline target surrogates share calibration lineage with the 12 flights. |
| RQ3 · Generalization | Stage 4 P0 controlled `2×2` factorial (`n=3,600` fresh Panel B, strictly outside training DR box) gave `Static-Binary` `68.61%` (`26` crashes), `Static-Interp` `65.08%` (`17` crashes), `LR10` `98.31%` (`0` crashes), and **`M-Interp` `99.69%`** (`0` crashes; **`+34.61 pp`** vs `Static-Interp`, `1,246` wins vs `0` losses, **`+4.92 pp`** positive `Memory × DR` interaction). Across `30` audited live KSP 1.12.5 flights (`M01–M09`, `F01–F03`, and Stage 7 `18` paired flights; `8,866` steps, `0` damage, `0.0` replay error), `M-Interp` achieved **`15/15` (`100%`)** safe in target (`2.15 m` mean), and on `gravity 1.35×` beat same-DR `Static-Interp` (`3/3`, `1.98 m` vs `2/3`, `5.17 m`, `−3.19 m`, 3/3 wins). | I/W orbit variants and their descent bases are prepared and scripted-validated; full `I01–I06`/`W01–W06` paired live mass/inertia trials remain pending. Per-condition live pair counts remain `n = 3`. |

**Manuscript draft.** The approved ICML 8-page-budget Chinese draft and its 5 English figures (`.png`/`.svg`) + portable plotting scripts live under [`paper/paper_draft_zh.md`](../paper/paper_draft_zh.md).

See the [KSP adaptation controls](validation.md#strictly-disjoint-real-ksp-22-and-a2-adaptation-results-on-unseen-6dof-seed2026)
and [December 10 study](validation.md#2026-12-10--p0-upstreaming-and-p1-3-seed-rq1rq2rq3-study-37-additional-live-ksp-flights-119-cumulative).
The December 13 study re-evaluated P1 in a reconstructed simulator on
different starts. Compare methods within each study.

## Apollo simulator and agent

- **Keep the new free-flight model experimental.** It cleared the original motion and event checks on three new mixed simulator panels. An all-random stress split still exposed near-ground and terminal errors. On archived KSP episodes, estimating acceleration from past observations improved shifted velocity forecasts. Its effect on closed-loop policies remains untested. [Motion diagnosis and experiments](validation.md#2026-12-14--apollo-motion-diagnosis-and-paired-replay-experiments)
- Adding random simulator replay to isolated copies of D’s event classifier reduced missed crashes from 19/119 to 7–8/119. Equal-budget original-only updates missed 20–23. Random-control motion errors remain above the gates. No live policy has been changed. [Event classification](validation.md#event-classification-with-extra-random-training-trajectories)
- The neural D model improved simulator policy precision at the cost of fuel. A and D both passed S3 and scored 300/300 safe hits on new starts. D reduced mean first-touch error from 1.43 m to 1.24 m and increased total fuel from 71.81 kg to 78.11 kg. Keep A as the raw-return reference. [Paired policy retraining](validation.md#simulator-policy-results)
- The fixed-step A/D rerun completed nine safe landings, none inside 5 m. On four paired requests A was closer by 0.85 m and used 5.95 kg less fuel on average. Seventeen timing interruptions left one A outcome missing. Offline replay points to rotation as a priority for transfer work. [Game comparison and replay](validation.md#fixed-step-a-and-d-paired-follow-up)
- In the [seed-33 P1 versus MSanchor follow-up](validation.md#fixed-step-seed-33-p1-and-msanchor-follow-up) both scored 5/5 safe in target. MSanchor reduced mean miss by 0.91 m and used 8.02 kg more. The earlier seed-32 panel favored P1 on different starts. A separate post hoc [A/D repeat](validation.md#separate-reverse-order-repeat-on-26121410) recovered the missing request without changing the primary estimates.

- Apollo S3 at 2 points/m passed the original three-seed qualification. The selected seed-33 round-16 policy and its behavior clone each landed safely within 5 m on all 100 fixed simulator test starts. The policy used 71.92 kg of propellant on average and the clone used 80.68 kg. On a separate 300-start test, the same policy landed safely in target 300 times, averaging 72.30 kg. Both inference exports passed the Fake kRPC transport check and have now completed **45 paired live-KSP flights** across fixed regression (`seed=33`), disjoint unseen 6DOF runtime (`seed=2026`, nonzero ω), and single-axis OOD perturbations (`thrust 0.80×`, `gravity 1.25×`). All three controllers (`s3_online`, `bc_seed33`, `scripted`) landed safely `15/15` (`45/45` total, zero damage); `s3_online` achieved the highest mean return (`84.86`) and lowest total propellant (`69.18 kg` vs `76.15 kg` BC and `77.28 kg` scripted), while both learned policies exhibited an ~8–10 m live-KSP horizontal miss (`1/15` inside 5 m) versus `14/15` (`2.16 m`) for `scripted`. [Live KSP results](validation.md#2026-12-08--live-ksp-apollo-craft-audit-45-flight-zero-shot-and-ood-paired-evaluation)
- On 27 nominal live-KSP flights (`7,585` one-step and `7,478` five-step airborne windows), the calibrated Apollo 6DOF simulator matched real KSP to `0.98 cm` position, `5.48 mm/s` velocity, `0.50 g` fuel, and `0.0168°` attitude at 1 step (`2.38 cm` / `0.368°` at 5 steps). [27-flight parity](validation.md#2026-12-08--27-flight-apollo-6dof-simulator-airborne-replay-parity)
- Cross-seed real-KSP world-model adaptation (`fixed_33` 12 flights / `3,818` transitions → unseen 6DOF `runtime_s2026` 15 flights / `5,226` transitions) showed that zero-shot simulator world models misclassified KSP's landing-leg touchdown transient (`W4 = 1/15`) and drifted in near-ground tilt (`2.13–2.33°` at 15 steps), whereas fine-tuning `S1` with the A1 fallback recipe (`3k`, `lr=3e-4`, `src=0.2`) passed `W2` (`0.162 m/s`, `0.89°`), raised `W4` hits to `15/15`, held `W5 = 15/15`, cut 32-step near-ground tilt error `4.2×` (`12.89° → 3.09°`), and beat matched 3k-update KSP-only scratch training by `2.24×–3.79×`. [Cross-seed world-model study](validation.md#2026-12-08--cross-seed-real-ksp-world-model-pretraining-and-adaptation-study)
- The agent uses [body-frame residual adaptation](../agent/src/mun_agent/body_residual.py) and a [batched kRPC adapter](../ksp_env/batched.py). Multiscale fitting reduced prediction drift on both historical and fresh flights. For the next comparison, keep the 64-step imagination horizon and select checkpoints on independent development starts. [Model checks](validation.md#airborne-world-model-checks) and [training comparisons](validation.md#matched-simulator-results)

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

- The seed-33 checkpoint used for the earlier KSP panel differs from the archived P1 simulator checkpoint. Keep their results separate until the same artifact has been tested in both environments. [Checkpoint audit](validation.md#cumulative-live-flight-audit-through-13-december)
- The team still needs to fix normalization, experiment budgets, seed count and evaluation perturbation ranges. The three [readiness flags](../configs/mun_landing.toml) remain false pending the corresponding checks.
- Low-altitude `Debug.set_position` on Apollo (5–20 m) still yields a zero-mass vessel in kRPC 0.7.0; runtime initial states remain in the `80–120 m` envelope.

Work items and dependencies: [todo.md](todo.md)  
Development order: [roadmap.md](roadmap.md)
