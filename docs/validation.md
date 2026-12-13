# Validation record

This page records measured evidence only. Current task values are in [`configs/mun_landing.toml`](../configs/mun_landing.toml), decisions in [`nominal-task-decisions.md`](nominal-task-decisions.md), and current status in [`status.md`](status.md).

## 2026-12-13 — Apollo policy optimization and fresh KSP pilot

This exploratory study used code revision `5662e4e` on 12–13 December. The task settings and released policies are unchanged. P1 refers to the archived policy adapted with the nine-parameter body-frame residual model. The study compared it with MSanchor (multiscale fitting plus an action penalty) and MSmix (multiscale fitting plus physical randomization during training). See the [current interpretation](status.md#research-findings-and-limits) and the [offline verification instructions](#offline-verification-of-the-december-13-study).

### KSP pilot on five new requested starts

The three seed-32 policies flew in order on the same requested starts `26121200` through `26121204`, at nominal gravity and thrust. The team selected MSanchor on simulator development results before testing. MSmix was added after inspecting simulator test results and is exploratory. The game received unmodified policy outputs. Recomputing actions with the recorded observations and contacts matched all 4,663 applied actions exactly. The registered save was reloaded and verified paused with 46 parts, 4,858.5 kg, normal gravity and full engine limit after each group.

| Policy | SHA-256 prefix | Safe | Safe within 5 m | Mean miss (m) | Worst miss (m) | Mean touch speed (m/s) | Mean total fuel (kg) |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | `8a12fd757b87` | 5/5 | 5/5 | 1.863 | 3.428 | 0.962 | 67.929 |
| MSanchor | `8a47650da90b` | 5/5 | 4/5 | 3.939 | 5.007 | 0.785 | 75.777 |
| MSmix | `158095c2840e` | 5/5 | 5/5 | 2.339 | 3.498 | 0.995 | 66.411 |

P1 landed closest to the target on every start. MSmix used less fuel on every start, saving 1.519 kg on average with 0.476 m higher mean error. MSanchor reduced mean touchdown speed by 0.178 m/s and used 7.848 kg more than P1. Miss is horizontal distance at first contact. Means cover safe flights. Total fuel includes main engine and RCS consumption.

- **Scoring.** Every completed outcome counted. MSanchor at `26121200` missed by 5.006907 m from the target center, just outside the 5 m limit. The unrounded value determined the result.
- **Interrupted attempts.** The first two P1 flights on 12 December were retained. A manual interruption on `26121202` and five clock errors (`tick_timeout`) produced no complete outcomes. Only those attempts were repeated. The first MSmix attempt at `26121202` had all four legs down at the last recorded tick but lacked a complete stability check.
- **Local audit files.** `live/live_plan_1213.json`, `live/flights.csv`, `live/results.json` and `live/infrastructure.csv`.

Observed reset positions differed from the paired P1 observations by 0.231 m on average for MSanchor and 0.365 m for MSmix (maximum across all policy pairs 0.744 m). The reconstructed simulator evaluated each policy from all 15 observations, yielding mean misses of P1 2.635 m, MSanchor 3.347 m, MSmix 2.610 m. Pooling the observed starts across all three policies shifted the simulated MSmix minus P1 mean miss difference by −0.012 m. This sensitivity check in `live/reset_sensitivity.json` cannot establish the causal effect of game resets. Five requested starts, one seed and a fixed flight order limit claims about game transfer.

### Cumulative live-flight audit through 13 December

The three earlier live collection indexes (45 + 37 + 37 flights) and the 15 new completed flights cover 54 distinct replay archives, 134 completed episodes and 41,002 transitions. All 54 replay hashes and 54 collection-metadata hashes matched the indexes. These counts include training data, baseline and perturbation flights, and six crashes in the two from-scratch groups. Reanalysis of prior flights does not add episodes.

The same seed-32 P1 checkpoint (`8a12fd757b87`) flew on 15 distinct nominal requested starts outside the adaptation data, comprising `runtime-s2026-000..009` and `26121200..04`. Pooling the 10 earlier and five new starts gives 15/15 safe and 14/15 safe within 5 m, with a mean miss of 2.168 m and mean total fuel of 69.974 kg. Only `runtime-s2026-008` missed the target (6.502 m). This descriptive tally overlaps the earlier three-seed, five-start panel on five seed-32 flights. The panels must not be added together. The seed-33 checkpoint in that earlier flight panel (`fc786f57`) differs from the archived P1 simulator checkpoint (`3bb24e6e`).

### Matched simulator results

Adaptation reused the same 12 training flights (3,818 transitions from four starts and three controllers) and the original simulator replay. The original proxy implementation was unavailable. The reconstruction applied the documented +0.055 body-X RCS bias to the simulated plant only. P1 was evaluated anew. The December 10 and December 13 rates use different simulator panels.

Using separate development, test and generalization draws from root `12122026`, the study checked 828 new policy snapshots plus three archived P1 checkpoints on 50 development starts, selecting per seed by safety, safe-in-target rate, worst-decile safe miss, mean safe miss and total fuel, then earlier update. All 24 methods used the same 100 new test starts per seed (7,200 episodes). The methods shown below were all 300/300 safe. The shifted hit rate averages 18 non-nominal single-axis settings equally on a separate 100 starts. The worst-decile column averages the ten largest safe misses per seed across three seeds.

| Method | Hits by seed 31, 32, 33 | Safe within 5 m | Mean miss (m) | Worst 10% mean (m) | Total fuel (kg) | Shifted hit rate |
|---|---:|---:|---:|---:|---:|---:|
| P1 | 98, 99, 79 | 276/300 | 2.813 | 5.408 | 65.162 | 81.15% |
| H64 | 99, 97, 89 | 285/300 | 2.329 | 5.051 | 66.324 | 83.37% |
| M0 | 99, 99, 90 | 288/300 | 2.273 | 5.007 | 66.182 | 83.57% |
| M3 | 98, 95, 96 | 289/300 | 2.254 | 5.104 | 65.542 | 83.46% |
| M4 | 99, 98, 94 | 291/300 | 2.240 | 5.022 | 65.608 | 83.80% |
| Anchor | 99, 96, 99 | 294/300 | 2.590 | 4.423 | 72.063 | 86.63% |
| MSanchor | 99, 97, 99 | 295/300 | 2.367 | 4.190 | 71.990 | 88.80% |
| MSmix | 99, 98, 96 | 293/300 | 2.200 | 4.914 | 65.703 | 84.39% |
| DRmix | 99, 97, 89 | 285/300 | 2.387 | 5.191 | 66.034 | 82.85% |

H64 retrains the policy with P1 residual parameters. M0–M4 refit the nine residuals with 8, 16, 32, multiscale or staged losses. Anchor penalizes deviation from the frozen S3 actor by 25 times mean squared action difference. DRmix randomizes mass, inertia, thrust and gravity in imagination. MSanchor and MSmix combine M3 with the respective modifications.

- **Training seed matters.** MSanchor gained 6.33 percentage points against P1 and used 6.83 kg more. The hit-count changes by seed were +1, −2 and +20. The paired 95% percentile interval (+3.33 to +9.67 percentage points) used 20,000 resamples of shared starts conditional on the three trained seeds. It does not capture uncertainty across seeds or transfer to KSP.
- **Sensitivity to the plant.** At +0.075 bias P1, MSanchor and MSmix scored 89.0%, 56.7% and 75.3%. At 3× inertia they scored 37.0%, 48.7% and 46.7%. The bias checks are separate from the 18 physical shifts. Local sources include `selection.json`, `test.json`, `sim/paired.json`, `ood.json` and `tables/`.

#### Imagination horizon and checkpoint selection

The table reports simulator safe-in-target rates. Each row compares the same 100 starts across all listed schedules and three training seeds. Selection used development starts only.

| Panel and budget per seed | 8 steps | 16 steps | 32 steps | 64 steps | Increasing | Cycling |
|---|---:|---:|---:|---:|---:|---:|
| Main, development-selected | 0.0% | 2.7% | 34.0% | 95.0% | — | — |
| Main, 491,520 imagined transitions | 0.0% | 5.3% | 48.0% | 71.7% | — | — |
| Separate, 245,760 imagined transitions | — | — | 25.3% | 88.3% | 44.7% | 17.0% |
| Separate, development-selected | — | — | 26.0% | 93.0% | 44.7% | 17.0% |

Each update used 128 starting states. The main fixed-budget runs used 480, 240, 120 and 60 updates respectively. On the separate panel (`12122027`), the fixed-budget 64-step arm used 30 updates and the other three used 60. Both variable schedules used the same number of updates at each length. Selected checkpoints can differ in cost. On the main panel, actor bootstrap at 32 steps achieved 12.7%. At 64 steps, learning rates of 0.00002 and 0.00001 gave 77.7% and 23.3%. See `sim/test_matched.json`, `sim/matched_updates.json` and `dynamic/`.

### Airborne world-model checks

The development panel comprised 15 archived replays. On 10 held-out replays from five other starts, M3 (equal losses at steps 1, 8, 16 and 32) reduced 64-step mean velocity-vector error from 1.210 to 1.061 m/s and absolute tilt error from 19.31° to 16.25° vs M0. In the 15 fresh flights above, the same comparison gave 1.041 to 0.893 m/s and 17.42° to 14.06°. These are overlapping pre-contact windows with recorded actions and no state feedback. See `wm/wm_results.json` and `live/prediction.json`.

On history-eligible held-out windows an AR(8) predictor of angular acceleration residuals reduced M3 velocity error at step 64 from 1.045 to 0.892 m/s. Training policies with these forecasts gave mixed results on 100 other starts (`12122028`). M3 without and with history scored 78.7% and 76.7% at update 60 and 93.7% each after development selection. MSanchor scored 95.7% and 94.7% at update 60 and 98.0% and 98.3% after selection. The actor interface was unchanged. See `history/summary.json` and `ar_policy/results.json`.

### Offline verification of the December 13 study

The local study bundle has SHA-256 `752b562768b8246cb54e114069b7c4efe3420ab2d7048079a7a1c243c9cf8e47`. With the unpacked bundle, run the following from its parent directory using Python 3. The verifier uses the standard library and does not contact KSP.

```sh
python3 Mun_1213/verify_bundle.py
```

It checks file hashes, the three flight checkpoints, the new 15-flight summary and the 7,200 primary simulator episodes. The cumulative audit additionally requires the three earlier local collection indexes and their original archives. Repeating training requires the prior S3 checkpoints, simulator replay and frozen KSP training data. These artifacts and the local study scripts under `reports/opt1212/` are outside Git.

## 2026-12-10 — P0 upstreaming and P1 3-seed RQ1/RQ2/RQ3 study (37 additional live KSP flights; 119 cumulative)

### P0 production upstreaming and offline test verification

Two validated adaptation and transport components were upstreamed from prototype scripts into the main packages with offline unit tests:
- [`agent/src/mun_agent/body_residual.py`](../agent/src/mun_agent/body_residual.py) + CLI [`agent/scripts/adapt_body_residual.py`](../agent/scripts/adapt_body_residual.py) + tests [`agent/tests/test_body_residual.py`](../agent/tests/test_body_residual.py) (`4 passed`: SO(2) yaw invariance, frozen base isolation, exact synthetic 9-parameter recovery, and `load_policy` export round-trip).
- [`ksp_env/batched.py`](../ksp_env/batched.py) (`BatchedKSPEnv`, `KRPCBatcher`, `KRPCPipeline`, lazily exported from `ksp_env/__init__.py`) + tests [`tests/test_batched_ksp_env.py`](../tests/test_batched_ksp_env.py) (`5 passed`: protobuf batch framing/decoding, error handling, socketpair pipeline burst, and subclass defaults).
- All 37 live KSP flights below ran directly on `ksp_env.BatchedKSPEnv` with **0 infrastructure errors across all 37 flights**.

### P1 3-seed RQ2 (2×2 factorial) and RQ1 data-efficiency curves (50 held-out test starts)

Using the three independent Apollo `s3_apollo_2_per_m` pretrained seeds (`31, 32, 33`) and strictly stratified tiers of the frozen `fixed_33` real-KSP dataset (`N = 3, 6, 9, 12` flights = `964, 1,929, 2,867, 3,818` real-KSP transitions), all `Arm D` checkpoints were selected exclusively on the disjoint 20-start validation manifest (`agent/runs/apollo-three-seed/validation.json`) and evaluated once on the disjoint 50-start held-out test manifest (`agent/runs/apollo-three-seed/test.json`) under the `fixed_33`-calibrated KSP body-frame plant surrogate (`3` seeds × `50` starts = `150` test flights per arm):

| Arm (3-seed aggregate on 50 held-out test starts, `N=12` real-KSP flights) | Pretrain | Imagination | Safe rate | Safe inside 5 m | Mean miss (m) | Total fuel (kg) | Mean return |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `arm_A_scratch_replay` | No | No | `0.0% ± 0.0%` | `0.0% ± 0.0%` | n/a | n/a | `−111.12 ± 1.83` |
| `arm_B_scratch_imagine` | No | Yes | `0.0% ± 0.0%` | `0.0% ± 0.0%` | n/a | n/a | `−191.93 ± 4.98` |
| `zeroshot_s3` (pre-adaptation) | Yes | None | `100.0% ± 0.0%` | `0.0% ± 0.0%` | `8.28 ± 0.33` | `73.4 ± 2.2` | `86.69 ± 0.33` |
| `arm_C_pretrain_replay` | Yes | No | `100.0% ± 0.0%` | `8.0% ± 5.7%` | `6.85 ± 0.51` | `72.4 ± 2.0` | `87.03 ± 0.29` |
| `control_A2_frozen` (matched 50 upd, frozen sim WM) | Yes | Frozen WM | `100.0% ± 0.0%` | `32.7% ± 25.3%` | `5.89 ± 1.07` | `65.5 ± 2.3` | `87.91 ± 0.37` |
| **`arm_D_body_res` (`val`-selected: `u50/u60/u50`)** | **Yes** | **Body-Res WM** | **`100.0% ± 0.0%`** | **`94.0% ± 6.8%`** | **`2.67 ± 0.61`** | **`64.9 ± 2.5`** | **`88.26 ± 0.19`** |
| *`scripted` reference (same 50 starts)* | *n/a* | *n/a* | *100.0%* | *100.0%* | *1.31* | *76.6* | *86.76* |

Per-seed `arm_D_body_res` held-out test scores: `seed-31` (`u50`): `100%` safe / `98%` in-target / `2.59 m` / `67.4 kg` / `88.02`; `seed-32` (`u60`): `100%` safe / `100%` in-target / `1.96 m` / `65.8 kg` / `88.29`; `seed-33` (`u50`): `100%` safe / `84%` in-target / `3.45 m` / `61.5 kg` / `88.48`.

**RQ1 3-seed data-efficiency curve** (`N` real-KSP flights / transitions → 3-seed mean safe-in-target rate & miss):
- `N=0` (`0` trans): `Arm A = 0%` safe; `Arm C = 0%` in-target (`8.28 m`); `Arm D = 0%` in-target (`8.28 m`).
- `N=3` (`964` trans): `Arm A = 0%` safe; `Arm C = 13%` (`6.80 m`); **`Arm D = 84%` in-target (`3.07 m`, exceeds 80% threshold with 3 flights)**.
- `N=6` (`1,929` trans): `Arm A = 0%` safe; `Arm C = 18%` (`6.29 m`); **`Arm D = 71%` (`4.19 m`)**.
- `N=9` (`2,867` trans): `Arm A = 0%` safe; `Arm C = 11%` (`6.64 m`); **`Arm D = 89%` (`2.82 m`)**.
- `N=12` (`3,818` trans): `Arm A = 0%` safe; `Arm C = 8%` (`6.85 m`); **`Arm D = 94%` (`2.67 m`)**.

### P1 3-seed 4-axis RQ3 OOD generalization curves (fast 6DOF simulator, 50 held-out starts)

Evaluating frozen 3-seed `arm_D_body_res` versus zero-shot `S3` across 22 single-axis perturbations (`3,300` test episodes per arm; full curves in local `reports/p1-multiseed-rq123-20261210/p1_multiseed_rq123_summary.json`):
- **Mass (`0.85×–1.15×`)**: `Arm D` `100%` safe, `90%–94%` safe-in-target (`2.67–2.86 m`) vs zero-shot `0%–3%` (`8.27–8.33 m`).
- **Inertia (`0.50×–3.00×`)**: `Arm D` `100%` safe at `0.5×–2.0×` (`97% / 94% / 81% / 65%` in-target, `2.46–4.60 m`) and `99%` safe / `38%` in-target at `3.0×` vs zero-shot `0%–20%`.
- **Thrust (`0.75×–1.25×`)**: `Arm D` `100%` safe across all 6 levels, `69% / 77% / 89% / 94% / 93% / 87%` in-target (`2.67–4.04 m`, return `87.43–89.05`) vs zero-shot `0%–11%` (`8.28–8.55 m`).
- **Gravity (`0.80×–1.35×`)**: `Arm D` `100%` safe across all 6 levels, `83% / 93% / 94% / 84% / 73% / 59%` in-target (`2.67–4.46 m`, return `87.26–88.60`) vs zero-shot `0%–15%` (`8.27–8.67 m`).

### P1 live KSP 1.12.5 verification (37 additional flights, 10,909 transitions, 0 infra errors; 119 cumulative)

1. **3-seed live KSP unseen 6DOF `seed=2026` (`s2026-000..004`, 15 flights across seeds `31, 32, 33`)**:
   - `arm_D_body_res_seed31` (`u50`): **5/5 safe, 5/5 (100%) safe-in-target**, `1.88 m` (`0.59, 1.16, 1.98, 2.97, 2.70 m`), `71.66 kg`, `ret=84.58`, `0` infra errors.
   - `arm_D_body_res_seed32` (`u60`): **5/5 safe, 5/5 (100%) safe-in-target**, `1.57 m` (`1.92, 1.67, 1.35, 2.07, 0.84 m`), `70.91 kg`, `ret=84.98`, `0` infra errors.
   - `arm_D_body_res_seed33` (`u50`, Phase 2): **5/5 safe, 5/5 (100%) safe-in-target**, `3.44 m` (`2.53, 4.92, 2.24, 3.56, 3.96 m`), `66.20 kg`, `ret=85.09`.
   - **3-seed live aggregate (15 flights)**: **15/15 (100%) safe, 15/15 (100%) safe-in-target**, mean miss **`2.30 ± 0.82 m`** (`-75.9%` vs zero-shot `9.55 m`), total fuel **`69.59 ± 2.42 kg`** (`-17.5%` vs `scripted` `84.36 kg`), return **`84.88 ± 0.22`** (`+3.39` over `scripted`).
2. **Expanded 10-start unseen 6DOF live KSP panel (`s2026-000..009`, 20 paired flights, 0 infra errors)**:
   - Zero-shot `s3_online`: `10/10` safe, **`1/10 (10%)` safe-in-target**, `8.61 m` mean miss, `75.07 kg`, `ret=84.19`.
   - `arm_D_body_res_seed32`: **`10/10` safe, `9/10 (90%)` safe-in-target**, **`2.32 m` mean miss (`-73.1%`)**, **`70.99 kg`**, **`ret=85.03`**.
3. **Phase 2 missing-sample backfill (5 flights, 0 infra errors)**:
   - `control_A2_frozen` (`s2026-000..004` now complete `5/5`): `5/5` safe, `1/5 (20%)` in-target, `7.79 m`, `73.13 kg`, `ret=84.16`.
   - `arm_D_body_res_u50` OOD `thrust 0.80×` (now complete `3/3`): `3/3` safe, `1/3` in-target, `4.63 m` (vs zero-shot `8.77 m`), `53.53 kg`, `ret=87.24`.
   - `arm_D_body_res_u50` OOD `gravity 1.25×` (now complete `3/3`): `3/3` safe, `2/3` in-target, `4.32 m` (vs zero-shot `7.73 m`), `65.11 kg`, `ret=86.26`.
4. **Live KSP extreme multi-point OOD sweep (`33-00/07/10`, 12 paired flights, 0 infra errors)**:
   - **Thrust `0.75×` (`45 kN`, `-25%` thrust)**: `s3_online` `3/3` safe / `0/3` in-target / `8.87 m` / `57.01 kg` / `86.56` vs **`arm_D_body_res_seed32` `3/3` safe / `3/3 (100%)` in-target / `3.80 m` (`-57.2%`) / `57.21 kg` / `86.67`**.
   - **Gravity `1.35×` (`2.20 m/s²`, `+35%` gravity)**: `s3_online` `3/3` safe / `1/3` in-target / `8.17 m` / `74.80 kg` / `84.74` vs **`arm_D_body_res_seed32` `3/3` safe / `0/3` in-target / `5.59 m` (`-31.6%`, range `5.32–6.00 m`) / `74.50 kg` / `84.80`**.

After all flights, the remote KSP host was verified restored to `Mun landing-apollo-candidate-140p5-100m-legs` (`GameScene.flight`, `paused=true`, `ut_s=406.26`, `part_count=46`, `gravity_multiplier=1.0`, `active_engine_thrust_limits=[1.0]`). Full archive paths and SHA-256 digests are indexed in local `reports/live-ksp-p1-master-summary-20261210.json` and `reports/live-ksp-p1-final-restore-20261210.json` (**cumulative across all phases: 39 collections, 119 complete live KSP episodes, 36,339 verified transitions**).

## 2026-12-08 — Phase 2 live KSP 2×2 and A2 policy adaptation (37 additional flights; 82 cumulative)

### Root-cause diagnosis of zero-shot horizontal landing miss

Comparing the frozen `s3_online` (`s3-2pt-seed33-r16.pt`) and `bc_seed33` policies from identical `runtime_s2026` initial observations in the Apollo 6DOF simulator (`1.32 m` and `1.55 m` mean error, `5/5` in-target) versus live KSP (`9.87 m` and `10.42 m`, `0/5` in-target) localized the sim-to-real offset to an **unmodeled body-frame pitch torque disturbance** on `阿卡佩罗-登录器` (asymmetric center-of-mass / main-engine thrust alignment):

- Across all five unseen yaw orientations on `runtime_s2026`, zero-shot `s3_online` landed consistently along body `-Y` (`end_BODY_y = -7.49` to `-10.75 m`, mean `-9.69 m`) while all three controllers (`s3_online`, `bc_seed33`, `scripted`) held a constant `-0.055` to `-0.064` pitch RCS trim throughout hover/descent.
- Airborne regression on `fixed_33` measured `dw_X/dt = +0.0314 rad/s²` at hover (`thr=0.15, u=0`, equilibrium trim `u_x = -0.0464`, gain `0.677 rad/s²`), `dw_Y/dt = +0.0056 rad/s²` (`eq u_y = -0.0080`, gain `0.702`), and `dw_Z/dt ≈ +0.0001 rad/s²`.
- Injecting the corresponding `+0.055` body-X pitch torque bias into `simulator/configs/apollo.json` reproduced the live-KSP outcomes across all three controllers on `runtime_s2026`: `s3_online` `9.76 m` (live `9.87 m`), `bc_seed33` `10.26 m` (live `10.42 m`), and high-gain `scripted` `1.34 m` (live `1.14 m`).

### Strictly disjoint real-KSP 2×2 and A2 adaptation results on unseen 6DOF `seed=2026`

All Phase 2 adapted models and policies were trained strictly on the frozen `fixed_33` real-KSP dataset (12 flights, `3,818` transitions from `33-00/07/10/18`, plus simulator source prefill for pretrained arms) with zero access to `seed=2026` starts or OOD data. All policies were exported as standard `policy_schema_version=1` checkpoints (`18→128→128→4` `Actor`) and flown live on KSP 1.12.5 on the disjoint unseen 6DOF `runtime_s2026` starts (`12` verified Phase 2 `KSPRecorder` collections, `37` additional live episodes, `11,423` transitions; cumulative total across Phases 1–2: **28 collections, 82 complete episodes, 25,430 transitions**).

| Controller / Arm (evaluated live on unseen 6DOF `seed=2026`) | Pretrain | Imagination | Flights | Safe | Safe inside 5 m | Mean miss (m) | Total fuel (kg) | Mean td speed (m/s) | Mean return |
| --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `arm_A_scratch_replay` (AWR/TD0 on `fixed_33`) | No | No | 3 | 0/3 | 0/3 | 54.68 (crash) | n/a | n/a | −285.81 |
| `arm_B_scratch_imagine` (KSP-only 3k WM + 64-step imag.) | No | Yes | 3 | 0/3 | 0/3 | 284.16 (crash) | n/a | n/a | −130.29 |
| `arm_C_pretrain_replay` (`S3-r16` + AWR/TD0 on `fixed_33`) | Yes | No | 5 | 5/5 | 0/5 | 9.26 | 79.88 | 0.90 | 82.94 |
| `control_A2_frozen` (`S3-r16` + frozen sim WM, 30 upd) | Yes | Frozen WM | 2 | 2/2 | 0/2 | 8.70 | 70.42 | 0.96 | 85.06 |
| `arm_D1_a2_std` (`S3-r16` + `A1-fallback` MLP WM, 30 upd) | Yes | Adapted MLP | 5 | 5/5 | 0/5 | 9.61 | 77.28 | 0.95 | 83.30 |
| `arm_D2_db_wm` (`S3-r16` + deadband-gated MLP WM, 60 upd) | Yes | Adapted MLP | 5 | 5/5 | 0/5 | 12.44 | 92.81 | 0.86 | 80.53 |
| `arm_D_pure_a2_u65` (`S3-r16` + `src=0.05` MLP WM, val-boot., 65 upd) | Yes | Adapted MLP | 5 | 5/5 | 0/5 | 8.25 | 88.85 | 0.82 | 81.05 |
| **`arm_D_body_res_u50`** (`S3-r16` + **9-param body-residual WM**, 50 upd) | **Yes** | **Body-Res WM** | **5** | **5/5** | **5/5 (100%)** | **3.44** | **66.20** | **1.10** | **85.09** |
| *Zero-shot `s3_online` baseline (Phase 1, same starts)* | *Yes* | *None* | *5* | *5/5* | *0/5* | *9.55* | *74.66* | *0.99* | *83.72* |
| *Zero-shot `bc_seed33` baseline (Phase 1, same starts)* | *Yes* | *None* | *5* | *5/5* | *0/5* | *9.91* | *83.59* | *0.88* | *82.19* |
| *`scripted` reference controller (Phase 1, same starts)* | *n/a* | *n/a* | *5* | *5/5* | *5/5 (100%)* | *1.24* | *84.36* | *0.47* | *81.49* |

Key mechanistic findings from the live ablation:
1. **Simulator pretraining is essential at 12-flight KSP budgets**: both scratch arms (`arm_A_scratch_replay`, `arm_B_scratch_imagine`) crashed `3/3` on live KSP.
2. **Replay-only fine-tuning (`arm_C`) and un-structured MLP world models (`arm_D1`, `arm_D_pure_a2_u65`) cannot close the 6DOF precision gap alone**: `arm_C` stayed at `0/5` in-target (`9.26 m`); `arm_D_pure_a2_u65` eliminated the body-Y pitch offset (`-9.69 m → +2.45 m`) via value-bootstrapped imagination, but because `DeterministicModel` is not yaw-equivariant, fitting it on only four near-zero-yaw `fixed_33` saves induced a spurious `dw_y` bias that shifted live `body_x` to `+8.26 m`.
3. **Yaw-equivariant 9-parameter body-frame actuator-residual world model (`BodyResidualWorldModel`) closes the live-KSP loop**: adding `u_rcs_eff = clamp(u_rcs * exp(log_gain) + b0 + b_thr * throttle, -1, 1)` around the pretrained simulator world model and fitting those 9 parameters strictly via 8-step dynamics backpropagation on `fixed_33` reduced airborne 8-step loss by `61.4%` (`8.8125 → 3.4042`), automatically recovering `bias@thr0.15 = [+0.0429, +0.0137, +0.0065]` and `gain = [0.871, 1.096, 0.444]`. Running 50 standard `update_actor_critic` steps (`s3_apollo_2_per_m` shaping) inside that residual world model produced **`arm_D_body_res_u50`**, which achieved **5/5 (100%) safe-in-target** on unseen 6DOF `seed=2026` (`2.53, 4.92, 2.24, 3.56, 3.96 m`; mean `3.44 m`, `-64.0%` vs zero-shot), lowest total propellant (`66.20 kg`, `-11.3%` vs zero-shot `s3_online` and `-21.5%` vs `scripted`), and highest mean return (`85.09`, `+3.60` above `scripted` and `+1.37` above zero-shot `s3_online`).

### Live single-axis OOD generalization of `arm_D_body_res_u50`

Without any OOD training data, `arm_D_body_res_u50` was evaluated live under `-20%` thrust (`0.80×`) and `+25%` gravity (`1.25×`) on `33-00/07/10` (note: `33-10` under thrust `0.80×` and `33-00` under gravity `1.25×` exhausted the 12-retry network jitter budget and are recorded as infrastructure errors, leaving 2 verified physical flights per OOD axis):

| Live OOD panel | Controller | Flights | Safe | Safe inside 5 m | Mean miss (m) | Total fuel (kg) | Mean return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Thrust `0.80×` (`48 kN`) | **`arm_D_body_res_u50`** | 2 | **2/2** | **1/2** (`1.49 m`, `5.78 m`) | **3.63** | **52.92** | **88.57** |
| Thrust `0.80×` (`48 kN`) | *Zero-shot `s3_online` (Phase 1)* | *3* | *3/3* | *0/3* | *8.77* | *58.81* | *86.46* |
| Gravity `1.25×` (`2.0375 m/s²`) | **`arm_D_body_res_u50`** | 2 | **2/2** | **1/2** (`4.76 m`, `5.52 m`) | **5.14** | **65.52** | **85.46** |
| Gravity `1.25×` (`2.0375 m/s²`) | *Zero-shot `s3_online` (Phase 1)* | *3* | *3/3* | *1/3* | *7.73* | *72.62* | *85.08* |

Across both live OOD perturbations (`4/4` safe, `2/4` in-target), `arm_D_body_res_u50` cut mean landing miss by `46.8%` (`8.25 m → 4.39 m`), saved `10.0%` fuel over zero-shot (`65.71 → 59.22 kg`) and `17.2%` over `scripted` (`71.48 kg`), and reached `87.01` mean return (`+4.16` over `scripted`). After all Phase 2 flights, the remote KSP host was verified restored to `Mun landing-apollo-candidate-140p5-100m-legs` (`GameScene.flight`, `paused=true`, `ut_s=406.26`, `part_count=46`, `gravity_multiplier=1.0`, `active_engine_thrust_limits=[1.0]`). Full archive paths and SHA-256 digests are indexed in local `reports/live-ksp-phase2-master-summary-20261208.json` and `reports/live-ksp-phase2-final-restore-20261208.json`.

## 2026-12-08 — Live KSP Apollo craft audit, 45-flight zero-shot and OOD paired evaluation

Live KSP 1.12.5 / kRPC 0.7.0 experiments were executed over a remote SSH port-forward tunnel (`127.0.0.1:50000/50001`, ~100–310 ms RTT) against the registered Apollo lander (`阿卡佩罗-登录器`). Craft and save-bank audits verified `46` loaded parts, part-name SHA-256 `d8c2d16dba78246363444ee23c058f6d91de5c9a734bc1ed0a34e09679370749` (matching [`configs/ksp_assets.toml`](../configs/ksp_assets.toml)), wet mass `4858.5 kg`, dry mass `2798.50 kg`, main propellant `1700.0 kg`, RCS propellant `360.0 kg`, deployed leg contact offset `1.3167 m`, available RCS torque `[4455.5, 4649.6, 2604.6] N·m`, and all seven registered saves present.

Because unbatched per-field RPC reads (~115 RPCs/tick) took `84.58 s` over high-RTT forwarding and exceeded kRPC's `1.0 s` `hold_tick` watchdog, live flights used an external batched/pipelined transport wrapper outside the repository that packs the exact same kRPC queries (`0.233 s/tick`, `362.6×` speedup, verified bit-exact against `KSPEnv`) and records standard `KSPRecorder` archives (`mun_lander_v1` reward, 14-D observations, 4-D actions, and separate infrastructure error counts). After all flights, the remote game was restored to `Mun landing-apollo-candidate-140p5-100m-legs` (`Flight` scene, `paused=true`, `ut_s=406.48`, `gravity_multiplier=1.0`, `active_engine_thrust_limits=[1.0]`).

Three controllers were compared on paired starts without any KSP policy fine-tuning:
- `s3_online`: frozen pure-S3 2-points/m policy (`s3-2pt-seed33-r16.pt`),
- `bc_seed33`: matched seed-33 behavior clone (`bc-seed33.pt`),
- `scripted`: `ScriptedController`.

Across 16 verified `KSPRecorder` collections totaling **45 complete episodes and 14,007 transitions**, four panels were run:
1. **Fixed regression (`seed=33`)**: `33-00`, `33-07`, `33-10`, `33-18` (4 × 3 = 12 flights, `3,818` transitions). Fixed save `33-11` sits on the `(80 m, -8 m/s)` envelope corner; ~310 ms remote load latency shifted its observed start slightly below the strict `--require-initial-envelope` gate and it was recorded as `reset_failure`.
2. **Disjoint unseen 6DOF runtime (`seed=2026`)**: 5 sampled runtime starts with nonzero three-axis initial angular velocity (5 × 3 = 15 flights, `5,226` transitions, `0` infrastructure errors across all 15 flights).
3. **Single-axis OOD thrust `0.80×`** (`48 kN`, `-20%` thrust via `KSPPerturbation` on `33-00/07/10`, 3 × 3 = 9 flights, `2,459` transitions).
4. **Single-axis OOD gravity `1.25×`** (`2.0375 m/s²`, `+25%` Mun gravity via `KSPPerturbation` on `33-00/07/10`, 3 × 3 = 9 flights, `2,504` transitions).

| Panel | Controller | Flights | Safe | Safe inside 5 m | Mean miss (m) | Main fuel (kg) | RCS fuel (kg) | Total fuel (kg) | Mean td speed (m/s) | Max td speed (m/s) | Mean return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed `seed=33` | `s3_online` | 4 | 4/4 | 0/4 | 8.86 | 64.38 | 3.14 | 67.52 | 1.03 | 1.22 | 84.92 |
| Fixed `seed=33` | `bc_seed33` | 4 | 4/4 | 0/4 | 10.37 | 71.48 | 3.40 | 74.88 | 0.91 | 1.01 | 83.46 |
| Fixed `seed=33` | `scripted` | 4 | 4/4 | 4/4 | 2.11 | 70.52 | 6.59 | 77.11 | 0.50 | 0.57 | 81.39 |
| Unseen 6DOF `seed=2026` | `s3_online` | 5 | 5/5 | 0/5 | 9.55 | 70.95 | 3.71 | 74.66 | 0.99 | 1.05 | 83.72 |
| Unseen 6DOF `seed=2026` | `bc_seed33` | 5 | 5/5 | 0/5 | 9.91 | 79.57 | 4.02 | 83.59 | 0.88 | 0.97 | 82.19 |
| Unseen 6DOF `seed=2026` | `scripted` | 5 | 5/5 | 5/5 | 1.24 | 78.44 | 5.92 | 84.36 | 0.47 | 0.52 | 81.49 |
| OOD thrust `0.80×` | `s3_online` | 3 | 3/3 | 0/3 | 8.77 | 55.71 | 3.10 | 58.81 | 1.34 | 1.50 | 86.46 |
| OOD thrust `0.80×` | `bc_seed33` | 3 | 3/3 | 0/3 | 8.97 | 60.00 | 3.26 | 63.26 | 1.16 | 1.27 | 85.66 |
| OOD thrust `0.80×` | `scripted` | 3 | 3/3 | 2/3 | 3.05 | 58.12 | 6.14 | 64.26 | 0.93 | 1.08 | 83.66 |
| OOD gravity `1.25×` | `s3_online` | 3 | 3/3 | 1/3 | 7.73 | 69.31 | 3.31 | 72.62 | 1.17 | 1.23 | 85.08 |
| OOD gravity `1.25×` | `bc_seed33` | 3 | 3/3 | 1/3 | 8.51 | 74.87 | 3.46 | 78.33 | 1.09 | 1.14 | 84.10 |
| OOD gravity `1.25×` | `scripted` | 3 | 3/3 | 3/3 | 2.84 | 72.16 | 6.54 | 78.70 | 0.87 | 0.97 | 82.04 |
| **All 45 flights** | `s3_online` | **15** | **15/15** | **1/15** | **8.85** | **65.82** | **3.36** | **69.18** | **1.11** | **1.50** | **84.86** |
| **All 45 flights** | `bc_seed33` | **15** | **15/15** | **1/15** | **9.57** | **72.56** | **3.59** | **76.15** | **0.99** | **1.27** | **83.60** |
| **All 45 flights** | `scripted` | **15** | **15/15** | **14/15** | **2.16** | **71.01** | **6.27** | **77.28** | **0.65** | **1.08** | **82.01** |

All 45 flights achieved `safe_landing` with zero part loss or leg damage. On every panel, zero-shot `s3_online` outperformed `bc_seed33` in total propellant (`69.18` vs `76.15 kg`, `-9.2%`), landing miss (`8.85` vs `9.57 m`), and `mun_lander_v1` return (`84.86` vs `83.60`), and used roughly half the RCS propellant of `scripted` (`3.36` vs `6.27 kg`). However, both learned policies exhibited an ~8–10 m horizontal landing miss in live KSP (`1/15` inside 5 m each) versus `1.47–1.53 m` (`100/100`) in the simulator, while `scripted` achieved `14/15` safe-in-target (`2.16 m` mean miss; only `33-10` under thrust `0.80×` missed at `5.42 m`). All 16 local `KSPRecorder` archive paths and SHA-256 digests are indexed in local `reports/live-ksp-final-master-summary-20261208.json`. Readiness flags in `configs/mun_landing.toml` remain `false` pending formal bank/budget freeze.

## 2026-12-08 — 27-flight Apollo 6DOF simulator airborne replay parity

[`scripts/compare_apollo_replay.py`](../scripts/compare_apollo_replay.py) evaluated the fast 6DOF simulator (`simulator/configs/apollo.json`) against all 27 nominal live-KSP flights (`fixed_33` 12 flights + `runtime_s2026` 15 flights) across `7,585` one-step and `7,478` five-step airborne windows (excluding post-contact steps).

| Slice | Horizon | Scored windows | Weighted mean position (cm) | Weighted mean velocity (mm/s) | Weighted mean ω (rad/s) | Weighted mean fuel (g) | Weighted mean attitude (°) | Max collection p95 pos (cm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_33` (12 flights) | 1 step | 3,177 | 0.97 | 5.39 | 0.0052 | 0.43 | 0.0164 | 2.62 |
| `runtime_s2026` (15 flights, ω≠0) | 1 step | 4,408 | 0.98 | 5.55 | 0.0054 | 0.54 | 0.0170 | 2.30 |
| **All 27 nominal flights** | **1 step** | **7,585** | **0.98** | **5.48** | **0.0053** | **0.50** | **0.0168** | **2.62** |
| `fixed_33` (12 flights) | 5 steps | 3,129 | 2.93 | 2.63 cm/s | 0.0245 | 1.16 | 0.360 | 8.39 |
| `runtime_s2026` (15 flights, ω≠0) | 5 steps | 4,349 | 1.98 | 2.68 cm/s | 0.0255 | 1.28 | 0.374 | 6.09 |
| **All 27 nominal flights** | **5 steps** | **7,478** | **2.38** | **2.66 cm/s** | **0.0251** | **1.23** | **0.368** | **8.39** |

Airborne replay parity on nonzero-angular-velocity runtime starts (`runtime_s2026`) matched fixed saves (`fixed_33`) to sub-centimetre 1-step accuracy (`0.98 cm` position, `5.48 mm/s` velocity, `0.50 g` main fuel, `0.0168°` attitude). Full collection-level breakdown is stored in local `reports/live-ksp-cross-seed-analysis-20261208.json`.

## 2026-12-08 — Cross-seed real-KSP world-model pretraining and adaptation study

Using strict cross-seed disjoint splits — **12 fixed `seed=33` real-KSP flights (`3,818` transitions)** for target adaptation and **15 unseen 6DOF `seed=2026` real-KSP flights (`5,226` transitions)** as the held-out test set — six deterministic world models were compared on the S1 evaluation suite (zero-shot simulator `S1` SHA-256 `3f69d82c...`, zero-shot `S3-r16` SHA-256 `c6b10cec...`, KSP-only from-scratch at 1k and matched 3k updates, and `S1` fine-tuned with the A1 main and A1 fallback recipes mixed with source prefill `74d8d3bf...`).

| Model | KSP updates / recipe | 15-step all pos (m) | 15-step all vel (m/s) | 15-step all tilt (°) | W2 near-ground 15-step vel / tilt | 32-step near-ground tilt (°) | W4 terminal hits | W5 return hits | Terminal reward MAE |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `scratch_ksp_only_1k` | 1k KSP-only | 0.342 | 0.384 | 2.41 | `0.161 / 0.83°` (PASS) | 1.95 | 13/15 | 0/15 (FAIL) | 29.79 |
| `scratch_ksp_only_3k` | 3k KSP-only (matched) | 0.335 | 0.427 | 3.90 | `0.210 / 1.28°` (FAIL) | 4.18 | 15/15 | 13/15 (PASS) | 10.71 |
| `zeroshot_sim_s1` | 0 (frozen sim `S1`) | 0.143 | 0.155 | 1.85 | `0.163 / 2.33°` (FAIL) | 12.89 | 1/15 | 15/15 (PASS) | 21.88 |
| `zeroshot_sim_s3_r16` | 0 (frozen `S3-r16`) | 0.159 | 0.174 | 1.75 | `0.173 / 2.13°` (FAIL) | 11.29 | 1/15 | 15/15 (PASS) | 21.24 |
| `pretrained_a1_main` | 1k, `lr=1e-4`, `src=0.5` | 0.360 | 0.254 | 1.29 | `0.252 / 1.27°` (FAIL) | 3.51 | 3/15 | 15/15 (PASS) | 5.01 |
| **`pretrained_a1_fallback`** | **3k, `lr=3e-4`, `src=0.2`** | **0.150** | **0.169** | **1.03** | **`0.162 / 0.89°` (PASS)** | **3.09** | **15/15** | **15/15 (PASS)** | **3.05** |

Zero-shot simulator world models (`S1`, `S3-r16`) retained accurate 15-step airborne translational dynamics (`0.143–0.159 m`) on real KSP, but misclassified KSP's spring-damped landing-leg touchdown transient as a crash (`W4 = 1/15`, terminal reward MAE `21.2–21.9`) and drifted in near-ground tilt (`2.13–2.33°` at 15 steps, `11.29–12.89°` at 32 steps). Adapting `S1` with the A1 fallback recipe on just 12 `seed=33` real-KSP flights generalized across seeds to all 15 unseen 6DOF `seed=2026` flights: passing `W2` (`0.162 m/s`, `0.89° <= 1.0°`), raising `W4` overall terminal hits from `1/15` to `15/15` (non-terminal false-alarm mean `6.82e-5`; formal `W4_pass` remains `false` only because the 15-flight safe held-out set contains `0` crash episodes), holding `W5` at `15/15 (PASS)`, reducing 32-step near-ground tilt error `4.2×` (`12.89° -> 3.09°`) and terminal reward MAE `7.2×` (`21.88 -> 3.05`), and outperforming matched 3k-update KSP-only scratch training by `2.24×–3.79×` across 15-step errors. Full metrics are stored in local `reports/live-ksp-cross-seed-analysis-20261208.json`.

## 2026-12-02 — Apollo S3 policy and clone handoff

The two CPU inference exports come from the seed-33 S3 policy at round 16 and its behavior clone before online training. On replay, the exports exactly reproduced their source actions on 1,213 and 1,330 frames respectively. Each passed a two-transition Fake kRPC transport check with zero infrastructure errors. The archive includes the fixed simulator validation and test manifests, each with 100 starts. Its 183,903 bytes have SHA-256 `4c3e450e63c914c83b52b811ce77f2f92e21602fc80a8edb6c7aedfeba3d3b35`. A learned-policy flight in KSP remains pending. [Apollo S3 policy and clone](https://github.com/Aurora-on/KSP/releases/tag/apollo-s3-pure-20261202-v1)

## 2026-12-02 — Apollo S3 first-touch training cost

The compared runs shared the six-degree-of-freedom Apollo simulator, source dataset, pretrained world model, corresponding per-seed clone initialization and 24-round training budget. The cost per metre of horizontal error at the first imagined touchdown varied between runs. Evaluation used the original simulator reward and 5 m target radius.

Training coefficients of 0, 1, 2 and 10 points/m were compared across seeds 31, 32 and 33. An additional 3-point trial used seed 32. All numbers in the following table are round-24 means on the common 100-start validation set, with the range taken over training seeds. The 0-point control includes three crashes at seed 33. Fuel and raw return include every episode.

| Imagined first-touch cost | Seeds | Safe inside 5 m / 100 | Propellant (kg) | Mean miss (m) | Original return |
|---|---:|---:|---:|---:|---:|
| 0 points/m | 3 | 46–57 | 51.50–53.33 | 4.63–5.93 | 83.56–89.48 |
| 1 point/m | 3 | 88–89 | 60.78–61.55 | 2.49–2.87 | 88.70–88.79 |
| 2 points/m | 3 | 100 | 75.04–77.16 | 1.61–1.70 | 87.09–87.26 |
| 3 points/m | 1 | 100 | 85.91 | 1.61 | 86.12 |
| 10 points/m | 3 | 100 | 108.46–141.81 | 1.33–1.98 | 79.53–83.39 |

The [2-point training recipe](../agent/configs/s3_apollo_2_per_m.json) reached 100/100 safe landings inside 5 m at round 24 for seeds 31, 32 and 33. The lowest safe-in-target counts across their scheduled online validations were 97, 99 and 98 respectively. The validation order (safety, safe in target, original return, then round) selected seed 33 at round 16. It passed the original S3 qualification. All four entries below use the fixed simulator manifests and the same seed-33 initialization.

| Split and policy | Safe / 100 | Safe inside 5 m / 100 | Mean first-touch error (m) | Mean first-touch speed (m/s) | Propellant (kg) | Original return |
|---|---:|---:|---:|---:|---:|---:|
| Validation, S3 round 16 | 100 | 100 | 1.441 | 0.826 | 71.838 | 87.579 |
| Validation, behavior clone | 100 | 98 | 1.476 | 0.607 | 80.612 | 86.463 |
| Test, S3 round 16 | 100 | 100 | 1.470 | 0.822 | 71.923 | 87.647 |
| Test, behavior clone | 100 | 100 | 1.525 | 0.605 | 80.682 | 86.537 |

The same S3 policy was frozen before a separate 300-start simulator test (root 2028, manifest SHA-256 `52d97ce398d77e98c5cadd7505cb632b5f50337a8a80e8cc4fdef1b4081d7cac`). It landed safely inside the target on all 300 starts. Mean first-touch error was 1.429 m, first-touch speed was 0.822 m/s, total propellant use was 72.297 kg, and original return was 87.541.

Two single-seed controls addressed different explanations for the excessive fuel use. In the first, imagined paths still airborne at the end of the 6.4 s window incurred their remaining horizontal distance cost there. At seed 32, round 24, 100/100 landed safely, 98/100 landed safely in target, mean fuel was 115.34 kg, and raw mean return was 82.355. On those same starts the original 10-point recipe achieved 100/100 safe in target using 110.05 kg with a return of 83.387. Across the same 100 near-ground branch states, the apparent return advantage of the late policy fell from about 14 points to 0.83–1.19 when charged at the window boundary. All 100 complete validation flights nevertheless lasted longer and used more propellant than the 10-point control. A terminal cost is a standard way to represent value beyond a finite trajectory window. Here the distance-only approximation was tested empirically. [MIT Underactuated Robotics, trajectory optimization](https://underactuated.mit.edu/trajopt.html)

The second control used the 10-point cost only beyond 2.5 m, with no endpoint cost. Seed 32 landed safely inside 5 m on every scheduled validation. At round 24 its mean miss was 1.286 m and fuel use was 80.683 kg, 29.371 kg below the original 10-point control. Raw return was 86.694 versus 86.755 for the clone. The validation-selected round 2 beat its clone by 0.000067 points. Both controls were screened on one seed.

## 2026-12-02 — Late-training fuel consumption under the Apollo first-touch cost

Paired simulator replays compared rounds 1 and 24 of the 10-point-per-metre recipe on the same 100 validation starts per seed. Every later policy took longer to reach first contact and used more main propellant on all 100 starts. The mean main-fuel increases for seeds 31, 32 and 33 were 28.33, 29.18 and 58.05 kg, while mean RCS use fell by about 0.08–0.09 kg. Mean first-touch distance changed by +0.259, −0.269 and +0.053 m. Scoring complete episodes with the fivefold horizontal process cost and 10-point-per-metre first-touch cost gave round-24 minus round-1 mean undiscounted score differences of −6.38, −0.34 and −8.42 points.

For seed 32, total propellant rose from 80.96 to 110.05 kg. The airborne portion below 10 m took 10.59 s at round 1 and 20.42 s at round 24. Mean throttle there fell from 13.87% to 13.36%, close to the approximately 13% level-flight hover setting. Main fuel in this phase rose from 26.04 to 48.38 kg, accounting for 76.6% of the whole-episode main-fuel increase. The extra airborne weight-support impulse, divided by the engine's exhaust velocity, was equivalent to 27.31 kg of fuel. The measured airborne main-fuel increase was 27.82 kg. Phase boundaries at 10 m were interpolated within a control interval. First-touch times came from simulator contact events.

For a matched near-ground comparison, the simulator restored states from each of the 100 seed-32 round-1 trajectories about five seconds before first contact (mean height 3.35 m). From identical states, rounds 1 and 24 touched down in 4.95 and 11.89 s on average. The 6.4 s imagination window contained first contact on 100/100 and 0/100 branches respectively. Applying the training reward to the actual simulator transitions gave mean 6.4 s discounted returns of −15.76 and −2.11. With the same discount and starting states, continuing to stable landing reversed their ordering (57.84 and 47.61). Each frozen round-1 and round-24 world model also predicted all 100 early-policy contacts and zero late-policy contacts inside the window. At a lower comparison height of 0.53 m, both physical policies made contact within the window on all starts. These interventions identify a short-window incentive in the sampled approach states. No training run varied window length to measure its share of the final fuel increase.

A local gradient check held fixed the initial cloned actor, first-round world model and 1,536 freshly sampled replay origins (12 batches sampled with the training proportions). In all 12 batches, enabling the 10-point cost flipped the return derivative with respect to a uniform pre-tanh throttle bias from negative to positive. The mean derivative changed from −0.315 to +1.242 reward points per unit of bias. This measures the local update incentive along one direction and does not reconstruct the historical optimizer steps.

## 2026-12-02 — Three-seed Apollo training with a 10-point first-touch cost per metre

Seeds 31, 32 and 33 each completed all 24 online rounds, 720 actor updates and 960 world-model updates. The shared initial S1 weights, prefill replay, validation starts and per-seed cloned actor weights matched the previous study. The sole recipe change was the first-touch cost. Its magnitude is calculated in the actor's imagined training trajectory. The following metrics use the simulator's ordinary evaluation.

| Seed | Round-24 safe within 5 m, old → new (out of 100) | Lowest new safe within 5 m over scheduled online validations | New round-24 mean first-contact error (m) | New round-24 mean total propellant (kg) |
| --- | ---: | ---: | ---: | ---: |
| 31 | 48 → 100 | 99 | 1.98 | 108.46 |
| 32 | 57 → 100 | 100 | 1.33 | 110.05 |
| 33 | 46 → 100 | 99 | 1.78 | 141.81 |

Each seed scored 100/100 safe at every scheduled online validation. In addition to the original fixed test, a second 100-start simulator test bank (root seed 2027, SHA-256 `d117d4edd032200e3391fa5f1d60c591ecafb273c7375eeeb72fb2b3f5d4f90b`) was frozen before the new policy was selected. At seed 32, round 24, the old and new policies scored 63 and 100 safe in-target on this second bank. Both landed safely 100 times. Mean landing error fell from 4.43 to 1.40 m, first-contact speed from 1.575 to 0.202 m/s, and mean propellant increased from 53.61 to 110.40 kg. Mean simulator return fell from 89.409 to 83.371.

The prescribed validation ranking selected the new seed-32 round-1 policy. On the second bank it landed safely inside 5 m on 100/100 starts, compared with 98/100 for the old selected seed-32 round-2 policy. Mean landing error was 1.42 versus 2.02 m and mean propellant was 81.38 versus 73.27 kg. The behavior clone and scripted controller each achieved 100/100 safe in-target on this bank (mean errors 1.72 and 1.30 m). All results in this study are from the Apollo simulator.

On the original fixed 100-start test, the new selected policy landed safely 100 times, 99 within 5 m. Its mean first-contact error was 1.437 m, speed 0.574 m/s and propellant 80.978 kg. The corresponding clone achieved 100 safe and 99 in-target, with 1.653 m error, 0.642 m/s and 77.915 kg. The safety and in-target test goal passed. The existing S3 qualification failed because the new policy's mean raw return was below its clone on both validation (86.454 vs 86.755) and test (86.581 vs 86.880).

Adding one 20 ms throttle delay to the fixed test preserved the safety and in-target counts for all three per-seed validation selections and their clones. The selected seed-32 online and cloned inference exports reproduced the 100 validation first actions and each passed a two-transition Fake kRPC replay check. The online export SHA-256 is `0bf6ee860b83fa225b41bc2d9a47c794cf92cb64aa15bb64496cd72ffd77b97b`. These weights have not been flown in KSP.

## 2026-12-02 — Apollo first-touch distance shaping

The [Apollo training recipe](../agent/configs/s3_apollo.json) adds a one-time cost of 10 reward points per metre from the target centre at the first predicted touchdown. A short CPU run completed one online round with two actor updates and two model updates. Its mean discounted, survival-weighted first-touch cost was 38.17 points per imagined start. The exported policy crashed in both smoke-test episodes. Their returns (−108.439963 and −106.627618) matched the sums of rewards from independent simulator rollouts. The smoke test verifies the training and evaluation paths. Results from the subsequent complete training run appear above.

On the previously recorded 100 paired seed-32 validation starts, recomputing undiscounted physical trajectory returns with the fivefold path cost and new first-touch cost gave means of 53.28 and 31.00 for rounds 2 and 24. The calculation ranked round 2 above round 24 on 87/100 starts. These scores describe the previously trained policies. Their raw simulator returns remain 87.31 and 89.44. [Apollo training and evaluation commands](../agent/README.md)

The frozen shared S1 model replayed recorded actions from the first 20 validation starts for each of these two policies. The training cost function identified contact in all 40 flights from each of three window origins, approximately 1, 3.2 and 5 s before actual first contact. Its predicted distance to the target centre had mean absolute errors of 0.013, 0.129 and 0.306 m respectively, measured against the simulator's first-contact position. All 40 initial high-altitude windows remained airborne. These results cover fixed historical actions in the Apollo simulator.

## 2026-12-02 — Apollo landing accuracy across training rounds

The following retrospective diagnostics use seed 32 and the frozen 100-start simulator validation bank. The original held-out test and checkpoint selection are recorded separately below. Replaying the scripted controller, behavior clone, round 2 and round 24 reproduced the recorded first-contact metrics, total propellant and episode returns within 1e-6 for all 400 flights.

| Policy | Safe within 5 m / 100 | Mean first-contact time (s) | Mean first-contact error (m) | Mean first-contact speed (m/s) | Mean raw episode return |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round 2 | 98 | 26.70 | 2.16 | 0.77 | 87.313 |
| Round 24 | 57 | 19.27 | 4.63 | 1.57 | 89.437 |

Both policies landed safely on all 100 starts. Round 24 raised raw return on every start, including all 41 that moved from inside to outside the target. It saved 19.61 kg of main-engine propellant per episode on average, worth 1.96 of the 2.12 additional reward points. The unweighted horizontal distance integral over the complete episode fell from 310.52 to 303.35 m·s. Re-scoring these physical trajectories with the fivefold training distance cost gave mean undiscounted returns of 74.892 and 77.303, with an increase on all 100 starts. The actual actor uses discounted 64-step world-model rollouts. Its terminal critic term was disabled for this run.

Crossing the throttle and attitude-control outputs of the two fixed policies on identical observations isolated the contributions of the two actuator groups. Early throttle with late RCS achieved 99/100 safe in-target (mean error 1.73 m, first-contact time 27.04 s). Late throttle with early RCS achieved 47/100 (5.58 m, 19.16 s). All 200 hybrids landed safely. In a separate single-switch test, using round 2 above 20 m then round 24 achieved 79/100, and the reverse achieved 90/100. Every switch happened at the first decision at or below 20 m. These validation interventions localize the change in flight behavior for seed 32. They do not estimate separate causal effects of the world model and reward during training.

## 2026-12-01 — Calibrated Apollo policy selection and fixed simulator test

Three seeds shared the same S1 initialization and each completed a behavior-cloning warm start and 24 online imagination rounds. The independent S1 assessment appears below. Selection used the 100 validation starts and ranked safety, safe landings inside 5 m, mean simulator return and round in that order. The selected online rounds for seeds 31, 32 and 33 were 1, 2 and 2. They scored 96, 98 and 97 safe landings inside 5 m on validation. At round 24 the counts fell to 48, 57 and 46, with 100, 100 and 97 safe landings respectively. Seed 32 round 2 was selected before opening the test split.

| Fixed simulator test, 100 common starts | Safe | Safe within 5 m | Mean landing error (m) | Mean propellant (kg) | Mean first-contact speed (m/s) | Mean simulator return |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scripted controller | 100 | 100 | 1.285 | 76.823 | 0.657 | 86.756 |
| Seed 32 behavior clone | 100 | 99 | 1.653 | 77.915 | 0.642 | 86.880 |
| Seed 32 round 2 online policy | 100 | 99 | 1.927 | 72.919 | 0.767 | 87.431 |

The fixed test used manifest `49b5b8a90e38eb6895d02a2581f0b8132c6b1b851879a82b511acc5ad0645ba4`. With immediate throttle the clone and selected online policy respectively had 95 and 93 safe in-target landings for seed 31, 99 and 99 for seed 32, and 100 and 100 for seed 33. Repeating the same starts with a 20 ms throttle delay gave the same counts for each of the six policies. All six scored 100/100 safe under both conditions. The delay changed mean simulator return by −0.00406 to −0.00265 across policies.

Both selected seed-32 inference exports reproduced the original policy's actions on all 100 validation first frames. Each passed a separate Fake kRPC game-entry and replay check with two recorded decisions, an injected impact and zero infrastructure errors. The online export SHA-256 was `ba677f0148ada2233938b4608c0afb5d0413e5658a9ecd69456994f28f50dc01` and the clone digest was `07ffb6847948e5c41781796549a751bbf73ca035bf90de7a81169f2dbdb3c41c`. Actual KSP performance of these weights is unmeasured. [Study and replay commands](../agent/README.md#在-apollo-上从训练到游戏运行)

## 2026-12-01 — Frozen Apollo world-model evaluation

The simulator generated 200 training, 50 development, 50 held-out and 400 policy-prefill episodes. Only the development split selected the S1 checkpoint (update 15,000 of 22,500, seed 31). The 50 held-out episodes contained 12 safe landings, 30 crashes, seven timeouts and one boundary exit. The held-out data and selected weights have SHA-256 digests recorded in the evaluation output. The shared policy validation and test starts use separate seed namespaces.

| Original S1 gate | Apollo held-out result |
| --- | --- |
| W1 all-altitude motion | Failed. One- and five-step horizons passed. At 15 steps, position was 0.349 m, velocity 0.463 m/s and tilt 1.069° against limits 0.5 m, 0.2 m/s and 1°. At 32 steps, velocity was 0.908 m/s against 0.833 m/s. |
| W2 near-ground motion | Passed. At 15 steps, mean velocity error was 0.079 m/s and tilt error was 0.232° for endpoints below 10 m. The other 9,112 endpoints averaged 0.818 m/s velocity error. |
| W4 terminal-event probability | Passed on 48/50 episodes (29/30 crashes, 11/12 safe landings, 7/7 timeouts and 1/1 boundary exit). |
| W5 terminal-window return | Passed on 46/50 episodes. |

The Apollo model failed the combined S1 criterion. The separately requested policy runs use this same frozen starting model for all three seeds. [Held-out evaluation entry point](../agent/scripts/evaluate_apollo.py)

## 2026-12-01 — Four-arm frozen-replay rehearsal

Each of seeds 31, 32 and 33 ran all four pretraining × imagination combinations on one frozen Mock collection (freeze SHA-256 `077cc2905809c58b27093e25b539b3ae8d6215be6373aeacbfef411f971b44da`). All arms had the same 1,378 usable target transitions. The counter charged 1,379, including the step from an intentionally interrupted attempt. Each arm ran eight target actor, value and world-model updates. Only C and D received the 1,353 source transitions and 16 updates each for pretraining the actor and world model. B and D used 2,048 imagined transitions per run. Every arm reported zero real KSP interactions.

None reached 80% validation safety at these rehearsal budgets. Each selected checkpoint had 0/3 safe landings on its fixed Mock test panel. Reloading the twelve checkpoints reproduced all 36 test outcomes and interaction counts. The Mock delay was one 100 ms control interval. The separate Apollo policy study models a 20 ms physics tick. [Rehearsal commands, optimizer paths and budgets](../agent/docs/OFFLINE_COMPARISON.md)

## 2026-12-01 — Apollo scripted baseline on 100 fixed simulator starts

The scripted controller landed safely inside 5 m on all 100 fixed test starts (seed 2026, manifest `49b5b8a90e38eb6895d02a2581f0b8132c6b1b851879a82b511acc5ad0645ba4`). First-touch speed averaged 0.657 m/s and reached 0.837 m/s at its maximum. Mean landing error was 1.285 m. The mean main and RCS consumption was 75.309 and 1.514 kg. On 10 starts, zero control produced 10 crashes and random control produced eight crashes and two boundary exits. The scripted controller also landed safely in target on 90/90 independent engineering sweep episodes. [Reproduce the baseline and see the sweep scope](../simulator/docs/VALIDATION.md)

## 2026-12-01 — Replay of the recorded Apollo contact crossing

The integrated episode runner was exercised offline on the five published KSP tick observations listed below. The recorder and dataset reader marked first contact at UT 411.62 s and used the last airborne sample at UT 411.60 s (speed 19.730 m/s). At the crossing, KSP still reported sub-orbital flight and no grounded legs. The recording retained the crash reward, terminal flag and the change in contact. This regression replays the measured crossing through a fake transport. It verifies the event and recording paths. The five live scripted landings were recorded by the adapter group on its own branch. [Runner regression](../tests/test_run_ksp_episode.py)

## 2026-12-01 — Apollo training and deployment smoke run

`python agent/scripts/train_apollo.py --smoke --seed 31 --device cpu --out agent/runs/apollo-aligned-smoke` used the Apollo calibration for six source training episodes, three development episodes and eight policy-prefill episodes. The run made 16 initial model updates, 256 cloning updates and one online round (two model and two actor updates). The exported round-one policy SHA-256 was `bae8eecc64d6cb1aa53ce509602d043aa2f8949c3c2245742bb47af8c15e8ccd`. Both simulator validation episodes crashed. A separate delayed-throttle MockKSPBackend evaluation of the same two starts and policy also recorded two crashes.

The Fake kRPC check ran this exact checkpoint through the Apollo game-command entry point. Five 20 ms physics ticks formed its first decision interval. An injected impact ended the second after 40 ms. Loading the recorded replay preserved both policy actions to an absolute tolerance of 1e-6. The capture carries `backend_source=fake_krpc`. On this Mac the game and kRPC plug-in were present, but the selected Apollo save was absent and both configured ports refused connections. A learned-policy landing in the actual game is pending. [Reproduction and live entry point](../agent/README.md#在-apollo-上从训练到游戏运行)

## 2026-12-01 — KSP task profile smoke and reset pilot

The nominal task profile now uses
`Mun landing-apollo-candidate-140p5-100m-legs` and
`[action].rcs_semantics = "normalized_input"`. A live task-profile smoke loaded
the base with `reset()` (`mode="named_save"`, vessel `阿卡佩罗-登录器`, Flight
scene, UT `406.06 s`), observed `85.69 m` contact-patch clearance and `1700 kg`
main fuel, then ran one zero-action `0.1 s` step with five physics ticks and
status `flying` (post-step clearance `84.36 m`). The base was restored and paused.

A seed-33 runtime reset pilot generated five states from the declared initial
state distribution and applied each after loading the base. All `5/5` observed
states were inside the envelope after two or three best-effort attempts:

- observed clearance: `85.0–102.5 m`;
- observed tilt: `3.6–10.8°`;
- observed angular speed: `0.027–0.045 rad/s`;
- no reset errors.

This is a pilot, not the final fixed bank: the full seed/count/split decision
and persisted evaluation bank remain open. `initial_state_ready` and
`reset_step_validated` stay `false`.

### Low-altitude runtime injection probe

A separate attempt to create low-altitude starts with
`reset(initial_state=...)` at requested clearances of `20`, `10` and `5 m`
left the active Apollo-like vessel with mass `0.0 kg` and no readable
LiquidFuel/Oxidizer resources; `observe()` then raised `VesselError`. A
`create_initial_save(..., position_m=(0, 0, 2))` attempt failed the same way.
The task-profile runtime pilot at `80–120 m` succeeded, so this is a
low-altitude reset limitation, not a general reset failure.

The failure was isolated to kRPC `Debug.set_position` itself: starting from the
intact Apollo base, a direct `set_position` call at `20 m` changed the active
vessel from `4858.5 kg` with resources to `0.0 kg` with no resources before
`set_velocity` or any adapter call ran. The vessel name and loaded state
remained, but its parts were gone. The low-altitude-drop approach is therefore
blocked; the scripted episode used the normal base descent instead.

kRPC 0.7.0 documents `Debug.set_position` as moving the active vessel while
leaving its velocity unchanged and as the inverse of `Vessel.position`; it does
not document a low-altitude restriction. The 0.7.0 source implements it by
building a state-vector orbit and calling the game's `SetShipOrbit`, then
waiting for the vessel to unpack; `SetLanded` is a separate surface operation
that explicitly sets the landed situation. The upstream Debug tests exercise
`set_position` only from a 100 km circular orbit and exercise `set_landed`, not
low-altitude `set_position`. The upstream issue tracker was searched: #145 and
#799 are teleport/position feature requests, #752 documents physics-range
position errors, and #352 documents an older landing-telemetry limitation;
no issue specifically describing low-altitude `set_position` destroying parts
was found. This points to an untested KSP orbit-teleport boundary rather than a
kRPC transport bug; the exact KSP mechanism is not yet proven.

## 2026-12-01 — Task-profile episode mechanics

`scripts/probe_task_episode.py` was used against the frozen task profile to
check 10 Hz episode mechanics, not landing quality.

- Zero action: `56` recorded steps, `5` physics ticks per step, `0.100 s`
  measured UT delta for every step. The craft reached `crash` at step `55`
  (`5.62 s`) with first-touch speed `19.76 m/s`; no main fuel was consumed.
- Simulator `ScriptedController` as an external test policy: `317` steps,
  `5` physics ticks per step, `0.100 s` UT delta for every step. It reached
  `safe_landing` at step `316` (`31.72 s`), with first pre-impact touchdown
  `0.418 m/s`, tilt `0.257°`, angular speed `0.0103 rad/s`, landing error
  `0.320 m`, and `74.95 kg` main fuel consumed. `touchdown_count=2`; the second
  contact was a settling recontact and did not reclassify the first touchdown.
  The 5 s stable window completed. `vessel_destroyed=false` and
  `observation_stale=false`.

A fixed low-altitude snapshot was created without low-altitude Debug
injection: the Apollo base was flown down by the external ScriptedController,
saved through `SpaceCenter.save` at about `19.8 m`, and reloaded. The loaded
state is authoritative: `10.7–11.1 m` clearance, `-5.1 m/s` vertical speed,
`1660.9 kg` main fuel. A scripted episode from that snapshot used `141` steps,
`0.1 s` and five physics ticks per step, and reached `safe_landing` at
`14.14 s`. First pre-impact touchdown was `0.420 m/s`, tilt `0.295°`, angular
speed `0.0090 rad/s`, landing error `0.388 m`, and `66.38 kg` main fuel
consumed. `touchdown_count=1`.

The solver now applies the touchdown speed/tilt/angular limits only to the
first pre-impact sample. KSP's post-contact collision/suspension transients
and later recontacts are recorded but do not reclassify that touchdown; the
stable window still requires continuous contact. The scripted results are
adapter/test-policy evidence from the base and a fixed low snapshot, not a
random-task-distribution acceptance run.

Both fixed-snapshot and base runs restored the task base and left the game
paused. These results verify task-profile reset/step timing, first-touch safety
and a scripted safe landing. They do not validate the full task distribution or
policy transfer; the scripted controller is an external test policy, not the
learned policy.

## 2026-12-01 — Runtime initial-state scripted acceptance smoke

`scripts/probe_task_acceptance.py` samples the frozen `[scenario]` runtime
distribution, applies each state through the best-effort `KSPEnv.reset`
path with at most four correction attempts, runs the external
`ScriptedController`, and restores the Apollo base afterwards. The command
was:

```sh
.venv/bin/python scripts/probe_task_acceptance.py --execute \
  --seed 33 --count 5 --output reports/ksp-runtime-acceptance-seed33.json
```

All five sampled episodes reached `safe_landing` inside the target. The
observed starts were `85.2–102.2 m` clearance, `-3.07` to `-6.59 m/s`
vertical speed, `3.59–10.82°` tilt and `0.0267–0.0448 rad/s` angular speed.
Runtime reset needed two attempts for three samples and three attempts for two
samples; there were no reset failures. First-touch pre-impact speed was
`0.419–0.518 m/s`, tilt `0.467–1.663°` and angular speed
`0.0037–0.0071 rad/s`. Landing error was `0.282–2.663 m` (mean `1.616 m`),
mean main fuel used was `71.71 kg`, and no episode reported vessel destruction
or stale observations. Two episodes recorded a settling recontact but did not
reclassify the first touchdown.

During this run the runtime reset path exposed a pause-state bug: `Debug`
initial-state writes leave the game paused, and `next_tick()` returned with a
zero UT delta. `_advance` now resumes the game only after the tick is held, so
the first action starts at the reset boundary. A unit test covers the pause
resume.

This is a five-sample adapter smoke run with the same seed used for the reset
pilot; it is not the final fixed bank, a training split or a task-readiness
acceptance. The readiness flags remain false.

## 2026-12-02 — Expanded runtime and fixed regression bank

The runtime acceptance probe was expanded to 20 sampled states and repeated
once with the same seed:

```sh
.venv/bin/python scripts/probe_task_acceptance.py --execute \
  --seed 33 --count 20 --output reports/ksp-runtime-acceptance-seed33-20.json
.venv/bin/python scripts/probe_task_acceptance.py --execute \
  --seed 33 --count 20 --output reports/ksp-runtime-acceptance-seed33-20-repeat.json
```

Both runs reached `20/20` `safe_landing` and `20/20` safe-in-target with no
reset failures. The first run needed two reset attempts for 10 states and three
for 10 states; the repeat needed two for 9 and three for 11. Observed starts
were `81.59–102.10 m` clearance, `-7.80` to `-3.04 m/s` vertical speed,
`2.70–11.96°` tilt and `0.0113–0.0473 rad/s` angular speed. Landing error was
`0.279–2.996 m` (mean `1.526 m`) and mean main fuel used was `71.69 kg`. The
repeat had `81.56–116.80 m` clearance, `-7.87` to `-3.00 m/s` vertical speed,
`2.66–11.96°` tilt, `0.0113–0.0499 rad/s` angular speed, mean landing error
`1.505 m` and mean fuel `71.96 kg`. Same requested states did not reproduce
the exact observed start: one retry sequence moved from `101.33 m` to
`116.80 m` and changed fuel use from `73.23 kg` to `79.07 kg`, while remaining
inside the envelope and safe. This confirms runtime reset is best-effort, not
an exact initial-state reproduction.

A five-state fixed regression bank was selected from the same deterministic
sequence at indices `0,7,10,11,18` to cover nominal, high vertical speed, high
tilt, high angular speed and high landing-error cases:

| Index | Save | Observed clearance (m) | Reset attempts | Save SHA-256 |
| --- | --- | ---: | ---: | --- |
| 0 | `Mun landing-regression-140p5-33-00` | 89.72 | 2 | `d4dd20e1b9ad72faa13ec1c4fdef32846e8cd4081993d3b74e9a796db3899778` |
| 7 | `Mun landing-regression-140p5-33-07` | 90.15 | 1 | `952765bc1ef9591659e5bd34f61c27b5bc96341f3bd3df3da074e09670336f40` |
| 10 | `Mun landing-regression-140p5-33-10` | 82.69 | 3 | `b01751ccabc5fb50a3f60356b5d1e2121d07a32b41e2797d49c3be5c89cd6f95` |
| 11 | `Mun landing-regression-140p5-33-11` | 81.72 | 3 | `3f07b726c13abc3f6b211e65ddd5249f02ead92d79b5289f545a55de25fc64b7` |
| 18 | `Mun landing-regression-140p5-33-18` | 87.37 | 3 | `bf125e55c2c264595d9a37df18a22081ea7031f0e204d02a30c9dbef60771620` |

The bank was generated with `create_initial_save` at the verified `80–120 m`
range and all entries reloaded with `within_frozen_envelope=true` and four
deployed legs. Running the external scripted policy twice from each save gave
`5/5` safe and safe-in-target both times. First-run landing errors were
`0.866–2.943 m`, first-touch speeds `0.441–0.556 m/s`, tilts `0.440–1.948°`
and angular speeds `0.00115–0.00801 rad/s`; the repeat stayed safe with
landing errors `0.843–2.922 m`. Mean main fuel used was `70.75 kg` on the
first run and `70.73 kg` on the repeat. The five save hashes above identify the
local snapshots; the craft source and loaded-part fingerprint are recorded in
the next section.

These results cover a small fixed regression bank, not a formal evaluation
split or a task-readiness acceptance. The runtime sample's 20/20 result still
has a wide confidence bound and the readiness flags remain false.

## 2026-12-02 — Damage detection and craft identity

The episode state now records part count, leg count and broken legs from each
tick sample. A conservative integrity check marks an episode `crash` when the
part count or leg count decreases, a leg is broken, or KSP reports the vessel
as destroyed. Damage that appears on the tick after an already-classified
crash is still recorded. The first-touch pre-impact speed/tilt/angular rules
are unchanged.

A live damage case used a temporary `1 km` drop save created with
`create_initial_save` (observed `953.04 m`, save SHA-256
`9d8e167ca7a2f45cc390fc424212221b2b8b5c95c4eb18e9c92d6befc53c6ff3`).
Zero-action free fall reached the surface at `55.23 m/s`; the next tick showed
part count `46 -> 9`, leg count `4 -> 3`, and main fuel `1700 -> 600 kg`.
The episode reported `status=crash`, `damage_detected=true`,
`damage_reason=part_loss` and `vessel_destroyed=false`. A scripted landing from
fixed regression save `00` still reported `damage_detected=false`.

Two lower-energy crash probes did not destroy parts: the base drop at
`19.73 m/s` and a `300 m` drop at `29.07 m/s` both kept part count `46` and
leg count `4`, so the detector correctly stayed false. This is a KSP
craft/settings measurement, not evidence that the touchdown is structurally
safe; the task still classifies those touchdown speeds as `crash`.

The local asset manifest now records the craft source and loaded structure:

- `Apollo lander.craft` SHA-256:
  `8a362c2363853e168c671927cc7873846751d190b5bcbb66b39d8724b974e3f8`;
- base save SHA-256 remains
  `82d5e9305db9005daedc2916e9efa5dd387b56db16fcc2ef15fd3cc9cfb54088`;
- loaded vessel part count `46`, dry mass `2798.500 kg`, wet mass `4858.5 kg`;
- part-name fingerprint SHA-256:
  `d8c2d16dba78246363444ee23c058f6d91de5c9a734bc1ed0a34e09679370749`,
  computed from sorted part names joined by newline.

The relationship between KSP's craft crash-damage settings and the task
contract is not yet measured; these probes only record observed structural
loss.

## 2026-12-02 — Contact calibration, replay capture and wall-clock cost

A low-altitude scripted episode was run with tick sampling and replay capture:

```sh
.venv/bin/python scripts/probe_task_episode.py --execute \
  --base-save "Mun landing-apollo-low-20m-probe" \
  --restore-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --policy scripted --record-ticks \
  --replay-dir reports/ksp-replay-low \
  --output reports/ksp-contact-low.json
.venv/bin/python scripts/analyze_contact.py reports/ksp-contact-low.json \
  --output reports/ksp-contact-low-analysis.json
.venv/bin/python scripts/probe_task_episode.py --execute --policy zero \
  --record-ticks --replay-dir reports/ksp-replay-crash \
  --output reports/ksp-contact-crash.json
```

The episode used `149` steps, `0.100 s` UT and five physics ticks per step,
and reached `safe_landing` at `14.92 s`. The measured leg contact offset was
`1.236–1.317 m` (mean `1.297 m`; near first touch `1.298–1.317 m`). The first
grounded leg and `landed` situation appeared at `428.88 s`, while the first
non-positive unclamped clearance appeared at `429.84 s`; grounded leg contact
therefore led the clearance crossing by `57` ticks (`0.96 s`). The last
airborne sample was `0.418 m/s`, tilt `0.083°`, angular speed
`0.0039 rad/s`. There were two later recontacts, a peak rebound clearance of
`0.071 m`, four grounded legs, and no part loss or broken legs.

A zero-action crash from the Apollo base produced `336` tick samples. Its
contact offset ranged `1.141–1.317 m` (mean `1.303 m`); first clearance
crossing was `-0.021 m` at `19.76 m/s`, with grounded leg after `2` ticks
(`0.04 s`) and `landed` after `3` ticks (`0.06 s`). Part count stayed `46`.

The same two episodes produced local raw replay archives:

| Episode | Transitions | Observations | Replay SHA-256 | Trace |
| --- | ---: | ---: | --- | --- |
| low-altitude scripted safe | 149 | 150 | `1247c446459122b599e0036659fe06b84eb2e390f24bc4c55b951fd354dcba6f` | `reports/ksp-replay-low/trace.jsonl` |
| base zero-action crash | 56 | 57 | `18d5ee7d176effe49cc6ba58c1a1061053961d54f97b37f46b59e0722b2d5f01` | `reports/ksp-replay-crash/trace.jsonl` |

Both archives use `source=ksp`, `split=adapter_calibration`, `dt` measured
per transition, and `reward_defined=false`; the NPZ reward is finite zero and
is not a training reward. `Replay.load` accepted both archives.

Wall-clock cost from the safe episode: `env.step` mean `0.141 s` per
`0.1 s` task step (range `0.086–0.216 s`, total `20.998 s` for 149 steps).
The reset took `12.67 s`. The crash episode measured `0.131 s` mean per step
(total `7.330 s` for 56 steps) and `12.49 s` reset. A separate reset benchmark
(`count=5`) measured:

- base-save load: mean `12.468 s` (range `12.447–12.482 s`);
- fixed regression save load: mean `12.337 s` (range `12.179–12.577 s`);
- in-memory raw state apply: mean `6.515 s`;
- in-memory corrected state apply: mean `26.046 s`.

These are current-machine wall-clock measurements, not a real-time guarantee.
The replay archives are adapter calibration records, not a training split. The
reset benchmark command was:

```sh
.venv/bin/python scripts/benchmark_reset.py \
  --config configs/mun_landing.toml \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --bank-save "Mun landing-regression-140p5-33-00" \
  --count 5 --output reports/ksp-wall-clock-reset.json
```

## 2026-12-01 — Apollo simulator/KSP parity probe

`scripts/probe_parity.py` was run three times against the Apollo-like base
`Mun landing-apollo-candidate-140p5-100m-legs` with
`simulator/configs/apollo.json` and the `ksp_mun_test` adapter profile. Each
case started from the observed KSP state, advanced one zero-action warm-up
tick, then applied the same action to KSP and the simulator. The base was
reloaded and left paused after every run.

The probe is an adapter measurement, not a task landing or training result.
The observed final-state differences over three runs were:

| Case | Position error | Velocity error | Angular-velocity error | Dominant angular ratio |
| --- | --- | --- | --- | --- |
| RCS, one `0.1 s` interval | `1.3–17.9 mm` | `6.5–9.1 mm/s` | `2.0–10.9 mrad/s` | `0.45–0.90` |
| RCS, `0.5 s` rollout | `8.6–21.4 mm` | `48.0–50.9 mm/s` | `3.6–7.3 mrad/s` | `0.98–1.07` |
| Engine, one `0.1 s` interval | `3.8–15.4 mm` | `44.72–44.73 mm/s` | `1.43–1.46 mrad/s` | n/a |

The RCS response onset varied from one to three physics ticks after the
command; the single-interval ratio therefore has a large startup component and
is not a stable actuator-gain estimate. The longer RCS rollout is the more
useful comparison, but it still varied by roughly ±5% around the simulator
response. A small task-frame cross-axis response was present in KSP and absent
from the simulator.

The main-engine interval was consistent across runs: KSP consumed
`0.2838 kg` of main propellant while the simulator consumed `0.3547 kg`, a
ratio of `0.800`, consistent with a one-physics-tick throttle delay. The KSP
vertical-velocity change over the interval was `0.0393 m/s` versus
`0.0840 m/s` in the simulator (`0.468` ratio), and the final fuel error was
`0.0709 kg`. This is not an engine-thrust calibration result by itself; it
shows that the current simulator has no equivalent command delay.

The command used was:

```sh
.venv/bin/python scripts/probe_parity.py --execute \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --output reports/apollo-parity.json
```

Before the unclamped-clearance fix, a separate `--case contact` run used the
same base and zero throttle until both KSP and `LanderEnv` reported terminal
contact. Three runs agreed on the outcome: both sides reported `crash` at
terminal step `55` (one simulator run terminated at step `54`). KSP and
simulator episode times differed by `0.091–0.191 s`, landing error by
`19.3–21.7 mm`, and the first KSP event was sometimes captured after the
impact: one run reported touchdown speed within `0.18 m/s` of the simulator
(`19.79` vs `19.97 m/s`), while two runs recorded `3.14` and `3.03 m/s` with
`preimpact_ut_s` after the impact. KSP also reported `contact=true` on crash
while the simulator's crash touchdown leaves `contact=false`.

This confirms contact outcome agreement for the tested crash, but not
task-grade contact telemetry. The free-fall probe intentionally crashes the
base craft and restores the base and pause state afterwards.

### kRPC contact-interface check

The installed kRPC 0.7.0 service is a direct pass-through, not a queue or a
filtered observation stream:

- `Vessel.Situation` returns `InternalVessel.situation` directly.
- `Leg.IsGrounded` returns `ModuleWheelBase.isGrounded` directly.
- `Flight.SurfaceAltitude` is read from the KSP flight state; `next_tick()`
  returns the state at the fixed physics-tick boundary.
- The current 0.7.0 client exposes leg `is_grounded` and `state`; it does not
  expose `Leg.ContactPosition`, `Leg.Load` or `Leg.ImpactTolerance`. Even the
  direct leg flag is a post-physics signal.

A 0.02 s tick trace from the free-fall case makes the ordering explicit. The
clearance is `Flight.surface_altitude - contact_clearance_offset`; the adapter's
14-wide observation clamps it to zero.

| UT | unclamped clearance | vertical speed | situation | grounded legs |
| --- | --- | --- | --- | --- |
| `411.58` | `+0.785 m` | `-19.698 m/s` | `sub_orbital` | `0` |
| `411.60` | `+0.371 m` | `-19.730 m/s` | `sub_orbital` | `0` |
| `411.62` | `-0.005 m` | `-19.762 m/s` | `sub_orbital` | `0` |
| `411.64` | `-0.400 m` | `-19.789 m/s` | `sub_orbital` | `0` |
| `411.66` | `-0.022 m` | `+3.179 m/s` | `landed` | `3` |

The clearance crosses zero at `411.62`, while KSP reports `landed` and grounded
legs only at `411.66`, after the collision has already reversed the vertical
velocity. The correct touchdown speed in this run came from the last still
airborne sample at `411.64`; when the KSP state update happens one tick later,
the same event logic can instead use a post-impact sample. This is a KSP
collision/state-update ordering limitation exposed through the interface, not
a kRPC caching or serialization bug. The adapter also amplifies it by using
`Vessel.situation` as the only contact source and by clamping clearance to zero
before the event logic sees it.

The contact detector now uses this unclamped crossing first and retains the
last airborne sample; `Vessel.situation` and grounded legs are secondary
confirmation. Four fresh `--case contact` runs after the change all reported
`crash` on both sides, with terminal step `54` or `55` (step delta `0` or `1`),
episode-time difference `0.032–0.132 s` and landing-error difference
`18.8–19.3 mm`. The KSP touchdown speed was stable at `19.73–19.76 m/s` versus
the simulator's `19.96–19.97 m/s` (`0.20–0.24 m/s` difference); the previous
post-impact `3.0–3.1 m/s` events no longer appeared. The event now records the
first negative clearance and the last positive sample before it.

This removes the observed touchdown-speed instability for the free-fall case,
but it is still a crash test, not a task-grade safe-landing or damage
validation. The free-fall probe intentionally crashes the base craft and
restores the base and pause state afterwards. A later low-speed scripted case
showed grounded legs leading the clearance crossing; contact detection uses
whichever signal leads.

No KSP training or policy evaluation was run.

## 2026-12-01 — KSP Gymnasium wrapper smoke test

`KSPGymEnv` was exercised against the live `Mun landing 1` adapter save. Its
`reset(options={"save_name": ...})` returned a float32 `(14,)` observation with
`mode="named_save"`; a zero action returned a Gymnasium five-tuple with
`reward=0.0`, `reward_defined=false`, and status `flying`. The game was restored
to the Apollo-like base and left paused. This verifies wrapper mechanics, not a
task landing or reward definition.

## 2026-12-01 — Apollo simulator calibration configuration

The final Apollo-like craft now has a checked-in simulator configuration,
[`simulator/configs/apollo.json`](../simulator/configs/apollo.json). It records
`4858.5 kg` wet mass, `3158.5 kg` dry mass including `360 kg` MonoPropellant,
`1700 kg` main propellant, `60 kN` maximum thrust, `345 s` main-engine Isp,
task-frame principal inertia `(3374.0, 3476.9, 2755.3) kg·m²`, `240 s` RCS Isp
and RCS torques `(2673.2, 2118.5, 1381.7) N·m`. The torques are the measured
Apollo angular accelerations times the task-frame inertia; the `1.4 m` RCS
lever arm remains an engineering assumption.

`SimConfig.load_default()`, `LanderEnv()`, `ScriptedController()` and the
`mun-lander` CLI now load this file. A seed-7 scripted demo with the Apollo
configuration landed safely and inside the 5 m target in `36.24 s`, with
`0.739 m` first-touch error and `78.87 kg` total propellant. This is a
source-simulator smoke test, not a KSP landing or policy-transfer result. The
committed simulator acceptance summary remains the earlier pilot-configuration
evidence until the Apollo acceptance run is completed.

## 2026-11-30 — Candidate action-axis calibration

Both candidate bases were unpaused for reversible control probes, then restored
and paused. The same KSP command convention appeared on both craft: positive
`pitch`, `yaw` and `roll` produce task-body +X, +Y and +Z angular acceleration.
This axis/sign mapping is the shared action convention.

RCS pulses used input `0.5` for 10 physics ticks. The clean, base-reloaded
measurements gave:

| Craft | pitch gain | yaw gain | roll gain |
| --- | --- | --- | --- |
| two-stage | 0.061 rad/s² | 0.063 rad/s² | 0.056 rad/s² |
| Apollo-like | 0.792 rad/s² | 0.609 rad/s² | 0.501 rad/s² |

Cross-axis components were below 0.034 rad/s² for Apollo-like and much smaller
for the two-stage craft. The large gain difference is a craft/actuator
calibration issue, not an action-axis convention difference.

Main-engine throttle `0.05` produced `3000.0` N on Apollo-like and `12000.0` N
on the two-stage craft. Both showed a one-physics-tick throttle delay. The API
reports one `60 kN` engine on Apollo-like and four `60 kN` engines plus Isp
`345 s` on the two-stage craft; the measured thrust is linear in the command.

The probe-derived mass flow was `0.889 kg/s` and `3.555 kg/s`. The
thrust/Isp reference values are `0.887 kg/s` and `3.547 kg/s`; the effective
Isp from the measured mass flow is `344.24 s` for both, about 0.22% below the
reported `345 s`. LiquidFuel/Oxidizer mass deltas agree with the measured
vehicle mass change within about 0.2%. Mass flow is therefore a derived
quantity, not a separate direct kRPC property. These are candidate
measurements; the final craft and control configuration still need confirmation.

## 2026-11-30 — KSP interface consistency check

The current Apollo-like base was inspected read-only and left paused. The
adapter now reflects kRPC's left-handed surface frame into the simulator's
right-handed ENU target frame. The live observation returned contact-patch
position `(-0.0472, 0.00265, 85.0129)` m, surface altitude `86.3295` m and a
deployed-leg offset `1.31667` m. Main-engine fuel was `1700.0` kg; the
body-to-target quaternion was `xyzw=(-9.038e-07, -1.935e-06, 0.707106, 0.707108)`
and `Observation.as_vector()` emitted `wxyz=(0.707108, -9.038e-07, -1.935e-06, 0.707106)`.
Body angular velocity, read from the non-rotating frame and reflected into the
task body, was about `(-5.01e-06, -1.05e-07, -2.35e-06)` rad/s. Task tilt was
`0.000245`°.

The 14-wide KSP vector was passed through `mun_lander.state.LanderState` and
compared with `LanderState.observation()`. The maximum absolute component
difference was `1.59e-06` (float32 storage), and both the KSP and simulator tilt
computations returned `0.000244713`°. `ScriptedController` accepted the vector
without an interface error. This verifies observation layout, frame and
quaternion order; it does not validate actuator axes or KSP dynamics.

A runtime reset was attempted from the base with a requested state of
`position=(1.0, 2.0, 100.0)` m, `velocity=(0.5, -0.5, -5.0)` m/s and angular
velocity `(0.01, -0.02, 0.03)` rad/s. The observed state was
`position=(2.211, 0.780, 51.468)` m, `velocity=(0.499, -0.500, -8.894)` m/s and
angular velocity `(0.0078, -0.0197, 0.0266)` rad/s. Debug calls advanced the
state. The observed altitude is outside the declared `80–120 m` envelope, and
the observed vertical speed is outside the declared `[-8, -3] m/s` envelope;
this attempt is therefore not acceptable as an episode start. The limitation
does not justify chasing exact reproduction of the requested `100.0 m` state:
correction should be limited and best-effort, and acceptance should use the
observed state inside the envelope. The base save was restored and the game
left paused. `reset_step_validated` remains `false`.

## 2026-11-30 — Runtime reset envelope probe

Using five seed-33 sampled S3 states per candidate, `KSPEnv.reset(initial_state=...)`
was run once per state. It loaded the candidate base, applied one `Debug` state
and checked the observed state against the declared envelope.

| Candidate | Raw accepted | Raw observed clearance | Fixed precompensation accepted |
| --- | --- | --- | --- |
| two-stage | 0/5 | 31.7–73.1 m | 3/5 |
| Apollo-like | 0/5 | 31.5–72.7 m | 3/5 |

The single-application raw reset was below the `80–120 m` clearance envelope
on every sample. The observed vertical speed was also about `3.9 m/s` more
negative than requested, so several samples failed the `[-8, -3] m/s` range as
well. A diagnostic fixed precompensation of `+50 m` clearance and `+4 m/s`
vertical velocity accepted 3/5 per candidate; the failures were overshoot of
the high-altitude samples and one near-boundary horizontal position. That fixed
offset is not a correction design and does not make runtime reset task-grade.

A follow-up tested whether `Debug.gravity_multiplier = 0.0` had simply not taken
effect before the application. With a `1.0 s` wait, the multiplier was active:
vertical speed changed by only `0.03 m/s` over the next second, compared with
`1.20 m/s` at normal gravity. The same sample still reset to `56.80 m` instead
of the requested `102.81 m`, so the reset bias is not gravity-setter latency.

Calling `Debug.set_position` again after the wait also did not reach the target.
With the target surface coordinate `(104.11, 19.02, 7.93)`, the first call
observed `(72.62, 19.02, 7.93)` and the second `(63.97, 19.02, 7.93)`. Each
call advanced UT by about `2.5 s` while the vessel retained its downward
velocity, consistent with motion during the blocking RPC rather than a lost
teleport. Calling `set_position` while paused blocked and was not a usable
workaround.

Zeroing velocity first was also tested. `Debug.set_velocity((0, 0, 0))` left
the task-frame vertical speed at `-3.58 m/s`; three further zero calls settled
at `-3.55 m/s`, and the vessel still dropped about `4.7 m` per call. Setting
the sampled desired velocity afterward produced `-7.09 m/s`, consistent with
the residual adding to the request. Zero-first ordering alone therefore did
not fix the reset. The game restored `gravity_multiplier = 1.0`, reloaded the
base and left it paused. `reset_step_validated` remains `false`.

## 2026-11-26 — Simulator-to-simulator adaptation

The frozen S3 seed-33 round-22 policy reproduced 36 safe and 27 safe in-target landings on the 100 P1 validation starts, with mean return −36.3491. P1 used four times the nominal inertia. P2 used an inertia multiplier of 0.75/0.07. For each domain the same frozen policy with action noise collected 30 training and 50 separate held-out episodes.

On P1, the unadapted world model missed all four S1 gates. The primary 1,000-update fit passed W4 (50/50 terminal events) and W5 (45/50 terminal-window returns). It missed W1 and W2. The 3,000-update fallback gave 1.018° mean absolute tilt error at 15 steps and 0.217 m/s velocity error near the ground, above the 1° and 0.2 m/s limits. It missed five crashes (45/50 events) and met the return tolerance in 42/50 episodes. Its first 20 held-out episodes passed W1, W2 and W5, while the full 50 passed none. P2 passed none under either recipe. The A1 stop rule ended formal evaluation before online policy adaptation, the frozen-model control, the P2 online stress test or the source-domain safety-margin experiment. [Methods, gate tables and interaction counts](../agent/docs/ADAPTATION.md)

On 2026-11-26, before A2 training, the team retained the original A1 scores and designated A1 as a diagnostic. The P1 primary fit identified all 50 terminal events, including 32/32 crashes. The fallback missed five crashes. The team therefore selected the primary world-model learning rate (0.0001) and source-data fraction (0.5) for A2. G-A2 still requires all three seeds’ checkpoints selected on 20 validation starts to land safely on at least 80 of the 100 full validation starts. The single actor fallback and matched frozen-world-model control remain in the protocol. The P2 online stress test and source safety-margin experiment require a G-A2 pass. [Pre-run decision and evaluation rules](../agent/docs/ADAPTATION.md#2026-11-26-的-a2-运行前决议)

The P1 primary actor recipe reached 72, 91 and 69 safe landings on full validation for seeds 31, 32 and 33. The single actor fallback passed G-A2 at 86, 81 and 83/100. Its locked checkpoints reached 83, 81 and 80/100 on the fixed test. The matched frozen-world-model control scored 81, 83 and 75/100 on validation and 80, 82 and 73/100 on test. The 20-start selector matched the full ranking in two of three fallback runs. Both choices for seed 33 scored 83/100 safe. Each attempt used 150 target training episodes and 120 cheap evaluation episodes per seed. [P1 learning curves, selections and budgets](../agent/docs/ADAPTATION.md#p1-在线适配结果)

The P2 stress run used the passing P1 actor recipe. Each seed used 150 training episodes and scored 0/100 safe at every scheduled validation. The selected checkpoints recorded 75/25, 78/22 and 72/28 crashes/timeouts. The privileged script also scored 0/100, leaving physical feasibility open. [P2 stress results](../agent/docs/ADAPTATION.md#p2-弱姿控压力档)

Source safety-margin experiment C completed 24 nominal S3 rounds with seed 33. Validation selected round 12. All 100 nominal landings were safe and in target. At inertia ×2.5, ×3 and ×4 the selected checkpoint landed safely 97, 89 and 57 times, compared with 94, 76 and 36 for v1. Nominal mean first-touchdown speed fell from 1.35597 to 1.01526 m/s. It exceeded the 1.0 m/s limit, so the team’s predeclared decision rule excludes C from the retraining recipe. The four verification suites completed, with 125 agent tests passed and one skipped. [C decision and comparison](../agent/docs/ADAPTATION.md#c-源域首次触地速度余量)

## 2026-11-26 — Source-domain transfer sensitivity

Using the 100 frozen **validation** starts, CPU revision `86465b4` evaluated 120 controller–condition pairs (12,000 episodes). Nominal online, BC-only and nominal scripted controllers each landed safely in target 100 times. Their mean returns reproduced 93.3988, 92.0332 and 92.1085. All 1,100 repeated episode records matched. Fuel-fraction conversion restored nominal outcome counts for all three, with a maximum absolute mean-return difference of 3.21e-8 (rounded).

At nominal thrust, uniform inertia multipliers of 2, 3 and 6 were the largest tested values with at least 95 safe landings for online (98), BC-only (97) and the script given the perturbed parameters (95), respectively. The next tested multipliers gave 94, 79 and 0 safe landings. The weak-control proxy gave the privileged script 100 crashes. The roll-only 4× inertia request violates the rigid-body triangle inequality. Separate roll-only 3× inertia and quarter roll torque diagnostics each retained 100 safe in-target landings for all four controllers.

At the candidate full-thrust acceleration ratio and nominal inertia, online landed safely in target 100/100 with either zero or one control step of delay. BC-only and the nominal script each timed out on all 100 starts in both cases. At the 25% thrust limit all three landed safely in target on every start, with and without delay. These are simulator results. The [transfer sensitivity report](../agent/docs/TRANSFER_SENSITIVITY.md) records the discrete torque brackets, KSP measurement requests, fuel proposal and preregistered zero-shot comparison.

## 2026-11-26 — Main-engine fuel mass observation

The adapter field `main_engine_fuel` was changed from one resource amount to the
summed mass of `main_engine_fuel_resources` in kg. For the candidate craft the
configured LiquidFuel and Oxidizer were 450 and 550 units, or 5,000 kg combined.
A live read-only `observe()` returned `main_engine_fuel=5000.0` kg, and the
opt-in live reset/step test passed. This is an interface check, not a landing
validation; normalization remains `TBD`.

## 2026-11-25 — Debug-generated low-altitude snapshot

`KSPEnv.create_initial_save` was exercised live from `Mun landing 1`. The
requested state was 140 m above the test target, `(0, 0, -5)` m/s, task body
`+z` up, zero angular velocity and full resources. The vessel started in the
high save with `can_save=True`; after the debug setup the game reported
`can_save=False`, and `SpaceCenter.save` still wrote the named snapshot. The
saved file had SHA-256
`d27f26fa764c7df39d03bb3b4e223d9ad48fbf8ed2b6d22c56fffdb62ddb4d38`.

The debug calls themselves advanced the game by roughly five seconds per
position/velocity call, so the saved state was not identical to the request.
After reload, the adapter observed:

```text
position:            (0.118, 0.000, 92.699) m
velocity:            (-0.015, 0.000, -14.868) m/s
attitude quaternion: (0.000009, -0.000009, -0.707107, 0.707106)
tilt (task +z):      0.00145 deg
fuel:                450.0
```

The task-frame tilt was therefore effectively upright, confirming the fixed
test body mapping. The generated test
save was removed and the game was restored to `Mun landing-100m`. A separate
`reset(save_name="Mun landing-100m")` also succeeded while `can_save=False`,
confirming that the load path does not depend on the save restriction. This is a
synthetic debug snapshot, not a task-grade initial state or landing result. The
three readiness flags remain `false`.

A second snapshot was kept as `Mun landing-debug-10m`. Its saved state was
10.05 m above the target, `(0, 0, -1.31)` m/s, task-frame tilt 0.0014° and
`can_save=False`; the file SHA-256 is
`7ab85fa78f2cf1a246c0439e5b71db4f3aac2cfbb070639da422b48a48d78530`.
With zero throttle, the adapter detected contact after 20 control steps at a
pre-impact speed of 5.153 m/s and tilt 0.0068°, classified it as `crash` and set
`terminated=True`. A simple hover-throttle descent reduced vertical speed to
about 0.45 m/s but was still airborne at 5.4 m after 60 steps, with tilt drifting
to about 8° because no attitude controller was active. The snapshot was restored
and the game left paused; no safe landing or task-level validation is claimed.

## 2026-11-25 — Candidate scene measurement

The existing `两级着陆器` and the equatorial point at latitude 0° and longitude
139.70616° were measured as the candidate craft and site. The initial pass was
read-only: it sent no controls and did not save or load the game. A separate
terrain check moved the craft out of the ray path with kRPC `Debug`, measured
the target, and then restored the candidate save.

The active craft reported 11,460 kg wet mass, 6,060 kg dry mass and 5,400 kg
of resources. Its four active `liquidEngine3.v2` engines consume LiquidFuel and
Oxidizer; their summed vacuum thrust is 240,000 N at Isp 345 s. The remaining
main-engine part and four separation motors were inactive. The available
LiquidFuel/Oxidizer was 450/550 units, or 2,250/2,750 kg; Monopropellant was 40
units (160 kg) and SolidFuel 32 units (240 kg). Principal moments were
18,760.8, 20,964.0 and 18,052.6 kg·m².

A 5 m terrain grid around the target, measured with the craft out of the ray
path, gave a fitted slope of 6.425°, terrain height at the target of -0.076 m
and an RMS residual of 0.054 m. A wider check found the terrain rising to about
100 m within 10 m to the north, so the point is next to a steep rise rather
than on an unqualified flat site. The craft used for the base snapshot reported
80.852 m surface altitude. The configured target altitude is still 0 m, and the
clearance convention was still open at that time.

A coarse 151-point scan along the equator from longitude 139.0° to 140.5° found
the lowest 5 m-grid slope at latitude 0°, longitude 140.5°: 2.623°, with 1.23 m
of 10 m-grid relief. This is a replacement candidate for follow-up, not an
accepted site.

A 110 m target-frame base save (`Mun landing-candidate-100m`) was also created
and verified at the first candidate; the debug calls advanced the state, so the
observed surface altitude was 80.852 m rather than the requested value. It is a
candidate asset, not a task-grade initial state.

## 2026-11-26 — Replacement candidate site check

The project lead selected latitude 0°, longitude 140.5° as the replacement
candidate site. With the craft moved out of the ray path, the fitted slopes
were 2.630° on a 5 m grid, 2.574° on a 10 m grid and 2.229° on a 20 m grid. The
5 m-grid RMS residual was 0.061 m; the 10 m-grid height range was 1.23 m. No
cliff comparable to the first candidate appeared in the sampled grids. The
normative target position is now recorded as `[0.0, 140.5, 0.0]`; the target
frame and clearance reference still need decisions, and repeatable reset
acceptance remains open.

A 110 m target-frame base save (`Mun landing-candidate-140p5-100m`) was created
and verified at the replacement point. The debug calls advanced the state, so
the observed position was 81.22 m above the target datum, the surface altitude
was 81.224 m and the vertical speed was -10.3005 m/s. Fuel was 5000.0 kg, the
save was verified, and its SHA-256 was
`00296a95ca3cb8e7e7b7e0cdc6a10e9aa3b9c7bf6a2d0e30f97889eb23891843`.
This is still a candidate asset, not a task-grade initial state. The project
lead also inspected the replacement point in the running game and found no
rocks, and accepted it as the landing point for integration. This is a visual
site check, not a reset or task validation; the target frame, clearance
reference and the three readiness flags remain open.

The base snapshot had retracted landing legs. A gear-deployed candidate save,
`Mun landing-candidate-140p5-100m-legs`, was created with the four
`landingLeg1-2` legs deployed and `Control.gear=True`. After a fresh load it
reported a surface altitude of 97.617 m, vertical speed -10.863 m/s and fuel
5000.0 kg. Its SHA-256 was
`f000663dce7a7a0cedb625086d0c08b3f58c759875b9a50e544b01adf5f5f866`.
This is a candidate asset, not a task-grade initial state.

## 2026-11-26 — Initial-state bank smoke test

The initial-state sampler was exercised live from
`Mun landing-candidate-140p5-100m-legs` with seed 33 and five states. The
sampler uses the frozen position, velocity, attitude and angular-velocity
ranges; the live wrapper applied each state with kRPC `Debug` and retried at
most four times when the observed clearance or horizontal position missed the
frozen envelope.

All five saved snapshots reloaded with `verified=True`, four deployed landing
legs and `gear=True`. Observed clearance ranged from 89.46 m to 117.33 m, and
position, velocity and tilt were inside the frozen envelope. KSP load resets the
vessel angular velocity to zero, so the requested 0–0.05 rad/s values were not
retained: the observed angular speed was about 1e-4 rad/s. This is accepted as
KSP-specific behavior for now, and the bank does not claim to match the S3
angular-velocity distribution. One entry required one attempt, three required
two and one required three. The generated snapshots are
`Mun landing-bank-140p5-v4-33-00` through `...-04`, and the ignored manifest is
`reports/initial-state-bank-v4.json`.

The generator now corrects position, clearance and all three velocity
components from observed error. If the observed attitude or angular speed is
still outside the envelope it retries with a vertical fallback and zero angular
velocity; the recorded observed state remains the source of truth.

## 2026-11-30 — Dual base assets and runtime initial-state smoke test

The two-stage and Apollo-like landers now have one local base snapshot each:
`Mun landing-candidate-140p5-100m-legs` and
`Mun landing-apollo-candidate-140p5-100m-legs`. Actual saves and craft files
remain outside Git; `configs/ksp_assets.toml` records their hashes and observed
states. The Apollo base was created at the candidate target with four deployed
legs, 1,700 kg of LF+OX fuel and an observed surface altitude of 86.553 m; its
SHA-256 is
`82d5e9305db9005daedc2916e9efa5dd387b56db16fcc2ef15fd3cc9cfb54088`.

A three-state runtime smoke test used no random snapshot persistence. All three
states landed in the 80–120 m envelope (87.83, 86.12 and 101.63 m), with four
deployed legs. A two-state Apollo smoke test also stayed in the envelope
(87.81 and 85.35 m), with four deployed legs and 1,700 kg fuel. The runtime path
applies the state after loading the base, so the sampled angular velocity was
nonzero at the start; the observed vectors are recorded in
`reports/runtime-initial-state-check-v2.json` and
`reports/runtime-apollo-initial-state-check.json`. This verifies the runtime
generation path, not the angular distribution or reset acceptance.

The legacy `--persist-snapshots` mode was also exercised once; it still writes a
named fixed-test snapshot. Persisted snapshots continue to load with effective
angular velocity zero. The three readiness flags remain `false`.

## 2026-11-26 — Reset mechanism benchmark

A five-repeat comparison measured named-save loads against an in-memory kRPC
`Debug` reset on the candidate scene. The base snapshot loads took 5.667 s on
average (range 5.642–5.685 s) and observed surface altitudes 97.155–97.402 m.
The fixed bank snapshot loads took 5.787 s on average and observed altitudes
102.668–102.778 m. Both were highly repeatable across five loads.

One in-memory `Debug` apply took 6.463 s on average. With the 30 m altitude
pre-compensation it landed at 127.967–128.232 m; with no compensation it landed
below the target. The altitude-only correction loop needed four attempts per
state and took 25.926 s per reset, still without correcting horizontal position
or vertical velocity. This benchmark therefore does not support replacing
named saves with the current in-memory path. Named-save loading is faster and
more repeatable for the fixed bank. The in-memory path remains an option for
training resets only if calibration and correction are redesigned and
re-benchmarked.

These are timing and mechanical checks, not task-grade reset acceptance.
`reset_step_validated` remains `false`.

This proves that the generation module runs and survives a load/save cycle. It
does not establish the sampling distribution, bank size, split policy or
task-grade reset acceptance; `initial_state_ready` remains `false`.

Following the measurement, the team decided that `main_engine_fuel` is the
total mass of the configured main-engine propellants in kg. For this craft the
configured LiquidFuel and Oxidizer correspond to 5,000 kg. The adapter now sums
amount × density; a live read-only `observe()` of the loaded candidate returned
`main_engine_fuel=5000.0` kg. The opt-in live reset/step test also passed with
the new field. Normalization and the target clearance convention were still open at that time. This is candidate measurement
evidence, not a frozen task scene; the three readiness flags remain `false`.

## 2026-11-25 — Integrated contact and snapshot check

The fixed-frame, snapshot and contact work was rebased onto the game-time
stepping branch. From `Mun landing-debug-10m` with `can_save=False`, `reset()`
loaded the save and reported 10.0 m altitude, `-1.31` m/s vertical speed and
0.0015° task-frame tilt. A 10 Hz step advanced five physics ticks and 0.1 s of
UT; consecutive `control_session()` steps shared their UT boundary.

With zero throttle, the integrated evaluator detected contact after 21 control
steps. The touchdown event used the preceding airborne tick: 5.312 m/s total
speed, 5.312 m/s vertical speed, 0.0069° tilt and 0.093 m horizontal error.
It classified the attempt as `crash` and set `terminated=True`. A temporary
`create_initial_save` snapshot was also created and verified at 9.77 m with
`can_save=False` and then deleted. These are synthetic debug checks, not a
task-grade landing result; all readiness flags remain `false`.

## 2026-11-25 — KSP adapter control interval and contact mechanics

The adapter now advances one configured control interval per `step()` and keeps
provisional contact/stability state. Offline tests use a fake kRPC transport:
the 10 Hz case advances five 0.02 s ticks, records `dt_s = 0.1`, detects the
first `landed` transition, takes impact metrics from the preceding airborne
sample, completes a stable window, and classifies unsafe contact, liftoff,
timeout and vessel loss. The kRPC-enabled `.venv` root suite ran 63 cases with
two opt-in live checks skipped; an interpreter without kRPC also skips the
thirteen step/snapshot cases. The simulator suite passed 61 with one skip and
the agent suite passed 111 with one skip.

The live kRPC server was started after the offline work. `KSP_LIVE_RESET_STEP=1`
with `configs/ksp_mun_test.toml` passed: `SpaceCenter.load("Mun landing 1")`
returned the `两级着陆器` in Flight, and one zero-action step advanced UT from
`369.87999999995355` to `369.97999999995346` over five physics ticks. The
measured `dt_s` was `0.09999999999990905` s for the configured 0.1 s interval.
The vessel remained `orbiting`, `contact=False`, `status="flying"`,
`surface_altitude_m=12633.5`, `tilt_deg=82.739`, `angular_speed_rad_s=0.0000849`
and `main_engine_fuel=450.0` under the previous resource-unit field (the current field reports kg); no staging was used and `close()` neutralized the
controls. This is live control-interval evidence only. Live touchdown detection
is still pending because the available Mun save is an orbit at about 12.6 km,
not a descent snapshot. The earlier 2026-11-18 live evidence covers the previous
one-tick adapter. The three readiness flags remain `false`.

## 2026-11-25 — Stable S3 training in the nominal 6DOF simulator

From a fresh behavior-cloning warm start, seeds 31, 32 and 33 each completed 24 online iterations. Each had 100/100 safe landings at every scheduled validation and 100/100 safe in-target landings at iteration 24. Validation selected seed 33, iteration 22, by safety, safe in-target rate, raw simulator mean return and then later iteration. The selected policy met all gates on the same test manifest used in the November 24 study.

### Complete training runs

| Seed | Online validations | Minimum safe / in target (per 100) | Last safe / in target | Last landing error (m) | Last return | Best iteration / return | Training time (min) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 13 | 100 / 97 | 100 / 100 | 1.472 | 93.2908 | 16 / 93.3094 | 8.4 |
| 32 | 13 | 100 / 95 | 100 / 100 | 1.304 | 93.2648 | 24 / 93.2648 | 8.6 |
| 33 | 13 | 100 / 100 | 100 / 100 | 1.385 | 93.3745 | 22 / 93.3988 | 8.6 |

The actors and online world models from all three seeds matched the independent shaping probe tensor-for-tensor at each of the 13 online validation points and after behavior cloning. The probe and fresh run also agreed exactly on outcome counts, in-target rates, landing errors and raw mean returns at those points. The one-seed 48-iteration extension used the unshaped reward and is a separate diagnostic.

### Frozen comparison on 100 starts per split

| Split | Controller | Safe | Safe in target | Safe landing error (m) | Total fuel (kg) | Flight time (s) | First impact (m/s) | Raw return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | bc_only | 100 | 100 | 1.739 | 32.008 | 34.557 | 0.514 | 92.0332 |
| validation | online | 100 | 100 | 1.361 | 24.803 | 27.503 | 1.356 | 93.3988 |
| validation | scripted | 100 | 100 | 1.328 | 31.515 | 34.080 | 0.654 | 92.1085 |
| test | bc_only | 100 | 100 | 1.644 | 32.047 | 34.542 | 0.511 | 92.1042 |
| test | online | 100 | 100 | 1.307 | 24.818 | 27.481 | 1.353 | 93.4473 |
| test | scripted | 100 | 100 | 1.283 | 31.553 | 34.066 | 0.657 | 92.1716 |

On validation and test, the online actor matched cloning on safety and improved mean return by 1.3656 and 1.3431, respectively. It passed the 80% safety qualification, the cloning comparisons and the test targets of 95% safety and 90% safe in-target. Simulator scoring uses the original reward for all three controllers.

### Model and policy diagnostics

| Data distribution | Horizon (steps) | Position (m) | Velocity (m/s) | Tilt (deg) | Horizontal position (m) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected policy | 1 | 0.001 | 0.010 | 0.025 | 0.000 |
| Selected policy | 5 | 0.012 | 0.033 | 0.125 | 0.006 |
| Selected policy | 15 | 0.075 | 0.087 | 0.438 | 0.052 |
| Selected policy | 32 | 0.302 | 0.179 | 1.074 | 0.226 |
| Permanent prefill | 1 | 0.002 | 0.010 | 0.047 | 0.001 |
| Permanent prefill | 5 | 0.014 | 0.040 | 0.224 | 0.007 |
| Permanent prefill | 15 | 0.089 | 0.108 | 0.636 | 0.060 |
| Permanent prefill | 32 | 0.343 | 0.214 | 1.375 | 0.252 |

Across 400 paired 32-step windows on the selected actor's fixed validation flights, mean unshaped return was 24.3713 in the simulator and 24.2092 in the world model (mean absolute difference 0.1746). There were 0 safety-rate declines between consecutive evaluations.

### Inputs and reproduction

The [configuration](../agent/configs/s3_nominal.json) removes the actor's terminal value and uses a 5× horizontal-distance cost for imagined rewards. The critic fits shaped λ-returns. The online budget was 720 actor and 960 model updates per seed on Apple M5 CPU, two threads per process. The training implementation is commit `bed9f12`. Run metadata captured the edits on base `ce2994daa1ab` and the training source SHA-256 was `8e72d598604da352ee2866d43fc26fa7936419adb91f60c2a94c73572ba8619e`.

Replay SHA-256 `b26f50ac573ea3f7fa1113cc7137bb4868cf3757caf4e53a7e2fb33ac269021c`, initial world model `cade1219d72c89bf5219690be3ec8a7837a09f4a681a1771a124d66a3fad7cff`, validation starts `2bf7a0898b9ed4f38dd46f996765f675a97fe703f0c9dcc0fee83727d0e51321`, test starts `c12a88bc1047314fb482bbeec67ba5395e608cdd8be444e7f212f23e8a483f35` and selected checkpoint `a4451b97f733712c4d7832572d787ff24b816d214bb9f55fc03cdfc0837eae65`.

Run `agent/scripts/launch_seeds.sh --device cpu --seeds 31,32,33 --jobs-per-device 3 --out-root agent/runs/s3-stable` from the repository root after the data preparation in the [agent instructions](../agent/README.md). Use the three run directories for `report`, `plot` and `policy-risk`. The local outputs are `report/report.md`, `risk/index.json`, `validation-curve.png` and `probe-reproduction.json` under that run root. The implementation passed 96 agent tests and 61 simulator tests, with one skipped in each suite. Offline unittest discovery ran 28 cases with five skips. The critic-slope tool reproduced all 630 paired perturbations from the seed-32 reference, including both the predicted and the measured return differences. The archived recipe and its November 24 acceptance follow below.

## 2026-11-24 — S3 nominal 6DOF simulator landing

The validation-selected seed-32 actor landed safely inside the target on 100/100 fixed validation starts and 100/100 fixed test starts. The corresponding behavior clone and independently run scripted controller also scored 100/100 on both measures on each split. One online update cycle improved the selected actor's average return over cloning on both splits. Continuing the identical training recipe for 24 cycles led to 100/100 timeouts on the validation manifest for every seed.

### Gates and paired controller comparison

| Split | Method | Safe / 100 | Safe in target / 100 | Safe landing error (m) | Fuel (kg) | Flight (s) | First-touch speed (m/s) | Mean return |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| validation | Behavior clone | 100 | 100 | 1.556 | 31.173 | 33.715 | 0.591 | 92.2116 |
| validation | Selected online | 100 | 100 | 1.421 | 30.373 | 32.920 | 0.652 | 92.3602 |
| validation | Scripted | 100 | 100 | 1.328 | 31.515 | 34.080 | 0.654 | 92.1085 |
| test | Behavior clone | 100 | 100 | 1.423 | 31.220 | 33.694 | 0.585 | 92.2949 |
| test | Selected online | 100 | 100 | 1.367 | 30.410 | 32.895 | 0.645 | 92.4312 |
| test | Scripted | 100 | 100 | 1.283 | 31.553 | 34.066 | 0.657 | 92.1716 |

Fuel, time and return average all episodes. Landing error averages safe landings. Touchdown statistics concern the first contact in each episode that touched the surface. The fixed comparisons cover all 100 starts, with zero failed episodes. Each 100/100 safety rate has a Wilson 95% interval of 96.3% to 100%.

| Criterion | Validation | Test |
| --- | --- | --- |
| Safety qualification (≥80%) | 100%, pass | 100%, pass |
| Safe rate at least cloning, mean return strictly above cloning | Same safety, +0.1486 return, pass | Same safety, +0.1363 return, pass |
| Test target (≥95% safe and ≥90% safe in target) | — | 100% safe, 100% in target, pass |

All 100 matched test flights consumed less fuel and finished sooner with the selected policy than with its clone. Average differences were −0.810 kg and −0.799 s. Returns improved in 86/100 test flights and 88/100 validation flights. The scripted controller retained the lowest average landing error on both splits. On test the selected policy's first-touch speed rose from the clone's 0.585 to 0.645 m/s. The selected policy's maximum first-touch speed, tilt and angular speed on test were 0.765 m/s, 1.758° and 0.00372 rad/s, compared with nominal limits of 2.0 m/s, 10° and 0.2 rad/s.

### Training, inputs and provenance

The three seeds were fixed at 31, 32 and 33. Each independently initialized and fit its own actor and critic, sampled cloning minibatches and collected its own trajectories. All started from the same S1 world model and immutable nominal prefill. The prefill contained 124,953 transitions in 400 train episodes, with 300 low-noise scripted, 80 hard-landing and 20 random episodes. It contained 305 safe landings and 95 crashes. All 300 scripted episodes (102,329 transitions) met the cloning filter on behavior and noise alone. An initial training-split-only probe using 53 S1 demonstrations on 24 disjoint train starts found 13/24 safe and 3/24 in target with world-frame inputs and 24/24 on both measures with heading-aligned inputs (seed 31). With the final prefill, independent train probes scored 40/40 on both measures for each of the three seeds. Formal selection used the validation file.

| Artifact | SHA-256 |
| --- | --- |
| Frozen S1 starting model | `cade1219d72c89bf5219690be3ec8a7837a09f4a681a1771a124d66a3fad7cff` |
| Nominal train manifest, collection seed 240 | `7ceed2552768a6efd31e80c2e60da7ba4478cd257b69f813f8b929d663b6edd0` |
| S3 permanent replay | `b26f50ac573ea3f7fa1113cc7137bb4868cf3757caf4e53a7e2fb33ac269021c` |
| Frozen validation, seed 2026 / 100 | `2bf7a0898b9ed4f38dd46f996765f675a97fe703f0c9dcc0fee83727d0e51321` |
| Frozen test, seed 2026 / 100 | `c12a88bc1047314fb482bbeec67ba5395e608cdd8be444e7f212f23e8a483f35` |
| Selected seed-32 cloning-only checkpoint | `60911be1a687d8dc6697369871260866fd9c6acae7db3225ed8c57978cb4ebf5` |
| Selected seed-32 online checkpoint | `67a3ca83692d2f83c231e5750bfad0cbc84c400f078bd2f5585a4ed947ab652b` |

The fits ran on an Apple M5 CPU, two threads per seed, Python 3.14.4, NumPy 2.5.4 and PyTorch 2.15.0. The run metadata recorded base commit `e9c5795cf7013ceba894159352ab9b9b27bcf7a1` with S3 edits. Training-time `train.py` SHA-256 was `8b85449f0f17b5ab88a406ebb8b7b5c354338344ae915fe034336055f173d70e`. The implementation and three-seed launcher are in `0508ba2a6cbe4ba2f966527d237c18bb74ba2dcb`. All three original runs used the [archived nominal configuration](../agent/configs/s3_nominal_legacy.json). The MLP uses heading-aligned observation features and all four learned action channels. Cloning ran 6,000 updates (batch 256). Each of 24 cycles collected 6 full episodes, updated the model 40 times and applied 30 pathwise actor updates (H=64, batch 128, actor LR 0.00001). Training used the existing task reward, nominal initial distribution, contact thresholds and timeout. Each run completed 960 online model updates and 720 actor updates.

### Validation across the fixed 24-cycle budget

| Seed | BC return | Best round | Best safe / in target | Best return | Last return | First online qualification (s) | Full run (s) | Total real training transitions |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 31 | 92.214273 | 1 | 100 / 100 | 92.338163 | -72.820 | 38.11 | 371.55 | 198,420 |
| 32 | 92.211605 | 1 | 100 / 100 | 92.360219 | -67.685 | 39.61 | 381.76 | 202,321 |
| 33 | 92.033199 | 1 | 100 / 100 | 92.129925 | -77.328 | 38.86 | 350.17 | 189,806 |

All three untrained actors scored 0/100. The best online checkpoint was the first validation after cloning for all seeds, even though training ran to completion. Selection ranked safe rate, then mean return, then iteration. The global winner's round 1 beat its round 2 by 0.000524 mean return. Independent recomputation from the 45 archived evaluations (4,500 episode records) reproduced the validation summaries and checkpoint ordering. Reloading the selected and clone checkpoints produced the exact original validation status counts and mean returns. The three final comparison policies each ran on the frozen test file once, after selection.

Safe-in-target counts fell ahead of safety. Columns give the number of safe landings inside the 5 m target on the 100-start validation manifest.

| Seed | Clone | 1 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31 | 100 | 100 | 94 | 68 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 32 | 100 | 100 | 96 | 92 | 81 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 33 | 100 | 100 | 93 | 42 | 14 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Seed-wise median collection rates were 3,208 / 3,179 / 3,211 simulator transitions/s. Corresponding model update rates were 113.48 / 110.97 / 115.97 per second and actor/critic update rates were 7.50 / 7.81 / 7.74 per second. These are within-phase CPU measurements. L40 scheduling and failure propagation were exercised with test subprocesses, and the launcher was also smoke-tested with real CPU training and resume. L40 throughput was not measured.

### World-model risk on visited states and prefill

The selected actor visited 33,000 simulator transitions across the 100 validation episodes. For each eligible observed origin, open-loop physical predictions followed recorded actions. Each cell gives mean position error (m), velocity-vector error (m/s) and tilt error (degrees). The final column reports only the horizontal component of position error on the selected actor's visited states.

| Steps | Selected policy, all origins | Permanent prefill, all origins | Selected policy, true endpoint below 10 m | Visited horizontal error (m) |
| ---: | --- | --- | --- | ---: |
| 1 | 0.001 / 0.005 / 0.010 | 0.002 / 0.010 / 0.040 | 0.001 / 0.007 / 0.005 | 0.000 |
| 5 | 0.008 / 0.019 / 0.049 | 0.012 / 0.038 / 0.183 | 0.007 / 0.017 / 0.024 | 0.004 |
| 15 | 0.041 / 0.049 / 0.183 | 0.079 / 0.101 / 0.519 | 0.035 / 0.040 / 0.122 | 0.029 |
| 32 | 0.157 / 0.095 / 0.601 | 0.299 / 0.191 / 1.188 | 0.119 / 0.073 / 0.436 | 0.121 |

For return comparisons, both branches start from the same observation and history, then independently recompute actions with the frozen actor. Returns are undiscounted over 32 steps and include survival weighting in imagination. Every validation episode contributed four windows for the winner.

| Origin | Windows | Simulator return | Imagined return | Mean absolute gap |
| --- | ---: | ---: | ---: | ---: |
| reset | 100 | -1.40040 | -1.39952 | 0.00802 |
| middle | 100 | -0.61824 | -0.61754 | 0.00297 |
| first_contact | 100 | -0.30822 | -0.28662 | 0.02165 |
| terminal | 100 | 99.86727 | 99.84934 | 0.01914 |
| all | 400 | 24.38510 | 24.38642 | 0.01295 |

### Safety drops and late flight behavior

All three safety declines were from 100 safe episodes to 100 timeouts and persisted to round 24. The six archived checkpoints were rerun on the same 100 starts. Physical errors below are the mean 32-step position (m), speed-vector (m/s) and tilt (degrees) errors on each checkpoint's own visited states. First-touch distributions give median / 95th percentile. A dash means no episode reached the ground.

| Seed / round | Safe / 100 | First contacts / 100 | Impact speed (m/s) | Impact tilt (degrees) | 32-step physical errors |
| --- | ---: | ---: | --- | --- | --- |
| 31 / 16 | 100 | 100 | 0.659 / 0.677 | 1.824 / 1.909 | 0.581 / 0.368 / 2.782 |
| 31 / 18 | 0 | 0 | — | — | 0.674 / 0.422 / 3.757 |
| 32 / 14 | 100 | 100 | 0.609 / 0.685 | 0.556 / 0.912 | 0.444 / 0.281 / 2.118 |
| 32 / 16 | 0 | 100 | 0.673 / 0.674 | 0.880 / 0.881 | 0.433 / 0.266 / 2.134 |
| 33 / 18 | 100 | 100 | 0.881 / 0.900 | 1.313 / 1.501 | 0.549 / 0.340 / 2.783 |
| 33 / 20 | 0 | 0 | — | — | 0.522 / 0.275 / 3.718 |

At the last safe check before the drop, mean first-touch horizontal errors were 32.53 m (seed 31), 15.74 m (32) and 23.16 m (33). Seeds 31 and 33 never touched down at the next evaluated checkpoint. For seed 32, round-16 impacts occurred at 87.39–88.09 s. Even the earliest left less than 3 s to complete the 5 s stability window before the 90 s timeout. Impact speeds stayed below 0.675 m/s. Later seed-32 policies never touched down. The drop coincided with larger position errors for seed 31 and smaller ones for seeds 32 and 33.

At round 24, seed 32 reached zero safe landings and had zero first contacts. Its 32-step position, velocity-vector, tilt and horizontal-position errors were 0.245 m, 0.158 m/s, 1.558° and 0.151 m. There were 300 paired reset, middle and terminal windows, with mean simulator return −17.4701, imagined return −17.4879 and MAE 0.0251. Short-range predictions agreed with both the successful and the failing actor's realized returns. These measures do not establish the accuracy of long-horizon policy gradients or the cause of drift.

### Reproduction, artifacts and checks

The [agent README](../agent/README.md) gives preparation, L40 launch, resume, selection and plotting commands. The [method](../agent/docs/METHOD.md) describes information boundaries and sampling. The Mac runs used the commands below from the repository root.

```sh
mun-agent collect --config agent/configs/s3_prefill.json --seed 240 --device cpu --out agent/data/s3-nominal-prefill
mun-agent prepare-nominal --validation agent/data/s3-validation.json --test agent/data/s3-test.json
# Run with SEED=31, 32 and 33 in separate processes.
mun-agent train-policy --config agent/configs/s3_nominal_legacy.json --seed "$SEED" --device cpu --data agent/data/s3-nominal-prefill --world-model agent/runs/s1-contact-seed31/best.pt --validation agent/data/s3-validation.json --out "agent/runs/s3-nominal-seed$SEED"
```

In `agent/runs/`, `s3-nominal-learning-curve.png` shows validation safety, target rate, return and first-touch speed. `s3-nominal-report/{report.json,report.md}` holds the three-seed results and same-manifest baselines. `s3-nominal-risk/index.json` links both winner/last policy diagnostics and all six drop snapshots. The selected inference and training checkpoint is `s3-nominal-seed32/checkpoints/best.pt`. Data, checkpoints, generated reports and plots are excluded from Git. This milestone used the standalone nominal simulator. Live KSP, physical OOD tests and the transfer research questions are separate experiments.


The four repository checks passed locally with the pinned environment. Compilation succeeded, root unittest ran 28 cases (23 passed, 5 opt-in skips), simulator pytest had 61 passes and one NumPy-specific skip, and agent pytest had 92 passes and one CUDA-only skip. The 14 additional agent cases since S2 cover full-action cloning and heading symmetry, fixed manifests, on-policy prediction diagnostics, checkpoint ranking and interrupted evaluation, the multi-seed launcher and the learning curve. The existing two Gymnasium warnings concern unbounded observation-space limits. The pinned Matplotlib version is included in the agent development extra so CI can run the plotting tests. `pip check` found no broken requirements.

## 2026-11-24 — S2 vertical simulator policy

The frozen post-update actor safely landed on all 100 fixed vertical validation starts, above the 80% gate (Wilson 95% interval 96.30% to 100%). Behavior cloning alone also landed on all 100. The online update reduced fuel and flight time on every paired start, with a higher first-touchdown speed. This is a single training seed in the vertical simulator diagnostic. The nominal 6DOF test manifest and live KSP are outside this measurement.

### Acceptance and selected checkpoints

| Check | Measurement |
| --- | --- |
| End-to-end smoke | Real train-split collection, online eight-step model fitting, actor/critic updates, checkpoint loading, official simulator evaluation and interrupted-run recovery passed |
| Initial untrained policy | 0/100 safe, 100 out of bounds |
| Behavior cloning only | 100/100 safe, mean fuel 29.803 kg, flight time 33.043 s, undiscounted return 95.861 |
| After one online iteration | 100/100 safe, mean fuel 23.917 kg, flight time 27.331 s, undiscounted return 96.564 |
| Failed episode counts | Selected policy and clone each had zero crashes, timeouts, out-of-bounds episodes and fuel aborts. The selected checkpoint's failure-only `status_counts` is `{}` |
| Single-run time limit | First eligible passing evaluation at 71.72 s on Apple M5 CPU, two threads, within the two-hour limit. The configured cutoff was 7,100 s |
| Within-phase update rates | 75.18 world-model updates/s and 5.10 actor updates/s including associated critic fitting |

Epoch-zero cloning and subsequent online validations used separate checkpoints. Reloading each produced exactly the recorded outcomes, fuel, flight times and returns on all 100 starts. Per-episode fuel savings ranged from 5.726 to 6.084 kg (mean 5.886 kg or 19.75%). Flights finished 5.559 to 5.931 s sooner. Mean first-touchdown speed rose from 0.567 to 1.233 m/s. The maximum after the update was 1.247 m/s against the simulator limit of 2.0 m/s. Horizontal error and RCS use are zero by construction in this task.

### Inputs, code and training

All seven configurations below used the same policy initialization seed 31 and frozen S1 world model. The vertical validation manifest projects 100 nominal validation starts (seed 2026) to zero horizontal position, horizontal velocity, tilt and angular rate, preserving altitude, vertical speed, yaw and fuel. Both simulated and imagined actions mask the three RCS channels. Evaluation uses the simulator's `evaluation.evaluate`, default `SimConfig` and a frozen file of initial states. Code rejects train/validation reset-seed overlap. Online collection seeds are `31 * 1,000,000 + iteration` on the train split.

| Input or output | SHA-256 |
| --- | --- |
| S1 starting model | `cade1219d72c89bf5219690be3ec8a7837a09f4a681a1771a124d66a3fad7cff` |
| Pretraining replay, vertical collection seed 230 | `5ebe8dcde9446577dca5085ecd825630e2d8c7e5606d77bf91986c7e3adea221` |
| Vertical prefill manifest | `69e3fc0fc29828764f5b9ec30cc57ea4a3e6e0f6905d6038183c60a5f09c677d` |
| Fixed vertical validation starts | `32d28afbb7e58f782aede7cb509e83111c141ae48d01a5762a3b957e1df39185` |
| Behavior-cloning-only checkpoint | `7773bbc3b2e17a8017a81af09cee01acd40ae297e86333d04c27d5b589d019ec` |
| Selected model, actor and critic | `cca47bd92f82c6c93e771fa2cbd489a6d5f138fec0129a4b85c489167eeea398` |

The machine used Python 3.14.4, PyTorch 2.15.0 and NumPy 2.5.4. G ran on top of `89b8b6922f3547b2d511904eb64e8da58e752c1c` with warm-start changes. Its run-time SHA-256 for `train.py` was `77e1094f88b040554c759677924e7e75fe4ade59e99eb099399cf36fe5b82bc6`. A same-seed rerun from the committed implementation `5d4fce7d66baeb627f1fb3af941d54af9d5c5d77` and the published configuration passed in 71.06 s. All actor, critic and world-model tensors were bitwise identical to the selected run at both the cloning-only and the post-update checkpoints. The rerun outputs are in `agent/runs/s2-reproduce-G31/`.

The permanent replay contained 67,962 transitions across 200 episodes (70 scripted, 120 hard-landing variants, 10 random). It included 87 safe landings, 99 crashes, 4 timeouts and 10 out-of-bounds episodes. G cloned 18,042 actions from 53 scripted episodes with noise standard deviation at most 0.1. Selection used behavior provenance, with no filter on episode outcome. Cloning used 6,000 Adam updates of batch 256, with half the batch sampled from below 10 m. One online cycle then collected six episodes (1,979 real transitions, all safe), fit the world model 40 times and updated the actor 30 times on 128 imagined trajectories per batch. Training used the simulator task reward and the S1 event calibration throughout.

### Validation curves and fallback order

Every validation point uses all 100 frozen starts. A through F had no cloning. Each row reports the last completed training iteration even when the last scheduled validation occurred earlier. Wall times are from the last saved iteration in interrupted runs. B and G completed normally.

| Run on seed 31 | Change from its stated baseline | Completed / last evaluated iteration | Best safe count | Last evaluation statuses | Wall time (s) |
| --- | --- | ---: | ---: | --- | ---: |
| A, preliminary pathwise | Initial H=32, exploration σ=0.10. Stopped to clip the diagnostic-head gradient separately | 15 / 12 | 0 | 100 crash | 89.3 |
| B, corrected pathwise | Corrected clipping, 50% permanent replay, 50% near-ground starts, actor LR 0.0002 | 90 / 90 | 35 | 100 timeout | 1,161.4 |
| C, sampling | B with 85% permanent replay, 75% near-ground starts stratified by contact phase, exploration σ=0.15 | 19 / 16 | 0 | 100 out of bounds | 189.4 |
| D, longer horizon | C with H=64, actor LR 0.0001 and a smooth +100 upper bound on critic output | 23 / 20 | 0 | 100 timeout | 391.6 |
| E, heading invariance | D with actor and critic inputs rotated to a common horizontal heading | 39 / 36 | 0 | 100 timeout | 735.8 |
| F, sampled gradient | E with advantage-weighted Gaussian score-function updates, tanh-input σ=0.30 for throttle | 48 / 48 | 0 | 100 crash | 456.5 |
| G, cloning + pathwise | E with low-noise behavioral warm start, checkpoint selection begins after online updates | 1 / 1 | 100 | 100 safe | 71.7 |

B's curve was 0/100 at iterations 0 through 24, 35/100 at 28 (173,931 real training transitions), 1/100 at 32 (194,533), then 0 at every four-iteration check through 88 and at 90 (507,733). At the selected B checkpoint, the 65 failures were all timeouts and 60 of them never touched down. G's curve was 0/100 untrained at 67,962 transitions, 100/100 after cloning at the *same* count, and 100/100 after online training at 69,941 transitions. Metrics count prefill and online training interactions, excluding validation rollouts and imagined steps.

All C, D, E and F validation points scored zero. C's critic diverged outside the attainable reward range. D bounded optimistic values, while E's FIFO contained 119 timeouts out of 120 at the iteration-35 diagnostic. Its mean terminal-state critic prediction on those timeouts was −661 versus an observed return of −50. F was still at 0/100 at its planned iteration-36 fallback review, and its last 120 collected episodes all crashed (median first touchdown 13.99 m/s). The final F critic predicted +100 at the terminal origin of these trajectories against roughly −100 realized. The real/imagined comparison at B and the outcome diagnostics led to the sampled-gradient comparison and then the warm start. No event recalibration, initial-state curriculum or additional reward shaping was applied.

### Frozen actor, paired 32-step returns

A simulator rollout supplied an observation and its causal history at each window origin. Both branches then ran the selected deterministic actor independently, on their own resulting states. The simulator return is the undiscounted sum of environment rewards. Imagination uses the learned dynamics, the calibrated events and survival-weighted task reward, with no critic bootstrap. Each of the 100 episodes supplied one window for each phase. All 400 origins were evaluated.

| Window | Count | Simulator mean | Imagined mean | Mean imagined − simulator | Mean absolute error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reset | 100 | −0.4150 | −0.3426 | +0.0724 | 0.0724 |
| Mid-episode | 100 | −0.4995 | −0.4604 | +0.0391 | 0.0391 |
| Around first touchdown | 100 | −0.2472 | −0.2295 | +0.0177 | 0.0177 |
| Ending at episode termination | 100 | 99.9375 | 99.8738 | −0.0638 | 0.0638 |
| All windows | 400 | 24.6940 | 24.7103 | +0.0163 | 0.0482 |

B's selected actor also had a small closed-loop difference on its own validation trajectories (340 windows, signed gap −0.0020, MAE 0.0200), despite its 65 timeouts. Broader replay probes reveal larger errors. When following recorded actions on G's six noisy training episodes, the frozen model's 1-step position/speed errors were 0.002 m and 0.017 m/s, rising to 0.866 m and 0.558 m/s after 32 steps. On the full permanent replay, the 32-step errors were 1.284 m and 0.872 m/s. The mean predicted minus observed return over the terminal 32 recorded steps was −0.041 on the six online episodes and +46.117 on the mixed prefill. At the last prefill state before termination, mean critic predictions were +21.57 for safe trajectories and +10.77 for crashes, while realized rewards were approximately +100 and −100. Calibration on failure trajectories and long-horizon value estimation remain limitations.

### Reproduction and local artifacts

The [agent README](../agent/README.md) gives the exact `prepare-vertical`, `train-policy`, `evaluate-policy` and `plot` commands. [The method](../agent/docs/METHOD.md) describes the pathwise gradient, sampled fallback and cloning details. Run B with `agent/configs/diag_vertical_pathwise.json` and G with `agent/configs/diag_vertical.json`, both using `--seed 31 --device cpu`. Run the following command to plot both curves.

```sh
mun-agent plot --run agent/runs/s2-pathwise-B31 --run agent/runs/s2-clone-G31 --out agent/runs/s2-clone-G31/validation-curve.png
```

Within `agent/runs/s2-clone-G31/`, `checkpoints/{untrained,bc-only,best}.pt` stores the three stages, `validation.jsonl` contains their validation points, and `metrics.jsonl` records collection, update rates and losses. `best-eval.json` contains individual simulator episodes and paired return windows. `bc-only-eval.json` contains the independent clone evaluation, `bc-vs-g-paired.json` the matched changes, and `replay-diagnostics.json` the stratified model/critic probes. `policy-change.json` compares both actors on the same 67,962 observed origins. Native mean throttle fell by 0.0844 and changed by more than 0.01 on 77.6% of origins. The validation plot, training arrays and checkpoints are local artifacts excluded from Git.

All four repository checks passed. Syntax compilation succeeded. Root unittest ran 28 tests (23 passed, 5 skipped), simulator pytest recorded 61 passes and one historical NumPy-version-specific skip, and agent pytest recorded 78 passes with one CUDA hardware skip. The S1 agent suite had 57 passing cases. The 22 additional cases cover both gradient estimators, derivatives through survival and terminal value, lambda returns, action projection and history, the fixed-manifest gate, clone selection, paired reports, staged curves and end-to-end recovery. The simulator emitted its two existing Gymnasium observation-bound warnings.

## 2026-11-24 — S1 deterministic simulator world model

The frozen model passed W1, W2, W4 and W5 on the original 50 held-out simulator episodes. W3 and W6 have reporting requirements only. All trajectories use recorded simulator actions. No policy was trained or evaluated in S1.

### Implementation and data

Evaluation used clean implementation `c2f89163e7ec928a1f030d1bf72bfc3fae73aaf8`. Training ran on Apple M5 CPU, Python 3.14.4, torch 2.15.0, with four CPU threads, from `6b8f2b1` with S1 changes in the working tree. For the selected fit, the training-time SHA-256 values of `deterministic.py` and `deterministic_fit.py` were `1fb4563e4a017406556d3d15dde2dd67353514d3768c0d5b3c6692cd8cd7f978` and `e40df046cc1ce4c7116ec0f091ee2766c5a915e1eb95d74ea2a86f56b7212529` respectively. The final checkpoint SHA-256 is `cade1219d72c89bf5219690be3ec8a7837a09f4a681a1771a124d66a3fad7cff`. The RSSM comparison uses `m2r-long-A/step-028000.pt`, SHA-256 `e761885ecebc424e8c16c2877a0cc69f187c83683e6ca6ee17d89f89926261f3`.

Each collection was regenerated with the original behavior mix, reset seeds and a new recorded transition duration. All six existing arrays matched the original replay exactly. Collection metadata matched apart from the replay checksum. Durations are used for reward verification. Neither durations nor event labels are model inputs.

| Split | Seed | Episodes / transitions | Manifest SHA-256 | Replay with durations SHA-256 |
| --- | ---: | ---: | --- | --- |
| train | 170 | 200 / 59,362 | `43afb9b859cdf5ad67d298610b7d9ab437bf3a30fba25cb849c171c745b2ba8d` | `965205a9e3cbb22b80928da12ab7d069cc97f6f2d8be0fb4bae6677d45aa4c25` |
| dev | 180 | 50 / 14,846 | `3ffb03d0258e7a1c6ba4c33cb969e838705bc1bfe5a6f0fad574fb6d59ce5ed1` | `8e5c6a9f523f62e2b7d26b24029a75e424411585675c3d67656466c61b57807c` |
| heldout | 190 | 50 / 14,332 | `ba1921414c2b258add7bfee2a4e8da2a14c6e04951cb344d072fb450323cecdb` | `36636630de6082b54c71d6ba66f37752ee8ccfb7928956ff8df6d1eba910fb99` |

### Development and selection

Three fits used identical splits and initialization seed 31. Every fit evaluated the frozen development scoring rule every 750 optimizer updates. Within each fit, the smallest development score selected its checkpoint. Each subsequent variant was motivated by development diagnostics and initialized independently. The smallest of the three scores selected the sole checkpoint evaluated on the final replay. The specified 30-minute single-fit limit was observed throughout.

| Fit configuration | Updates / selected | Wall time, s | Dev score | Dev first event | Dev final 15 rewards |
| --- | ---: | ---: | ---: | ---: | ---: |
| `s1.json` | 15,000 / 10,500 | 102.76 | 1.6108 | 47/50 | 25/50 |
| `s1-kinematic.json` | 22,500 / 15,750 | 179.41 | 0.8132 | 47/50 | 42/50 |
| `s1-contact.json` | 22,500 / 15,750 | 205.08 | 0.6198 | 48/50 | 46/50 |

The first model left the ground spuriously during 11/19 safe development suffixes, resetting the stability counter. The kinematic support and liftoff variant recovered all 19 safe suffixes. Adding continuous contact and motion margins to the event readout improved final-window return agreement to 46/50 on development. The 195 observed training liftoffs initialized the positive velocity branch. All final model selection used development data only. The 15,750-update checkpoint passed all four gates on the complete development replay before the final run.

### Physical predictions on the final replay

Each cell gives mean endpoint position error (m), speed-vector error (m/s) and absolute tilt error (degrees). All four columns use the same origins and endpoints. The RSSM filters the real prefix up to each origin. The two baselines use the observed origin or a single mean fitted on training frames.

| Horizon | Endpoints | Deterministic | Selected RSSM | Persistence | Training mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14,332 | 0.0017 / 0.0107 / 0.0443 | 3.3846 / 0.4920 / 1.9268 | 0.3693 / 0.0512 / 0.2188 | 30.4170 / 2.5352 / 5.9456 |
| 5 | 14,132 | 0.0139 / 0.0420 / 0.1966 | 4.7127 / 0.5665 / 2.4181 | 1.8413 / 0.2199 / 1.0042 | 29.8505 / 2.5297 / 5.9522 |
| 15 | 13,632 | 0.0893 / 0.1090 / 0.5716 | 7.6654 / 0.7936 / 3.6791 | 5.4716 / 0.5981 / 2.3831 | 28.5021 / 2.5144 / 5.8503 |
| 32 | 12,782 | 0.3204 / 0.1999 / 1.1951 | 11.3042 / 1.2343 / 5.9378 | 11.5178 / 1.1481 / 3.7039 | 26.4681 / 2.4866 / 5.2211 |

| Gate | Final measurement | Criterion | Result |
| --- | --- | --- | --- |
| W1 | All 12 comparisons passed. At 15 steps the errors were 0.0893 m, 0.1090 m/s and 0.5716° | ≤ 50% of persistence at each horizon and ≤ 0.5 m, 0.2 m/s, 1° at 15 steps | Pass |
| W2 | 5,109 endpoints below 10 m, 0.0547 m/s and 0.2884° | ≤ 0.2 m/s and 1° at 15 steps | Pass |
| W3 | 31 contacts in safe episodes, 0.3443 m/s and 0.0239°. 33 in crash episodes, 0.0520 m/s and 0.6956° | One-step errors on air-to-ground transitions, including repeat contacts | Reported |
| W4 | 50/50 first outcomes within one step (16/16 safe, 33/33 crash, 1/1 timeout). Mean terminal probability on 14,282 nonterminal steps was 0.00836% | Overall ≥ 95%, safe and crash each ≥ 90%, mean nonterminal risk ≤ 1% | Pass |
| W5 | 47/50 within 25 reward units. Safe 16/16, crash 30/33, timeout 1/1 | ≥ 85% | Pass |
| W6 | Reward-head MAE 0.0377 over all 14,332 transitions and 6.4926 on the 50 terminal transitions | Diagnostic head only | Reported |

49/50 first predicted events occurred on the exact observed step, one occurred one step early. W5 missed three crashes (zero-based episodes 19, 33, 44), with true versus predicted 15-step returns of −101.24 versus −1.21, −101.47 versus −1.52, and −100.26 versus −68.71. In real windows surviving all 32 transitions, mean predicted survival was 0.99852 across 3,584 origins below 10 m and 0.99992 across 9,148 origins at or above 10 m.

As a separate frozen-model check, each episode supplied its first actual air-to-ground endpoint and the recorded actions over the preceding 1, 5 or 15 control steps. Errors below are velocity-vector error (m/s) and post-transition tilt error (degrees). These are sampled endpoints after the simulator's contact response. Ground contact is inferred from clearance on the observation grid.

| Final outcome | Episodes | 1 step | 5 steps | 15 steps | Exact first contact from 15 steps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Safe landing | 16 | 0.619 / 0.019 | 0.488 / 0.050 | 0.378 / 0.093 | 10/16 |
| Crash | 33 | 0.052 / 0.696 | 0.259 / 1.782 | 0.583 / 3.493 | 27/33 |

Six crash trajectories had yet to contact the ground by the observed first-contact frame in the 15-step prediction. For safe episodes, three predicted contact early and three had yet to touch by that frame. The timeout episode had a contact and is separately recorded in `agent/runs/s1-contact-seed31/first-contact.json`. As W4 supplies a fresh true state at each origin, its 50/50 agreement can coexist with these timing errors in open loop.

True-state reward replay used actual durations, including 49 shortened held-out steps. Absolute nonterminal process error (median / 95th percentile / max) was 0.00000183 / 0.00000552 / 0.00000863. Terminal total error was 0.00000186 / 0.00000481 / 0.00000574. Full split distributions, input hashes, and per-episode W4/W5 records are in the ignored artifacts `agent/runs/s1-replay-parity.json` and `agent/runs/s1-contact-seed31/heldout.json`.

### Reproduction and checks

The [agent README](../agent/README.md) gives the three collection commands, model fitting and the four-way final report. The [method](../agent/docs/METHOD.md) specifies gradient isolation, window masking, calibration, benchmark roles, and the development selection rule. The final report took 3.83 s on CPU. The four repository checks passed. Compilation succeeded, the root unittest suite ran 28 tests (5 skipped), simulator pytest had 61 passes and 1 skip, and agent pytest had 57 passes (44 previously). The simulator skip is the historical NumPy-version-specific manifest check. No changes to the simulator, KSP adapter or shared task configuration were required.

## 2026-11-24 — M2R simulator world-model quality

The selected model fell short of the M2R criteria on 50 final held-out simulator episodes. Only G3 passed. These measurements evaluate model predictions conditioned on recorded actions.

### Simulator collections

Nominal `SimConfig()` generated all starts. Sampling targeted 60% hard-landing and 5% random-action episodes, with counts rounded to whole episodes. The other episodes cycled through scripted action noise at standard deviations 0, 0.05, 0.1 and 0.2. Hard landings capped throttle near the surface and applied a short RCS pulse. The three collections have disjoint reset seeds. Each loading path checked the saved manifest and replay.

| Collection | Seed | Episodes | Transitions | Safe | Crash | Timeout | Safe hard landings | Hard episodes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 170 | 200 | 59362 | 79 | 120 | 1 | 10 | 120 |
| dev | 180 | 50 | 14846 | 19 | 31 | 0 | 2 | 30 |
| heldout | 190 | 50 | 14332 | 16 | 33 | 1 | 0 | 30 |

First-touchdown coverage for hard episodes, with counts in successive left-closed, right-open bins. Speed bins start at 0, 1, 2, 3, 4, 5 and 6 m/s. Tilt bins start at 0, 5, 10, 15 and 20°. The final bin in each series has no upper bound.

| Collection | Speed bin counts | 1.5–2 / 2–2.5 m/s | Tilt bin counts |
| --- | --- | --- | --- |
| train | 0 / 21 / 26 / 15 / 29 / 21 / 8 | 9 / 10 | 28 / 15 / 24 / 26 / 27 |
| dev | 1 / 5 / 6 / 4 / 4 / 6 / 4 | 1 / 3 | 7 / 8 / 6 / 4 / 5 |
| heldout | 0 / 1 / 11 / 5 / 5 / 6 / 2 | 1 / 9 | 5 / 4 / 10 / 3 / 8 |

| Collection | Manifest SHA-256 | Replay SHA-256 |
| --- | --- | --- |
| train | `43afb9b859cdf5ad67d298610b7d9ab437bf3a30fba25cb849c171c745b2ba8d` | `a5a3848297831da0fc285aec45489d10c1aeb1f762d3c291d915bb64b7a479ce` |
| dev | `3ffb03d0258e7a1c6ba4c33cb969e838705bc1bfe5a6f0fad574fb6d59ce5ed1` | `41a313d1c847e5f4564df16d4fac93ce00acba46504c24dd6a99f7bc31cdd79f` |
| heldout | `ba1921414c2b258add7bfee2a4e8da2a14c6e04951cb344d072fb450323cecdb` | `01c5f052fb2050bc4b30a3c2168de488a6fea0d56ab9aa550483899280d7075e` |

### Fits and model selection

The fits used Apple M5 CPU, seed 31, Adam at 0.0003 and 16 sequences of 32 transitions per update. Observations used 20 m, 5 m/s and 0.2 rad/s scales. Each reconstruction loss sums squared errors across 16 features before averaging over samples. Rewards use two-hot interpolation and expectation in original reward units.

| Fit | Source | Seed | Factors × classes | KL dyn / rep | End loss weight | Ground history | Update budget | Updates logged | Fit time (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Short A | `e9ce3da58b5d` (dirty) | 31 | 16×16 | 1.0 / 0.1 | 1.0 | no | 2000 | 2000 | 85.3 |
| Short B (exploratory) | `e9ce3da58b5d` (dirty) | 31 | 32×32 | 0.5 / 0.03 | 40 | yes | 2000 | 2000 | 151.9 |
| Short C | `97df4f5cbc7e` (clean) | 31 | 32×32 | 0.5 / 0.03 | 1.0 | yes | 2000 | 2000 | 144.1 |
| Long A | `eb95aa9d4f88` (clean) | 31 | 16×16 | 1.0 / 0.1 | 1.0 | no | 300000 | 204325 | 7140.0 |
| Long B (exploratory) | `e9ce3da58b5d` (dirty) | 31 | 32×32 | 0.5 / 0.03 | 40 | yes | 180000 | 7947 | 561.0 (last log) |

**Protocol correction.** Short B and the initial long B increased the reward and continuation loss weights on terminal transitions to 40. This change was outside the permitted adjustments in section 4 of the rework brief. The initial long B was stopped, and the weighted B results are retained as exploratory measurements. Formal model selection compared short A with short C. Short C uses B's larger categorical latent, lower KL weights and observation-derived ground-history input at terminal weight 1. All official long-fit candidates use terminal weight 1.

Scoring times for the short fits (1-, 5- and 15-step diagnostics) were Short A train 13.58 s, Short A dev 3.68 s, Short B (exploratory) train 16.77 s, Short B (exploratory) dev 5.09 s, Short C train 16.04 s, Short C dev 4.00 s.

The official long fit `m2r-long-A` used seed 31, a budget of 300,000 updates or 7,140 s, and snapshots every 4,000 updates.

Development gate count ranked checkpoints first, then worst and mean threshold ratios, then the earliest update. The selected checkpoint was `agent/runs/m2r-long-A/step-028000.pt` at update 28,000, from 53 scored candidates. SHA-256 `e761885ecebc424e8c16c2877a0cc69f187c83683e6ca6ee17d89f89926261f3`.

The safe-reward group had zero hits at every official checkpoint, making the worst and mean gate ratios infinite. Five snapshots passed G3 (28k, 36k, 40k, 60k and 68k). All other snapshots passed zero gates. The earliest-update tie-break selected 28k. The final update had development posterior errors of 3.988 m, 0.708 m/s and 2.548° and passed zero gates.

### Gate results

G1 gives posterior position (m), velocity (m/s) and tilt (degrees). G2 lists position and velocity at each horizon. G3 lists near-ground 15-step velocity and tilt. G4 counts passing safe and crash episodes separately. G5 counts episodes whose predicted 15-step reward sum has the true sign and at least half its magnitude. G1 limits are 0.5 m, 0.2 m/s and 1°. G3 limits are 0.5 m/s and 2°. G4 requires at least 80% in each group and G5 requires 70% overall. Relative G2 limits for each collection appear in the next table.

| Fit, collection | Episodes | Passing gates | G1 pos / vel / tilt | G2 pos / vel (5) | G2 pos / vel (15) | G3 vel / tilt | G4 safe / crash hits | G5 hits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Short A, train | 200 | None | 3.23 / 0.75 / 2.89 | 6.18 / 1.21 | 10.16 / 2.06 | 1.03 / 2.35 | 0 of 79 / 6 of 120 | 77 of 200 |
| Short A, dev | 50 | None | 3.42 / 0.78 / 3.17 | 6.37 / 1.25 | 10.53 / 2.13 | 1.05 / 2.55 | 0 of 19 / 1 of 31 | 18 of 50 |
| Short B (exploratory), train | 200 | G4, G5 | 3.79 / 0.63 / 2.81 | 4.53 / 0.94 | 7.72 / 1.64 | 1.04 / 3.03 | 79 of 79 / 119 of 120 | 165 of 200 |
| Short B (exploratory), dev | 50 | G4, G5 | 3.72 / 0.72 / 3.30 | 4.45 / 1.02 | 7.77 / 1.71 | 1.04 / 2.50 | 19 of 19 / 29 of 31 | 37 of 50 |
| Short C, train | 200 | None | 6.26 / 0.73 / 2.81 | 9.48 / 0.87 | 12.85 / 1.16 | 0.73 / 1.97 | 0 of 79 / 21 of 120 | 56 of 200 |
| Short C, dev | 50 | None | 6.49 / 0.78 / 3.01 | 9.59 / 0.95 | 12.79 / 1.24 | 0.73 / 2.13 | 0 of 19 / 2 of 31 | 14 of 50 |
| Selected m2r-long-A, train | 200 | None | 2.81 / 0.39 / 1.41 | 4.52 / 0.49 | 7.21 / 0.71 | 0.505 / 2.100 | 0 of 79 / 38 of 120 | 5 of 200 |
| Selected m2r-long-A, dev | 50 | G3 | 3.09 / 0.46 / 1.99 | 4.79 / 0.56 | 7.57 / 0.80 | 0.47 / 1.88 | 0 of 19 / 11 of 31 | 4 of 50 |
| Selected m2r-long-A, heldout | 50 | G3 | 2.98 / 0.47 / 1.75 | 4.71 / 0.57 | 7.67 / 0.79 | 0.49 / 1.98 | 0 of 16 / 11 of 33 | 2 of 50 |

| Collection | G2 limits, 5 steps (m / m/s) | G2 limits, 15 steps (m / m/s) |
| --- | --- | --- |
| train | 1.823 / 0.214 | 5.429 / 0.583 |
| dev | 1.778 / 0.217 | 5.285 / 0.596 |
| heldout | 1.841 / 0.220 | 5.472 / 0.598 |

### One-step prediction and baselines

| Collection | Predictor | Endpoints | Position (m) | Velocity (m/s) | Tilt (°) | Angular velocity (rad/s) | Fuel (kg) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | Model | 59362 | 3.231 | 0.411 | 1.593 | 0.020 | 6.696 |
| train | Persistence | 59362 | 0.365 | 0.050 | 0.221 | 0.010 | 0.093 |
| train | Train mean | 59362 | 31.708 | 2.584 | 5.748 | 0.054 | 9.089 |
| dev | Model | 14846 | 3.509 | 0.481 | 2.196 | 0.025 | 7.320 |
| dev | Persistence | 14846 | 0.357 | 0.051 | 0.223 | 0.011 | 0.093 |
| dev | Train mean | 14846 | 31.309 | 2.609 | 6.264 | 0.055 | 9.223 |
| heldout | Model | 14332 | 3.385 | 0.492 | 1.927 | 0.025 | 6.781 |
| heldout | Persistence | 14332 | 0.369 | 0.051 | 0.219 | 0.011 | 0.095 |
| heldout | Train mean | 14332 | 30.417 | 2.535 | 5.946 | 0.054 | 9.015 |

Selected-checkpoint CLI wall times were train 25.58 s, dev 10.60 s, heldout 10.36 s.

The independent episode-by-episode calculation covered 19 published gate components in 2.87 s. The maximum absolute discrepancy across the 13 continuous components was 0.000321 in the units of each component. The maximum count discrepancy was 0. The largest absolute differences in terminal posterior reward and final-15 predicted sum were 0.00168 and 9.93e-05.

### Terminal predictions on the independent episodes

At the selected checkpoint, all 16 safe endings received posterior predicted rewards between −0.012 and +0.034. The 33 crash predictions ranged from −98.36 to −2.13. At one step the reward MAE was 0.336 overall versus 0.373 for a zero predictor. On the 50 actual endings it was 70.58 versus 99.01. The one-step continuation medians were 0.900 on terminal and 1.000 on nonterminal steps. At the 0.5 cutoff the model detected 15 of the 50 endings and generated eight false positives among 14,282 nonterminal steps. At 15 steps it detected two endings and generated 37 false positives among 13,582 nonterminal steps.

| Horizon | Endpoints | Position (m) | Velocity (m/s) | Tilt (°) | Angular velocity (rad/s) | Fuel (kg) | Reward MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 14,332 | 3.3846 | 0.4920 | 1.9268 | 0.0249 | 6.7810 | 0.3357 |
| 5 | 14,132 | 4.7127 | 0.5665 | 2.4181 | 0.0338 | 6.0821 | 0.3782 |
| 15 | 13,632 | 7.6654 | 0.7936 | 3.6791 | 0.0521 | 6.3997 | 0.5571 |
| 50 | 11,882 | 14.0183 | 1.6093 | 8.2979 | 0.0763 | 9.4722 | 0.9177 |

The full JSON includes the near-ground subset at each horizon, the per-episode true and predicted rewards, the last-15 returns, continuation quantiles and threshold confusion counts. The 16 held-out safe landings all came from the regular scripted controller. Performance on safe episodes under the hard perturbation remains unmeasured on this split.

### Interpretation and reproduction

The selected model missed the posterior position target on both training and held-out episodes (2.813 and 2.978 m). The held-out loss of accuracy is already present when decoding an observed frame. Open-loop rollout adds further position and velocity error. On training and development only, restarting the posterior from the true observation every 32 steps reduced position error from 2.813 to 2.682 m and from 3.093 to 2.931 m, respectively, on the same endpoints. Matching the training-window length recovered a small part of the gap to 0.5 m.

After 204,325 updates the long fit had exhausted its time budget. Its fixed training-probe reconstruction loss fell from 5.807 to 0.0155 while no development checkpoint passed G1 or G2. The curves, full-history training errors and restart diagnostic support underfitting of the physical representation and dynamics in this configuration. They do not isolate the effect of categorical precision, KL regularization or the decoder. The 32-step training window also covers only 3.2 s of the 5 s safe-landing dwell time. Short C encoded the observed ground history and still missed all safe rewards at 2,000 updates. At that budget, B and C differed only in terminal loss weighting and produced very different terminal predictions. The weighted comparison is exploratory and will require a separate calibration study if adopted.

M2R failed the five-gate acceptance requirement. A controlled comparison within the same CPU or L40 budget could distinguish latent precision and KL regularization effects before extending the same training configuration. The project lead decides whether to change latent form, authorize more compute or revisit event weighting. Policy training awaits that decision.

All fits ran on an Apple M5 CPU with macOS arm64, Python 3.14.4, PyTorch 2.15.0, NumPy 2.5.4 and Gymnasium 1.4.0. The local agent suite passed 44 tests (12 more than M2), the simulator suite passed 61 and skipped one version-specific manifest test, and the offline root suite passed 26 and skipped two opt-in live checks. The simulator emitted its two existing unbounded-observation warnings. Commands from the repository root:

```sh
python -m compileall -q ksp_env scripts tests agent/src agent/scripts
python -m unittest discover -s tests -v
python -m pytest simulator/tests -q
python -m pytest agent/tests -q
```

The [agent README](../agent/README.md) gives the exact collection, fit, checkpoint scoring and plot commands. [Method and selection rules](../agent/docs/METHOD.md) document the model variants. Local artifacts are under `agent/runs/m2r-study/` (`selection.json`, `selected-{train,dev,heldout}.json`, `independent-gate-check.json` and `quality-curve.{svg,png}`). Datasets, checkpoints and generated reports are kept outside version control.

### Error across updates

Development checkpoint scores use all 50 diagnostic episodes. The table records the evaluation series used to plot the local quality curves.

| Fit | Update | Posterior pos (m) | 15-step pos / vel | Near-ground 15-step vel | G4 safe rate | G4 crash rate | G5 rate | Passing gates |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Short A | 0 | 40.43 | 37.79 / 4.72 | 3.11 | 0.000 | 0.000 | 0.000 | None |
| Short A | 1000 | 8.05 | 27.40 / 1.59 | 1.20 | 0.000 | 0.000 | 0.000 | None |
| Short A | 2000 | 3.42 | 10.53 / 2.13 | 1.05 | 0.000 | 0.032 | 0.360 | None |
| Short B (exploratory) | 0 | 40.67 | 39.28 / 7.35 | 5.37 | 0.000 | 0.000 | 0.000 | None |
| Short B (exploratory) | 1000 | 6.31 | 12.13 / 1.26 | 0.84 | 0.158 | 0.903 | 0.420 | None |
| Short B (exploratory) | 2000 | 3.72 | 7.77 / 1.71 | 1.04 | 1.000 | 0.935 | 0.740 | G4, G5 |
| Short C | 0 | 40.67 | 39.28 / 7.35 | 5.37 | 0.000 | 0.000 | 0.000 | None |
| Short C | 1000 | 6.88 | 14.61 / 1.46 | 1.21 | 0.000 | 0.000 | 0.000 | None |
| Short C | 2000 | 6.49 | 12.79 / 1.24 | 0.73 | 0.000 | 0.065 | 0.280 | None |
| Short C | 2000 | 6.49 | 12.79 / 1.24 | 0.73 | 0.000 | 0.065 | 0.280 | None |
| Long A | 0 | 40.43 | 37.79 / 4.72 | 3.11 | 0.000 | 0.000 | 0.000 | None |
| Long A | 4000 | 3.97 | 6.23 / 1.25 | 0.61 | 0.000 | 0.355 | 0.340 | None |
| Long A | 8000 | 3.93 | 8.51 / 1.23 | 1.13 | 0.000 | 0.097 | 0.040 | None |
| Long A | 12000 | 3.95 | 8.59 / 1.02 | 0.73 | 0.000 | 0.516 | 0.440 | None |
| Long A | 16000 | 3.54 | 10.56 / 1.09 | 0.89 | 0.000 | 0.452 | 0.320 | None |
| Long A | 20000 | 3.35 | 9.64 / 0.99 | 0.70 | 0.000 | 0.677 | 0.300 | None |
| Long A | 24000 | 3.23 | 7.51 / 0.93 | 0.42 | 0.000 | 0.323 | 0.080 | None |
| Long A | 28000 | 3.09 | 7.57 / 0.80 | 0.47 | 0.000 | 0.355 | 0.080 | G3 |
| Long A | 32000 | 3.34 | 10.82 / 1.14 | 0.59 | 0.000 | 0.516 | 0.060 | None |
| Long A | 36000 | 2.94 | 8.41 / 0.90 | 0.48 | 0.000 | 0.613 | 0.080 | G3 |
| Long A | 40000 | 2.96 | 8.20 / 0.77 | 0.36 | 0.000 | 0.484 | 0.080 | G3 |
| Long A | 44000 | 3.37 | 7.61 / 0.73 | 0.51 | 0.000 | 0.484 | 0.080 | None |
| Long A | 48000 | 3.92 | 8.55 / 0.89 | 0.68 | 0.000 | 0.581 | 0.060 | None |
| Long A | 52000 | 3.50 | 7.71 / 0.86 | 0.65 | 0.000 | 0.645 | 0.080 | None |
| Long A | 56000 | 3.69 | 8.57 / 0.88 | 0.73 | 0.000 | 0.548 | 0.060 | None |
| Long A | 60000 | 2.74 | 6.43 / 0.75 | 0.49 | 0.000 | 0.613 | 0.060 | G3 |
| Long A | 64000 | 4.13 | 7.47 / 0.76 | 0.59 | 0.000 | 0.355 | 0.060 | None |
| Long A | 68000 | 3.46 | 6.93 / 0.66 | 0.41 | 0.000 | 0.645 | 0.100 | G3 |
| Long A | 72000 | 3.72 | 7.47 / 0.87 | 0.73 | 0.000 | 0.484 | 0.040 | None |
| Long A | 76000 | 3.70 | 8.25 / 0.83 | 0.67 | 0.000 | 0.387 | 0.040 | None |
| Long A | 80000 | 3.08 | 6.70 / 0.75 | 0.56 | 0.000 | 0.548 | 0.040 | None |
| Long A | 84000 | 4.14 | 9.73 / 0.94 | 0.81 | 0.000 | 0.355 | 0.040 | None |
| Long A | 88000 | 2.98 | 6.46 / 0.76 | 0.62 | 0.000 | 0.581 | 0.020 | None |
| Long A | 92000 | 3.46 | 7.20 / 0.76 | 0.68 | 0.000 | 0.516 | 0.100 | None |
| Long A | 96000 | 3.72 | 9.27 / 0.87 | 0.60 | 0.000 | 0.226 | 0.080 | None |
| Long A | 100000 | 3.67 | 8.06 / 0.92 | 0.82 | 0.000 | 0.226 | 0.020 | None |
| Long A | 104000 | 4.14 | 8.33 / 0.97 | 1.01 | 0.000 | 0.484 | 0.060 | None |
| Long A | 108000 | 3.60 | 7.52 / 0.93 | 0.94 | 0.000 | 0.516 | 0.040 | None |
| Long A | 112000 | 3.69 | 8.56 / 0.89 | 0.93 | 0.000 | 0.516 | 0.060 | None |
| Long A | 116000 | 3.98 | 6.33 / 0.78 | 0.77 | 0.000 | 0.258 | 0.060 | None |
| Long A | 120000 | 4.23 | 8.24 / 0.82 | 0.82 | 0.000 | 0.323 | 0.060 | None |
| Long A | 124000 | 3.76 | 8.20 / 0.96 | 0.96 | 0.000 | 0.452 | 0.040 | None |
| Long A | 128000 | 4.57 | 8.97 / 1.03 | 0.98 | 0.000 | 0.484 | 0.040 | None |
| Long A | 132000 | 4.89 | 12.09 / 0.98 | 0.93 | 0.000 | 0.419 | 0.040 | None |
| Long A | 136000 | 3.77 | 8.14 / 0.93 | 0.94 | 0.000 | 0.323 | 0.040 | None |
| Long A | 140000 | 3.46 | 6.84 / 0.82 | 0.78 | 0.000 | 0.355 | 0.060 | None |
| Long A | 144000 | 3.65 | 6.56 / 0.79 | 0.74 | 0.000 | 0.516 | 0.040 | None |
| Long A | 148000 | 4.01 | 7.52 / 0.90 | 0.91 | 0.000 | 0.581 | 0.040 | None |
| Long A | 152000 | 5.08 | 9.16 / 0.97 | 1.00 | 0.000 | 0.290 | 0.020 | None |
| Long A | 156000 | 4.46 | 7.93 / 0.93 | 0.94 | 0.000 | 0.484 | 0.020 | None |
| Long A | 160000 | 4.43 | 7.96 / 0.97 | 1.04 | 0.000 | 0.387 | 0.080 | None |
| Long A | 164000 | 3.95 | 8.05 / 1.04 | 1.02 | 0.000 | 0.387 | 0.080 | None |
| Long A | 168000 | 3.94 | 7.03 / 0.92 | 0.94 | 0.000 | 0.323 | 0.040 | None |
| Long A | 172000 | 3.95 | 8.08 / 0.95 | 0.90 | 0.000 | 0.516 | 0.100 | None |
| Long A | 176000 | 4.12 | 6.78 / 0.93 | 1.01 | 0.000 | 0.323 | 0.020 | None |
| Long A | 180000 | 3.76 | 7.12 / 0.84 | 0.79 | 0.000 | 0.323 | 0.040 | None |
| Long A | 184000 | 3.86 | 8.56 / 0.89 | 0.85 | 0.000 | 0.355 | 0.020 | None |
| Long A | 188000 | 5.12 | 9.11 / 1.14 | 1.25 | 0.000 | 0.258 | 0.060 | None |
| Long A | 192000 | 4.71 | 8.71 / 1.10 | 1.22 | 0.000 | 0.161 | 0.020 | None |
| Long A | 196000 | 4.35 | 7.28 / 0.91 | 0.99 | 0.000 | 0.387 | 0.020 | None |
| Long A | 200000 | 3.89 | 7.13 / 0.91 | 0.93 | 0.000 | 0.323 | 0.080 | None |
| Long A | 204000 | 4.42 | 8.81 / 0.99 | 1.06 | 0.000 | 0.290 | 0.040 | None |
| Long A | 204325 | 3.99 | 8.10 / 0.95 | 1.04 | 0.000 | 0.290 | 0.080 | None |
| Long B (exploratory) | 0 | 40.67 | 39.28 / 7.35 | 5.37 | 0.000 | 0.000 | 0.000 | None |
| Long B (exploratory) | 4000 | 4.88 | 6.61 / 0.89 | 0.69 | 1.000 | 0.871 | 0.600 | G4 |

## 2026-11-24 — M1 replay and M2 pipeline checks

Apple M5 CPU, macOS arm64, Python 3.14.4, PyTorch 2.15.0, NumPy 2.5.4 and Gymnasium 1.4.0. These runs cover offline model fitting and simulator-only prediction. Landing-policy evaluation starts in a later milestone.

### M1 collection and replay

M1 source `4e4cf4e`. Both collections used nominal `SimConfig()` and `agent/configs/debug.json`. Each used seven scripted episodes (native action noise standard deviations 0, 0.05, 0.1 and 0.2) and one uniform-random episode. Both come from the simulator train split, using disjoint reset seeds. The real trajectory arrays (observations, applied actions, rewards and both end flags) matched the stored NPZ arrays element for element when collected again. The fixed validation and test sets were reserved for later policy assessment.

| Collection | Root seed | Episodes | Transitions | Manifest SHA-256 | Collection wall time |
| --- | ---: | ---: | ---: | --- | ---: |
| Training | 17 | 8 | 2633 | `890a1e09e8f0bf619feec949c8a3c3b614aadd3285d9902ad76b707e84eb1abd` | 1.62 s |
| Held out | 18 | 8 | 2673 | `7a665e436f46ecb240b69446fe47c6e3a2d5b6dd06b11d752de19759908492e1` | 1.23 s |

### M2 pipeline passed; model quality fell short (see M2R)

M2 source `f40f6de`, clean at the start of both runs. Each preset was fitted once on the same eight training episodes using seed 31. The loss was evaluated before and after fitting using identical real transitions from the training replay, with the posterior set to its mode. The probe depends on batch size and sequence length, so each loss pair is interpreted within its own preset.

| Preset | Updates | Probe transitions (terminal) | Loss before | Loss after | Fit command wall time | Report command wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| debug | 120 | 128 (0) | 7.5179 | 1.6097 | 2.74 s | 1.25 s |
| base | 1000 | 866 (3) | 8.2536 | 2.4501 | 73.28 s | 2.03 s |

Each origin incorporates observations up to that frame. The RSSM then predicts using only recorded future actions. Every eligible origin in the held-out collection contributes. Vector errors are mean Euclidean distances at the endpoint. Tilt, fuel and reward use mean absolute errors. Terminal labels combine termination and truncation at the endpoint. Counts are given for both rates because each horizon has only eight actual endings.

| Preset | Horizon | Endpoints | Position (m) | Velocity (m/s) | Tilt (deg) | Angular velocity (rad/s) | Fuel (kg) | Reward | Terminal recall (TP/actual) | False positives (FP/actual negatives) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| debug | 1 | 2673 | 31.278 | 3.022 | 12.269 | 0.0677 | 58.540 | 0.3173 | 0/8 | 0/2665 |
| debug | 5 | 2641 | 30.357 | 2.943 | 7.897 | 0.0690 | 18.221 | 0.3205 | 0/8 | 0/2633 |
| debug | 15 | 2561 | 29.105 | 2.905 | 7.897 | 0.0647 | 14.873 | 0.3296 | 0/8 | 0/2553 |
| debug | 50 | 2281 | 24.279 | 2.793 | 6.601 | 0.0635 | 17.537 | 0.3663 | 0/8 | 0/2273 |
| base | 1 | 2673 | 23.166 | 2.412 | 8.557 | 0.0954 | 23.064 | 0.3309 | 0/8 | 0/2665 |
| base | 5 | 2641 | 24.609 | 2.459 | 8.840 | 0.0936 | 24.270 | 0.3374 | 0/8 | 0/2633 |
| base | 15 | 2561 | 25.503 | 2.524 | 9.112 | 0.0875 | 27.482 | 0.3503 | 0/8 | 0/2553 |
| base | 50 | 2281 | 23.972 | 2.500 | 7.845 | 0.0926 | 31.108 | 0.3947 | 0/8 | 0/2273 |

Both presets missed all eight real endings at every horizon and produced zero false positives. Position error at one step exceeded 23 m in both runs. The loss decreased on the training probes, while the held-out trajectories show substantial physical prediction error.

The debug CPU smoke took 6.84 s across the two collection commands, fitting and the report, including separate interpreter startups. Longer horizons exclude origins too near the episode end. Aggregate errors at different horizons therefore use different sets of origins.

From the repository root with the editable simulator and agent installed:

```sh
mun-agent collect --config agent/configs/debug.json --seed 17 --device cpu --out agent/data/m1-train
mun-agent collect --config agent/configs/debug.json --seed 18 --device cpu --out agent/data/m2-heldout
for preset in debug base; do
  mun-agent train --config "agent/configs/${preset}.json" --seed 31 --device cpu \
    --data agent/data/m1-train --out "agent/runs/m2-${preset}"
  mun-agent wm-report --config "agent/configs/${preset}.json" --device cpu \
    --data agent/data/m2-heldout --checkpoint "agent/runs/m2-${preset}/world_model.pt" \
    --out "agent/runs/m2-${preset}/wm-report.json"
done
```

Offline syntax and regression checks passed. The initial M2 acceptance criteria covered pipeline operation and loss reduction. The M2R entry assesses model quality. At M1, `python -m pytest agent/tests -q` passed 21 cases (20 added). At M2, it passed 32 (11 additional). For each milestone, `python3 -m compileall -q ksp_env scripts tests` succeeded, `python3 -m unittest discover -s tests -v` passed 26 and skipped two opt-in live checks, and `python -m pytest simulator/tests -q` passed 61 and skipped the NumPy 2.4.6 manifest reproduction test. The simulator tests emitted the two existing unbounded-observation warnings.

## 2026-11-24 — M0 agent packaging and CPU checks

Tested the M0 source at `5133edf` (base `e6a67b9`) on an Apple M5, macOS arm64.
Each Python version used a fresh virtual environment and the release pins for
PyTorch 2.15.0, NumPy 2.5.4, Gymnasium 1.4.0 and pytest 9.2.0.
The following commands ran from the repository root. Times are elapsed seconds.

| Command | Python 3.12.14 | Python 3.14.4 |
| --- | --- | --- |
| `python -m pip install -c requirements/runtime.txt -e ./simulator -e './agent[dev]'` | Installed, 29.19 s | Installed, 30.11 s |
| `python -m pip check` | Passed, 0.23 s | Passed, 0.26 s |
| `python -m pytest agent/tests -q` | 1 passed, 20.37 s | 1 passed, 13.24 s |

On Python 3.14.4, `python3 -m compileall -q ksp_env scripts tests` succeeded
(0.08 s). In an environment with the kRPC client installed,
`python3 -m unittest discover -s tests -v` passed 26 tests and skipped both
opt-in live tests (0.18 s). In the clean agent environment,
`python -m pytest simulator/tests -q -rs` passed 61 and skipped one (4.83 s).
The manifest reproduction test requires NumPy 2.4.6. Gymnasium emitted two
warnings about unbounded observations.

These checks cover simulator-side installation, a CPU tensor operation and
offline regressions. Training configuration, seed and evaluation manifest hash
are inapplicable to M0. No training or live KSP run was performed.

## 2026-11-19: standalone 6DOF simulator source-domain acceptance

The `simulator/` module was re-run with the pinned `simulator/requirements-tested.txt` stack (Python 3.14.4, NumPy 2.4.6, Gymnasium 1.4.0). Per-check detail is in [`simulator/docs/VALIDATION.md`](../simulator/docs/VALIDATION.md); the machine-readable record is [`simulator/docs/validation-summary.json`](../simulator/docs/validation-summary.json).

- 62 simulator tests and the 8 existing offline tests pass.
- 100/100 scripted landings are safe on the agreed 5 s window; mean first-touchdown error is 1.283 m; the Wilson 95% safe-landing interval is 96.30%-100%.
- Zero-action and random-action baselines crash 10/10; 9 one-axis physical conditions (mass, inertia, thrust, gravity at 0.8/1.0/1.2) over 10 generalization starts all land safely inside 5 m.
- The summary was rebuilt as schema 2 and now records dependency versions plus source and start-manifest hashes; `python examples/build_validation_summary.py --check` verifies them. Manifest hashes in the earlier summary were not reproducible from the committed code and were regenerated.
- This is source-domain engineering evidence with a scripted controller. It does not validate KSP reset/step, real craft parameters, shared safety thresholds, cross-environment alignment, transfer, training or RQ1-RQ3. All `TBD` values and readiness flags in `configs/mun_landing.toml` are unchanged.

## 2026-11-18: Windows/WSL2 live transport and adapter skeleton

The current host is Windows 11 Pro with WSL2. KSP 1.12.5 (build 03190) runs on
Windows from the Steam installation; Python 3.14.4 runs in WSL2. kRPC 0.7.0
server and ModuleManager 4.2.3 were installed into the game's `GameData` and
verified against the official ZIP SHA-256 `cd4f062e...8bf028`.

- WSL2 mirrored networking reached Windows `127.0.0.1`; no port proxy was used.
- `scripts/doctor.py` passed: RPC/stream ports, kRPC 0.7.0 handshake, required
  services, Flight scene, 17 celestial bodies, 5 Hz UT stream and advancing
  simulation time.
- `scripts/telemetry.py` recorded 50 rows over 10 s with finite numeric fields
  and advancing UT while the vessel was on the Kerbin launchpad.
- `scripts/doctor.py --control-test` passed with
  `lights False -> True -> False`; the original state was restored.
- The adapter skeleton in `ksp_env/` connects and reads diagnostic telemetry.
  `configs/ksp_adapter_test.toml` was added for live adapter mechanics on the
  Kerbin launchpad. Its `observe()` path was verified with a target-relative
  Kerbin frame. A live mechanical reset and one zero-action step also passed:
  `SpaceCenter.load("persistent")` advanced `game_state_loads`, the Flight
  scene was reacquired, and the step advanced UT by one 0.02 s physics tick
  with `terminated=False`, `truncated=False` and `episode_evaluated=False`.
  These are adapter mechanics only, not task validation. Live reset and step
  used `KSP_LIVE_RESET_STEP=1` and remain opt-in.
- kRPC's `SpaceCenter.load` takes the save file name inside the current save
  folder (for example `persistent` or `Mun landing 1`), not the folder name.
- The new `configs/ksp_mun_test.toml` profile was exercised against
  `Mun landing 1`. `reset()` returned the `两级着陆器` in Flight with UT 367.78
  and `game_state_loads=15`; one zero-action step advanced UT by 0.02 s with
  `terminated=False`, `truncated=False` and `episode_evaluated=False`. This is
  adapter mechanics on a Mun orbit test target, not a landing.
- `scripts/probe_controls.py` was first run with `--execute --stage-once` on the
  pre-stage save. The saved state had current stage 3 and no active engine; one
  stage activation changed stage `3 -> 2` and active engines `0 -> 4`. A 0.05
  throttle pulse produced a peak of 12,000 N thrust and consumed 0.3545 kg of
  propellant; thrust returned to zero after the one-tick throttle lag.
- After `Mun landing 1.sfs` was overwritten with the stage-2 state, a second
  probe ran without staging. RCS pitch/yaw/roll pulses produced peak angular
  speeds of 0.006873/0.006753/0.006312 rad/s and residual rates around
  0.00027 rad/s after the counter-pulse. Monopropellant consumption was
  0.02013/0.02013/0.01699 units per axis, total 0.05725 units.
- Throttle was zeroed and control toggles were restored after both probes;
  staging is not reversible, so the live session remains at stage 2 with four
  active engines. This control-response run is mechanical evidence only; no
  Mun landing or task-level threshold was validated.
- After the probe, `Mun landing 1.sfs` was overwritten from the live game with
  current stage 2 and four active `liquidEngine3.v2` engines. A fresh
  `reset()` on that save returned stage 2, active engines `4 / 9`, throttle 0
  and 450 LiquidFuel. The test profile target was updated to the new saved
  sub-satellite longitude `139.70616`. This makes the save usable for
  reset/step mechanics, but it is still a test state, not a frozen task.
- Task observation, reset and step remain blocked by unresolved `TBD`
  target/frame/fuel/RCS decisions in the normative config; no landing was
  validated.
- kRPC 0.7 streams only send when a value changes. A constant mass on the
  launchpad updates once, so stream age is not a liveness signal.
- Offline `compileall` and unit tests passed, including the fake-transport step
  sequencing tests when the kRPC client is installed; the opt-in live smoke
  test passed separately with KSP running. The live test is gated by
  `KSP_LIVE=1` and is not part of CI.

These results establish the Windows/WSL2 transport and diagnostic layer only.
The Mun descent scenario, deterministic reset/step, landing criteria and all
learning experiments remain unimplemented.

## 2026-11-17: final proposal review

Reviewed the nine-slide `KSP_World_Model_Proposal_final.pptx` and recorded its qualitative decisions in [`task-spec.md`](task-spec.md), [`experiment-protocol.md`](experiment-protocol.md), [`proposal.md`](proposal.md) and `configs/mun_landing.toml`.

- The task is fixed as a nominal Mun powered descent with a fixed lander, fixed nominal gravity and a flat site; initial position, velocity and attitude are randomized.
- The observation is numeric telemetry, and the action is RCS pitch/yaw/roll plus main-engine throttle.
- Safety uses a 5 s stability window; crashes, timeouts and fuel-exhaustion aborts count as failures.
- The controlled comparison is the 2x2 pretraining/imagination design, with an 80% validation learning-curve threshold and at least three seeds.
- No code, KSP run, training run or experiment was performed. Numeric thresholds, initial-state distributions, target radius, budgets, OOD ranges and model architecture remain open.
- Offline Python syntax compilation and all 8 unit tests pass, including the new task-config invariants.
- The deck's images are context, not experimental results. The binary is kept in the gitignored `downloads/proposals/` directory; its SHA-256 is recorded in `proposal-source.json`.

## 2026-11-09: repository and scientific environment

Local machine: Apple M5, arm64, 16 GiB memory, Python 3.14.4. All dependencies were installed in this repository's `.venv`; the earlier standalone KSP control environment was preserved.

- `pip check`: no broken requirements.
- Imports: kRPC 0.7.0, protobuf 7.36.2, NumPy 2.5.4, SciPy 1.18.1, Gymnasium 1.4.0, PyTorch 2.15.0 and Matplotlib 3.11.2 passed.
- NumPy/SciPy linear solve: residual approximately `1.78e-15`.
- Gymnasium sampling: finite samples within the declared spaces.
- PyTorch CPU forward/backward: finite outputs, loss and gradients.
- MPS: available, simple tensor calculation returned the expected `17.0`. Full-model MPS training, numerical equivalence and throughput have not been tested.
- Local kRPC metadata: 0.7.0, KSP supported range 1.12.5–1.12.5.
- Offline readiness tests: 5 passed. These cover Python support, optional CPU-only/no-game execution, missing paths, plugin metadata/version and command-line defaults.
- Python syntax compilation passed for scripts/tests.

The environment check did not start KSP or connect to the live server. It does not certify a functioning Mun landing scenario. Raw local output is in ignored `reports/`; `validation-2026-11-09.json` is the shareable machine-check result without local absolute paths.

GitHub Actions runs only syntax and offline diagnostic-rule tests for Python 3.12 and 3.14. It does not install the scientific stack, launch KSP, evaluate a policy or certify Linux/CUDA training compatibility. Python 3.12 is within the declared dependency support range, but the complete scientific environment was tested locally only on 3.14.4.

## 2026-11-06: historical game control acceptance

The earlier local setup was tested with KSP 1.12.5.3190, kRPC server/client 0.7.0 and protobuf 7.36.2. In a sandbox test save:

- RPC and stream ports were bound to loopback `127.0.0.1:50000/50001`.
- SpaceCenter queries returned 17 celestial bodies and increasing universal time.
- Python placed a stock-derived Kerbal X on the Kerbin launchpad.
- The Flight check toggled lights `False → True → False`, reading back every state.
- Ten seconds of telemetry yielded 50 complete rows with finite numeric fields and advancing simulator time.

No ignition, lunar descent, automatic landing, training or long-duration stability test was performed. This historical result was not rerun on 2026-11-09; it is preserved as transport-level evidence. The original game, craft, saves and raw machine-specific reports remain outside Git.
