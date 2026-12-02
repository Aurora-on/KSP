# Mun landing task contract

Current values and readiness flags live in [`configs/mun_landing.toml`](../configs/mun_landing.toml). Decisions and evidence are kept in the [decision log](nominal-task-decisions.md) and [validation record](validation.md); current status is in [status.md](status.md).

The team adopted the qualitative Mun task on 2026-11-17 and froze its nominal initial-state distribution, timing, observation fields and safety limits on 2026-11-25. The current target value is in [`configs/mun_landing.toml`](../configs/mun_landing.toml); craft calibration and KSP landing acceptance are still being completed. [Decision record](nominal-task-decisions.md)

The KSP adapter and the fast pretraining simulator MUST expose the same observation, action, timing and episode semantics. `configs/mun_landing.toml` mirrors the machine-readable subset of this contract; when the two disagree, this document and the config MUST be reconciled before an experiment is run.

## 1. Nominal scenario

- Target body: Mun.
- Target site: flat surface. The current target coordinate is in the config. The task frame is right-handed ENU (`x=east, y=north, z=up`) and clearance is measured to the contact patch; the Apollo-like named descent save is recorded in the task config and asset manifest.
- Lander: one fixed nominal craft, selected as the Apollo-like lander on 2026-12-01. Simulator mass, inertia, engine and RCS values are recorded in `simulator/configs/apollo.json`; KSP craft identity/contact calibration remains open. Part damage is recorded as an observed integrity check, not a numeric threshold.
- Gravity: fixed nominal Mun gravity. OOD gravity is an evaluation condition, not the nominal task.
- Initialization: randomize initial position, velocity and attitude for every training and evaluation method. Use the S3 distribution for target-relative position, velocity, attitude and body angular velocity. Its support and sampling law are recorded in the [decision table](nominal-task-decisions.md).
- Sample initial clearance uniformly from 80 to 120 m, hold commands at 10 Hz of game time, and end the episode at 90 s. The target point, contact-patch clearance convention and Apollo-like named descent save are recorded.

The nominal task is fixed, but the agent must still see randomized initial states. "Fixed craft" does not mean fixed initial state.

## 2. Observation contract

The policy consumes numeric telemetry, not images:

| Field | Meaning | Status |
| --- | --- | --- |
| Position | Position relative to the target, in the right-handed ENU frame; z is contact-patch clearance | Frame recorded; gear offset calibration pending |
| Velocity | Velocity relative to the target/rotating body, in the same right-handed ENU frame | Frame recorded |
| Attitude | Unit body-to-target quaternion; vector form is scalar-first `wxyz` | Body reflection recorded; final craft mapping pending |
| Angular velocity | Body angular velocity in rad/s | Non-rotating rate rotated into task body |
| Main-engine fuel | Remaining main-engine propellant mass, summed over the configured main-engine resources | kg; normalization TBD |

All values use SI units unless degrees are explicitly named. Frame transformations MUST be explicit and shared by both environments. Mass and inertia are diagnostic telemetry, excluded from policy and world-model input.

Implementation note: the adapter reads the configured `main_engine_fuel_resources`, converts each resource amount to mass with its kRPC density, and reports the total in kg. The selected Apollo-like craft uses LiquidFuel and Oxidizer; normalization remains **TBD**. kRPC returns attitude quaternions as `(x, y, z, w)` and angular velocity in rad/s. `Observation` stores that scalar-last order internally; `Observation.as_vector()` emits the simulator's scalar-first `(w, x, y, z)` layout at the shared 14-wide vector boundary. The adapter reads the inertial angular rate, rotates it into the KSP body frame and then applies the body mapping; it does not use `Vessel.angular_velocity` in the vessel frame, which is zero. The target frame, body reflection and contact-patch convention are recorded; the final craft mapping and normalization remain pending.

Do not hide an autopilot or attitude controller inside the environment. If one is used, it changes the task dynamics and MUST be documented as part of the action interface.

## 3. Action contract

- RCS pitch, yaw and roll commands.
- Main-engine throttle in `[0, 1]`.
The candidate-craft probes measured the same axis convention on both the two-stage and Apollo-like landers: positive `rcs_pitch` produces task-body +X angular acceleration, `rcs_yaw` produces +Y and `rcs_roll` produces +Z. The Apollo-like craft is now the final task craft; the two-stage row is retained as calibration history. This axis/sign mapping is the shared action convention; the gains below are craft-specific. The nominal control interval is 0.1 s of game time.

| Craft | pitch gain | yaw gain | roll gain |
| --- | --- | --- | --- |
| two-stage | 0.061 rad/s² | 0.063 rad/s² | 0.056 rad/s² |
| Apollo-like | 0.792 rad/s² | 0.609 rad/s² | 0.501 rad/s² |

Gains and throttle delay remain actuator-calibration data, not part of the 4-wide action interface.
- The action is held for one fixed control interval. Wall-clock timing is not a substitute for simulation-time stepping.
- An inner-loop autopilot is disabled by default; any exception MUST be recorded in the experiment configuration.

## 4. Reset and step semantics

- Reset loads a named save/snapshot and checks `game_state_loads`. `SpaceCenter.can_save` describes saving, not loading; it must not block a load.
- KSP reset is best-effort: loading or applying a `Debug` state can advance universal time and physics, so the requested and observed states can differ. The observed state is authoritative and is the episode start.
- Acceptance requires the expected Flight scene and a usable vessel; once the final craft is frozen, it also requires the expected craft identity. The observed state must be inside the declared initial-state envelope. Exact reproduction of the requested state is not required. Record requested-versus-observed residuals and reset timing. The save name and craft identity are recorded; the asset hash is in the local manifest and the numeric acceptance margin remains **TBD**.
- Stepping uses kRPC 0.7 `hold_tick`, `next_tick` and `release_tick`. For consecutive task transitions, read the first observation and issue actions inside a control session. The adapter holds the physics tick across policy decisions and releases it on session exit. Standalone steps release their own hold. [Adapter API](ksp-env.md#stepping-by-game-time)
- Record the actual universal-time delta for every step and compare it with the intended action interval.
- Do not wait for streams while holding a tick. Use measured timing to detect hold timeouts.
- Return Gymnasium-style `terminated` for task outcomes and `truncated` for time limits. Connection, reset and tick failures are infrastructure errors, not successful or failed landings.

Implementation note: the core adapter uses Gymnasium-compatible `terminated`/`truncated` semantics but does not depend on the `gymnasium` package. A thin `gym.Env` wrapper is implemented as `ksp_env.KSPGymEnv`: it exposes the raw 14-wide observation, the simulator action order `[throttle, rcs_x, rcs_y, rcs_z]`, and Gymnasium's five-tuple API. KSP has no frozen task reward yet, so the wrapper returns `reward=0.0` by default and sets `info["reward_defined"]=false`; an explicit `reward_fn` can supply a reward for an experiment. The KSP adapter's current contact detector uses the unclamped contact-patch clearance crossing first, records the last airborne sample as pre-impact, and uses `Vessel.situation` and grounded legs as confirmation. KSP/kRPC use a left-handed coordinate system; the adapter reflects the surface frame to right-handed ENU and reflects the KSP body frame to the task body frame. The configured body reflection is `KSP +X -> task +X`, `+Y -> task +Z`, `+Z -> task +Y`; it remains a craft-specific mapping before final calibration. KSP part damage is recorded as an observed integrity flag; no numeric damage threshold is defined.

For randomized KSP episodes, the adapter supports `reset(initial_state=...)`: it loads the named base save, applies the sampled target-frame state with kRPC `Debug`, and returns the observed state as the episode start. Correction is limited and best-effort, not an exact state-set operation. If the observed state remains outside the declared initial-state envelope after the allowed attempts, the reset is an infrastructure failure and is not used as an episode start.

KSP `SpaceCenter.load` currently zeroes vessel angular velocity. The runtime path sets angular velocity after the load, but the observed value remains authoritative. This is a known KSP-specific reset deviation, not a change to the frozen S3 distribution; exact reproduction of the requested angular velocity is not required.

## 5. Safety, precision and failure

A safe landing requires all of the following:

- Touchdown speed, tilt and angular velocity within limits, evaluated on the first pre-impact sample.
- Stable observation for 5 s after touchdown.
- The vessel survives and the relevant parts remain intact.

The limits are 2.0 m/s for total touchdown speed, 10° for tilt, 0.2 rad/s for the angular-speed norm and 5.0 m for the target radius. The shared angular-speed threshold is stored in degrees/s. The first contact uses the last airborne sample as its pre-impact state. Post-contact collision, suspension and angular transients are not training targets and do not reclassify that first touchdown; later recontacts are recorded, while the 5 s stability window still requires continuous contact.

Part survival is a presence check, not a separate numeric damage threshold: any observed part/leg loss or broken leg after reset makes the landing unsafe. The simulator does not model part damage; if KSP observes damage on a touchdown that satisfies the motion limits, it is recorded as a model discrepancy and investigated rather than tuned with a new threshold.

Metric definitions:

- **Safe-landing rate:** safe landings divided by all attempts.
- **Precision rate:** attempts within the target radius divided by all attempts. The denominator includes unsafe attempts.
- **Landing error:** distance from the target in the surface tangent plane; summary statistics use safe landings only.
- **Propellant consumed:** total consumed propellant mass; report main-engine and RCS breakdowns on safe landings.

Crashes, timeouts and fuel-exhaustion aborts count as task failures. Connection loss, reset failure and tick timeouts are logged separately as infrastructure errors and handled consistently across methods.

The main engine consumes fuel and changes mass normally. RCS reserves are treated as ample, with negligible depletion dynamics; this assumption MUST be recorded and checked if RCS usage becomes material.

## 6. Data and budget accounting

Record at least:

- KSP training transitions and KSP evaluation transitions separately.
- Simulator steps and simulation seconds.
- Reset count and wall-clock time.
- Policy updates, model updates and GPU hours.
- Dataset hash, split, policy version and code revision.

Imagined transitions are never counted as KSP data. RQ2 variants use the same recorded KSP dataset with identical splits.

## 7. Unresolved numerical parameters

The following MUST remain marked `TBD` until a decision is recorded:

- Lander model and its mass/inertia/engine/RCS parameters.
- Reset construction, numeric acceptance margin and achievable readback residuals.
- Final craft-specific body mapping, actuator axes/scaling and physical calibration.
- Touchdown-detection tolerance and the mapping from KSP contact signals to an uninterrupted stable interval.
- KSP interaction budget and per-group simulator budget.
- OOD perturbation ranges.
- Observation normalization and action scaling.


`initial_state_ready`, `success_thresholds_ready` and `reset_step_validated` stay `false` until the corresponding acceptance checks pass.
