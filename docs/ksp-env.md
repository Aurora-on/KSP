# KSP environment adapter

The Apollo profile specifies the descent save, the right-handed ENU frame,
contact-patch clearance and normalized control inputs. The controlled episode
runs at 10 Hz of game time. The scripted controller passed two runs on 20 runtime starts and two runs
on five fixed regression snapshots. The remaining acceptance conditions are recorded in [validation.md](validation.md)
and [status.md](status.md).

The adapter lives in `ksp_env/`; [`scripts/`](../scripts) keeps operational
diagnostics (`doctor.py`, `telemetry.py`, `check_environment.py`). The package
does not import from `scripts/`.

## Layout

```text
ksp_env/
├── __init__.py       # public exports
├── contracts.py      # Observation, Action, StepResult, errors, config
├── env.py            # KSPEnv: connect / reset / step / close
├── episode.py        # contact samples and episode state machine
├── frames.py         # KSP/task frame reflections
├── geometry.py       # vectors and quaternions
├── initial_states.py # frozen KSP initial-state sampler and envelope
├── reward.py         # optional per-step reward and component costs
├── gym_bridge.py     # vector actions and control-session lifecycle
├── gym_env.py        # lazy KSPGymEnv Gymnasium wrapper
├── recorder.py       # complete replay, raw telemetry and failure log
└── ood.py            # scoped single-axis perturbations
```

The package has no mandatory NumPy, Gymnasium or PyTorch import; `KSPGymEnv`
loads its Gymnasium/NumPy dependencies only when accessed. kRPC is imported
lazily inside `connect()` and `apply_action()` so offline tests and CI do not
need the game. Remote teammates keep kRPC on loopback and use the SSH tunnel in
[remote-access.md](remote-access.md); no adapter connection setting changes.

## kRPC reuse map

The adapter must reuse kRPC instead of reimplementing its transport or math.

| Need | kRPC API |
| --- | --- |
| Connection, version, services | `krpc.connect`, `KRPC.get_status`, `KRPC.get_services` |
| Scene and pause | `KRPC.game_scene`, `KRPC.paused` |
| Named-save reset | `SpaceCenter.save/load/can_save`, `KRPC.game_state_loads` |
| Target-relative frame | `CelestialBody.surface_reference_frame(lat, lon, alt)` |
| Position and velocity | `Vessel.position(frame)`, `Vessel.velocity(frame)` |
| Attitude | `Vessel.rotation(frame)` → `(x, y, z, w)` quaternion |
| Angular velocity | `Vessel.angular_velocity(frame)` → rad/s |
| Altitude, surface speed, vertical speed | `Vessel.flight(frame)` |
| Manual frame transforms | `SpaceCenter.transform_position/velocity/rotation/direction` |
| Main-engine fuel | `Vessel.resources`, `Resource.density`, `Engine.propellants` |
| RCS and throttle | `Vessel.control`, `Control.pitch/yaw/roll/throttle` |
| Physics-tick stepping | `KRPC.hold_tick/next_tick/release_tick` |
| Debug snapshot setup | `Debug.set_position/set_velocity/set_direction/set_angular_velocity/fill_all_resources` |
| Landing state | `Vessel.situation` (`landed`, `splashed`, …), `Flight.surface_altitude` |
| Leg contact | `Leg.is_grounded` and `Leg.state` (kRPC 0.7.0; no `ContactPosition`/`Load`) |
| Scenario/OOD helpers | `Debug.gravity_multiplier`, `Debug.set_*`, `Engine.thrust_limit` |

`AutoPilot` is deliberately not used: it would hide an inner-loop controller
inside the environment and change the task dynamics.

## Adapter test profiles

Two non-task profiles exercise the live adapter:

- `configs/ksp_adapter_test.toml`: Kerbin launchpad save file `persistent`,
  target at the launchpad.
- `configs/ksp_mun_test.toml`: Mun orbit save file `Mun landing 1`, target at
  the candidate equatorial point recorded in the config.

Both are explicitly marked `status = "adapter_test_only"` and keep the
readiness flags owned by the task config. Do not report results from these
profiles as Mun task results.

The nominal task profile now points at the Apollo-like base
`Mun landing-apollo-candidate-140p5-100m-legs` with
`[action].rcs_semantics = "normalized_input"`. Its reset policy uses runtime
`Debug` states for the training distribution and a fixed snapshot bank for
repeatable evaluation. Five saved states from the seed-33 runtime sequence form a regression bank. Formal evaluation requires a separate held-out bank. A task-profile
reset plus one zero-action `0.1 s` step was exercised live with five physics
ticks. This is still a mechanical check, not a task landing. The Mun test target is the accepted candidate equatorial landing point for KSP integration; the target coordinate is in the normative config.

The adapter reads kRPC's native surface frame (`x=up, y=north, z=east`) and
reflects it to the simulator's right-handed ENU target frame
(`x=east, y=north, z=up`). It also reflects the KSP vessel body frame to the
task body frame: `KSP +X -> task +X`, `+Y -> task +Z`, `+Z -> task +Y`.
The position z is contact-patch clearance; the adapter subtracts the lowest
deployed-leg point from `Flight.surface_altitude` and still records that offset
as calibration telemetry. Reversible pulses on the Apollo craft verified the action-axis signs. The measured gains are specific to that craft.

```python
env = KSPEnv.from_config("configs/ksp_mun_test.toml")
```

The profile save names are machine-local and are passed to kRPC's
`SpaceCenter.load`, which expects the save file name inside the current save
folder (for example `persistent` or `Mun landing 1`), not the folder name.
Replace them or move them to a local manifest when using the profiles on another
machine. Live `observe()`, `reset()` and a 10 Hz zero-action step have been
verified on the Mun orbit profile; the earlier launchpad profile used a
single-tick step. The control interval and provisional contact state have also
been exercised live on the synthetic `Mun landing-debug-10m` snapshot; that is
not an accepted descent initial state. These are mechanical checks only, not
task validation.

## Control response probe

`scripts/probe_controls.py` exercises the main engine and RCS without changing
the task contract. It is read-only by default; `--execute` sends short pulses.

```sh
.venv/bin/python scripts/probe_controls.py \
  --config configs/ksp_mun_test.toml --execute \
  --stage-once --output reports/control-response.json
```

- `--stage-once` activates at most **one** stage, and only when no engine is
  active. It never loops through stages, because a second activation could fire
  separation motors or decouplers. Staging cannot be undone.
- The engine probe applies a short throttle pulse (default 5 ticks at 0.05) and
  records thrust, mass and propellant deltas. Engine thrust can persist for one
  tick after the throttle command; the script waits for it to settle.
- Each RCS axis gets a short pulse and an equal counter-pulse (default 10 ticks
  at 0.5). Peak and residual angular speed are recorded, along with the RCS
  propellant delta for that axis. Monopropellant consumption is reported
  explicitly and aggregated across axes.
- Throttle is zeroed and RCS/SAS/reaction-wheel/input-mode toggles are restored
  from the pre-probe snapshot. The **stage is not restored**; re-save a new
  initial state if the active engine configuration should become the episode
  start.

The script writes `reports/control-response.json` when `--output` is given.

The 2026-11-30 probe measured the same axis convention on both candidates:
`pitch -> task +X`, `yaw -> task +Y` and `roll -> task +Z`. The normalized
gains were about `0.79/0.61/0.50` rad/s² (Apollo-like) and
`0.061/0.063/0.056` rad/s² (two-stage). Main-engine throttle `0.05` produced
`3000 N` and `12000 N` respectively, with a one-physics-tick application delay.
The script writes a compact `summary` with the detected task axis, gain,
mass flow and throttle delay. These values are candidate measurements; the
final craft and control configuration still need confirmation.

## Simulator/KSP parity probe

`scripts/probe_parity.py` compares the source simulator with the live adapter
from the same observed start state. It is read-only by default;
`--execute` loads the named base save, advances one zero-action warm-up tick,
runs matched RCS and main-engine cases, and then reloads the base and pauses.

```sh
.venv/bin/python scripts/probe_parity.py --execute \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --output reports/apollo-parity.json
```

The script overrides the adapter-test profile's `task` to `powered_descent`
so each case uses the simulator's `0.1 s` control interval; it does not edit
the repository configuration. Each case records the final 14-wide error, a
per-tick KSP/simulator trace, the dominant angular-response ratio, the first
nonzero response tick, and the engine fuel/vertical-velocity ratios. A
`0.5 s` RCS rollout is included because a single `0.1 s` KSP step is dominated
by control startup and tick quantization.

This is an adapter parity measurement, not a task landing result. It starts
both sides from the observed KSP state and does not attempt exact KSP reset
reproduction. The latest measurements and variability are recorded in
[`validation.md`](validation.md).

`--case contact` runs a separate free-fall contact check from the base save:
both KSP and `LanderEnv` use zero throttle until each reports a terminal
contact outcome, then the probe compares terminal status, step, elapsed time,
landing error and touchdown speed. This intentionally crashes the base craft;
the base is reloaded and paused afterwards. It exercises contact semantics,
not a safe landing.

The raw 0.02 s free-fall trace shows that `Vessel.situation` and
`Leg.is_grounded` are post-physics KSP signals: they can remain airborne through
the first clearance crossing and switch after the collision has reversed the
velocity. kRPC 0.7.0 passes those KSP values through directly, so the lag is not
a transport cache. The 14-wide observation still clamps contact-patch clearance
to zero, but the episode detector retains the unclamped
`Flight.surface_altitude - contact_offset` value. Contact is triggered by
whichever leads: the first non-positive clearance sample, a landed/splashed
situation, or a grounded leg. A low-speed scripted landing showed the
grounded-leg signal leading the clearance crossing by `0.96 s`; the last
airborne sample remains the pre-impact state.

## Task-profile episode probe

`scripts/probe_task_episode.py` runs the frozen task profile end to end without
simulator physics. It records reset metadata, every 10 Hz step's measured UT
delta, wall time and tick count, clearance, fuel, status and terminal flags.
`--record-ticks` retains raw per-tick telemetry; `--replay-dir` writes a local
agent-compatible `replay.npz` plus JSONL trace. Replays are marked
`source=ksp`, `split=adapter_calibration`, `reward_defined=false` and are not
training data. `--execute` is required; `--policy zero` is the mechanical
baseline and `--policy scripted` uses the simulator's external
`ScriptedController` as a test policy, not an autopilot inside the environment.
`scripts/analyze_contact.py` summarizes contact offset, grounding/landed lag,
rebound and recontact from a report with tick samples.

```sh
.venv/bin/python scripts/probe_task_episode.py --execute   --policy zero --output reports/task-episode-zero.json
.venv/bin/python scripts/probe_task_episode.py --execute   --policy scripted --output reports/task-episode-scripted.json
  # Fixed low-altitude fixture:
  .venv/bin/python scripts/probe_task_episode.py --execute   --base-save "Mun landing-apollo-low-20m-probe"   --restore-save "Mun landing-apollo-candidate-140p5-100m-legs"   --policy scripted --record-ticks   --replay-dir reports/ksp-replay-low   --output reports/task-episode-low-snapshot.json
```

The script reloads the Apollo base and leaves the game paused after each run.
It is an adapter mechanics test, not a safe-landing or training result. The
latest timing and outcomes are in [`validation.md`](validation.md).

## Candidate-scene measurement

`scripts/measure_candidate.py` is a read-only measurement pass for a candidate
craft and landing point. It reads the active vessel's mass, dry mass, inertia,
resources, engines and RCS parts, then casts a small vertical-ray grid around
the configured target to estimate local terrain height, slope and surface
normal. It does not send controls, save, load or modify
`configs/mun_landing.toml`.

```sh
.venv/bin/python scripts/measure_candidate.py \
  --config configs/ksp_mun_test.toml \
  --output reports/candidate-scene.json
```

The default terrain grid has a 5 m step, matching the frozen 5 m target radius.
The ray start is lowered below the craft but kept above the target datum, so a
nearby lander cannot be mistaken for terrain. A ray that still hits a vessel
part is recorded but excluded from the plane fit. The JSON also warns when
the configured target altitude differs from the measured terrain height and
when the configured main-engine fuel resources do not cover the active engine
propellants.

## Initial-state bank

The frozen distribution sampler lives in `ksp_env/initial_states.py`. It
samples position, velocity, thrust-axis direction, roll and body angular
velocity from the ranges in `configs/mun_landing.toml`; it does not touch KSP.

`scripts/generate_initial_state_bank.py` by default applies sampled states to a
base snapshot at runtime and does **not** persist random snapshots. It applies
the complete state with kRPC `Debug`, records requested versus observed state,
and uses limited retry correction for position, velocity and attitude/angular
fallback. Correction is best-effort and does not guarantee exact reproduction.
`--persist-snapshots` retains the old behavior of saving each state as a named
KSP snapshot for a fixed-test bank.

The two local base assets are identified in `configs/ksp_assets.toml`:

- Apollo-like lander (final task craft): `Mun landing-apollo-candidate-140p5-100m-legs`
- original two-stage lander (calibration history): `Mun landing-candidate-140p5-100m-legs`

Actual `.sfs` and `.craft` files are not committed. Keep them locally or in an
external backup; the manifest records names and hashes.

KSP currently resets the vessel's angular velocity to zero when a save is
loaded. Persisted snapshots therefore have effective angular velocity zero.
The runtime path loads the base first and sets angular velocity after the load;
the observed value is recorded and is still being validated against the S3
distribution. Do not claim persisted snapshots match that distribution.

### Reset fidelity

KSP reset is best-effort, not an exact state injection. Applying `Debug`
position and velocity can advance universal time and physics; in the
2026-11-30 runtime-reset measurement, a requested `100 m` state was observed at
about `51.47 m`. `SpaceCenter.load` also zeroes angular velocity, and the
runtime path sets it after loading. Named snapshot loads are more repeatable
than a raw `Debug` apply, but they are not bit-exact either.

The observed state is always the episode start. Acceptance checks the expected
Flight scene and whether the observed state lies inside the declared
initial-state envelope; it does not require `observed == requested`. Record the
residuals and reset time. A state that remains outside the envelope after the
allowed best-effort attempts is a reset failure, not a task outcome. Use the
persisted fixed bank when a comparison needs stable starts, and record the
observed start actually used. The Apollo vessel name, source craft and save
hashes, and loaded part-name fingerprint are recorded in the
[asset manifest](../configs/ksp_assets.toml) for checking restored craft.

`KSPEnv.reset(initial_state=...)` returns the check in
`ResetInfo.initial_state_check` (per-field checks, observed tilt, angular speed
and requested-versus-observed residuals) and records the request in
`ResetInfo.requested_initial_state`. It raises `ResetError` if the observed
state is outside the envelope. The core reset performs one `Debug` application
and one check; callers that retry must cap their own retry budget.
At the first held decision the bridge checks the observed state again and
records its residuals in `info["initial_state_check"]`. For named saves with a
declared envelope the bridge records the result even for diagnostic starts.
Set `require_initial_envelope=True` on either wrapper to reject out-of-range
named starts before the first command. `ut_s` is the initial readback time;
`reset_ut_s` is the held time aligned with the first recorded observation.
Adapter-test profiles with fixed ranges do not define an envelope, so the check
is skipped there.

```sh
# Runtime generation: no random snapshot persistence
.venv/bin/python scripts/generate_initial_state_bank.py \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --count 5 --seed 33 \
  --output reports/runtime-initial-state-check.json

# Fixed-test bank: persist named snapshots
.venv/bin/python scripts/generate_initial_state_bank.py \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --save-dir "/path/to/saves/Munar landing" \
  --persist-snapshots --count 5 --seed 33 \
  --output reports/initial-state-bank.json
```

Generated snapshots and JSON manifests stay outside Git. Use
`--prefix` to choose a separate fixed bank and `--altitude-offset-m` /
`--vertical-velocity-offset-m-s` to tune the Debug compensation. These offsets
are calibration aids, not a guarantee that a requested state is reproduced.

## Reset mechanism benchmark

`scripts/benchmark_reset.py` compares named-save loads with an in-memory
`Debug` reset. It records wall-clock time and observed state for repeated base
loads, a fixed bank load, a single in-memory apply and an altitude-corrected
apply. It restores the base snapshot and pauses at the end.

```sh
.venv/bin/python scripts/benchmark_reset.py \
  --base-save "Mun landing-apollo-candidate-140p5-100m-legs" \
  --bank-save "Mun landing-bank-140p5-v4-33-00" \
  --count 5 --output reports/reset-benchmark.json
```

This is a measurement harness, not a task reset implementation. The observed
state is always the source of truth; do not treat a requested `Debug` state as
the episode start. Exact reproduction is not a supported acceptance criterion.

## Public API

```python
from ksp_env import InitialState, KSPEnv, Action, KSPGymEnv

env = KSPEnv.from_config()          # does not connect
env.connect()
try:
    state = env.read_diagnostic_state()   # raw, non-task telemetry
    # observation = env.observe()         # requires a complete observation profile
    # vector = observation.as_vector()    # 14-wide wxyz simulator layout
    # result = env.step(Action(...))      # requires target/frame and safety config
    # observation, info = env.reset(save_name="...")
    # observation, info = env.reset(
    #     save_name="base-save", initial_state=initial_state
    # )

    gym_env = KSPGymEnv(env)            # thin Gymnasium view
    observation, info = gym_env.reset(
        options={"save_name": "base-save", "initial_state": state}
    )
    observation, reward, terminated, truncated, info = gym_env.step(
        [0.2, 0.0, 0.0, 0.0]            # [throttle, rcs_x, rcs_y, rcs_z]
    )
finally:
    env.close()
```

`KSPGymEnv` uses the same held decision frames, raw observations, action mapping
and terminal outcomes as `KSPVectorEnv`. Enabling the adapter's task reward
returns the measured per-step reward and its components. With the reward
disabled, Gym returns `0.0` with `info["reward_defined"]=False`. A supplied
`reward_fn(StepResult)` overrides the reward for that Gym instance.

`Observation.as_vector()` is the shared 14-wide boundary: position, velocity,
body-to-target quaternion in `wxyz` order, body angular velocity in rad/s and
main-engine fuel in kg. The underlying `Observation.attitude_quaternion` remains
in kRPC's `xyzw` order; the conversion is a component reorder, not a frame or
sign change.

`reset(initial_state=InitialState(...))` loads the named base save and applies
the sampled position, velocity, attitude and angular velocity through kRPC
`Debug`. `ResetInfo.mode` reports `"named_save"` or
`"runtime_initial_state"`. The observed state is the episode start; Debug calls
can advance game time, so the requested state is not automatically the observed
state. Runtime resets also return `requested_initial_state` and
`initial_state_check`; the latter records the per-field envelope checks and
residuals. Correction is best-effort and does not require exact reproduction;
task-grade acceptance checks the observed state against the declared
initial-state envelope and remains open. The initial-state bank script and
reset benchmark still record the correction experiments.

`read_diagnostic_state()` is a live connection check. It reads body-frame
position/velocity, attitude, angular velocity, mass/inertia, resources and
engines. It is **not** the task observation.

`observe()` builds the `Observation` defined in `docs/task-spec.md`. It refuses
to run until all of the following are defined:

- `[observation].frame = "target_surface"`
- `[scenario].target_position` (latitude, longitude, altitude)
- `[observation].main_engine_fuel_resources` (non-empty list; summed mass in kg)
- `[observation].target_frame = "east_north_up"`
- `[observation].clearance_reference = "contact_patch"`
- `[observation].body_to_task_reflection` (3x3 KSP body -> task body reflection)

### Stepping by game time

With `task = "powered_descent"`, `step(action)` applies the command once and
advances physics ticks until elapsed universal time (UT) reaches
`1 / scenario.control_hz`. The nominal task requests 0.1 s. At 0.02 s per
tick this takes five ticks. If the target falls between tick boundaries, the
step ends on the first boundary that reaches it. Use the measured UT
difference as the transition duration.

For a single-tick probe, call `step_tick(action)`. The two bundled
`adapter_test_only` profiles also retain single-tick behavior through
`step(action)`. Both entry points require a configured target frame, configured
main-engine fuel resources and `[action].rcs_semantics = "normalized_input"`.
They apply the action through `Vessel.control` with `input_mode = override`,
SAS and reaction wheels disabled.

Each successful hold supplies timing data in `StepResult.info`.

| Field | Meaning |
| --- | --- |
| `ut_start_s`, `ut_end_s`, `ut_delta_s` | Start and end game time in seconds and their measured difference. |
| `physics_ticks`, `control_interval_s` | Count of completed `next_tick()` calls and the requested task interval in seconds. Single-tick probes have `control_interval_s=None`. |
| `tick_samples` | A sample at the start and after each observed tick, including in single-tick probes. Each carries `ut_s`, vessel `situation`, `part_count`, the counts `leg_count`, `grounded_legs`, `broken_legs`, `position_m`, `surface_altitude_m`, `velocity_m_s`, `attitude_quaternion`, `angular_velocity_rad_s`, `speed_m_s` and `angular_speed_rad_s`. Position and velocity use the right-handed ENU target frame. Attitude and angular velocity are expressed in the task body frame after the surface/body reflections. |

The episode detector uses `surface_altitude_m - contact_clearance_offset_m`
from the raw samples; `position_m[2]` in the 14-wide observation remains
clamped at zero and must not be used as the contact-crossing signal.

Leg contact, leg damage and changes in part count provide raw evidence for
calibrating touchdown and integrity checks. Altitude, velocity and attitude
samples preserve the motion at each physics tick so the evaluator
can recover the pre-impact speed and orientation even when touchdown occurs
inside a control interval. The action hold ends at the first physical terminal tick or the scheduled control boundary. On a timing or vessel failure during the hold,
`InfrastructureError.tick_samples` retains the samples already verified at a
single UT. UT must stay fixed while a tick is held and advance on each
`next_tick()`. A long UT increment during that call can reflect a long physics
tick, missed ticks or warp. The adapter checks its wall-clock deadline between
RPCs. A blocked socket read in the kRPC 0.7 client can outlast that deadline.

For consecutive policy decisions, enter a control session on the configured
and connected task environment after reset. Read the first observation inside
the session.
The physics tick stays held between decisions so the next action starts at the
previous action's end UT.

```python
with env.control_session():
    observation, decision_ut, contact = env.observe_episode_start()
    for _ in range(number_of_decisions):
        action = policy(observation)  # returns an Action in the adapter's order
        result = env.step(action)
        observation = result.observation
```

Keep policy calls shorter than the kRPC server's hold timeout. If physics
advances while the adapter expects the boundary to be held, the next step
raises `TickError`. On exit the session attempts to neutralize the commanded
vessel before releasing the hold. A successful standalone `step` leaves its
action applied and releases the tick at the end of the interval. Game time can
then advance before the next call. Record that gap separately when inspecting
standalone traces.

Contact begins at the first tick with a nonpositive unclamped contact-patch clearance,
a grounded leg, or a landed/splashed vessel situation. In the low-speed Apollo
probe the leg flag led the clearance crossing by 0.96 s. The detector uses the
last airborne sample for first-touch speed, tilt and angular speed. Later
recontacts are recorded and the stability window requires continuous contact.

The episode records part count, leg count and the number of broken legs.
Part loss, leg loss, a broken leg or vessel destruction takes precedence over
success, sets `damage_detected` and records `damage_reason` as `part_loss`,
`leg_loss`, `broken_leg` or `vessel_destroyed`. Damage observed on the next
tick of an already identified crash is also recorded. See the
[task contract](task-spec.md) and [live calibration results](validation.md).

A boundary exit is checked before airborne fuel exhaustion and timeout.
`crash`, `safe_landing` and `fuel_exhausted` terminate the episode.
`timeout` and `out_of_bounds` truncate it. Reward can be enabled per
environment. Further steps raise `EpisodeDoneError` until the next reset.

#### Fixed-step Apollo timing diagnostic

For the batched client, pass `tick_sync=TickSync(physics_dt_s=0.02)` from
`ksp_env.tick_sync` for one Apollo episode. A normal decision requires five
20 ms increments. Each group checks that UT was still held on entry. The entry
read shares a request with the next tick and, for the first group, the action.
A failed check invalidates the attempt, even though the server may already
have run the queued calls. Never score the partial trajectory.

In the airborne fast path the client requests four intermediate timestamps
and a final observation. When full telemetry is required, including during
stabilization, it samples all five ticks in groups of two, two and one. A
terminal observation stops scoring at that tick. One subsequent tick can
already have been requested. A short nonterminal step or a time jump raises
`TickError`. Pipeline reads share the step deadline and an incomplete reply
closes the socket. Repeating `HoldTick` cannot refresh an existing hold in
kRPC 0.7. The legacy `keep_tick_held=True` flag now raises before dispatch.

Run the following from the repository root with both project packages installed.
The first command runs offline. The second explicitly takes control of a paused
Apollo flight, loads the registered base and runs one diagnostic. Use it only
when the current flight can be discarded and there are no other clients.

```sh
python scripts/check_ksp_timing.py --checkpoint "$ACTOR"
python scripts/check_ksp_timing.py --checkpoint "$ACTOR" --seed 26121410 --execute --out reports/timing-01
```

Use a fresh output directory. The runner checks the scene and nominal vehicle,
records the request and weights in `plan.json`, writes per-group measurements in
`trace.json` and summarizes them in `timing.json`. `client_gap_s` is the time
between the end of one exchange and the start of the next. `exchange_s`
includes encoding, network transit, server work and receiving the replies.
Neither measures the server's hold duration directly. The runner tries to
restore the registered paused base after a run. Verify `restored.json` even
when the timing check fails. Exit code 2 means an infrastructure interruption.
A physical outcome (exit 0) may be an unsuccessful landing. A connection loss
or a new client can prevent restoration. In that case inspect the game before
retrying. Keep historical flight plans tied to their original client hashes.

### Reset

`reset(save_name=...)` loads a named save, waits for `game_state_loads` to
advance, requires the Flight scene, and returns `(Observation, ResetInfo)`.
The nominal task profile records the Apollo-like save; callers may still pass a
save explicitly for adapter tests. Loading does not depend on
`SpaceCenter.can_save`; that flag only describes whether the current game state
can be saved. Low-altitude saves remain loadable even when `can_save` is false.

A runtime `initial_state` reset leaves the game paused after the Debug writes.
The next `step` resumes physics only after the tick is held, so the first
action starts at the reset boundary. Calling `next_tick()` on a paused game
returns a zero UT delta and raises `TickError`.

### Debug snapshot creation

`create_initial_save(...)` creates a named low-altitude save with a debug-set
state. The kRPC 0.7.0 `Debug.set_position` implementation goes through the
game's state-vector orbit teleport. A direct call at `20 m` above the Apollo
target destroyed the vessel's parts (mass became `0 kg`, resources empty),
while the `80–120 m` runtime reset path worked. Upstream documentation does not
state a low-altitude restriction and its Debug tests cover `set_position` only
from a `100 km` orbit. Treat low-altitude Debug injection as untested and
unsupported until the boundary is characterized; prefer a saved descent
snapshot or the normal base descent for near-surface tests.

```python
from ksp_env import KSPEnv

env = KSPEnv.from_config("configs/ksp_mun_test.toml")
env.connect()
try:
    info = env.create_initial_save(
        "Mun descent test 1",
        position_m=(0.0, 0.0, 140.0),
        velocity_m_s=(0.0, 0.0, -5.0),
        body_z_direction=(0.0, 0.0, 1.0),
        save_dir="/mnt/e/.../saves/Munar landing",
        verify=True,
    )
finally:
    env.close()
```

The method:

- neutralizes controls;
- unpauses for kRPC `Debug.set_position/set_velocity` (those calls block while
  paused), canceling orbital velocity first when the source vessel is
  `orbiting` so an orbit save does not drift before the position write;
- sets attitude from the task `+z` direction through the configured fixed
  body-to-task rotation;
- saves through `SpaceCenter.save`, which does not check KSP's UI `can_save`;
- records `can_save_before/after`, requested and observed state, and optional
  save-file SHA-256;
- optionally reloads and verifies the snapshot.

The debug calls take time and advance the game, so the saved state is recorded
as observed, not assumed to equal the requested state. `save_dir` is optional;
without it the method cannot detect an existing same-named save. This is a
synthetic debug snapshot, not a task-grade reset or landing result.


## Error taxonomy

| Exception | Meaning |
| --- | --- |
| `ConfigurationError` | Missing decision, including any `TBD` field |
| `KSPConnectionError` | Connection or server-version/service failure |
| `VesselError` | No active vessel, or wrong scene |
| `ResetError` | Named save could not be loaded/verified |
| `TickError` | Held tick or step timing failed |
| `EpisodeDoneError` | `step()` called after a terminal or truncated episode |
| `SnapshotError` | Debug snapshot creation, save or verification failed |
| `InfrastructureError` | Base class for the four infrastructure failures above |

Infrastructure failures must never be converted into a successful or failed
landing. Gymnasium-style `terminated`/`truncated` are reserved for task outcomes.

## kRPC 0.7 notes

- Streams only send when the value changes. A constant mass may update once;
  do not use stream age as a liveness signal.
- `Control` getters return the input applied on the previous tick, so readback
  immediately after a set can be stale.
- `Control.input_mode` defaults to additive; the adapter uses `override`.
- `Vessel.resources_in_decouple_stage` and `Parts.in_stage` were removed in 0.7.

## Dependencies and tests

The KSP-interface-only environment needs:

```sh
uv pip install --python .venv/bin/python \
  krpc==0.7.0 protobuf==7.36.2 numpy==2.5.4 gymnasium==1.4.0 matplotlib==3.11.2
```

`numpy`, `gymnasium` and `matplotlib` are pinned in
`requirements/runtime.txt`; PyTorch is not needed for adapter work.

Offline checks:

```sh
python3 -m compileall -q ksp_env scripts tests
python3 -m unittest discover -s tests -v
```

Live read-only smoke test (game loaded, kRPC server running):

```sh
KSP_LIVE=1 .venv/bin/python -m unittest discover -s tests -p 'test_ksp_env_live.py' -v
```

Live adapter mechanics, including named-save reset and one zero-action
control interval:

```sh
KSP_LIVE_RESET_STEP=1 .venv/bin/python -m unittest discover -s tests -p 'test_ksp_env_live.py' -v

# Mun orbit profile instead of the default Kerbin launchpad profile
KSP_LIVE_RESET_STEP=1 KSP_TEST_CONFIG=configs/ksp_mun_test.toml \
  .venv/bin/python -m unittest discover -s tests -p 'test_ksp_env_live.py' -v
```

The reset/step commands load the save named in the selected profile and write
control inputs; they are not read-only and are not task validation. Both live
tests are skipped by default and are never run in CI.

## Vector episodes and replay

Wrap a connected `KSPEnv` in `ksp_env.gym_bridge.KSPVectorEnv`. Its reset loads the named save, optionally applies an initial state and enters a held control session. The bridge returns the observed 14D state and the UT of the held decision boundary. It releases the session on termination, error, another reset or close. The bridge clips throttle to [0,1] and the three task-body commands to [−1,1], applying optional `[action].rcs_axis_signs` in X/Y/Z order. Step info includes applied controls, physical contact, tick samples, damage and the per-step and cumulative main/RCS fuel consumption in kg.

`KSPEnv(..., enable_reward=True)` enables the versioned `mun_lander_v1` reward, as does a `[reward]` block unless explicitly disabled. `reward_terms` carries time, distance, speed, tilt, propellant and terminal contributions. The default without a reward block returns `None`. `[bounds].max_horizontal_distance` and `max_altitude` are in metres. Optional `[observation].rcs_fuel_resources` selects RCS resources, with MonoPropellant as the default.

`KSPRecorder` buffers a reset and its steps. Call `finish_episode` for a physical result, or `record_infrastructure_error` to discard a partial attempt and retain its failure type, last verified UT and tick count. `finalize()` publishes a new directory containing `replay.npz`, `collection.json`, `infrastructure_failures.jsonl` and, by default, `raw_episodes.jsonl`. NumPy is needed only for NPZ I/O. Provide the actual split and craft. The rollout command enables reward when recording, identifies the craft from the loaded vessel and accepts zero, scripted and checkpoint controllers. A zero-duration outcome detected before a command is sent records neutral controls and `action_applied=False`. If connection or reset fails before identifying the vessel, the failure-only collection uses `craft="unverified"`. The operator step limit aborts an incomplete flight. The bundled transport-test profiles advance one physics tick per step. The Apollo entry point below uses the powered-descent contract and the measured normalized controls. Its 10 Hz decisions group physics ticks until the next decision or the first terminal event.

```sh
python scripts/run_ksp_episode.py --apollo --controller checkpoint \
  --checkpoint agent/runs/apollo-training/policy.pt --record-dir reports/apollo-one --split validation
```

Use `ksp_env.ood.KSPPerturbation(env, OODSpec(axis, scale, save_name=...))` as a context manager for one axis at a time. Gravity and active engine thrust limits are scaled from their original values and restored on exit. Mass and inertia require a named prebuilt variant and restore the loaded baseline save. When using a raw connection for a save variant, pass `base_save_name` explicitly. The configured variant must correspond to the specified physical scale.

For a short Apollo measurement, load the asset named in `configs/ksp_assets.toml`. The report records task-axis inertia, deployed-leg geometry and projected clearance offset, available torque when exposed by kRPC, RCS propellant mass and non-main resource mass.

```sh
python scripts/measure_candidate.py --config configs/ksp_mun_test.toml \
  --save-name "Mun landing-apollo-candidate-140p5-100m-legs" \
  --output reports/apollo-measurement.json
```
