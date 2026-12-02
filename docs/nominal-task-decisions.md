# Nominal Mun descent decisions

This is an append-only decision log. Current task values live in [`configs/mun_landing.toml`](../configs/mun_landing.toml); measurements live in [`validation.md`](validation.md); current readiness is in [`status.md`](status.md).

On 2026-11-25 the project lead approved the S3 task values for nominal KSP descent. The KSP integration group will identify a flat site, supply its measured coordinates and clearance reference, and provide a reproducible descent save. The team will choose how to reconcile the craft and simulator **after measuring the craft**. The orbit test save and its sub-satellite coordinates identify the probe used to collect existing evidence. The authoritative fields are in the [shared task configuration](../configs/mun_landing.toml).

## Candidate craft and site for measurement (2026-11-25; site updated 2026-11-26)

The project lead selected the existing `两级着陆器` for task integration and
moved the candidate landing site from latitude 0°, longitude 139.70616° to
latitude 0°, longitude 140.5°. The first point was not flat: a 5 m-grid slope of
6.425° and a steep rise to about 100 m within 10 m north. The replacement point
measured 2.630° on a 5 m grid, 2.574° on a 10 m grid and 2.229° on a 20 m grid,
with 1.23 m of 10 m-grid relief and no comparable cliff in the sampled grid.
These were candidate measurements at that time; the target frame and
clearance convention were subsequently recorded in the 2026-11-30 decision.
Actuator calibration and the named descent save remain open.

The project lead inspected the replacement point in the running game on
2026-11-26 and found no rocks; it is accepted as the landing point for KSP
integration. The normative target is recorded as latitude 0°, longitude
140.5°, altitude 0 m. The local frame and clearance convention were subsequently recorded in the
2026-11-30 decision; actuator calibration and the named descent save remain
open.

## Dual candidate craft and base assets (2026-11-30)

The two-stage lander and Apollo-like lander are both retained as integration
candidates. Each has one local descent base snapshot:
`Mun landing-candidate-140p5-100m-legs` and
`Mun landing-apollo-candidate-140p5-100m-legs`. Actual save and craft files
are not committed; `configs/ksp_assets.toml` records their names and hashes.
Random initial states are generated from a base at runtime and are not
persisted. Named snapshots remain available only for fixed-test banks.

## Target frame and body mapping (2026-11-30)

The project lead selected a right-handed ENU task frame
(`x=east, y=north, z=up`) and contact-patch clearance. The KSP surface frame is
left-handed (`x=up, y=north, z=east`), so the adapter reflects it into ENU.
The KSP vessel body frame is also left-handed; the selected body reflection is
`KSP +X -> task +X`, `+Y -> task +Z`, `+Z -> task +Y`. This keeps the main
thrust axis at task `+Z`. The numeric leg/terrain offset and final craft
confirmation remain calibration work, not task-value changes.

## Main-engine fuel observation (2026-11-26)

The project lead decided that `main_engine_fuel` is the total mass of the
configured main-engine propellant resources in kg, not the amount of one raw
resource. For the candidate craft the resources are LiquidFuel and Oxidizer:
450 and 550 units, or 5,000 kg combined. The adapter sums amount × density for
`[observation].main_engine_fuel_resources`. Normalization remains `TBD`.

## Approved task values

The numeric task values are authoritative in [`configs/mun_landing.toml`](../configs/mun_landing.toml) and are interpreted semantically in [`task-spec.md`](task-spec.md). This decision log records why and when they were accepted; it no longer duplicates the full value table.

## Decision deferred until KSP measurements

The recorded 5% throttle pulse peaked at 12 kN. A linear extrapolation gives about 240 kN at full throttle, versus 9 kN in the pilot simulator. The short RCS pulses suggest about 0.07 rad/s² at full input on the tested configuration. The pilot's nominal torque-to-inertia ratios are 0.75, 0.75 and 0.50 rad/s² by axis. Compare signs and gains per axis after the frames are mapped. The observed throttle lag also matters on a 0.1 s control interval. [Game measurements](validation.md) · [Adapter test configuration](../configs/ksp_mun_test.toml)

| Owner | Evidence to return | Decision it enables |
| --- | --- | --- |
| KSP integration | Identify the exact craft, stage, enabled engines, propellant level, craft/save hashes and date. For this configuration record wet/dry mass, principal inertias and axes, thrust curve and delay, Isp, three-axis RCS response, and resource-to-kg conversion. Supply timestamped measurements with units. | Compare acceleration and controllability at matched fuel loads in the two domains. |
| KSP integration | Identify the site and named descent snapshot. Supply target latitude, longitude, altitude/reference body, the clearance reference, and readback after repeated resets. | Populate the destination and save fields and verify the approved initial-state envelope is reproducible. |
| Simulator and world-model teams | Compare thrust divided by mass, estimated hover throttle at local gravity, and torque divided by principal inertia for each axis. Account for measured delay. | Present the measured cost of keeping the current craft versus limiting main thrust/changing RCS on the craft. The team then records the chosen route before physical recalibration and retraining. |

For context, the pilot wet mass is 1,800 kg. At 1.63 m/s² nominal gravity and 9 kN maximum thrust, its wet hover throttle is approximately 0.326. The corresponding KSP estimate requires wet mass and the actual thrust curve. The task-level thresholds above can be used immediately for offline interface work.

## KSP reset fidelity (2026-11-30)

The project lead accepted that KSP reset is best-effort and will not reproduce a
requested state exactly. Loading a save or applying a `Debug` state can advance
universal time and physics, and `SpaceCenter.load` zeroes vessel angular
velocity; the runtime path sets it after loading. The observed state is
authoritative and is the episode start. Acceptance is based on the correct
craft/scene and whether the observed state lies inside the declared
initial-state envelope, not on exact reproduction of the requested state.
Requested-versus-observed residuals and reset timing are recorded. If the
observed state remains outside the envelope after limited best-effort attempts,
the reset is an infrastructure failure. Named snapshot banks remain available
for stable fixed starts, but they are not bit-exact either.

## Final craft selection (2026-12-01)

The project lead selected the Apollo-like lander as the final task craft. This
supersedes the 2026-11-25 selection of the two-stage lander for task
integration. The Apollo-like base remains
`Mun landing-apollo-candidate-140p5-100m-legs` with vessel name
`阿卡佩罗-登录器`; the two-stage base remains archived as a calibration
candidate and is not the task craft. Mass, inertia, engine, RCS and contact
parameters for Apollo-like still require final measurement and configuration.

## KSP task profile and reset pilot (2026-12-01)

The project lead approved the first KSP task-profile freeze:

- Task base save: `Mun landing-apollo-candidate-140p5-100m-legs` (Apollo-like
  lander `阿卡佩罗-登录器`).
- `[action].rcs_semantics = "normalized_input"`.
- Reset uses both paths: runtime `Debug` states for the training distribution
  and a fixed snapshot bank for repeatable evaluation. The observed state is
  always authoritative; exact requested-state reproduction is not required.
- The initial runtime pilot uses seed `33`, five states, and the declared
  initial-state envelope. The fixed bank has not yet been generated.

The pilot accepted all five observed states after two or three best-effort
attempts each. This is a pilot gate, not the final bank acceptance: the full
seed/count/split decision and fixed-bank generation remain open, and the
readiness flags stay `false`.

The task profile no longer carries `save_name = "TBD"` or
`rcs_semantics = "TBD"`. The remaining unresolved task values and acceptance
margins are still recorded in [`configs/mun_landing.toml`](../configs/mun_landing.toml)
and [`task-spec.md`](task-spec.md).

## KSP touchdown safety uses the pre-impact sample (2026-12-01)

The project lead decided that the touchdown speed, tilt and angular-speed
limits apply to the first pre-impact sample. KSP's post-contact collision and
suspension transients are not training targets and do not reclassify that
touchdown. Later recontacts are recorded in `last_touchdown` and increment
`touchdown_count`, but the first `touchdown` event remains the safety event;
the 5 s stable window still requires continuous contact and resets on liftoff.

This resolved the observed false crash where a low-speed first touch
(`0.419 m/s`, tilt `0.060°`, angular speed `0.0079 rad/s`) was followed by a
post-contact angular sample above `0.2 rad/s`. With the pre-impact rule, scripted
runs from the Apollo base and a fixed low-altitude snapshot both reached
`safe_landing`. Damage and part-survival telemetry are recorded separately; see
the next section.

## No numeric part-damage threshold (2026-12-02)

The project lead decided that part survival is a presence check, not a separate
numeric damage threshold. The simulator does not model part damage; within the
frozen speed/tilt/angular limits, part damage is not expected. KSP continues to
record part count, leg count, broken legs, `damage_detected` and
`damage_reason` as integrity telemetry, and any observed structural loss still
makes the landing unsafe. If damage appears under motion values that already
satisfy the touchdown limits, it is treated as a KSP/simulator model
discrepancy to investigate rather than a threshold to tune.

No part-specific impact tolerance, leg damage threshold or KSP-only damage
acceptance value will be frozen as part of the task contract.
