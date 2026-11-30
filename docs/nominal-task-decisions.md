# Nominal Mun descent decisions

On 2026-11-25 the project lead approved the S3 task values for nominal KSP descent. The KSP integration group will identify a flat site, supply its measured coordinates and clearance reference, and provide a reproducible descent save. The team will choose how to reconcile the craft and simulator **after measuring the craft**. The orbit test save and its sub-satellite coordinates identify the probe used to collect existing evidence. The authoritative fields are in the [shared task configuration](../configs/mun_landing.toml).

## Candidate craft and site for measurement (2026-11-25; site updated 2026-11-26)

The project lead selected the existing `两级着陆器` for task integration and
moved the candidate landing site from latitude 0°, longitude 139.70616° to
latitude 0°, longitude 140.5°. The first point was not flat: a 5 m-grid slope of
6.425° and a steep rise to about 100 m within 10 m north. The replacement point
measured 2.630° on a 5 m grid, 2.574° on a 10 m grid and 2.229° on a 20 m grid,
with 1.23 m of 10 m-grid relief and no comparable cliff in the sampled grid.
These are candidate measurements, not frozen task values: the target local
frame, clearance reference, actuator calibration and named descent save remain
open.

The project lead inspected the replacement point in the running game on
2026-11-26 and found no rocks; it is accepted as the landing point for KSP
integration. The normative target is recorded as latitude 0°, longitude
140.5°, altitude 0 m. The target local frame, site elevation convention and
clearance reference remain open.

## Dual candidate craft and base assets (2026-11-30)

The two-stage lander and Apollo-like lander are both retained as integration
candidates. Each has one local descent base snapshot:
`Mun landing-candidate-140p5-100m-legs` and
`Mun landing-apollo-candidate-140p5-100m-legs`. Actual save and craft files
are not committed; `configs/ksp_assets.toml` records their names and hashes.
Random initial states are generated from a base at runtime and are not
persisted. Named snapshots remain available only for fixed-test banks.

## Main-engine fuel observation (2026-11-26)

The project lead decided that `main_engine_fuel` is the total mass of the
configured main-engine propellant resources in kg, not the amount of one raw
resource. For the candidate craft the resources are LiquidFuel and Oxidizer:
450 and 550 units, or 5,000 kg combined. The adapter sums amount × density for
`[observation].main_engine_fuel_resources`. Normalization remains `TBD`.

## Approved task values

| Quantity | Decision |
| --- | --- |
| Initial position | Draw each local horizontal coordinate independently and uniformly from −30 to +30 m. Draw vertical clearance uniformly from 80 to 120 m. |
| Initial velocity | In the target-relative, upward-positive convention, draw each horizontal component independently and uniformly from −2 to +2 m/s and vertical velocity from −8 to −3 m/s. |
| Initial attitude and rate | Draw the thrust direction uniformly in solid angle in a 12° cone about vertical, with uniform azimuth and yaw over a full turn. Draw body angular velocity uniformly by volume inside a ball of radius 0.05 rad/s. |
| Control interval and horizon | Hold each action for 0.1 s of game time (10 Hz). Time out at 90 s. Record the actual UT interval on every transition. |
| Touchdown and stability | Total speed ≤2.0 m/s, tilt ≤10°, angular-speed norm ≤0.2 rad/s (11.4591559026°/s). Require 5 consecutive seconds of stable contact and an intact vessel. |
| Target point | Latitude 0°, longitude 140.5°, altitude 0 m in the target surface frame; local frame and clearance reference remain TBD. |
| Precision | Target radius 5.0 m. Report precision across all attempts and safe-in-target separately. |
| Observation | Retain position, velocity, orientation, body angular velocity and main-engine propellant mass in kg. Record mass and inertia for diagnostics only. Source checkpoint preprocessing is recorded in the handoff. |

The source reset sampler starts with a full main tank. The candidate KSP craft uses LiquidFuel and Oxidizer; the final craft and normalization remain open. The KSP contact signal, terrain reference and repeatable reset still need live acceptance before any readiness flag changes. The exact source sampling code and the nominal pilot configuration are available for comparison. [Reset sampler](../simulator/src/mun_lander/state.py) · [Pilot configuration](../simulator/configs/nominal.json)

## Decision deferred until KSP measurements

The recorded 5% throttle pulse peaked at 12 kN. A linear extrapolation gives about 240 kN at full throttle, versus 9 kN in the pilot simulator. The short RCS pulses suggest about 0.07 rad/s² at full input on the tested configuration. The pilot's nominal torque-to-inertia ratios are 0.75, 0.75 and 0.50 rad/s² by axis. Compare signs and gains per axis after the frames are mapped. The observed throttle lag also matters on a 0.1 s control interval. [Game measurements](validation.md) · [Adapter test configuration](../configs/ksp_mun_test.toml)

| Owner | Evidence to return | Decision it enables |
| --- | --- | --- |
| KSP integration | Identify the exact craft, stage, enabled engines, propellant level, craft/save hashes and date. For this configuration record wet/dry mass, principal inertias and axes, thrust curve and delay, Isp, three-axis RCS response, and resource-to-kg conversion. Supply timestamped measurements with units. | Compare acceleration and controllability at matched fuel loads in the two domains. |
| KSP integration | Identify the site and named descent snapshot. Supply target latitude, longitude, altitude/reference body, the clearance reference, and readback after repeated resets. | Populate the destination and save fields and verify the approved initial-state envelope is reproducible. |
| Simulator and world-model teams | Compare thrust divided by mass, estimated hover throttle at local gravity, and torque divided by principal inertia for each axis. Account for measured delay. | Present the measured cost of keeping the current craft versus limiting main thrust/changing RCS on the craft. The team then records the chosen route before physical recalibration and retraining. |

For context, the pilot wet mass is 1,800 kg. At 1.63 m/s² nominal gravity and 9 kN maximum thrust, its wet hover throttle is approximately 0.326. The corresponding KSP estimate requires wet mass and the actual thrust curve. The task-level thresholds above can be used immediately for offline interface work.
