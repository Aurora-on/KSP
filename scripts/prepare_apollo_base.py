"""Create a new Apollo base candidate from the active separated lander in Mun Flight."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import uuid

try:
    from ntpath import isreserved
except ImportError:  # Python 3.12
    from pathlib import PureWindowsPath

    def isreserved(name):
        return PureWindowsPath(name).is_reserved()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ksp_env import InitialStateEnvelope, KSPEnv, KSPEnvError
from scripts.measure_candidate import resource_summary
from scripts.run_ksp_episode import apollo_profile


def check_craft(vessel, config, asset, thrust_n):
    body, name = vessel.orbit.body.name, vessel.name
    if body != config.raw["target_body"] or name != asset["vessel_name"]:
        raise ValueError(f"expected {asset['vessel_name']} at {config.raw['target_body']}, found {name} at {body}")
    legs = vessel.parts.legs
    if (bool(vessel.control.gear) != asset["gear"] or len(legs) != asset["legs"]["count"]
            or any(not leg.deployed or leg.state.name != "deployed" for leg in legs)):
        raise ValueError("expected gear down and four deployed, intact landing legs")
    engines = vessel.parts.engines
    if len(engines) != 1 or not engines[0].active:
        raise ValueError("expected the separated lander with exactly one engine, active")
    actual_thrust = float(engines[0].max_vacuum_thrust)
    if not math.isclose(actual_thrust, thrust_n, abs_tol=0.1):
        raise ValueError(f"expected {thrust_n:g} N vacuum main engine, found {actual_thrust:g} N")
    capacities = {row["name"]: row["max_mass_kg"] for row in resource_summary(vessel)}
    if any(capacities.get(key, 0) <= 0 for key in ("LiquidFuel", "Oxidizer")):
        raise ValueError("expected LiquidFuel and Oxidizer tanks")
    main_capacity = capacities["LiquidFuel"] + capacities["Oxidizer"]
    expected_main_capacity = asset.get("main_engine_fuel_capacity_kg", asset["main_engine_fuel_kg"])
    if not math.isclose(main_capacity, expected_main_capacity, abs_tol=0.01):
        raise ValueError(
            f"unexpected LiquidFuel + Oxidizer capacity {main_capacity:g} kg; "
            f"expected {expected_main_capacity:g} kg"
        )
    expected_mono_capacity = asset.get("mono_propellant_capacity_kg", 360.0)
    if not math.isclose(capacities.get("MonoPropellant", 0), expected_mono_capacity, abs_tol=0.01):
        raise ValueError(
            f"expected the Apollo {expected_mono_capacity:g} kg MonoPropellant capacity, "
            f"found {capacities.get('MonoPropellant', 0):g} kg"
        )
    return {"body": body, "vessel": name, "deployed_legs": len(legs), "gear": bool(vessel.control.gear),
            "active_engines": 1, "vacuum_thrust_n": actual_thrust, "resource_capacities_kg": capacities}


def prepare(env, asset, *, save_dir, save_name):
    directory = Path(save_dir).expanduser().resolve()
    if not directory.is_dir() or not (directory / "persistent.sfs").is_file():
        raise ValueError("--save-dir must be the active campaign directory containing persistent.sfs")
    reserved_source = asset.get("source_save_name", asset["save_name"]).casefold()
    if (not save_name or save_name != save_name.strip() or save_name.endswith(".")
            or any(c in '<>:"/\\|?*' or ord(c) < 32 for c in save_name)
            or isreserved(save_name) or save_name.lower().endswith(".sfs")
            or save_name.casefold() in {".", "..", "persistent", "quicksave", reserved_source}):
        raise ValueError("--save-name must be a new portable filename without .sfs; the source save is reserved")
    destination = directory / f"{save_name}.sfs"
    if os.path.lexists(destination):
        raise FileExistsError(f"{destination} already exists")
    thrust_n = json.loads((ROOT / "simulator/configs/apollo.json").read_text())["vehicle"]["max_thrust"]
    env.connect()
    check_craft(env._require_flight(), env.config, asset, thrust_n)

    # SpaceCenter.save takes a name in the active game only. Never pass the
    # operator's chosen name to that overwriting RPC, even with a wrong --save-dir.
    staging_name = f"apollo-prepare-{uuid.uuid4().hex}"
    staging_file = directory / f"{staging_name}.sfs"
    if os.path.lexists(staging_file):
        raise FileExistsError(f"temporary save already exists: {staging_file}")
    snapshot = None
    try:
        snapshot = env.create_initial_save(
            staging_name, save_dir=directory, position_m=tuple(asset["requested_position_m"]),
            velocity_m_s=tuple(asset["requested_velocity_m_s"]),
            body_z_direction=tuple(asset["requested_body_z_direction"]),
            fill_resources=bool(asset.get("fill_resources", True)), verify=False, overwrite=False,
        )
        if not staging_file.is_file() or not staging_file.stat().st_size or not snapshot.save_sha256:
            raise ValueError(f"KSP wrote {staging_name}.sfs outside --save-dir or produced an empty file; check the active campaign")
        # Wait for KSP's load counter before reading a fresh Flight vessel.
        try:
            _, _, vessel, loads = env._load_named_save(staging_name, timeout_s=env.config.timeout_s)
        finally:
            env.connection.krpc.paused = True
        craft = check_craft(vessel, env.config, asset, thrust_n)
        observation = env.observe()
        observed = env._snapshot_state(observation)
        envelope = InitialStateEnvelope.from_scenario(env.config.raw["scenario"])
        if envelope is None:
            raise ValueError("Apollo profile is missing the target-area ranges")
        readback = envelope.check(observation).as_dict()
        if not all(readback["checks"][key] for key in ("clearance", "position_x", "position_y")):
            raise ValueError(f"reloaded position outside the Apollo target area: {observed['position_m']}")
        if not math.isclose(observed["main_engine_fuel"], asset["main_engine_fuel_kg"], abs_tol=0.01):
            raise ValueError(f"unexpected main propellant after refill: {observed['main_engine_fuel']:g} kg")
        digest = hashlib.sha256(staging_file.read_bytes()).hexdigest()
        if digest != snapshot.save_sha256:
            raise ValueError("KSP save changed between creation and verification")
        # Same-directory link publishes exactly the verified bytes, refusing an
        # existing destination atomically on APFS, NTFS and Linux filesystems.
        os.link(staging_file, destination)
        return {"save_name": save_name, "save_path": str(destination), "save_sha256": digest,
                "verified": True, "game_state_loads": loads, "target_position": snapshot.target_position,
                "requested": snapshot.requested, "observed": observed, "initial_state_check": readback, "craft": craft}
    finally:
        if snapshot is not None:
            staging_file.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-dir", type=Path, required=True, help="active KSP campaign directory containing persistent.sfs")
    parser.add_argument("--save-name", required=True, help="new candidate name without .sfs")
    parser.add_argument("--asset", default="apollo",
                        help="registered Apollo-family asset name (default: apollo)")
    parser.add_argument("--address", help="override the configured kRPC host")
    args = parser.parse_args()
    config, asset = apollo_profile(args.address, args.asset)
    env = KSPEnv(config)
    try:
        result = prepare(env, asset, save_dir=args.save_dir, save_name=args.save_name)
    except (KSPEnvError, ValueError, OSError) as exc:
        parser.exit(1, f"Could not create Apollo candidate: {exc}\n")
    finally:
        env.close()
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
