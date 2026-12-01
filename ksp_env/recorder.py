"""Record complete physical episodes and transport failures into separate streams."""
from collections import Counter
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path
import tempfile

from .contracts import InfrastructureError

TERMINATIONS = {"safe_landing", "crash", "fuel_exhausted"}
TRUNCATIONS = {"timeout", "out_of_bounds"}


def _dict(value):
    return asdict(value) if is_dataclass(value) else dict(value)


def _vector(values, length):
    vector = tuple(float(v) for v in values)
    if len(vector) != length or not all(map(math.isfinite, vector)):
        raise ValueError(f"expected {length} finite components")
    return vector


def _check_id(value):
    if not ((type(value) is int and value >= 0) or (isinstance(value, str) and value.strip())):
        raise ValueError("episode and attempt IDs must be nonnegative integers or nonempty strings")


def _observation(obs):
    vector = _vector(obs, 14)
    if not math.isclose(math.hypot(*vector[6:10]), 1., abs_tol=1e-4) or vector[13] < 0:
        raise ValueError("expected a unit quaternion and nonnegative fuel mass")
    return vector


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False)


class KSPRecorder:
    def __init__(self, output_dir, *, split, craft, save_name, reward_version="mun_lander_v1",
                 save_raw_jsonl=True, use_observed_craft=False):
        if split not in {"adaptation", "validation", "test"}:
            raise ValueError("unknown KSP split")
        if not all(isinstance(s, str) and s.strip() for s in (craft, save_name, reward_version)):
            raise ValueError("craft, save name and reward version must be nonempty strings")
        self.use_observed_craft = use_observed_craft
        self._observed_craft = None
        self.path = Path(output_dir)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.metadata = dict(source="ksp", schema_version=1, split=split, craft=craft,
                             save_name=save_name, reward_version=reward_version)
        self.raw = save_raw_jsonl
        self.episodes = []
        self.failures = []
        self._active = None
        self._ids = set()
        self._episode_ids = set()

    def start_episode(self, attempt_id, obs_14d, reset_info, *, contact=False):
        _check_id(attempt_id)
        if self._active is not None or attempt_id in self._ids:
            raise ValueError("unfinished episode or duplicate attempt ID")
        info = _dict(reset_info)
        episode_id = info.get("episode_id", attempt_id)
        _check_id(episode_id)
        mode = info.get("reset_mode", info.get("mode"))
        ut = info.get("reset_ut_s", info.get("ut_s"))
        if not isinstance(mode, str) or not mode.strip() or type(ut) not in (int, float) or not math.isfinite(ut):
            raise ValueError("a physical attempt requires a reset mode and finite observed UT")
        if episode_id in self._episode_ids:
            raise ValueError("duplicate episode ID")
        if self.use_observed_craft:
            observed = info["vessel_name"]
            if not isinstance(observed, str) or not observed.strip() or (
                    self._observed_craft is not None and self._observed_craft != observed):
                raise ValueError("invalid or inconsistent reset vessel")
            self._observed_craft = observed
            self.metadata["craft"] = observed
        self._active = dict(id=attempt_id, reset=info, obs=[_observation(obs_14d)], contact=[bool(contact)],
                            action=[], reward=[], terminated=[], truncated=[], dt=[], raw=[], tick_sample_count=0,
                            last_valid_ut_s=ut)

    def record_step(self, action_4d, obs_14d, reward, terminated, truncated, dt_s, info):
        ep = self._active
        if ep is None or (ep["terminated"] and (ep["terminated"][-1] or ep["truncated"][-1])):
            raise ValueError("start a new episode before adding a step")
        action = _vector(info.get("applied_action", action_4d), 4)
        if not 0 <= action[0] <= 1 or any(abs(x) > 1 for x in action[1:]):
            raise ValueError("record the clipped, applied controls")
        obs = _observation(obs_14d)
        if reward is None or not math.isfinite(reward) or not math.isfinite(dt_s) or dt_s < 0:
            raise ValueError("recording requires defined reward and a finite nonnegative duration")
        if terminated and truncated:
            raise ValueError("terminal flags are mutually exclusive")
        ep["tick_sample_count"] += len(info.get("tick_samples", ()))
        ep["last_valid_ut_s"] = info.get("ut_end_s", ep["last_valid_ut_s"])
        if self.raw:
            ep["raw"].append(dict(info, observation=obs, action=action, reward=float(reward),
                                  terminated=bool(terminated), truncated=bool(truncated), dt=float(dt_s)))
        for key, value in (("action", action), ("obs", obs), ("reward", float(reward)),
                           ("terminated", bool(terminated)), ("truncated", bool(truncated)),
                           ("dt", float(dt_s)), ("contact", bool(info["contact"]))):
            ep[key].append(value)

    def finish_episode(self, final_info):
        ep = self._active
        status = final_info["status"]
        if (not ep or not ep["dt"] or status not in TERMINATIONS | TRUNCATIONS
                or ep["terminated"][-1] != (status in TERMINATIONS)
                or ep["truncated"][-1] != (status in TRUNCATIONS)):
            raise ValueError("episode must end with flags matching its physical outcome")
        reset = ep["reset"]
        row = dict(episode_id=reset.get("episode_id", ep["id"]), attempt_id=ep["id"],
                   status=status, steps=len(ep["dt"]), in_target=bool(final_info["in_target"]),
                   safe_in_target=status == "safe_landing" and bool(final_info["in_target"]),
                   landing_error_m=final_info.get("landing_error_m"),
                   reset_mode=reset.get("reset_mode", reset.get("mode")), reset_ut_s=reset.get("reset_ut_s", reset.get("ut_s")),
                   observed_initial_obs=list(ep["obs"][0]), requested_initial_state=reset.get("requested_initial_state"),
                   initial_state_check=reset.get("initial_state_check"))
        if final_info.get("touchdown") is not None:
            row["touchdown"] = dict(final_info["touchdown"])
        for key in ("main_fuel_used_kg", "rcs_fuel_used_kg", "total_fuel_used_kg"):
            value = float(final_info[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid {key}")
            row[key] = value
        if not math.isclose(row["main_fuel_used_kg"] + row["rcs_fuel_used_kg"], row["total_fuel_used_kg"],
                            rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError("total fuel use disagrees with the main and RCS fuel use")
        error = row["landing_error_m"]
        if error is not None and (not math.isfinite(error) or error < 0):
            raise ValueError("landing error must be finite and nonnegative")
        ep["provenance"] = row
        self.episodes.append(ep)
        self._episode_ids.add(row["episode_id"])
        self._ids.add(ep["id"])
        self._active = None

    def record_infrastructure_error(self, attempt_id, exc, *, last_valid_ut_s=None):
        _check_id(attempt_id)
        if not isinstance(exc, InfrastructureError):
            raise TypeError("expected an adapter infrastructure error")
        if attempt_id in self._ids or (self._active is not None and self._active["id"] != attempt_id):
            raise ValueError("infrastructure failure must identify its own attempt")
        ticks = exc.tick_samples
        count = len(ticks)
        if self._active is not None:
            count += self._active["tick_sample_count"]
            if last_valid_ut_s is None:
                last_valid_ut_s = self._active["last_valid_ut_s"]
        if ticks:
            last_valid_ut_s = ticks[-1].get("ut_s", last_valid_ut_s)
        row = dict(attempt_id=attempt_id, error_type=exc.error_type, message=str(exc),
                   last_valid_ut_s=last_valid_ut_s, tick_sample_count=count)
        if self.raw and ticks:
            row["failed_step_tick_samples"] = list(ticks)
        self.failures.append(row)
        self._ids.add(attempt_id)
        self._active = None

    def finalize(self):
        import numpy as np

        if self._active is not None:
            raise ValueError("finish or discard the incomplete attempt before finalizing")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        rows = [ep["provenance"] for ep in self.episodes]
        arrays = {"lengths": np.array([r["steps"] for r in rows], dtype=np.int64)}
        for key in ("obs", "action", "reward", "dt", "contact", "terminated", "truncated"):
            dtype = bool if key in ("contact", "terminated", "truncated") else np.float32
            values = [v for ep in self.episodes for v in ep[key]]
            arrays[key] = np.asarray(values, dtype=dtype)
        arrays["obs"] = arrays["obs"].reshape(-1, 14)
        arrays["action"] = arrays["action"].reshape(-1, 4)
        with tempfile.TemporaryDirectory(dir=self.path.parent) as tmp:
            stage = Path(tmp) / "collection"
            stage.mkdir()
            archive = stage / "replay.npz"
            np.savez_compressed(archive, **arrays)
            with archive.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            meta = dict(self.metadata, replay_file=archive.name, replay_sha256=digest, episodes=len(rows),
                        env_steps=len(arrays["dt"]), status_counts=dict(Counter(r["status"] for r in rows)),
                        infrastructure_error_count=len(self.failures), episode_provenance=rows)
            (stage / "collection.json").write_text(_json(meta) + "\n", encoding="utf-8")
            with (stage / "infrastructure_failures.jsonl").open("w", encoding="utf-8") as f:
                for failure in self.failures:
                    print(_json(failure), file=f)
            if self.raw:
                with (stage / "raw_episodes.jsonl").open("w", encoding="utf-8") as f:
                    for ep in self.episodes:
                        print(_json(dict(attempt_id=ep["id"], reset=ep["reset"], initial_obs=ep["obs"][0],
                                         steps=ep["raw"])), file=f)
            stage.rename(self.path)
        return meta
