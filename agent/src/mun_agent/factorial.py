"""Offline rehearsal of the pretraining x imagination comparison on frozen Mock replay."""
import argparse
import copy
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from mun_lander import SimConfig
from mun_lander.controller import ScriptedController
from mun_lander.evaluation import generate_initial_states, validate_manifest

from .adapt import check_seed_partition, world_optimizer
from .backends import (ExperimentBudget, MockKSPBackend, SimulatorBackend, StartSpec, collect_backend_episodes,
                       evaluate_backend_policy, save_ksp_collection)
from .behavior_clone import fit_clone
from .collect import collect
from .dataset import file_hash, load_dataset, load_ksp_dataset, save_dataset
from .deterministic import DeterministicModel
from .deterministic_fit import EpisodeWindows
from .fit import code_version
from .imagination import Actor, Critic, fit_values, update_actor_critic
from .interface import deterministic_spec
from .policy import Policy, load_policy, policy_checkpoint


GROUPS = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}
# One decision interval here exercises delayed actions. This mock is not the one-physics-tick probe.
MOCK_OPTIONS = dict(action_delay_steps=1, contact_z_jitter_m=0., reset_drift_std=0.)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, indent=2)
        stream.write("\n")


def starts(manifest):
    return [StartSpec(row["id"], initial_state=row["initial_state"], reset_seed=row["seed"])
            for row in manifest["starts"]]


def make_backend(name, config, failure):
    if name == "simulator":
        return SimulatorBackend(config)
    if name == "mock_ksp":
        return MockKSPBackend(config, **MOCK_OPTIONS, fail_on_attempts={0: failure})
    raise ValueError(f"unknown offline backend: {name}")


def prepare(directory, episodes=4, eval_episodes=3, data_seed=417, target_backend="mock_ksp"):
    """Collect once. The freeze receipt is published only after all artifacts exist."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    config = SimConfig.load_default()
    began = time.perf_counter()
    source, source_meta = collect(seed=data_seed, episodes=episodes, noise_levels=(0., .04),
                                  random_fraction=0., config=config)
    save_dataset(directory / "source", source, source_meta)
    source_budget = ExperimentBudget()
    for episode in source.episodes:
        source_budget.record_episode(phase="train", source="simulator", transitions=len(episode),
                                     simulation_seconds=float(episode.dt.sum()), wall_seconds=0.)
    source_budget.wall_seconds = time.perf_counter() - began
    manifests = {key: generate_initial_states(config, count, data_seed + 1, namespace)
                 for key, namespace, count in (("adaptation", "train", episodes),
                                                ("validation", "validation", eval_episodes),
                                                ("test", "test", eval_episodes))}
    for key, manifest in manifests.items():
        write_json(directory / f"{key}-starts.json", manifest)
    target_budget = ExperimentBudget()
    backend = make_backend(target_backend, config, "tick_timeout")
    try:
        replay, outcomes, errors = collect_backend_episodes(
            backend, starts(manifests["adaptation"]), ScriptedController(config), noise_std=.03,
            seed=data_seed, budget=target_budget, max_infra_retries=1)
    finally:
        backend.close()
    if len(outcomes) != episodes:
        raise RuntimeError("adaptation starts exhausted the infrastructure retry budget")
    if target_backend == "mock_ksp":
        save_ksp_collection(directory / "adaptation", replay, outcomes, errors, split="adaptation",
                            craft="mock_apollo", save_name="mock-runtime")
    else:
        manifest = manifests["adaptation"]
        rows = [dict(start_id=r.start_id, reset_seed=start["seed"], steps=r.transitions, status=r.status)
                for r, start in zip(outcomes, manifest["starts"], strict=True)]
        save_dataset(directory / "adaptation", replay, dict(source="simulator", source_config=config.to_dict(),
                     manifest=manifest, train_manifest_sha256=manifest["sha256"], episode_provenance=rows))
    freeze = dict(schema_version=1, source="simulator", target=target_backend, sim_config=config.to_dict(),
                  mock_options=MOCK_OPTIONS if target_backend == "mock_ksp" else {}, code=code_version(),
                  source_collection_budget=source_budget.as_dict(),
                  adaptation_collection_budget=target_budget.as_dict(),
                  files={p.relative_to(directory).as_posix(): file_hash(p)
                         for p in sorted(directory.rglob("*")) if p.is_file()})
    write_json(directory / "freeze.json", freeze)
    return file_hash(directory / "freeze.json")


def read_freeze(directory, expected_hash):
    if file_hash(directory / "freeze.json") != expected_hash:
        raise ValueError("freeze receipt SHA-256 mismatch")
    freeze = json.loads((directory / "freeze.json").read_text())
    required = {"source/collection.json", "source/replay.npz", "adaptation/collection.json",
                "adaptation/replay.npz", "adaptation-starts.json", "validation-starts.json", "test-starts.json"}
    if freeze["target"] == "mock_ksp":
        required.add("adaptation/infrastructure_failures.jsonl")
    if set(freeze["files"]) != required:
        raise ValueError("incomplete or unexpected inventory in freeze receipt")
    for name, digest in freeze["files"].items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory.resolve()) or file_hash(path) != digest:
            raise ValueError(f"frozen file checksum mismatch: {name}")
    if (freeze["target"] not in ("mock_ksp", "simulator") or
            freeze["mock_options"] != (MOCK_OPTIONS if freeze["target"] == "mock_ksp" else {})):
        raise ValueError("incompatible rehearsal backend")
    manifests = {}
    for key, namespace in (("adaptation", "train"), ("validation", "validation"), ("test", "test")):
        manifest = json.loads((directory / f"{key}-starts.json").read_text())
        validate_manifest(manifest)
        if manifest["split"] != namespace:
            raise ValueError(f"unexpected manifest split for {key}")
        manifests[key] = manifest
    source, sm = load_dataset(directory / "source")
    if freeze["target"] == "mock_ksp":
        adaptation, am = load_ksp_dataset(directory / "adaptation", expected_split="adaptation")
    else:
        adaptation, am = load_dataset(directory / "adaptation")
    if sm["source_config"] != freeze["sim_config"] or am.get("backend_source", am["source"]) != freeze["target"]:
        raise ValueError("replay config/source mismatch")
    if [r["start_id"] for r in am["episode_provenance"]] != [r["id"] for r in manifests["adaptation"]["starts"]]:
        raise ValueError("adaptation replay origin differs from declared starts")
    seeds = {k: [r["seed"] for r in v["starts"]] for k, v in manifests.items()}
    check_seed_partition(target_train=seeds["adaptation"], source_prefill=sm["reset_seeds"],
                         target_heldout=[], validation=seeds["validation"], test=seeds["test"])
    return freeze, manifests, (source, sm), (adaptation, am)


@dataclass(frozen=True)
class Settings:
    rounds: int = 2
    updates_per_round: int = 4
    pretrain_updates: int = 16
    batch: int = 32
    horizon: int = 8
    width: int = 32
    actor_lr: float = .0002
    critic_lr: float = .0002
    model_lr: float = .0001
    gamma: float = .997

    def __post_init__(self):
        for name in ("rounds", "updates_per_round", "pretrain_updates", "batch", "horizon", "width"):
            if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.batch < 2 or not 0 < self.gamma <= 1:
            raise ValueError("invalid batch or discount")
        if not all(np.isfinite(x) and x > 0 for x in (self.actor_lr, self.critic_lr, self.model_lr)):
            raise ValueError("learning rates must be positive and finite")


def model_step(model, optimizer, pool, rng, batch):
    losses = model.losses(*pool.sample(rng, batch, 8))
    optimizer.zero_grad(set_to_none=True)
    sum(losses).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()


def set_scales(model, pool):
    delta = pool.following[:, :16] - pool.current[:, :16]
    model.delta_std.copy_(delta.std(0, unbiased=False).clamp_min(1e-6))


def digest_weights(module):
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def replay_actor_critic(actor, critic, actor_opt, critic_opt, pool, indices, ends, gamma):
    """Advantage-weighted action regression and TD(0) value fitting on recorded transitions."""
    state = pool.current[indices]
    action = pool.actions[indices]
    with torch.no_grad():
        value = critic(state)
        target = pool.rewards[indices] + gamma * (~ends[indices]) * critic(pool.following[indices])
        # A fixed temperature of one reward unit. Clipping caps outlier influence.
        weights = torch.exp((target - value).clamp(-5., 5.))
        weights = weights / weights.mean()
    actor_loss = (weights * (actor(state) - action).square().mean(-1)).mean()
    actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(actor.parameters(), 1., error_if_nonfinite=True)
    actor_opt.step()
    fit_values(critic, state, target, torch.ones_like(target), critic_opt, 1)


def evaluate(actor, spec, config, manifest, backend_name):
    # Recreate the backend per evaluation so every arm sees the same initial states and fault.
    budget = ExperimentBudget()
    backend = make_backend(backend_name, config, "reset_failure")
    try:
        result = evaluate_backend_policy(backend, starts(manifest), Policy(actor, spec),
                                         max_infra_retries=1, budget=budget)
    finally:
        backend.close()
    if result["n_episodes"] != len(manifest["starts"]):
        raise RuntimeError("evaluation panel incomplete after retry")
    result["mean_return"] = float(np.mean([row["return_value"] for row in result["episodes"]]))
    return result, budget


def run_group(directory, group, networks, pool, spec, config, manifests, seed, settings, accounting):
    pretrained, imagine = GROUPS[group]
    directory.mkdir()
    actor, critic, model = copy.deepcopy(networks)
    optim_model = world_optimizer(model, settings.model_lr)
    optim_actor = torch.optim.Adam(actor.parameters(), lr=settings.actor_lr)
    optim_critic = torch.optim.Adam(critic.parameters(), lr=settings.critic_lr)
    world_rng, policy_rng = [np.random.default_rng(seq) for seq in np.random.SeedSequence(seed).spawn(2)]
    ends = torch.zeros(len(pool.current), dtype=torch.bool)
    ends[np.cumsum(pool.lengths) - 1] = True
    hashes = {"actor_before": digest_weights(actor), "model_before": digest_weights(model),
              "critic_before": digest_weights(critic)}
    trajectory, costs = [], ExperimentBudget()
    best = None
    imagined_steps = 0
    target_update_seconds = 0.
    tick = time.perf_counter()
    first_passing = None
    for iteration in range(settings.rounds + 1):
        if iteration:
            update_began = time.perf_counter()
            for _ in range(settings.updates_per_round):
                model_step(model, optim_model, pool, world_rng, settings.batch)
                indices = policy_rng.integers(len(pool.current), size=settings.batch)
                if imagine:
                    update_actor_critic(model, actor, critic, pool.current[indices], optim_actor, optim_critic,
                                        horizon=settings.horizon, critic_epochs=1, gamma=settings.gamma,
                                        actor_terminal_value=False)
                    imagined_steps += len(indices) * settings.horizon
                else:
                    replay_actor_critic(actor, critic, optim_actor, optim_critic, pool, indices, ends, settings.gamma)
                costs.record_updates(policy_updates=1, model_updates=1)
            target_update_seconds += time.perf_counter() - update_began
        result, evaluation_budget = evaluate(actor, spec, config, manifests["validation"], accounting["backend"])
        costs += evaluation_budget
        result["round"] = iteration
        trajectory.append(result)
        if first_passing is None and result["safe_landing_rate"] >= .8:
            first_passing = iteration
        rank = (result["safe_landing_rate"], result["safe_in_target_rate"], result["mean_return"], iteration)
        if best is None or rank > best:
            best = rank
            torch.save(policy_checkpoint(actor, spec), directory / "selected.pt")

    policy = load_policy(directory / "selected.pt", expected_config=config)
    test, test_budget = evaluate(policy.actor, spec, config, manifests["test"], accounting["backend"])
    costs += test_budget
    write_json(directory / "validation.json", trajectory)
    write_json(directory / "test.json", test)
    # Shared collection cost is allocated once per arm for comparison, not repeated physical work.
    return dict(group=group, pretrained=pretrained, imagination=imagine, seed=seed,
                target_replay_sha256=accounting["target_replay_sha256"],
                source_sim_transitions=accounting["source_transitions"] if pretrained else 0,
                pretrain_model_updates=settings.pretrain_updates if pretrained else 0,
                pretrain_actor_updates=settings.pretrain_updates if pretrained else 0,
                backend_source=accounting["backend"], target_training_transitions=accounting["target_steps"],
                retained_target_train_transitions=len(pool.current),
                target_evaluation_transitions=costs.ksp_evaluation_transitions + costs.n_sim_transitions,
                evaluation_attempts=costs.resets, evaluation_errors=costs.infrastructure_errors,
                evaluation_simulation_seconds=costs.simulation_seconds, elapsed_s=time.perf_counter()-tick,
                target_actor_updates=costs.policy_updates, target_model_updates=costs.model_updates,
                target_critic_updates=costs.policy_updates, gpu_hours=costs.gpu_hours, real_ksp_transitions=0,
                target_update_seconds=target_update_seconds,
                pretrain_seconds=accounting["pretrain_seconds"] if pretrained else 0.,
                imagined_transitions=imagined_steps,
                validation_starts_sha256=manifests["validation"]["sha256"],
                test_starts_sha256=manifests["test"]["sha256"], selected_round=best[-1],
                first_validation_at_80pct=first_passing, test_safe_rate=test["safe_landing_rate"],
                selected_sha256=file_hash(directory / "selected.pt"),
                actor_after=digest_weights(actor), model_after=digest_weights(model),
                critic_after=digest_weights(critic), **hashes)


def run(directory, out, *, freeze_sha256, seeds=(31, 32, 33), settings=Settings()):
    directory, out = Path(directory), Path(out)
    if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or s < 0 for s in seeds):
        raise ValueError("seeds must be distinct nonnegative integers")
    freeze, manifests, (source, sm), (target, am) = read_freeze(directory, freeze_sha256)
    config = SimConfig.from_dict(freeze["sim_config"])
    spec = deterministic_spec(config)
    src_pool = EpisodeWindows(source, sm, spec, "cpu")
    tgt_pool = EpisodeWindows(target, am, spec, "cpu")
    costs = dict(backend=freeze["target"], source_transitions=source.transitions, target_replay_sha256=am["replay_sha256"],
                 target_steps=(freeze["adaptation_collection_budget"]["ksp_train_transitions"] +
                               freeze["adaptation_collection_budget"]["n_sim_transitions"]))
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        actor = Actor(settings.width, vertical_only=False, yaw_invariant=True)
        critic = Critic(settings.width, yaw_invariant=True)
        model = DeterministicModel(spec, width=settings.width, kinematic=True, contact_margin=True)
        scratch = (actor, critic, model)
        warm = copy.deepcopy(scratch)
        warm_actor, _, warm_model = warm
        set_scales(model, tgt_pool)
        pretrain_began = time.perf_counter()
        set_scales(warm_model, src_pool)
        warm_model.initialize_liftoff(src_pool.current, src_pool.actions, src_pool.following)
        opt = world_optimizer(warm_model, settings.model_lr)
        for _ in range(settings.pretrain_updates):
            model_step(warm_model, opt, src_pool, rng, settings.batch)
        fit_clone(warm_actor, src_pool, sm, {"bc_updates": settings.pretrain_updates, "bc_batch": settings.batch,
                                            "bc_lr": settings.actor_lr}, rng, lambda: None)
        costs["pretrain_seconds"] = time.perf_counter() - pretrain_began
        state = out / str(seed)
        state.mkdir()
        for group, (pretrained, _) in GROUPS.items():
            rows.append(run_group(state / group, group, warm if pretrained else scratch, tgt_pool, spec,
                                  config, manifests, seed, settings, costs))
    summary = dict(scope="offline 2x2 frozen-replay rehearsal", backend_source=freeze["target"], code=code_version(),
                   harness_sha256=file_hash(Path(__file__)),
                   settings=asdict(settings), seeds=list(seeds), freeze_sha256=freeze_sha256,
                   real_ksp_transitions=0, groups=rows,
                   mean_test_safe_rate={g: float(np.mean([r["test_safe_rate"] for r in rows if r["group"] == g]))
                                        for g in GROUPS})
    write_json(out / "summary.json", summary)
    return summary


def verify(directory, results, freeze_sha256):
    """Repeat fixed-test episodes with exported checkpoints, ignoring only wall-clock measurements."""
    directory, results = Path(directory), Path(results)
    freeze, manifests, _, _ = read_freeze(directory, freeze_sha256)
    summary = json.loads((results / "summary.json").read_text())
    if summary["freeze_sha256"] != freeze_sha256:
        raise ValueError("results refer to a different freeze receipt")
    config = SimConfig.from_dict(freeze["sim_config"])
    verified = []
    grid = [(r["seed"], r["group"]) for r in summary["groups"]]
    if len(grid) != len(set(grid)) or set(grid) != {(s, g) for s in summary["seeds"] for g in GROUPS}:
        raise ValueError("invalid seed/group grid")
    for row in summary["groups"]:
        location = results / str(row["seed"]) / row["group"]
        checkpoint = location / "selected.pt"
        if file_hash(checkpoint) != row["selected_sha256"] or row["test_starts_sha256"] != manifests["test"]["sha256"]:
            raise ValueError(f"checkpoint or fixed test panel changed: {location}")
        candidate = load_policy(checkpoint, expected_config=config)
        observed, _ = evaluate(candidate.actor, candidate.spec, config, manifests["test"], freeze["target"])
        recorded = json.loads((location / "test.json").read_text())
        for report in (observed, recorded):
            report["budget"].pop("wall_seconds")
            for episode in report["episodes"]:
                episode.pop("wall_seconds")
        if observed != recorded:
            raise ValueError(f"fixed-test outcomes or budgets changed: {location}")
        verified.append(dict(seed=row["seed"], group=row["group"], episodes=observed["n_episodes"],
                             checkpoint_sha256=row["selected_sha256"], test_starts_sha256=manifests["test"]["sha256"],
                             test_report_sha256=file_hash(location / "test.json"), freeze_sha256=freeze_sha256))
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="freeze source simulator data, target Mock data and common starts")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--target", choices=["mock_ksp", "simulator"], default="mock_ksp")
    prep.add_argument("--episodes", type=int, default=4)
    prep.add_argument("--eval-episodes", type=int, default=3)
    prep.add_argument("--data-seed", type=int, default=417)
    train = sub.add_parser("run", help="train and evaluate A/B/C/D against the supplied freeze receipt")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--freeze-sha256", required=True)
    train.add_argument("--out", type=Path, required=True)
    train.add_argument("--seeds", type=int, nargs="+", default=[31, 32, 33])
    for name in ("rounds", "pretrain_updates", "updates_per_round", "batch", "width", "horizon"):
        train.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(Settings(), name))
    check = sub.add_parser("verify", help="reload exported weights and reproduce every fixed-test episode")
    check.add_argument("--data", type=Path, required=True)
    check.add_argument("--freeze-sha256", required=True)
    check.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        print(prepare(args.out, args.episodes, args.eval_episodes, args.data_seed, args.target))
    elif args.command == "verify":
        print(json.dumps(verify(args.data, args.results, args.freeze_sha256)))
    else:
        settings = Settings(**{key: getattr(args, key) for key in vars(Settings()) if hasattr(args, key)})
        run(args.data, args.out, freeze_sha256=args.freeze_sha256, seeds=args.seeds, settings=settings)
        print(args.out / "summary.json")


if __name__ == "__main__":
    main()
