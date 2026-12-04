"""Evaluate a frozen U08 policy on all native val_seen tours, for one inference seed."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RUNS = Path(os.environ.get("U08_RUNS", "/home/xxl/runs"))
METHOD = RUNS/"memoir-spl-budget-20261204/full/access/SR2-20261204-U08/method.json"


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def apply_settings(fn, edits, **settings):
    source = inspect.getsource(fn)
    for original, replacement in edits:
        if source.count(original) != 1:
            raise RuntimeError(f"Unexpected frozen source for {fn.__name__}: {original}")
        source = source.replace(original, replacement)
    scope = dict(fn.__globals__, **settings)
    exec(compile(source, inspect.getfile(fn), "exec"), scope)
    return scope[fn.__name__]


def load_model(cfg):
    assert sha(METHOD) == cfg["original_method_sha256"]
    method = load(METHOD)
    assert method["model_identity"] == cfg["model_identity"]
    assert method["composite_checkpoint_sha256"] == cfg["composite_checkpoint_sha256"]
    assert all(sha(RUNS / k) == h for k, h in method["runtime"].items())
    source = RUNS / "memoir-world-sampling-20261203"
    sys.path[:0] = [str(source), str(RUNS / "memoir-branch-outcome-20261203/collector")]
    spec = importlib.util.spec_from_file_location("u08_frozen", source / "run.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def with_tour_metrics(env, evaluate, out):
    """Use the weighting, episode boundaries and distance function from Memoir train_ir2r.valid."""
    from nav_src.envs.eval_utils import compute_tour_ndtw

    def score(predictions):
        scores, detail = evaluate(predictions)
        indices = {key: i for i, key in enumerate(detail["instr_id"])}
        tours = []
        for scene, scene_tours in env.tour_data.items():
            for number, ids in enumerate(scene_tours):
                pred, ref = [], []
                sr_sum = spl_sum = weight_sum = 0.0
                for pos, key in enumerate(ids):
                    j = indices[key]
                    nodes = [(n[0], pred) for n in detail["agent_path"][j]]
                    nodes.extend((n, ref) for n in detail["gt_path"][j])
                    for node, target in nodes:
                        target.append(dict(position=env.hash_node_map[scene + "_" + node], episode_id=pos))
                    length = detail["gt_length"][j]
                    weight = max(length, detail["trajectory_lengths"][j]) / length
                    weight_sum += weight
                    sr_sum += weight * detail["success"][j]
                    spl_sum += weight * detail["spl"][j]
                ndtw = compute_tour_ndtw(pred, ref, lambda x,y: env.hash_distance_map[x[0]*100000+y[0]])
                tours.append({"scene":scene, "tour":number, "members":len(ids), "t-sr":sr_sum/weight_sum,
                              "t-spl":spl_sum/weight_sum, "t-nDTW":float(ndtw)})
        for metric in ("t-sr","t-spl","t-nDTW"):
            scores[metric] = 100*sum(r["members"]*r[metric] for r in tours)/len(indices)
        (out / "tour-metrics.json").write_text(json.dumps(tours,allow_nan=False))
        return scores, detail
    return score


def main(config, seed):
    cfg = load(config)
    assert cfg["split"] == "val_seen" and cfg["batch_size"] == 4 and seed in cfg["seeds"]
    assert os.environ["PYTHONHASHSEED"] == "0" and os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "3"
    out = RUNS / "memoir-u08-seen-b4-20261205" / "official" / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=False)
    model = load_model(cfg)
    core = model.core
    assert model.mc.SECOND_SEED == cfg["second_replica_seed_offset"] and core.SHA == cfg["source_commit"]
    model.mc.SECOND_SEED += seed
    events = model.bind()
    configure = apply_settings(core.configure, [("batch_size=2,seed=0","batch_size=4,seed=SEED")], SEED=seed)
    args, contract = configure(out)
    assert args.seed == seed and args.batch_size == 4 and args.max_pairs == 10 and args.look_ahead_steps == 5
    # The training contract pins only some splits. Use the frozen complete seen manifest as well.
    assert all(contract["assets"][k] == v for k,v in cfg["assets"].items() if k in contract["assets"])
    envfn = apply_settings(core.environment, [
        ("split='val_unseen' if official else 'train'", "split='val_seen'"),
        ("2349 if official else 4", "1011 if official else 4"),
        ("batch_size=2", "batch_size=4"), ("seed=0", "seed=SEED"),
    ], SEED=seed)
    env, ids, assets = envfn(args, dict(contract, assets=cfg["assets"]), True)
    assert env.seed == seed and env.batch_size == 4 and len(env.full_data) == cfg["tours"]
    assert core.digest(sorted(ids)) == cfg["member_ids_sha256"] and assets == cfg["assets"]
    assert len(ids) == cfg["instructions"] and len(env.tour_data) == cfg["scenes"]
    agents = core.models(args, env)
    adapter = core.load_adapter(core.ADAPTER,"cuda",expected_base_sha256=core.BASE_SHA)
    navigate = apply_settings(model.run_navigation, [
        ("core.seed_all(0)", "core.seed_all(SEED)"), ("split=split,seed=0", "split=split,seed=SEED"),
        ("max_pairs=10,batch_size=2", "max_pairs=10,batch_size=4"),
    ], SEED=seed)
    env.eval_metrics = with_tour_metrics(env, env.eval_metrics, out)
    core.write(out/"execution.json", dict(config_sha256=sha(config),runner_sha256=sha(Path(__file__)),
               model_identity=cfg["model_identity"],execution_seeds=[seed,model.mc.SECOND_SEED],
               tour_scorer_sha256=sha(core.SOURCE/"nav_src/envs/eval_utils.py")))
    navigate(*agents, adapter, env, ids, out, 2, assets, "val_seen", "val_seen")
    core.write(out/"teacher-diagnostic.json",events)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("seed", type=int, choices=(0,1,2))
    options=cli.parse_args()
    main(options.config.resolve(), options.seed)
