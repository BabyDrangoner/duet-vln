"""Execute a single registered U08 inference cell; the original policy remains frozen."""
import argparse
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
SOURCE = RUNS / "memoir-world-sampling-20261203"
U08 = RUNS / "memoir-spl-budget-20261204/full"
METHOD = U08 / "access/SR2-20261204-U08/method.json"
METHOD_SHA = "5c0bef997aaa57561ba89c98c26fb475d4255cf03e03335f826d1f16c78a9222"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def original():
    assert sha(METHOD) == METHOD_SHA
    method = load(METHOD)
    assert all(sha(RUNS / p) == value for p, value in method["runtime"].items())
    sys.path[:0] = [str(SOURCE), str(RUNS / "memoir-branch-outcome-20261203/collector")]
    spec = importlib.util.spec_from_file_location("u08_original", SOURCE / "run.py")
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model, method


def with_settings(function, changes, seed):
    # Apply named configuration substitutions to the original SHA-verified
    # procedure. Fail if a replacement matches zero or multiple places.
    body = inspect.getsource(function)
    for before, after in changes:
        if body.count(before) != 1:
            raise ValueError(f"Expected a unique setting in {function.__name__}: {before}")
        body = body.replace(before, after)
    scope = dict(function.__globals__, MATRIX_SEED=seed)
    exec(compile(body, inspect.getfile(function), "exec"), scope)
    return scope[function.__name__]


def evaluate(batch, seed, smoke):
    assert os.environ["PYTHONHASHSEED"] == "0"
    assert os.environ["MKL_NUM_THREADS"] == os.environ["OMP_NUM_THREADS"] == "3"
    cell = f"U08M-20261204-B{batch}S{seed}"
    if not smoke and (batch, seed) == (2, 0):
        raise ValueError("Archived U08 provides this cell")
    model, method = original()
    core = model.core
    assert model.mc.SECOND_SEED == 37591
    model.mc.SECOND_SEED += seed
    out = ROOT / ("smoke" if smoke else "official") / cell
    if not smoke:
        path = ROOT / "access" / cell / "registration.json"
        receipt = load(path)
        assert receipt["access_id"] == cell
        assert receipt["batch_size"] == batch and receipt["seed"] == seed
        assert receipt["replica_seeds"] == [seed, model.mc.SECOND_SEED]
        assert receipt["source_commit"] == method["source_commit"] == core.SHA
        assert receipt["original_method_sha256"] == METHOD_SHA
        assert receipt["checkpoint_sha256"] == method["composite_checkpoint_sha256"] == core.CHECKPOINT_SHA
        assert all(sha(ROOT / k) == v for k, v in receipt["runner_files"].items())
        assert {"runner/evaluate.py", "runner/queue.sh"} <= receipt["runner_files"].keys()
        assert len(receipt["registration_sha256"]) == len(receipt["code_sha256"]) == 64
    out.mkdir(exist_ok=False, parents=True)
    if not smoke:
        execution = {k: receipt[k] for k in (
            "access_id", "seed", "batch_size", "replica_seeds", "code_sha256",
            "registration_sha256", "checkpoint_sha256", "budget_sha256",
            "protocol_sha256", "source_commit", "original_method_sha256")}
        execution.update(secondary_seed=model.mc.SECOND_SEED, receipt_sha256=sha(path),
                         runner_files=receipt["runner_files"], model_identity=method["model_identity"],
                         pythonhashseed=0, cpu_threads=3)
        core.write(out / "execution.json", execution)
    configure = with_settings(core.configure, [
        ("seed=0", "seed=MATRIX_SEED"),
    ], seed)
    environment = with_settings(core.environment, [
        ("seed=0", "seed=MATRIX_SEED"),
    ], seed)
    navigate = with_settings(model.run_navigation, [
        ("core.seed_all(0)", "core.seed_all(MATRIX_SEED)"),
        ("split=split,seed=0", "split=split,seed=MATRIX_SEED"),
    ], seed)
    events = model.bind()
    cfg, contract = configure(out)
    assert cfg.batch_size == batch and cfg.seed == seed
    env, ids, assets = environment(cfg, contract, not smoke)
    assert env.seed == seed and env.batch_size == batch and len(env.env.sims) == batch
    if not smoke:
        parent = load(U08 / "official/SR2-20261204-U08/complete.json")
        assert assets == parent["assets"] and core.digest(sorted(ids)) == parent["member_ids_sha256"]
        assert len(env.tour_data) == 11 and len(env.full_data) == 33
    agents = core.models(cfg, env)
    adapter = core.load_adapter(core.ADAPTER, "cuda", expected_base_sha256=core.BASE_SHA)
    split = "train" if smoke else "val_unseen"
    navigate(*agents, adapter, env, ids, out, 2, assets, split, split)
    core.write(out / "teacher-diagnostic.json", events)
    if smoke and (batch, seed) == (2, 0):
        archived = load(SOURCE / "artifacts/smoke/smoke.json")["runs"]["n2"]["paths"]
        actual = {str(p["instr_id"]): p["trajectory"] for p in load(out / "predictions.json")}
        assert actual == archived, "U08 compatibility test failed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("batch", type=int, choices=(2,))
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--train-smoke", action="store_true")
    args = parser.parse_args()
    evaluate(args.batch, args.seed, args.train_smoke)
