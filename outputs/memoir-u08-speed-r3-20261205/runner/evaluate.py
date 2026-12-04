"""Run one frozen native U08 evaluation at a specified number of simulator slots."""
import time
PROCESS_START = time.monotonic()
import argparse
from collections import defaultdict
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT.parent
U08 = RUNS / "memoir-spl-budget-20261204/full"
METHOD = U08 / "access/SR2-20261204-U08/method.json"
METHOD_SHA = "5c0bef997aaa57561ba89c98c26fb475d4255cf03e03335f826d1f16c78a9222"


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original():
    assert sha(METHOD) == METHOD_SHA
    m = read(METHOD)
    assert all(sha(RUNS / k) == v for k, v in m["runtime"].items())
    source = RUNS / "memoir-world-sampling-20261203"
    sys.path[:0] = [str(source), str(RUNS / "memoir-branch-outcome-20261203/collector")]
    spec = importlib.util.spec_from_file_location("frozen_u08", source / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, m


def patch_function(fn, changes, **extra):
    text = inspect.getsource(fn)
    for before, after in changes:
        assert text.count(before) == 1, (fn.__name__, before)
        text = text.replace(before, after)
    scope = dict(fn.__globals__, **extra)
    exec(compile(text, inspect.getfile(fn), "exec"), scope)
    return scope[fn.__name__]


def select_tours(all_tours, mode, core):
    if mode == "full":
        return all_tours
    if mode == "panel":
        return {s: [t[:6] for t in tours] for s, tours in all_tours.items()}
    allowed = read(core.SOURCE / "configs/drama-split.json")["train_fit"]
    train = defaultdict(list)
    selected = [(s, t) for s in sorted(allowed) for t in all_tours[s]][:33]
    for scan, tour in selected:
        train[scan].append(tour[:2])
    return dict(train)


def execute(batch, mode):
    assert os.environ["PYTHONHASHSEED"] == "0"
    assert os.environ["OMP_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] == "3"
    assert batch in (1, 2, 4, 8, 16, 32)
    if mode == "panel":
        assert batch in (8, 16, 32)
    model, method = original()
    core = model.core
    expected = {"train":66, "panel":198, "full":2349}[mode]
    label = {"train":"T", "panel":"P", "full":"F"}[mode]
    cell = f"U08SPD3-20261205-{label}{batch:02d}"
    out = ROOT / ("smoke" if mode == "train" else "official") / cell
    if mode != "train":
        registration = ROOT / "access" / cell / "registration.json"
        receipt = read(registration)
        for key, value in dict(access_id=cell, batch_size=batch, seed=0, expected_episodes=expected,
                               replica_seeds=[0,37591], original_method_sha256=METHOD_SHA,
                               checkpoint_sha256=core.CHECKPOINT_SHA, source_commit=core.SHA).items():
            assert receipt[key] == value, key
        assert {"runner/evaluate.py","runner/run.sh","runner/schedule.py"} <= receipt["runner_files"].keys()
        assert all(sha(ROOT / k) == v for k, v in receipt["runner_files"].items())
    out.mkdir(parents=True, exist_ok=False)
    if mode != "train":
        core.write(out / "execution.json", dict(receipt, registration_file_sha256=sha(registration),
                                                 model_identity=method["model_identity"]))
    events = model.bind()
    configure = patch_function(core.configure, [("batch_size=2", "batch_size=BATCH")], BATCH=batch)
    cfg, contract = configure(out)
    source = inspect.getsource(core.environment)
    old = source[source.index("    if not official:"):source.index("    ids=")]
    envfn = patch_function(core.environment, [(old,"    tours=selected(tours)\n"),
                          ("2349 if official else 4","EXPECTED"),("batch_size=2","batch_size=BATCH")],
                          selected=lambda t: select_tours(t,mode,core), EXPECTED=expected, BATCH=batch)
    env, ids, assets = envfn(cfg, contract, mode != "train")
    assert len(ids) == expected and len(env.full_data) == 33 and env.batch_size == cfg.batch_size == batch
    if mode != "train":
        prior = read(U08 / "official/SR2-20261204-U08/complete.json")
        assert core.digest(sorted(ids)) == receipt["member_ids_sha256"] and assets == prior["assets"]
    agents = core.models(cfg, env)
    adapter = core.load_adapter(core.ADAPTER,"cuda",expected_base_sha256=core.BASE_SHA)
    marks = {}
    class CounterReporter(core.Reporter):
        def __call__(self, *args, **kwargs):
            rows = super().__call__(*args, **kwargs)
            marks["rollout_calls"] = marks.get("rollout_calls",0) + 1
            marks["returned_instructions"] = marks.get("returned_instructions",0) + len(rows)
            return rows
    def stamp(key):
        model.torch.cuda.synchronize()
        marks[key] = time.monotonic()
    navigation = patch_function(model.run_navigation, [
        ("core.Reporter(main,len(ids))", "CounterReporter(main,len(ids))"),
        ("start=time.monotonic()", "stamp('nav_start'); start=marks['nav_start']"),
        ("    assert set(main.results)", "    stamp('nav_end')\n    assert set(main.results)"),
        ("env.eval_metrics(pred)", "env.eval_metrics(pred); stamp('score_end')"),
        ("elapsed=time.monotonic()-start", "stamp('io_end'); elapsed=marks['io_end']-start"),
        ("max_pairs=10,batch_size=2","max_pairs=10,batch_size=BATCH")
    ], BATCH=batch, stamp=stamp, marks=marks, CounterReporter=CounterReporter)
    split = "train" if mode == "train" else "val_unseen"
    navigation(*agents,adapter,env,ids,out,2,assets,split,mode)
    core.write(out / "teacher-diagnostic.json", events)
    speed = dict(batch_size=batch, split=split, mode=mode, scored_instructions=len(ids),
                 returned_instructions=marks["returned_instructions"], rollout_calls=marks["rollout_calls"],
                 setup_seconds=marks["nav_start"]-PROCESS_START,
                 navigation_seconds=marks["nav_end"]-marks["nav_start"],
                 scoring_seconds=marks["score_end"]-marks["nav_end"],
                 output_seconds=marks["io_end"]-marks["score_end"],
                 elapsed_seconds=marks["io_end"]-marks["nav_start"],
                 peak_host_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,
                 peak_reserved_mib=model.torch.cuda.max_memory_reserved()/2**20)
    core.write(out / "speed.json",speed)
    print("SPEED", json.dumps(speed), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=["train","panel","full"])
    cli.add_argument("batch", type=int, choices=(1,2,4,8,16,32))
    args = cli.parse_args()
    execute(args.batch, args.mode)
