"""Read-only component swaps for the Loop-3000 / IR2R-6004 comparison."""
import hashlib
import json
from pathlib import Path

import torch


ARMS = {
    "author_pre": ("initial", "initial"),
    "author_post": ("initial", "post"),
    "post_pre": ("post", "initial"),
    "post_post": ("post", "post"),
}
ENCODER_PREFIXES = ("embeddings.", "lang_encoder.", "img_embeddings.")
WORLD_PREFIXES = ("lang_init.", "prior.", "posterior.", "to_vis_embed.", "to_reward.", "obs_transform.")
LOOP_BUFFER = "prior._loop_iterations"
INITIAL_FILE = "e623612f9622d6ac521eb2db668975edb7a9a24c159a1456fe2c6edef7525083"
INITIAL_MODEL = "407d4ddb2fed34eb2166417313961530df9e9174ce21fac53df2960f25ab4313"
EXPERIMENT = "4b588daa623c869f5d3d39f68f0957ebd0425404f8d9aa507a7070fc99c2d479"
IDENTITY = "a23f2ea21b8fa0c3391ba35b9090f0aeb7b8fba99b313474aa3de9a507893005"
RETAINED_ID = "step-000000006004-f52cc307ea744e48a75d4d84a1fc1946"
RETAINED_STATE = "0ff58edfc78023b68f7ebb785113d987d2ea1e1ff4a99ab920eeb5d33b0a8658"
EVALUATED_ID = "step-000000006004-7d915265e4dc410fb946a00499eecc7e"
EVALUATED_STATE = "eef8dde7e12eeea92e6cce3ea177e7dfc9a74472bfaa436f88c3461b6cd184fd"
EVALUATED_REPORT = "1b9e1dfe081097c1019ddc37380c8ca5278980122de25c9f21f3c339ae315cd5"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_sha(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def load(path):
    return torch.load(path, mmap=True, map_location="cpu", weights_only=True)


def tensor_records(state):
    records = {}
    for key, t in state.items():
        raw = memoryview(t.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()).cast("B")
        records[key] = dict(shape=list(t.shape), dtype=str(t.dtype), sha256=hashlib.sha256(raw).hexdigest())
    return records


def partition_hashes(records, groups):
    return {k: json_sha({name: records[name] for name in names}) for k, names in groups.items()}


def compose_arm(training_root, snapshot, arm):
    require(arm in ARMS, f"Unknown arm {arm}")
    source = Path(training_root)
    run = source / "run/ir2r-b2"
    snapshot = Path(snapshot)
    if snapshot.name == "state.pt":
        snapshot = snapshot.parent
    if not snapshot.is_absolute() and not snapshot.is_dir():
        snapshot = run / "checkpoints/snapshots" / snapshot
    base_file = source / "initial/full-model.pt"
    state_file = snapshot / "state.pt"
    identity = json.loads((run / "identity.json").read_bytes())
    require(json_sha(identity) == IDENTITY and identity["experiment_id"] == EXPERIMENT, "Wrong training identity")
    require(file_sha(base_file) == INITIAL_FILE, "Incorrect initial model file")
    manifest_path = snapshot / "manifest.json"
    manifest_sha = file_sha(manifest_path)
    manifest = json.loads(manifest_path.read_bytes())
    require((snapshot / "COMMITTED").read_text().strip() == manifest_sha and manifest["step"] == 6004
            and manifest["checkpoint_id"] == RETAINED_ID and manifest["is_best"] is True
            and manifest["run_id"] == identity["store_id"], "Wrong 6004 snapshot commit")
    state_sha = file_sha(state_file)
    require(state_sha == manifest["files"]["state.pt"]["sha256"] == RETAINED_STATE, "Wrong 6004 state file")
    require(file_sha(snapshot / "head.pt") == manifest["files"]["head.pt"]["sha256"], "Snapshot head checksum mismatch")
    head = load(snapshot / "head.pt")
    require(head["pretrain_model_sha256"] == INITIAL_FILE and head["experiment_id"] == EXPERIMENT,
            "Snapshot initialized from a different run")
    state = load(state_file)
    p = state["progress"]
    require(state["schema"] == "memoir-drama-ir2r-strict-tour-v1" and state["identity_sha256"] == IDENTITY
            and state["strict_resume_supported"] and state["step"] == p["completed_updates"] == p["best_step"] == 6004,
            "Snapshot runtime or step differs")
    result = p["history"][-1]
    require(result["step"] == 6004 and result["status"] == "completed" and result["ordinal"] == 11
            and result["checkpoint"]["id"] == EVALUATED_ID and result["checkpoint"]["state_sha256"] == EVALUATED_STATE
            and result["report_sha256"] == EVALUATED_REPORT, "Missing evaluation link for the retained best")
    base, delta = load(base_file), state["trainable_state"]
    base_records = tensor_records(base)
    require(json_sha(base_records) == INITIAL_MODEL, "Wrong initial tensor state")
    encoders = {name for name in base if name.startswith(ENCODER_PREFIXES)}
    world = {name for name in base if name.startswith(WORLD_PREFIXES)}
    navigation = set(base) - encoders - world
    require((len(encoders), len(navigation), len(world)) == (186, 366, 82), "Wrong model partition")
    groups = {"frozen_encoders": encoders, "navigation": navigation, "world": world}
    initial_parts = partition_hashes(base_records, groups)
    require(initial_parts == identity["contract"]["model_audit"]["partition_sha256"], "Wrong initial partition")
    require(set(delta) == navigation | world and
            {k for k, flag in state["requires_grad"].items() if not flag} == encoders and
            {k for k, flag in state["requires_grad"].items() if flag} == set(delta) - {LOOP_BUFFER},
            "Delta does not preserve exact frozen encoder partition")
    require(int(base[LOOP_BUFFER].item()) == int(delta[LOOP_BUFFER].item()) == 2, "Wrong Loop iteration count")
    require(all(delta[k].shape == base[k].shape and delta[k].dtype == base[k].dtype for k in delta),
            "Posttraining tensor shape or dtype mismatch")
    delta_records = tensor_records(delta)
    source_parts = partition_hashes({**base_records, **delta_records}, groups)
    require(source_parts["world"] != initial_parts["world"] and source_parts["navigation"] != initial_parts["navigation"],
            "A posttraining component did not change")
    verified_original = False
    original = snapshot.parent / EVALUATED_ID / "state.pt"
    if original.is_file():
        require(file_sha(original) == EVALUATED_STATE, "Evaluated state checksum differs")
        require(tensor_records(load(original)["trainable_state"]) == delta_records, "Weights differ after evaluation")
        verified_original = True
    policy_version, world_version = ARMS[arm]
    updated = (navigation if policy_version == "post" else set()) | (world if world_version == "post" else set())
    # Use the initial model's key order for all four methods.
    mixed = {key: delta[key] if key in updated else val for key, val in base.items()}
    mixed_records = {key: delta_records[key] if key in updated else val for key, val in base_records.items()}
    parts = partition_hashes(mixed_records, groups)
    expected = {"frozen_encoders": initial_parts["frozen_encoders"],
                "navigation": (source_parts if policy_version == "post" else initial_parts)["navigation"],
                "world": (source_parts if world_version == "post" else initial_parts)["world"]}
    require(parts == expected, "Crossed model does not have the specified partitions")
    receipt = dict(arm=arm, tensor_count=len(mixed), composite_tensor_state_sha256=json_sha(mixed_records),
                   partition_sha256=parts, frozen_encoders_unchanged=True,
                   partition_counts={key: len(names) for key, names in groups.items()},
                   policy_source=policy_version, world_source=world_version, composer_sha256=file_sha(__file__),
                   source_partition_sha256={"initial": initial_parts, "post": source_parts},
                   sources=dict(initial_path=str(base_file), initial_sha256=INITIAL_FILE,
                                initial_tensor_sha256=INITIAL_MODEL, retained_path=str(state_file),
                                retained_id=RETAINED_ID, retained_sha256=state_sha, manifest_sha256=manifest_sha,
                                evaluated_id=EVALUATED_ID, evaluated_state_sha256=EVALUATED_STATE,
                                evaluated_report_sha256=EVALUATED_REPORT, training_experiment=EXPERIMENT,
                                training_identity_sha256=IDENTITY,
                                directly_compared_pre_and_post_evaluation_snapshots=verified_original))
    return mixed, receipt
