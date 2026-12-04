"""Fit a small STOP residual on frozen decisions collected over official IR2R train."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from torch.nn import functional as F

from stop_module import FEATURE_DIM, FEATURE_SCHEMA, StopResidual


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def save_torch(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        torch.save(data, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def emit(event, values):
    print(event, json.dumps(values, sort_keys=True), flush=True)


def load_data(root):
    marker = root / "complete.json"
    metadata = json.loads(marker.read_text())
    expected = metadata["expected_instructions"]
    if expected != 14025 or metadata["completed_instructions"] != expected or metadata["sampled_instructions"] != expected:
        raise ValueError("fit requires sampled decisions from every official full-train tour instruction")
    if metadata["coverage"]["scans"] != 61 or metadata["coverage"]["tours"] != 183:
        raise ValueError("fit requires complete 61-scene 183-tour collection")
    base_sha = metadata["base_sha256"]
    if len(base_sha) != 64 or any(c not in "0123456789abcdef" for c in base_sha):
        raise ValueError("full-train completion marker lacks base checkpoint identity")
    keys = ("features", "base_margin", "teacher_margin", "goal_distance", "exact_goal")
    rows = {k: [] for k in keys}
    manifest = {"complete.json": digest(marker)}
    instruction_ids = set()
    paths = sorted(root.glob("shard-*.pt"))
    if len(paths) != metadata["shards"]:
        raise ValueError("missing or extra collection shard")
    for ordinal, path in enumerate(paths):
        if path.name != f"shard-{ordinal:04}.pt":
            raise ValueError("non-contiguous collection shards")
        manifest[path.name] = digest(path)
        shard = torch.load(path, map_location="cpu", weights_only=True)
        n = len(shard["features"])
        if len(shard["instr_id"]) != n:
            raise ValueError(f"decision records missing instruction IDs in {path}")
        instruction_ids.update(shard["instr_id"])
        if shard["features"].shape != (n, FEATURE_DIM):
            raise ValueError(f"invalid features in {path}")
        for k in keys:
            tensor = shard[k]
            if k != "features" and tensor.shape != (n,):
                raise ValueError(f"invalid {k} shape in {path}")
            if not tensor.isfinite().all() or (k == "goal_distance" and tensor.min() < 0):
                raise ValueError(f"invalid {k} in {path}")
            if k == "exact_goal" and not ((tensor == 0) | (tensor == 1)).all():
                raise ValueError(f"invalid exact_goal labels in {path}")
            dtype = torch.float16 if k == "features" else torch.float32
            rows[k].append(tensor.to(torch.bool if k == "exact_goal" else dtype))
    if not rows["features"]:
        raise ValueError("no train decision shards")
    data = {k: torch.cat(rows.pop(k)) for k in keys}
    member_bytes = json.dumps(sorted(instruction_ids), separators=(",", ":"), allow_nan=False).encode()
    if (len(data["features"]) != metadata["decision_counts"]["rows"] or
            len(instruction_ids) != expected or hashlib.sha256(member_bytes).hexdigest() != metadata["member_ids_sha256"]):
        raise ValueError("shards do not cover the original complete full-train decision set")
    return data, manifest, base_sha


def groups(data):
    margin, teacher = data["base_margin"], data["teacher_margin"]
    distance = data["goal_distance"]
    # Fused STOP has index 0, so an exact tie chooses STOP.
    positives = data["exact_goal"] & (teacher >= 0) & (margin < 0)
    outside = distance >= 3
    hard = outside & ((distance <= 5) | (margin.abs() <= 2))
    return positives, hard


def draw(indices, size, generator):
    return indices[torch.randint(len(indices), (size,), generator=generator)]


def train_epoch(model, optimizer, data, args, epoch, positives, hard):
    generator = torch.Generator().manual_seed(args.seed + epoch)
    n = len(positives)
    permutation = torch.randperm(n, generator=generator)
    pos_ids, neg_ids = positives.nonzero().flatten(), hard.nonzero().flatten()
    reserve = max(1, args.batch_size // 8)
    replay_batch = args.batch_size - 2 * reserve
    totals = dict(loss=0., positive=0., negative=0., retention=0.)
    batches = 0
    for replay_ids in permutation.split(replay_batch):
        plus = draw(pos_ids, reserve, generator)
        minus = draw(neg_ids, reserve, generator)
        ids = torch.cat((replay_ids, plus, minus))
        feats = data["features"][ids].to(args.device, dtype=torch.float32)
        base = data["base_margin"][ids].to(args.device)
        teacher = data["teacher_margin"][ids].to(args.device)
        positive = positives[ids].to(args.device)
        negative = hard[ids].to(args.device)
        delta = model(feats)
        revised = base + delta
        # Only exact goals at which the two policies disagree get a positive target.
        # A capped teacher margin keeps high teacher confidence from dominating.
        pos_gap = (teacher[positive].clamp(0.1, 0.75) - revised[positive]).relu()
        pos_loss = F.smooth_l1_loss(pos_gap, torch.zeros_like(pos_gap), beta=0.5)
        # Preserve at least 0.25 logit MOVE margin when the base had it, and
        # forbid further promotion of STOP when the base already approached STOP.
        allowed_delta = (-base[negative] - 0.25).clamp_min(0)
        neg_gap = (delta[negative] - allowed_delta).relu()
        neg_loss = neg_gap.square().mean()
        keep = ~positive[:len(replay_ids)]
        replay_delta = delta[:len(replay_ids)][keep]
        # Retain scores on ordinary decisions including ambiguous in-radius states.
        keep_loss = replay_delta.square().sum() / keep.sum().clamp_min(1)
        loss = pos_loss + 4 * neg_loss + 2 * keep_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        batches += 1
        for key, val in zip(totals, (loss, pos_loss, neg_loss, keep_loss)):
            totals[key] += val.detach().item()
    return {k: v / batches for k, v in totals.items()}, batches


@torch.no_grad()
def diagnostics(model, data, device, batch_size):
    chunks = [model(x.to(device, dtype=torch.float32)).cpu() for x in data["features"].split(batch_size)]
    delta = torch.cat(chunks)
    baseline = data["base_margin"] >= 0
    pred = (data["base_margin"] + delta) >= 0
    exact = data["exact_goal"]
    outside = data["goal_distance"] >= 3
    target, hard = groups(data)
    return {"target_count": int(target.sum()), "target_recovered": int((target & pred).sum()),
            "exact_base_stops_lost": int((exact & baseline & ~pred).sum()),
            "outside_count": int(outside.sum()), "outside_new_stops": int((outside & ~baseline & pred).sum()),
            "outside_stops_removed": int((outside & baseline & ~pred).sum()),
            "hard_negative_count": int(hard.sum()), "mean_abs_delta": delta.abs().mean().item()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 8 or args.epochs < 1:
        raise ValueError("require batch-size >= 8 and epochs >= 1")
    args.out.mkdir(exist_ok=True, parents=True)
    ckpt = args.out / "last.pt"
    if ckpt.exists() != args.resume:
        raise ValueError("existing checkpoint requires --resume; --resume requires last.pt")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    data, manifest, base_sha = load_data(args.data)
    positives, hard = groups(data)
    if not positives.any() or not hard.any():
        raise ValueError("full train data contains no usable teacher disagreements or no hard negatives")
    src = Path(__file__).resolve()
    model_config = {"hidden_size": 16, "bound": 1.5}
    identity = {"schema": FEATURE_SCHEMA, "base_sha256": base_sha,
                "code_sha256": [digest(src), digest(src.with_name("stop_module.py"))],
                "data_sha256": manifest, "model_config": model_config, "epochs": args.epochs,
                "batch_size": args.batch_size, "lr": args.lr, "seed": args.seed, "device": args.device}
    model = StopResidual(**model_config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epoch0 = updates = 0
    cuda = torch.device(args.device).type == "cuda"
    if args.resume:
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        if state["identity"] != identity:
            raise ValueError("training identity changed across resume")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        epoch0, updates = state["epoch"], state["updates"]
    emit("STOP_FIT_START", {"rows": len(positives), "epochs_completed": epoch0,
                            "epochs": args.epochs, "batch_size": args.batch_size,
                            "trainable_parameters": sum(v.numel() for v in model.parameters()),
                            "positives": int(positives.sum()), "hard_negatives": int(hard.sum())})
    for epoch in range(epoch0 + 1, args.epochs + 1):
        losses, iterations = train_epoch(model, optimizer, data, args, epoch, positives, hard)
        updates += iterations
        measures = diagnostics(model, data, args.device, args.batch_size)
        status = {"epoch": epoch, "updates": updates, **losses, **measures,
                  "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20 if cuda else 0}
        state = {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                 "python_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if cuda else None,
                 "epoch": epoch, "updates": updates, "diagnostic": status}
        save_torch(ckpt, state)
        emit("STOP_FIT_EPOCH", status)
    export = {"version": 1, "schema": FEATURE_SCHEMA, "base_sha256": base_sha,
              "model_config": model_config, "model": model.state_dict(),
              "full_training_checkpoint_sha256": digest(ckpt)}
    save_torch(args.out / "adapter.pt", export)
    emit("STOP_FIT_DONE", {"epoch": args.epochs, "updates": updates,
                           "adapter_sha256": digest(args.out / "adapter.pt")})


if __name__ == "__main__":
    main()
