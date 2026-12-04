"""Check the published U08 source bytes and experiment identities without a GPU."""
import hashlib
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RUNS = REPO / "outputs"
BUNDLE_SHA256 = "2a84717b6215d6210607726d70a2e90c561df22e6fa50d93967d4b47b5c503f9"


def read(file):
    return json.loads(file.read_bytes())


def check(file, expected):
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"{file}: expected {expected}, got {digest}")


def main():
    seen = read(REPO / "configs/memoir_u08_b4_val_seen_20261205.json")
    method_file = RUNS / "memoir-spl-budget-20261204/full/access/SR2-20261204-U08/method.json"
    check(method_file, seen["original_method_sha256"])
    method = read(method_file)
    for path, expected in method["sources"].items():
        check(RUNS / path, expected)
    runtime = read(HERE / "runtime.json")
    if runtime["source_commit"] != seen["source_commit"]:
        raise ValueError("Recorded runtime differs from the configured Memoir revision")
    for path, expected in runtime["helper_sha256"].items():
        check(RUNS / path, expected)
    for name in ("memoir-u08-matrix-20261204", "memoir-u08-speed-r2-20261205",
                 "memoir-u08-speed-r3-20261205"):
        run = RUNS / name
        protocol = read(run / "protocol.json")
        for path, expected in protocol.get("binding_files", protocol["runner_files"]).items():
            check(run / path, expected)
    model = json.dumps(method["model_identity"], sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(model).hexdigest() != seen["composite_checkpoint_sha256"]:
        raise ValueError("Model identity differs between the seen and unseen runs")
    bundle = HERE / "runtime.bundle"
    check(bundle, BUNDLE_SHA256)
    heads = subprocess.check_output(["git", "bundle", "list-heads", bundle], text=True).split()
    if heads != [seen["source_commit"], "HEAD"]:
        raise ValueError("Memoir runtime commit differs from the evaluated commit")
    print("U08 source hashes, batch protocols, fixed weights identity and runtime bundle verified.")


if __name__ == "__main__":
    main()
