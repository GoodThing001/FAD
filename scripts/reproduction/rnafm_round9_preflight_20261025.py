"""Label-free resource and official RNA-FM loading checks for round nine."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/rnafm_round9_20261025/preflight"
EXTERNAL = ROOT / "external/rnafm_round9_20261025"
CODE_COMMIT = "348951516e0963d22bbb33b3c9fc18c89081d38e"
WEIGHT_REVISION = "43aa1f5f069e636e275159861fc35ce44b552d7a"
WEIGHT_SHA256 = "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99"
WEIGHT_URL = f"https://huggingface.co/cuhkaih/rnafm/resolve/{WEIGHT_REVISION}/RNA-FM_pretrained.pth"
POSITIONS = [115, 116, 117, 118, 119, 133, 134, 135, 136, 137, 138, 139]


def write(name: str, value: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(value, ensure_ascii=False), flush=True)


def resources() -> None:
    import psutil
    import torch
    packages = {}
    for package in ("torch", "numpy", "pandas", "scikit-learn", "scipy", "xgboost", "catboost", "ptflops"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    active = []
    for process in psutil.process_iter(["cmdline"]):
        command = " ".join(process.info["cmdline"] or [])
        if str(ROOT) in command and ("run_experiment.py" in command or "joblib" in command):
            active.append({"pid": process.pid, "command": command[:220]})
    write("resources.json", {"checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
          "python": sys.version, "executable": sys.executable, "platform": platform.platform(),
          "logical_cpus": os.cpu_count(), "load": os.getloadavg(),
          "memory_available_gib": psutil.virtual_memory().available/2**30,
          "disk_free_gib": psutil.disk_usage(ROOT).free/2**30,
          "gpus_csv": gpu.stdout.strip(), "packages": packages,
          "cuda_available": torch.cuda.is_available(), "torch_cuda": torch.version.cuda,
          "torch_architectures": torch.cuda.get_arch_list(), "active_project_training": active})


def download(url: str, destination: Path) -> str:
    digest = hashlib.sha256()
    if destination.exists():
        with destination.open("rb") as source:
            for block in iter(lambda: source.read(4*1024*1024), b""):
                digest.update(block)
    else:
        temporary = destination.with_suffix(destination.suffix+".part")
        with urllib.request.urlopen(url, timeout=60) as source, temporary.open("wb") as target:
            for block in iter(lambda: source.read(4*1024*1024), b""):
                target.write(block)
                digest.update(block)
        temporary.replace(destination)
    return digest.hexdigest()


def prepare() -> None:
    EXTERNAL.mkdir(parents=True, exist_ok=True)
    source_url = f"https://codeload.github.com/ml4bio/RNA-FM/zip/{CODE_COMMIT}"
    archive = EXTERNAL / f"RNA-FM-{CODE_COMMIT}.zip"
    download(source_url, archive)
    source = EXTERNAL / f"RNA-FM-{CODE_COMMIT}"
    if not source.exists():
        with zipfile.ZipFile(archive) as package:
            package.extractall(EXTERNAL)
    weight = EXTERNAL / "RNA-FM_pretrained.pth"
    started = time.perf_counter()
    digest = download(WEIGHT_URL, weight)
    if digest != WEIGHT_SHA256:
        raise ValueError("official weight checksum does not match published weight")
    write("official_assets.json", {"source_repository": "https://github.com/ml4bio/RNA-FM",
          "source_commit": CODE_COMMIT, "source_path": str(source.relative_to(ROOT)),
          "weight_repository": "cuhkaih/rnafm", "weight_revision": WEIGHT_REVISION,
          "weight_url": WEIGHT_URL, "weight_sha256": digest,
          "weight_bytes": weight.stat().st_size, "weight_path": str(weight.relative_to(ROOT)),
          "download_or_verification_seconds": time.perf_counter()-started,
          "status": "PUBLIC_WEIGHT_VERIFIED", "old_project_checkpoint_used": False})


def forward() -> None:
    import torch
    assets = json.loads((OUT / "official_assets.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / assets["source_path"]))
    import fm
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    samples = []
    with (ROOT / "data/latest_20261021/dataset.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            samples.append((row["candidate_id"], row["Sequence"]))
            if len(samples) == 4:
                break
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for this resource feasibility check")
    device = torch.device("cuda:0")
    if not (ROOT / assets["weight_path"]).is_file():
        raise FileNotFoundError("locked official RNA-FM weight is missing")
    started = time.perf_counter()
    with torch.serialization.safe_globals([argparse.Namespace]):
        model, alphabet = fm.pretrained.rna_fm_t12(str(ROOT / assets["weight_path"]))
    load_seconds = time.perf_counter()-started
    model.requires_grad_(False)
    model.eval().to(device)
    _, _, tokens = alphabet.get_batch_converter()(samples)
    assert tokens.shape == (4, 151)
    for sequence_index, (_, sequence) in enumerate(samples):
        for position in POSITIONS:
            assert alphabet.get_tok(tokens[sequence_index, position].item()) == sequence[position-1]
    tokens = tokens.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        single = model(tokens[:1], repr_layers=[12], return_contacts=False)["representations"][12]
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        first = model(tokens, repr_layers=[12], return_contacts=False)["representations"][12]
        torch.cuda.synchronize(device)
        batch_seconds = time.perf_counter()-started
        repeat = model(tokens, repr_layers=[12], return_contacts=False)["representations"][12]
    ordered = first[:, POSITIONS, :].reshape(4, -1)
    pooled = torch.cat((first[:, 115:120].mean(1), first[:, 133:140].mean(1)), 1)
    assert ordered.shape == (4, 7680) and pooled.shape == (4, 1280)
    assert torch.isfinite(ordered).all() and torch.isfinite(pooled).all()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    args = model.args
    peak_mib = torch.cuda.max_memory_allocated(device)/2**20
    repeat_difference = (first-repeat).abs().max().item()
    batch_difference = (first[:1]-single).abs().max().item()
    assert repeat_difference <= 1e-6 and batch_difference <= 1e-4
    del first, repeat, single, ordered, pooled, model
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(20261025)
    random_model = fm.BioBertModel(args, alphabet)
    assert sum(parameter.numel() for parameter in random_model.parameters()) == parameters
    random_model.requires_grad_(False)
    random_model.eval().to(device)
    with torch.inference_mode():
        random = random_model(tokens[:1], repr_layers=[12], return_contacts=False)["representations"][12]
    assert random.shape == (1, 151, 640) and torch.isfinite(random).all()
    write("forward_check.json", {"status": "PASS_LABEL_FREE", "label_values_used": False,
          "samples": [sample[0] for sample in samples], "training_performed": False,
          "source_version": fm.__version__, "source_path": fm.__file__,
          "parameters": parameters, "layers": args.layers, "embedding_dimension": args.embed_dim,
          "precision": "float32; TF32 disabled", "token_shape": [4, 151],
          "ordered_shape": [4, 7680], "pooled_shape": [4, 1280],
          "load_seconds": load_seconds, "warm_batch4_seconds": batch_seconds,
          "peak_allocated_mib": peak_mib, "repeat_max_abs_difference": repeat_difference,
          "single_vs_batch_max_abs_difference": batch_difference,
          "random_initialization_seed": 20261025, "random_same_architecture_forward": "PASS",
          "projected_2004_two_encoder_seconds_excluding_io": batch_seconds/4*2004*2})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("resources", "prepare", "forward"))
    args = parser.parse_args()
    {"resources": resources, "prepare": prepare, "forward": forward}[args.mode]()


if __name__ == "__main__":
    main()
