"""sft and dpo on modal. run from the repo root; local src/, configs/, data/, pairs/ get copied in.

  modal run modal_app.py::prepare_data
  modal run modal_app.py::train --limit 20
  modal run --detach modal_app.py::train
  modal run modal_app.py::merge --sft-output-dir /vol/ckpt/sft_limit_test --checkpoint final --output-dir /vol/ckpt/sft_merged_limit_test
  modal run modal_app.py::merge
  modal run modal_app.py::select_checkpoint --limit 20
  modal run --detach modal_app.py::select_checkpoint
  modal run modal_app.py::evaluate --split val --limit 20
  modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/select_merged/checkpoint-300 --tag sft --split test

  modal run modal_app.py::dpo --variant random --max-steps 5 --name smoke_test
  modal run --detach modal_app.py::dpo --variant visual      # lr is fixed in src/dpo.py (DPO_LR)
  modal run --detach modal_app.py::mcq_evaluate --model-path /vol/ckpt/sft_merged --tag sft --scoring path

  modal run modal_app.py::self_negatives --model-path /vol/ckpt/sft_b100_mixed_merged --out-dir /vol/pairs/b100/self_s42
  python src/sweep_configs.py --split-seed 7 --seed 1     # configs + commands for a new split/seed
"""

import json
import os
import shutil
import subprocess
import tarfile
import time
import urllib.request
from pathlib import Path

import modal

GPU = "A100-40GB"  # needs compute capability 8.0+ for bf16

LOCAL_REPO = Path(__file__).parent
REMOTE_REPO = "/root/tadpo"
VOLUME_PATH = "/vol"

# tried in order. same archive (1150585339 bytes)
CUB_URLS = [
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
    "https://s3.amazonaws.com/fast-ai-imageclas/CUB_200_2011.tgz",
]
# caltech 403s the default Python-urllib user agent
USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
CUB_TGZ = f"{VOLUME_PATH}/raw/CUB_200_2011.tgz"
CUB_ROOT = f"{VOLUME_PATH}/CUB_200_2011"
CUB_NUM_IMAGES = 11788
DATA_DIR = f"{VOLUME_PATH}/data"
PAIRS_DIR = f"{VOLUME_PATH}/pairs"  # for dpo, sft doesn't read it
EXPECTED_ROWS = {"sft_train.jsonl": 5394, "sft_val.jsonl": 600}

app = modal.App("tadpo")

# last commit wins on a volume, so don't run two jobs that write the same dir at once
volume = modal.Volume.from_name("tadpo-vol", create_if_missing=True)


def with_repo(img):
    # add_local_* has to come last in modal 1.x
    return (
        img.env({
            "HF_HOME": f"{VOLUME_PATH}/hf_cache",  # weights download once
            # where src/dpo.py finds pairs/, ckpt/ and the images (see src/common.py)
            "TADPO_ROOT": VOLUME_PATH,
            "TADPO_CUB": CUB_ROOT,
        })
        .add_local_dir(LOCAL_REPO / "src", f"{REMOTE_REPO}/src", ignore=["**/__pycache__"])
        .add_local_dir(LOCAL_REPO / "configs", f"{REMOTE_REPO}/configs")
        .add_local_dir(LOCAL_REPO / "data", f"{REMOTE_REPO}/data")
        .add_local_dir(LOCAL_REPO / "pairs", f"{REMOTE_REPO}/pairs")
    )


image = with_repo(
    modal.Image.debian_slim(python_version="3.11")
    # pypi wheels bundle cuda, so no cuda base image
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements.txt"))
)

# separate image: vllm pins its own torch/transformers (see requirements-eval.txt)
eval_image = with_repo(
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements-eval.txt"))
    # vllm's engine subprocess can't re-init cuda after a fork
    .env({"VLLM_WORKER_MULTIPROC_METHOD": "spawn"})
)


def count_lines(path):
    with open(path) as f:
        return sum(1 for line in f if line.strip() != "")


def download_cub(urls, dest):
    partial = dest + ".partial"
    errors = []
    for url in urls:
        print(f"[prepare] downloading {url}")
        try:
            # urlopen follows redirects (caltech sends a 302 to a signed s3 url)
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as f:
                shutil.copyfileobj(response, f, length=16 * 1024 * 1024)
            # reads the whole gzip stream, so a truncated or html file fails here
            with tarfile.open(partial, "r:gz") as tar:
                names = tar.getnames()
            if "CUB_200_2011/images.txt" not in names:
                raise ValueError("archive has no CUB_200_2011/images.txt")
        except Exception as e:
            errors.append(f"{url}: {type(e).__name__}: {e}")
            print(f"[prepare] failed: {errors[-1]}")
            if os.path.exists(partial):
                os.remove(partial)
            continue
        # rename at the end so a broken download isn't mistaken for a finished one
        os.rename(partial, dest)
        print(f"[prepare] downloaded {os.path.getsize(dest) / 1e9:.2f} GB from {url}")
        return
    raise RuntimeError("could not download CUB from any source:\n  " + "\n  ".join(errors))


@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=2 * 60 * 60)
def prepare_data():
    if os.path.exists(CUB_TGZ):
        print(f"[prepare] {CUB_TGZ} already exists, skipping download")
    else:
        os.makedirs(os.path.dirname(CUB_TGZ), exist_ok=True)
        download_cub(CUB_URLS, CUB_TGZ)

    images_txt = os.path.join(CUB_ROOT, "images.txt")
    if os.path.exists(images_txt) and count_lines(images_txt) == CUB_NUM_IMAGES:
        print(f"[prepare] {CUB_ROOT} already extracted, skipping")
    else:
        print(f"[prepare] extracting to {VOLUME_PATH}")
        subprocess.run(["tar", "-xzf", CUB_TGZ, "-C", VOLUME_PATH], check=True)
    num_images = count_lines(images_txt)
    assert num_images == CUB_NUM_IMAGES, f"images.txt has {num_images} lines, expected {CUB_NUM_IMAGES}"

    # always overwrite so the volume matches the repo
    shutil.copytree(f"{REMOTE_REPO}/data", DATA_DIR, dirs_exist_ok=True)
    print(f"[prepare] copied data/ to {DATA_DIR}: {sorted(os.listdir(DATA_DIR))}")
    shutil.copytree(f"{REMOTE_REPO}/pairs", PAIRS_DIR, dirs_exist_ok=True)
    print(f"[prepare] copied pairs/ to {PAIRS_DIR}: {sorted(os.listdir(PAIRS_DIR))}")
    for name, expected in EXPECTED_ROWS.items():
        rows = count_lines(os.path.join(DATA_DIR, name))
        assert rows == expected, f"{name} has {rows} rows, expected {expected}"
        print(f"[prepare] {name}: {rows} rows (OK)")

    missing = []
    for name in EXPECTED_ROWS:
        with open(os.path.join(DATA_DIR, name)) as f:
            for line in f:
                if line.strip() != "":
                    image_path = json.loads(line)["image_path"]
                    if not os.path.exists(os.path.join(CUB_ROOT, image_path)):
                        missing.append(image_path)
    assert not missing, f"{len(missing)} images are missing, e.g. {missing[:3]}"
    print("[prepare] all SFT images found")

    volume.commit()
    print("[prepare] done, Volume committed")


def run_and_commit(cmd):
    print("[modal] running:", " ".join(cmd))
    try:
        result = subprocess.run(cmd, cwd=REMOTE_REPO)
    finally:
        # commit even on failure so the checkpoints so far survive and a rerun resumes
        volume.commit()
        print("[modal] Volume committed")
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")


# sft.py resumes from the newest complete checkpoint, so just rerun after a crash/timeout
@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=12 * 60 * 60)
def train(limit: int | None = None, config: str = "configs/sft_modal.yaml"):
    cmd = ["python", "src/sft.py", "--config", config]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    run_and_commit(cmd)


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 60)
def merge(checkpoint: str | None = None, sft_output_dir: str | None = None, output_dir: str | None = None,
          base_model: str | None = None, config: str = "configs/sft_modal.yaml"):
    # DPO adapters: --base-model /vol/ckpt/sft_merged (they were trained on top of the SFT model)
    cmd = ["python", "src/merge.py", "--config", config]
    if checkpoint is not None:
        cmd += ["--checkpoint", checkpoint]
    if sft_output_dir is not None:
        cmd += ["--sft-output-dir", sft_output_dir]
    if output_dir is not None:
        cmd += ["--output-dir", output_dir]
    if base_model is not None:
        cmd += ["--base-model", base_model]
    run_and_commit(cmd)


@app.function(image=eval_image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=4 * 60 * 60)
def evaluate(model_path: str | None = None, tag: str | None = None, split: str | None = None,
             mode: str | None = None, backend: str | None = None, limit: int | None = None,
             config: str = "configs/eval_modal.yaml"):
    # infer then score; anything left out comes from the eval config
    infer_cmd = ["python", "src/eval/infer.py", "--config", config]
    score_cmd = ["python", "src/eval/metrics.py", "--config", config, "score"]
    for flag, value in [("--model-path", model_path), ("--backend", backend)]:
        if value is not None:
            infer_cmd += [flag, value]
    for flag, value in [("--tag", tag), ("--split", split), ("--mode", mode), ("--limit", limit)]:
        if value is not None:
            infer_cmd += [flag, str(value)]
            score_cmd += [flag, str(value)]
    run_and_commit(infer_cmd)
    run_and_commit(score_cmd)


# the Bottleneck paper's CUB multiple-choice benchmark on one merged model (src/eval/mcq_eval.py)
@app.function(image=eval_image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=4 * 60 * 60)
def mcq_evaluate(model_path: str, tag: str, scoring: str, max_pixels: int | None = None, limit: int | None = None,
                 shard: str | None = None, config: str = "configs/eval_modal.yaml"):
    cmd = ["python", "src/eval/mcq_eval.py", "--config", config,
           "--model-path", model_path, "--tag", tag, "--scoring", scoring]
    for flag, value in [("--max-pixels", max_pixels), ("--limit", limit), ("--shard", shard)]:
        if value is not None:
            cmd += [flag, str(value)]
    run_and_commit(cmd)


# the same, split over `shards` GPUs at once (same total GPU time, ~shards x faster), then merged into one file
@app.function(image=eval_image, volumes={VOLUME_PATH: volume}, timeout=4 * 60 * 60)
def mcq_parallel(model_path: str, tag: str, scoring: str, shards: int = 4, max_pixels: int | None = None,
                 limit: int | None = None, config: str = "configs/eval_modal.yaml"):
    list(mcq_evaluate.starmap([(model_path, tag, scoring, max_pixels, limit, f"{i}/{shards}", config)
                               for i in range(shards)]))
    volume.reload()  # see the shard files the GPU containers committed
    cmd = ["python", "src/eval/mcq_eval.py", "--config", config, "--model-path", model_path,
           "--tag", tag, "--scoring", scoring, "--merge-shards", str(shards)]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    run_and_commit(cmd)


# merges every checkpoint (~7.5 GB each on the volume) and runs val inference for each
@app.function(image=eval_image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=8 * 60 * 60)
def select_checkpoint(checkpoints: str | None = None, backend: str | None = None, limit: int | None = None,
                      base_model: str | None = None, name: str | None = None,
                      config: str = "configs/eval_modal.yaml"):
    # checkpoints: comma-separated dirs; default is every checkpoint-* + final in the sft output_dir
    cmd = ["python", "src/eval/select_checkpoint.py", "--config", config]
    if checkpoints is not None:
        cmd += ["--checkpoints"] + [c.strip() for c in checkpoints.split(",")]
    if backend is not None:
        cmd += ["--backend", backend]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    if base_model is not None:  # DPO checkpoints: --base-model /vol/ckpt/sft_merged
        cmd += ["--base-model", base_model]
    if name is not None:
        cmd += ["--name", name]
    run_and_commit(cmd)


# dpo.py resumes from the newest complete checkpoint and refuses a resume with different settings.
# Saves the volume every minute while it trains, so if the container dies Modal's retry resumes from the
# last checkpoint. Different runs write different ckpt/ dirs, so runs can go at the same time.
@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=6 * 60 * 60,
              retries=modal.Retries(max_retries=2, initial_delay=30.0))
def dpo(variant: str, max_steps: int = -1, name: str | None = None, model: str | None = None,
        pairs_dir: str | None = None, sft_weight: float = 0.0, batch_size: int = 2,
        gradient_checkpointing: bool = True, dpo_weight: float = 1.0, seed: int | None = None):
    # no lr argument on purpose: it is fixed in src/dpo.py (DPO_LR), the same for all three runs
    cmd = ["python", "-u", "src/dpo.py", "--variant", variant, "--max_steps", str(max_steps),
           "--sft_weight", str(sft_weight), "--dpo_weight", str(dpo_weight), "--batch_size", str(batch_size)]
    if not gradient_checkpointing:
        cmd += ["--no_gradient_checkpointing"]
    for flag, value in [("--name", name), ("--model", model), ("--pairs_dir", pairs_dir), ("--seed", seed)]:
        if value is not None:
            cmd += [flag, str(value)]
    print("[modal] running:", " ".join(cmd))
    proc = subprocess.Popen(cmd, cwd=REMOTE_REPO)
    while proc.poll() is None:
        time.sleep(60)
        volume.commit()
    volume.commit()
    print("[modal] Volume committed")
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {' '.join(cmd)}")


# self negatives (src/self_negatives.py): scores every seen species' path for each training image, one shard
@app.function(image=eval_image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=6 * 60 * 60)
def self_negatives_score(model_path: str, out_dir: str, config: str, limit: int | None, shard: str):
    cmd = ["python", "src/self_negatives.py", "score", "--config", config, "--model-path", model_path,
           "--out-dir", out_dir, "--shard", shard]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    run_and_commit(cmd)


# score on `shards` GPUs at once, merge, then build self.jsonl + MANIFEST.json in out_dir (no GPU here)
@app.function(image=eval_image, volumes={VOLUME_PATH: volume}, timeout=6 * 60 * 60)
def self_negatives(model_path: str, out_dir: str, config: str = "configs/eval_modal_b100.yaml",
                   limit: int | None = None, shards: int = 4):
    list(self_negatives_score.starmap([(model_path, out_dir, config, limit, f"{i}/{shards}") for i in range(shards)]))
    volume.reload()  # see the shard files the GPU containers committed
    base = ["python", "src/self_negatives.py"]
    rest = ["--config", config, "--out-dir", out_dir] + (["--limit", str(limit)] if limit is not None else [])
    run_and_commit(base + ["score", "--merge-shards", str(shards)] + rest)
    run_and_commit(base + ["build"] + rest)


# plain `modal run modal_app.py` just prints usage, never starts a gpu
@app.local_entrypoint()
def main():
    print(__doc__)
