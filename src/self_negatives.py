"""DPO variant `self`: the seen species the SFT model itself finds most likely for each training photo.

For every training image of a seen/unseen split (src/b100.py), score the full path of every SEEN species with the
merged SFT model DPO starts from, and keep the 2 wrong ones it scores highest. Collected once, up front, so DPO
trains on a fixed pair file exactly like random/visual/taxonomy (not regenerated during training).

Scoring = the `path` scoring of src/eval/mcq_eval.py, same helpers (scored_tokens, mean_logprob): the training
prompt, then "Order: <order>; Family: ...; Species: <species><|im_end|>", score = mean log-prob of the tokens
after "Order:". The eval does it level by level over 4 options; here the options are the seen species' paths.

Two steps (the paths come from the eval config: splits.json, its classes.json, taxonomy, images, cub_root):
  score  GPU, vLLM. {out_dir}/scores.jsonl: per training image, the seen class ids and their scores,
         plus {out_dir}/scores_info.json (model, split, scoring). --shard i/N + --merge-shards N to split the work.
  build  CPU. {out_dir}/self.jsonl (2 pairs per image, same fields as pairs/b100/*.jsonl, + neg_rank, beats_true)
         and {out_dir}/MANIFEST.json (sha256 of self.jsonl and scores.jsonl, read by src/dpo.py).
         Only reads scores.jsonl, so rerunning gives the same bytes. If MANIFEST.json is already there, build
         checks the rebuilt pairs match it and refuses to change them.

    python src/self_negatives.py score --config configs/eval_modal_b100.yaml \
        --model-path /vol/ckpt/sft_b100_mixed_merged --out-dir /vol/pairs/b100/self_s42
    python src/self_negatives.py build --config configs/eval_modal_b100.yaml --out-dir /vol/pairs/b100/self_s42
    python src/dpo.py --variant self --pairs_dir /vol/pairs/b100/self_s42 --sft_weight 1.0 ...
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # before vllm is imported, as in infer.py

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SRC_DIR)
from common import (  # noqa: E402
    PATH_PROMPT,
    Tree,
    build_messages,
    get_torch_dtype,
    load_config,
    load_image,
    load_images,
    load_processor,
    read_json,
    read_jsonl,
    render_path,
    write_json,
)
from eval.infer import batches, load_image_paths  # noqa: E402
from eval.mcq_eval import mean_logprob, scored_tokens  # noqa: E402
from eval.metrics import split_image_ids  # noqa: E402

LEVEL_NAMES = ["root", "order", "family", "genus"]  # index = depth of the shared ancestor, as in b100.py
PREFIX = "Order:"  # scored tokens = everything after it, like the order level of the eval
N_NEG = 2


def read_split(paths, limit=None):
    """training image ids (seen species only) and the seen class ids of the split the config points at"""
    train_ids = split_image_ids(paths["splits"], "train", limit)
    seen = read_json(Path(paths["splits"]).parent / "classes.json")["seen"]
    return train_ids, seen


def shard_file(out_dir, i, n):
    return Path(out_dir) / f"scores.shard{i}of{n}.jsonl"


def write_lines(rows, path):
    path = Path(path)
    tmp = Path(str(path) + ".partial")  # rename at the end so a crash never leaves a short file
    tmp.write_bytes(jsonl_bytes(rows))
    tmp.replace(path)
    print(f"[self] wrote {len(rows)} rows to {path}")


def jsonl_bytes(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# score (GPU)
# ---------------------------------------------------------------------------

def score(args, config):
    paths, infer_cfg = config["paths"], config["infer"]
    train_ids, seen = read_split(paths, args.limit)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.merge_shards:
        n = args.merge_shards
        by_id = {r["image_id"]: r for i in range(n) for r in read_jsonl(shard_file(out_dir, i, n))}
        assert sorted(by_id) == sorted(train_ids), f"shards have {len(by_id)} images, expected {len(train_ids)}"
        write_lines([by_id[i] for i in train_ids], out_dir / "scores.jsonl")
        for i in range(n):
            shard_file(out_dir, i, n).unlink()
        return

    out = out_dir / "scores.jsonl"
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        train_ids, out = train_ids[i::n], shard_file(out_dir, i, n)

    from vllm import LLM, SamplingParams  # only in the eval image

    sft_config = load_config(config["sft_config"])
    max_pixels = sft_config["processor"]["max_pixels"]
    tax = read_json(paths["taxonomy"])
    image_paths = load_image_paths(paths["images_csv"])
    print(f"[self] {args.model_path}: {len(train_ids)} training images x {len(seen)} seen species, "
          f"max_pixels {max_pixels}, seed {infer_cfg['seed']}")

    processor = load_processor(args.model_path, max_pixels)
    llm = LLM(model=args.model_path, dtype=str(get_torch_dtype(sft_config["precision"])).replace("torch.", ""),
              seed=infer_cfg["seed"], max_model_len=infer_cfg["vllm"]["max_model_len"],
              gpu_memory_utilization=infer_cfg["vllm"]["gpu_memory_utilization"],
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": max_pixels})
    tok = processor.tokenizer
    path_prompt = processor.apply_chat_template(build_messages(PATH_PROMPT), tokenize=False, add_generation_prompt=True)

    # the candidate texts don't depend on the image, so tokenize them once
    texts = [render_path(tax[c - 1]) + "<|im_end|>" for c in seen]
    targets = [scored_tokens(tok, PREFIX, t) for t in texts]
    params = SamplingParams(max_tokens=1, prompt_logprobs=1)

    rows = []
    for batch in batches(train_ids, args.images_per_call):
        requests = []
        for i in batch:
            image = load_image(paths["cub_root"], image_paths[i])
            requests += [{"prompt": path_prompt + t, "multi_modal_data": {"image": image}} for t in texts]
        results = llm.generate(requests, params, use_tqdm=False)
        for k, i in enumerate(batch):
            res = results[k * len(seen):(k + 1) * len(seen)]
            # 6 decimals: build picks from these stored values, so a rebuild never depends on float noise
            rows.append({"image_id": i, "classes": seen,
                         "scores": [round(mean_logprob(r, t), 6) for r, t in zip(res, targets)]})
        print(f"[self] {len(rows)}/{len(train_ids)}")

    write_lines(rows, out)
    write_json({"model_path": args.model_path, "splits": paths["splits"], "seen": len(seen),
                "scoring": "mean log-prob of the path after 'Order:' (mcq_eval path scoring)",
                "seed": infer_cfg["seed"], "limit": args.limit}, out_dir / "scores_info.json")


# ---------------------------------------------------------------------------
# build (CPU)
# ---------------------------------------------------------------------------

def build_pairs(score_rows, train_ids, images, tax, seen):
    """2 pairs per training image: the true path vs the 2 wrong seen species the model scores highest
    (ties by class id). Pure function of score_rows."""
    tree = Tree(tax)
    seen_idx = {c - 1 for c in seen}  # 0-based class index
    assert [r["image_id"] for r in score_rows] == train_ids, "scores.jsonl rows are not the split's training images"
    rows = []
    for r in score_rows:
        i = r["image_id"]
        t = images[i]["class_id"] - 1
        assert t in seen_idx, f"image {i} is not a seen species"
        assert sorted(r["classes"]) == sorted(seen) and len(r["scores"]) == len(seen), \
            f"image {i}: scores are not exactly the seen species"
        scores = {c - 1: s for c, s in zip(r["classes"], r["scores"])}
        wrong = sorted((c for c in scores if c != t), key=lambda c: (-scores[c], c))
        for slot, c in enumerate(wrong[:N_NEG], start=1):
            assert c in seen_idx and c != t, f"image {i}: negative {c + 1} is not a wrong seen species"
            rows.append({"pair_id": f"{i}_{slot}", "image_id": i, "image_path": images[i]["image_path"],
                         "prompt": PATH_PROMPT, "chosen": render_path(tax[t]), "rejected": render_path(tax[c]),
                         "true_class": t + 1, "neg_class": c + 1, "slot": slot,
                         "neg_group": LEVEL_NAMES[tree.depth[t, c]], "fallback": False,
                         "tree_distance": tree.distance(t, c), "neg_rank": slot,
                         "beats_true": bool(scores[c] > scores[t])})
    assert len(rows) == N_NEG * len(train_ids)
    return rows


def write_pairs(out_dir, rows, scores_bytes, info):
    """self.jsonl + MANIFEST.json. Refuses to change an existing (frozen) self.jsonl."""
    out_dir = Path(out_dir)
    data = jsonl_bytes(rows)
    manifest = {"variant": "self", "source": info, "counts": {"self": len(rows)},
                # same key format as pairs/MANIFEST.json, which src/dpo.py checks
                "sha256": {"pairs/self.jsonl": sha256(data), "pairs/scores.jsonl": sha256(scores_bytes)}}
    old = out_dir / "MANIFEST.json"
    if old.exists():
        assert read_json(old)["sha256"] == manifest["sha256"], \
            f"rebuilt pairs differ from the frozen {old}; delete it only if you mean to replace the pairs"
        print(f"[self] rebuilt pairs match {old}")
    (out_dir / "self.jsonl").write_bytes(data)
    write_json(manifest, old)
    return manifest


def build(args, config):
    paths = config["paths"]
    out_dir = Path(args.out_dir)
    train_ids, seen = read_split(paths, args.limit)
    scores_bytes = (out_dir / "scores.jsonl").read_bytes()
    score_rows = [json.loads(line) for line in scores_bytes.decode("utf-8").splitlines() if line.strip()]
    rows = build_pairs(score_rows, train_ids, load_images(Path(paths["images_csv"]).parent),
                       read_json(paths["taxonomy"]), seen)
    info = read_json(out_dir / "scores_info.json")
    write_pairs(out_dir, rows, scores_bytes, info)

    beats = sum(r["beats_true"] for r in rows if r["slot"] == 1)
    dist = sum(r["tree_distance"] for r in rows) / len(rows)
    print(f"[self] {out_dir / 'self.jsonl'}: {len(rows)} pairs from {len(train_ids)} images; the model scores its "
          f"top wrong species above the true one on {beats} images; mean tree distance of the wrong answer {dist:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=["score", "build"])
    p.add_argument("--config", default="configs/eval_modal_b100.yaml", help="eval config: which split, which images")
    p.add_argument("--out-dir", required=True, help="e.g. /vol/pairs/b100/self_s42")
    p.add_argument("--model-path", default=None, help="score: the merged SFT model DPO will start from")
    p.add_argument("--limit", type=int, default=None, help="first N training images only (test runs)")
    p.add_argument("--images-per-call", type=int, default=8, help="score: images sent to vLLM together")
    p.add_argument("--shard", default=None, help="score: i/N, every N-th image starting at i")
    p.add_argument("--merge-shards", type=int, default=None, help="score: N, combine the shard files (no GPU)")
    args = p.parse_args()
    config = load_config(args.config)
    if args.step == "score":
        assert args.model_path or args.merge_shards, "score needs --model-path"
        score(args, config)
    else:
        build(args, config)


if __name__ == "__main__":
    main()
