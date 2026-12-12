"""The Bottleneck paper's CUB benchmark (Tan et al., CVPR 2026) on one merged model.

Each test image gets 4 multiple-choice questions, one per level (order, family, genus, species), from
data/mcq/CUB200_with_similar_choice.jsonl: the answer + the 3 labels SigLIP finds most similar to the image.
The questions, option order, system prompt and question text follow evaluation/vllm/qwen/eval_CUB.py in their
repo (prompt_order 0, options shuffled with random.seed(42) in file order).

Two ways to read the model's answer (--scoring):
  letter  their exact protocol: one question per level (their system prompt and question text), greedy
          generation, the first of A/B/C/D that appears in the reply. Use for the pretrained models, to compare
          with the numbers in their paper.
  path    our models' own format. Our SFT/DPO models were trained to always write the full path with
          PATH_PROMPT and never answer a letter (or a bare name: tried, it scores near chance), so: with the
          training prompt, pick the most likely of the 4 order options as "Order: X;", then the most likely of
          the 4 family options after it, then genus, then species ("... Species: X<|im_end|>"). Score = mean
          log-prob of the option's tokens; names capitalized as in taxonomy.json (their file lowercases all).
          The 4 answers come from one path, so they are chosen in order, not as 4 separate questions.

The image size is our training max_pixels (configs/sft.yaml), as in infer.py. Most CUB images are smaller than
that cap, so this rarely changes anything.

Writes {preds_dir}/{tag}__mcq_{scoring}__{split}.jsonl, one line per image:
    {"image_id", "truth": [order, family, genus, species], "pred": [...], "replies" or "scores"}
Score it with src/eval/mcq_metrics.py.

    python src/eval/mcq_eval.py --config configs/eval_modal.yaml --model-path /vol/ckpt/sft_merged --tag sft \
        --scoring path
"""

import argparse
import json
import os
import random
import sys

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")  # before vllm is imported, as in infer.py

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)
from common import PATH_PROMPT, build_messages, get_torch_dtype, load_config, load_image, load_processor  # noqa: E402
from eval.infer import batches, load_image_paths  # noqa: E402
from eval.metrics import preds_path  # noqa: E402

QUESTIONS = "data/mcq/CUB200_with_similar_choice.jsonl"
LEVELS = ["order", "family", "genus", "species"]
LABELS = ["Order", "Family", "Genus", "Species"]
# their eval_CUB.py, prompt_order 0
SYSTEM = ("You are an expert in hierarchical image classification. Given an image, classify it at its current "
          "hierarchy level by selecting the most appropriate option from the provided choices (labeled with "
          "letters). Respond with only the corresponding letter.")
QUESTION = "Based on taxonomy, what is the {level} of the bird in this image?"
INSTRUCTION = "Answer with the option's letter from the given choices directly."
LETTERS = "ABCD"


def canonical_names(taxonomy_path):
    """(level, lowercase name) -> the name as written in taxonomy.json, i.e. as our models were trained on it.
    Their file lowercases every name ("black-footed albatross"); every option is a CUB name (checked)."""
    tax = json.load(open(taxonomy_path))
    names = {(lvl, e[lvl].lower()): e[lvl] for lvl in ["order", "family", "genus"] for e in tax}
    for e in tax:
        for n in [e["species"], *e["aliases"]]:
            names.setdefault(("species", n.lower()), e["species"])
    return names


def load_questions(path, images_csv, limit=None):
    """One entry per image, options shuffled exactly like their script (one RNG, file order, level order)."""
    path_to_id = {p: i for i, p in load_image_paths(images_csv).items()}
    random.seed(42)
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            entry = {"image_id": path_to_id["images/" + r["image"].split("/images/", 1)[1]],
                     "truth": [r[f"level{k}"] for k in range(1, 5)], "choices": []}
            for k in range(1, 5):
                choices = list(r[f"choices_level{k}"])
                random.shuffle(choices)
                entry["choices"].append(choices)
            out.append(entry)
    return out[:limit] if limit else out


def question_text(level, choices):
    options = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(choices))
    return f"{QUESTION.format(level=level)}\n{options}\n{INSTRUCTION}"


def chat_prompt(processor, level, choices):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question_text(level, choices)}]}]
    return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def letter_answer(reply, choices):
    # their rule: the first of A, B, C, D (in that order) that appears anywhere in the reply
    letter = next((x for x in LETTERS if x in reply), None)
    return choices[LETTERS.index(letter)] if letter else None


def letter_batch(llm, SamplingParams, processor, batch, images):
    """Their protocol: one question per level, the model writes a letter."""
    requests = [{"prompt": chat_prompt(processor, level, q["choices"][k]),
                 "multi_modal_data": {"image": images[q["image_id"]]}}
                for q in batch for k, level in enumerate(LEVELS)]
    results = llm.generate(requests, SamplingParams(temperature=0.0, max_tokens=10), use_tqdm=False)
    rows = []
    for j, q in enumerate(batch):
        replies = [r.outputs[0].text for r in results[4 * j: 4 * j + 4]]
        pred = [letter_answer(replies[k], q["choices"][k]) for k in range(4)]
        rows.append({"image_id": q["image_id"], "truth": q["truth"], "pred": pred, "replies": replies})
    return rows


def scored_tokens(tok, prefix, text):
    """token ids of `text` after `prefix` (text starts with prefix): the ones that get scored"""
    prefix_ids = tok.encode(prefix, add_special_tokens=False)
    ids = tok.encode(text, add_special_tokens=False)
    assert ids[:len(prefix_ids)] == prefix_ids, f"token boundary moved: {text!r}"
    return ids[len(prefix_ids):]


def mean_logprob(res, target):
    """mean log-prob of the scored tokens, from a vLLM result with prompt_logprobs"""
    n = len(target)
    assert res.prompt_token_ids[-n:] == target, "scored tokens are not the option"
    return sum(lp[t].logprob for t, lp in zip(target, res.prompt_logprobs[-n:])) / n


def path_batch(llm, SamplingParams, tok, path_prompt, names, batch, images):
    """Our models' own format: the training prompt, and at each level the most likely of the 4 options as the
    next part of the path, after the options already picked above it ("Order: X; Family: Y; Genus: ...")."""
    picked = {q["image_id"]: [] for q in batch}  # names picked so far, as written in taxonomy.json
    pred = {q["image_id"]: [] for q in batch}     # the same options in the benchmark's own spelling
    scores = {q["image_id"]: [] for q in batch}
    for k, level in enumerate(LEVELS):
        requests, meta = [], []
        for q in batch:
            i = q["image_id"]
            prefix = "".join(f"{LABELS[j]}: {picked[i][j]}; " for j in range(k)) + f"{LABELS[k]}:"
            for c in q["choices"][k]:
                text = prefix + " " + names[(level, c)] + (";" if k < 3 else "<|im_end|>")
                requests.append({"prompt": path_prompt + text, "multi_modal_data": {"image": images[i]}})
                meta.append((i, c, scored_tokens(tok, prefix, text)))
        results = llm.generate(requests, SamplingParams(max_tokens=1, prompt_logprobs=1), use_tqdm=False)
        level_scores = {q["image_id"]: [] for q in batch}
        for res, (i, c, target) in zip(results, meta):
            # mean log-prob of the option's tokens + the ';' or <|im_end|> after it
            level_scores[i].append((mean_logprob(res, target), c))
        for q in batch:
            i = q["image_id"]
            best = max(level_scores[i])[1]
            pred[i].append(best)
            picked[i].append(names[(level, best)])
            scores[i].append([round(s, 4) for s, _ in level_scores[i]])
    return [{"image_id": q["image_id"], "truth": q["truth"], "pred": pred[q["image_id"]],
             "scores": scores[q["image_id"]]} for q in batch]


def write_rows(rows, out):
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".partial", "w") as f:  # rename at the end so a crash never leaves a short file
        for r in rows:
            f.write(json.dumps(r) + "\n")
    os.replace(out + ".partial", out)
    print(f"[mcq] wrote {len(rows)} rows to {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval_modal.yaml")
    p.add_argument("--model-path", required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--scoring", required=True, choices=["letter", "path"])
    p.add_argument("--questions", default=QUESTIONS)
    p.add_argument("--max-pixels", type=int, default=None, help="default: processor.max_pixels in the sft config")
    p.add_argument("--limit", type=int, default=None, help="first N images only")
    p.add_argument("--images-per-call", type=int, default=64, help="images sent to vLLM together")
    p.add_argument("--shard", default=None, help="i/N: score every N-th image starting at i (run N of these at once)")
    p.add_argument("--merge-shards", type=int, default=None, help="N: combine the N shard files into one (no GPU)")
    args = p.parse_args()

    config = load_config(args.config)
    paths, infer_cfg = config["paths"], config["infer"]
    questions = load_questions(args.questions, paths["images_csv"], args.limit)
    out = preds_path(paths["preds_dir"], args.tag, f"mcq_{args.scoring}", "test", args.limit)
    shard_file = lambda i, n: out.replace(".jsonl", f".shard{i}of{n}.jsonl")  # noqa: E731
    if args.merge_shards:
        n = args.merge_shards
        by_id = {r["image_id"]: r for i in range(n) for r in map(json.loads, open(shard_file(i, n)))}
        assert len(by_id) == len(questions), f"shards have {len(by_id)} images, expected {len(questions)}"
        write_rows([by_id[q["image_id"]] for q in questions], out)
        for i in range(n):
            os.remove(shard_file(i, n))
        return
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        questions, out = questions[i::n], shard_file(i, n)

    from vllm import LLM, SamplingParams  # only in the eval image

    sft_config = load_config(config["sft_config"])
    max_pixels = args.max_pixels or sft_config["processor"]["max_pixels"]
    image_paths = load_image_paths(paths["images_csv"])
    names = canonical_names(paths["taxonomy"])
    print(f"[mcq] {args.tag}: {len(questions)} images x 4 levels, scoring {args.scoring}, max_pixels {max_pixels}")

    processor = load_processor(args.model_path, max_pixels)
    llm = LLM(model=args.model_path, dtype=str(get_torch_dtype(sft_config["precision"])).replace("torch.", ""),
              seed=infer_cfg["seed"], max_model_len=infer_cfg["vllm"]["max_model_len"],
              gpu_memory_utilization=infer_cfg["vllm"]["gpu_memory_utilization"],
              limit_mm_per_prompt={"image": 1}, mm_processor_kwargs={"max_pixels": max_pixels})

    tok = processor.tokenizer
    path_prompt = processor.apply_chat_template(build_messages(PATH_PROMPT), tokenize=False, add_generation_prompt=True)
    rows = []
    for batch in batches(questions, args.images_per_call):
        images = {q["image_id"]: load_image(paths["cub_root"], image_paths[q["image_id"]]) for q in batch}
        if args.scoring == "letter":
            rows += letter_batch(llm, SamplingParams, processor, batch, images)
        else:
            rows += path_batch(llm, SamplingParams, tok, path_prompt, names, batch, images)
        print(f"[mcq] {len(rows)}/{len(questions)}")

    write_rows(rows, out)
    print("[mcq] first:", json.dumps(rows[0]))


if __name__ == "__main__":
    main()
