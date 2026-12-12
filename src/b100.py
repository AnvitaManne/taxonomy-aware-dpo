"""Seen/unseen-species setup (like HiR², He et al. 2026): train on 100 species, test on all 200.

--split-seed picks the split (default 42, the original one). Every random choice below uses it, so the same
seed always gives the same files; seed 42 writes data/b100/ and pairs/b100/, any other N writes
data/b100_splitN/ and pairs/b100_splitN/ (common.b100_name), so earlier splits are never overwritten.

1. Pick 100 "seen" species at random (split seed); the other 100 are "unseen".
2. data/b100/: classes.json {"seen": [...], "unseen": [...]}, splits.json (train and val: seen species only,
   test: all), sft_train.jsonl and sft_val.jsonl (rows of data/sft_*.jsonl for seen species).
3. Cross-fit classifier on the seen species' training images (5 folds, 100 classes, C=0.03 as in the full run).
4. pairs/b100/{random,visual,taxonomy}.jsonl: the same three samplers as src/data_and_pairs.py, but every wrong
   answer is a seen species, so no unseen species name is ever trained on.
5. data/b100/sft_train_mixed.jsonl: every training row twice, once as the full path (as in sft_train.jsonl) and
   once as a multiple-choice question in the benchmark's wording (src/eval/mcq_eval.py) at one random level,
   answered with a letter. Wrong options: the 3 labels at that level the cross-fit classifier finds most similar,
   from seen species only.

CPU, about a minute. Needs features/ (src/features.py) under TADPO_ROOT.

    TADPO_ROOT="tadpo 2" python src/b100.py
    TADPO_ROOT="tadpo 2" python src/b100.py --split-seed 7
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from classifier import load_split, make_classifier
from eval.mcq_eval import LETTERS, LEVELS, question_text
from common import (
    DATA,
    REPO_ROOT,
    SEED,
    Tree,
    b100_name,
    load_images,
    load_splits,
    load_taxonomy,
    read_jsonl,
    render_path,
    write_json,
    write_jsonl,
)

N_SEEN = 100
BEST_C = 0.03  # picked on val by src/classifier.py for the full run
LEVEL_NAMES = ["root", "order", "family", "genus"]  # index = depth of the shared ancestor


def ranked_wrong(scores, t, seen):
    """Seen classes other than t, best score first (ties by class index), as in data_and_pairs.py."""
    order = np.lexsort((np.arange(len(scores)), -scores))
    return [int(c) for c in order if c != t and c in seen]


def choose_seen(split_seed):
    """the 100 seen class_ids (1..200), sorted"""
    rng = np.random.default_rng(split_seed)
    return sorted(int(c) for c in rng.choice(np.arange(1, 201), N_SEEN, replace=False))


def pick(variant, scores, t, tree, seen, image_id, seed):
    wrong = ranked_wrong(scores, t, seen)
    if variant == "random":
        rng = np.random.default_rng([seed, int(image_id)])
        return [int(c) for c in rng.choice(sorted(wrong), 2, replace=False)], False
    if variant == "visual":
        return wrong[:2], False
    # taxonomy: best-scoring class in the closest group, then the best one from a less specific group
    depth = tree.depth[t, wrong]
    close = [c for c, d in zip(wrong, depth) if d == depth.max()]
    far = [c for c, d in zip(wrong, depth) if d < depth.max()]
    if not far:
        return wrong[:2], True
    return [close[0], far[0]], False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split-seed", type=int, default=SEED, help="which 100 species are seen (and every other seed here)")
    args = p.parse_args()
    split_seed = args.split_seed
    out_data = DATA / b100_name(split_seed)
    out_pairs = Path(REPO_ROOT) / "pairs" / b100_name(split_seed)
    print(f"split seed {split_seed}: writing {out_data} and {out_pairs}")

    tax = load_taxonomy()
    tree = Tree(tax)
    images = load_images()
    splits = load_splits()

    seen_ids = choose_seen(split_seed)  # class_id 1..200
    unseen_ids = sorted(set(range(1, 201)) - set(seen_ids))
    seen = {c - 1 for c in seen_ids}  # 0-based class index
    is_seen = lambda i: images[i]["class_id"] - 1 in seen  # noqa: E731

    out_data.mkdir(parents=True, exist_ok=True)
    write_json({"seen": seen_ids, "unseen": unseen_ids}, out_data / "classes.json")
    b100_splits = {"train": [i for i in splits["train"] if is_seen(i)],
                   "val": [i for i in splits["val"] if is_seen(i)],
                   "test": splits["test"]}
    write_json(b100_splits, out_data / "splits.json")
    for split in ["train", "val"]:
        rows = [r for r in read_jsonl(DATA / f"sft_{split}.jsonl") if is_seen(r["image_id"])]
        assert [r["image_id"] for r in rows] == b100_splits[split]
        write_jsonl(rows, out_data / f"sft_{split}.jsonl")
    print({k: len(v) for k, v in b100_splits.items()}, "seen species:", len(seen_ids))

    # cross-fit scores for the seen species' training images (columns = all 200 classes, unseen ones never win)
    X, y = load_split("train", splits, images)
    keep = np.array([is_seen(i) for i in splits["train"]])
    X, y, train_ids = X[keep], y[keep], b100_splits["train"]
    scores = np.full((len(y), len(tax)), -np.inf)
    for fit_rows, held_out in StratifiedKFold(5, shuffle=True, random_state=split_seed).split(X, y):
        clf = make_classifier(BEST_C).fit(X[fit_rows], y[fit_rows])
        scores[np.ix_(held_out, clf.classes_)] = clf.decision_function(X[held_out])
    print(f"cross-fit top-1 on seen training images: {(scores.argmax(1) == y).mean():.1%}")

    path_rows = read_jsonl(out_data / "sft_train.jsonl")
    mixed = mixed_sft_rows(path_rows, scores, y, tax, seen, split_seed)
    write_jsonl(mixed, out_data / "sft_train_mixed.jsonl")
    print(f"{out_data}/sft_train_mixed.jsonl: {len(mixed)} rows (path + one multiple-choice question per image)")

    out_pairs.mkdir(parents=True, exist_ok=True)
    prompt = read_jsonl(DATA / "sft_train.jsonl")[0]["prompt"]
    for variant in ["random", "visual", "taxonomy"]:
        rows = []
        for k, (image_id, t) in enumerate(zip(train_ids, y)):
            negs, fallback = pick(variant, scores[k], int(t), tree, seen, image_id, split_seed)
            for slot, c in enumerate(negs, start=1):
                assert c in seen and c != t
                rows.append({"pair_id": f"{image_id}_{slot}", "image_id": image_id,
                             "image_path": images[image_id]["image_path"], "prompt": prompt,
                             "chosen": render_path(tax[int(t)]), "rejected": render_path(tax[c]),
                             "true_class": int(t) + 1, "neg_class": c + 1, "slot": slot,
                             "neg_group": LEVEL_NAMES[tree.depth[t, c]], "fallback": fallback,
                             "tree_distance": tree.distance(int(t), c)})
        write_jsonl(rows, out_pairs / f"{variant}.jsonl")
        dist = np.mean([r["tree_distance"] for r in rows])
        print(f"{out_pairs}/{variant}.jsonl: {len(rows)} pairs, mean tree distance of the wrong answer {dist:.2f}")


def mixed_sft_rows(path_rows, scores, y, tax, seen, seed):
    """Full-path row + one multiple-choice row (random level, letter answer) per training image."""
    rng = np.random.default_rng(seed)
    rows = []
    for k, (r, t) in enumerate(zip(path_rows, y)):
        rows.append(r)
        level = LEVELS[rng.integers(4)]
        truth = tax[int(t)][level]
        # best classifier score of any seen species under each wrong label at this level
        best = {}
        for c in np.argsort(-scores[k]):
            name = tax[int(c)][level]
            if int(c) in seen and name != truth and name not in best:
                best[name] = scores[k][c]
        options = [truth] + list(best)[:3]
        rng.shuffle(options)
        options = [o.lower() for o in options]  # the benchmark file writes every name in lowercase
        rows.append({**r, "prompt": question_text(level, options),
                     "answer": LETTERS[options.index(truth.lower())]})
    return rows


if __name__ == "__main__":
    main()
