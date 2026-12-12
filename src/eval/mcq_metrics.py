"""Score the multiple-choice benchmark (src/eval/mcq_eval.py) with the Bottleneck paper's metrics.

Same definitions as utils/metric.py in their repo (CUB: all 4 levels, case-insensitive):
  HCA     all 4 levels right (their main metric)
  leaf    species right
  POR     share of levels right, averaged over images
  S-POR   share of levels right counting from the top until the first mistake
  TOR     share of consecutive level pairs that are both right
plus accuracy per level, and paired bootstrap CIs on HCA and leaf for each scoring (D's paired_bootstrap_ci, seed 42).

--by-sister also splits every group into species that share their genus with another CUB species and the rest.
--classes optionally restricts to a set of species (for the seen/unseen split later), given as a JSON file
{"name": [class_id, ...], ...}; every group is reported separately.

Writes {out_dir}/mcq_results_test.csv and mcq_bootstrap_test.csv.

    python src/eval/mcq_metrics.py --config configs/eval.yaml
"""
import argparse
import csv
import json
import os
import sys

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)
from common import load_config, load_images, load_taxonomy, read_jsonl  # noqa: E402
from eval.metrics import paired_bootstrap_ci, preds_path  # noqa: E402

# (tag, scoring, label)
MODELS = [
    ("classifier_levels", "probs", "Per-level classifiers (most likely option)"),
    ("classifier_levels_b100", "probs", "Per-level classifiers seen species only (most likely option)"),
    ("pretrained", "letter", "Pretrained (their protocol: letter)"),
    ("pretrained", "path", "Pretrained (path)"),
    ("sft", "path", "SFT (path)"),
    ("sft", "letter", "SFT (their protocol: letter)"),
    ("dpo_random", "path", "SFT + DPO (Random) (path)"),
    ("dpo_visual", "path", "SFT + DPO (Visual) (path)"),
    ("dpo_taxonomy", "path", "SFT + DPO (Taxonomy-Aware) (path)"),
    ("pretrained_7b", "letter", "Pretrained 7B (their protocol: letter) check vs paper"),
    # trained on the 100 seen species only (src/b100.py); report with --classes data/b100/classes.json
    ("sft_b100", "path", "SFT-b100 (path)"),
    ("sft_b100", "letter", "SFT-b100 (their protocol: letter)"),
    ("sft_b100_mixed", "path", "SFT-b100 mixed-format (path)"),
    ("sft_b100_mixed", "letter", "SFT-b100 mixed-format (their protocol: letter)"),
    # DPO-b100 runs start from sft_b100_mixed
    ("dpo_random_b100", "path", "SFT-b100 mixed + DPO (Random) (path)"),
    ("dpo_random_b100", "letter", "SFT-b100 mixed + DPO (Random) (their protocol: letter)"),
    ("dpo_visual_b100", "path", "SFT-b100 mixed + DPO (Visual) (path)"),
    ("dpo_visual_b100", "letter", "SFT-b100 mixed + DPO (Visual) (their protocol: letter)"),
    ("dpo_taxonomy_b100", "path", "SFT-b100 mixed + DPO (Taxonomy-Aware) (path)"),
    ("dpo_taxonomy_b100", "letter", "SFT-b100 mixed + DPO (Taxonomy-Aware) (their protocol: letter)"),
    # control: the DPO-visual run with the DPO loss switched off (--dpo_weight 0), only the SFT loss is left
    ("sft_only_b100", "path", "SFT-b100 mixed + SFT-loss-only control (path)"),
    ("sft_only_b100", "letter", "SFT-b100 mixed + SFT-loss-only control (their protocol: letter)"),
    # negatives = the SFT model's own top wrong seen species (src/self_negatives.py)
    ("dpo_self_b100", "path", "SFT-b100 mixed + DPO (Self) (path)"),
    ("dpo_self_b100", "letter", "SFT-b100 mixed + DPO (Self) (their protocol: letter)"),
]
COMPARISONS = [("dpo_taxonomy", "dpo_visual"), ("dpo_taxonomy", "dpo_random"), ("dpo_taxonomy", "sft"),
               ("dpo_visual", "sft"), ("dpo_random", "sft"), ("sft", "pretrained"),
               ("dpo_taxonomy_b100", "dpo_visual_b100"), ("dpo_taxonomy_b100", "dpo_random_b100"),
               ("dpo_taxonomy_b100", "sft_b100_mixed"), ("dpo_visual_b100", "sft_b100_mixed"),
               ("dpo_random_b100", "sft_b100_mixed"), ("sft_b100_mixed", "sft_b100"), ("sft_b100", "pretrained"),
               ("sft_b100_mixed", "pretrained"), ("dpo_visual_b100", "pretrained"),
               ("sft_only_b100", "sft_b100_mixed"), ("dpo_visual_b100", "sft_only_b100"),
               ("dpo_taxonomy_b100", "sft_only_b100"), ("dpo_random_b100", "sft_only_b100"),
               ("dpo_self_b100", "sft_b100_mixed"), ("dpo_self_b100", "sft_only_b100"),
               ("dpo_self_b100", "dpo_visual_b100"), ("dpo_self_b100", "dpo_taxonomy_b100")]


def per_image(row):
    t = [x.lower() for x in row["truth"]]
    p = [(x or "").lower() for x in row["pred"]]
    right = [a == b for a, b in zip(p, t)]
    lcp = next((i for i, r in enumerate(right) if not r), 4)
    return {
        "image_id": row["image_id"],
        "hca": 100.0 * all(right),
        "leaf": 100.0 * right[3],
        "por": 100.0 * sum(right) / 4,
        "s_por": 100.0 * lcp / 4,
        "tor": 100.0 * sum(right[i] and right[i + 1] for i in range(3)) / 3,
        **{f"acc_{lvl}": 100.0 * r for lvl, r in zip(["order", "family", "genus", "species"], right)},
    }


def mean(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 2)


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[mcq_metrics] wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--classes", default=None, help='JSON {"group": [class_id, ...]}; default: all species')
    p.add_argument("--out-dir", default="results")
    p.add_argument("--preds-dir", default=None, help="default: paths.preds_dir in the config")
    p.add_argument("--suffix", default="", help="added to the output file names, e.g. _b100")
    p.add_argument("--by-sister", action="store_true",
                   help="also split each group into species with / without a sister species (same genus) in CUB")
    args = p.parse_args()

    config = load_config(args.config)
    preds_dir = args.preds_dir or config["paths"]["preds_dir"]
    images = load_images()
    groups = {"all": None}
    if args.classes:
        groups = {name: set(ids) for name, ids in json.load(open(args.classes)).items()}
    if args.by_sister:  # fixed from the species list alone, no model output involved
        genera = [t["genus"] for t in load_taxonomy()]
        sister = {c + 1 for c, g in enumerate(genera) if genera.count(g) > 1}
        everything = set(range(1, len(genera) + 1))
        for name, ids in list(groups.items()):
            ids = ids or everything
            groups[f"{name}_sister"] = ids & sister
            groups[f"{name}_no_sister"] = ids - sister

    results, scored = [], {}
    for tag, scoring, label in MODELS:
        path = preds_path(preds_dir, tag, f"mcq_{scoring}", "test")
        if not os.path.exists(path):
            print(f"[mcq_metrics] skipping missing file: {path}")
            continue
        rows = [per_image(r) for r in read_jsonl(path)]
        assert len(rows) == len({r["image_id"] for r in rows}) == 5794, f"{path}: expected 5794 unique test images"
        for group, classes in groups.items():
            sub = [r for r in rows if classes is None or images[r["image_id"]]["class_id"] in classes]
            scored[(tag, scoring, group)] = sub
            results.append({"model": label, "tag": tag, "scoring": scoring, "classes": group, "n": len(sub),
                            **{k: mean(sub, k) for k in ["hca", "leaf", "por", "s_por", "tor", "acc_order",
                                                         "acc_family", "acc_genus", "acc_species"]}})
    if not results:
        print("[mcq_metrics] no mcq preds found in", preds_dir)
        return
    os.makedirs(args.out_dir, exist_ok=True)
    write_csv(results, os.path.join(args.out_dir, f"mcq_results_test{args.suffix}.csv"))
    for r in results:
        print(r)

    boot = []
    for a, b in COMPARISONS:
        for scoring, group in [(s, g) for s in ["path", "letter"] for g in groups]:
            ka, kb = (a, scoring, group), (b, scoring, group)
            if ka not in scored or kb not in scored:
                continue
            for key in ["hca", "leaf"]:
                res = paired_bootstrap_ci(scored[ka], scored[kb], metric_key=key,
                                          n_resamples=config["bootstrap"]["n_resamples"], seed=config["bootstrap"]["seed"])
                boot.append({"model_a": a, "model_b": b, "scoring": scoring, "classes": group, "metric": key,
                             **{k: round(v, 4) for k, v in res.items()}})
    if boot:
        write_csv(boot, os.path.join(args.out_dir, f"mcq_bootstrap_test{args.suffix}.csv"))


if __name__ == "__main__":
    main()
