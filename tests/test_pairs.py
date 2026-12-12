"""Seen/unseen pairs: split seed, the frozen b100 pairs, the self variant and the sweep configs.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from b100 import choose_seen, pick  # noqa: E402
from common import PATH_PROMPT, SEED, Tree, b100_name, load_images, load_taxonomy, read_jsonl, sweep_run_name  # noqa: E402
from self_negatives import build_pairs, write_pairs  # noqa: E402
from sweep_configs import make_configs  # noqa: E402

B100 = Path(REPO_ROOT) / "data" / "b100"
PAIRS = Path(REPO_ROOT) / "pairs" / "b100"


def b100_split():
    seen = json.loads((B100 / "classes.json").read_text())["seen"]
    train_ids = json.loads((B100 / "splits.json").read_text())["train"]
    return seen, train_ids


class TestSplitSeed(unittest.TestCase):
    def test_seed_42_is_the_frozen_split(self):
        seen, _ = b100_split()
        self.assertEqual(choose_seen(SEED), seen)

    def test_other_seed_other_split(self):
        a, b = choose_seen(7), choose_seen(7)
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 100)
        self.assertTrue(all(1 <= c <= 200 for c in a))
        self.assertNotEqual(a, choose_seen(SEED))

    def test_names(self):
        self.assertEqual(b100_name(SEED), "b100")
        self.assertEqual(b100_name(7), "b100_split7")
        self.assertEqual(sweep_run_name(7, 1), "b100_split7_s1")
        self.assertNotEqual(sweep_run_name(7, 1), sweep_run_name(7, 2))


class TestFrozenB100Pairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seen, cls.train_ids = b100_split()
        cls.pairs = {v: read_jsonl(PAIRS / f"{v}.jsonl") for v in ["random", "visual", "taxonomy"]}

    def test_counts_and_seen_only(self):
        seen = set(self.seen)
        for v, rows in self.pairs.items():
            self.assertEqual(len(rows), 2 * len(self.train_ids), v)
            self.assertEqual(len(rows), 5396, v)
            for r in rows:
                self.assertIn(r["neg_class"], seen, v)
                self.assertIn(r["true_class"], seen, v)
                self.assertNotEqual(r["neg_class"], r["true_class"], v)
            negs = {}
            for r in rows:
                negs.setdefault(r["image_id"], set()).add(r["neg_class"])
            self.assertEqual(sorted(negs), sorted(self.train_ids), v)
            self.assertTrue(all(len(n) == 2 for n in negs.values()), v)

    def test_random_sampler_unchanged_with_seed_42(self):
        # the random pick doesn't depend on the scores, so the frozen file can be checked without features/
        tree = Tree(load_taxonomy())
        seen_idx = {c - 1 for c in self.seen}
        rows = self.pairs["random"]
        for k in range(0, len(rows), 2):
            t = rows[k]["true_class"] - 1
            negs, _ = pick("random", np.zeros(200), t, tree, seen_idx, rows[k]["image_id"], SEED)
            self.assertEqual([c + 1 for c in negs], [rows[k]["neg_class"], rows[k + 1]["neg_class"]])


class TestSelfPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.seen, train_ids = b100_split()
        cls.train_ids = train_ids[:30]
        cls.images = load_images()
        cls.tax = load_taxonomy()

    def score_rows(self, seed=0):
        rng = np.random.default_rng(seed)
        return [{"image_id": i, "classes": self.seen, "scores": [round(float(x), 6) for x in rng.normal(size=100)]}
                for i in self.train_ids]

    def build(self, rows):
        return build_pairs(rows, self.train_ids, self.images, self.tax, self.seen)

    def test_two_seen_negatives_per_image_top_scored(self):
        score_rows = self.score_rows()
        pairs = self.build(score_rows)
        self.assertEqual(len(pairs), 2 * len(self.train_ids))
        seen = set(self.seen)
        for k, r in enumerate(score_rows):
            t = self.images[r["image_id"]]["class_id"]
            wrong = sorted((s, c) for c, s in zip(r["classes"], r["scores"]) if c != t)
            expected = [wrong[-1][1], wrong[-2][1]]
            got = [pairs[2 * k]["neg_class"], pairs[2 * k + 1]["neg_class"]]
            self.assertEqual(got, expected)
            for p in pairs[2 * k: 2 * k + 2]:
                self.assertIn(p["neg_class"], seen)
                self.assertEqual(p["true_class"], t)
                self.assertEqual(p["prompt"], PATH_PROMPT)

    def test_prompt_is_the_sft_prompt(self):
        self.assertEqual(read_jsonl(B100 / "sft_train.jsonl")[0]["prompt"], PATH_PROMPT)

    def test_ties_by_class_id(self):
        rows = [{"image_id": i, "classes": self.seen, "scores": [0.0] * 100} for i in self.train_ids]
        pairs = self.build(rows)
        t = self.images[self.train_ids[0]]["class_id"]
        self.assertEqual([pairs[0]["neg_class"], pairs[1]["neg_class"]], [c for c in self.seen if c != t][:2])

    def test_unseen_class_in_scores_fails(self):
        rows = self.score_rows()
        unseen = next(c for c in range(1, 201) if c not in set(self.seen))
        rows[3]["classes"] = rows[3]["classes"][:-1] + [unseen]
        with self.assertRaises(AssertionError):
            self.build(rows)

    def test_wrong_image_order_fails(self):
        rows = self.score_rows()
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(AssertionError):
            self.build(rows)

    def test_manifest_reproducible_and_frozen(self):
        rows = self.score_rows()
        scores_bytes = b"".join(json.dumps(r).encode() + b"\n" for r in rows)
        info = {"model_path": "test"}
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            write_pairs(a, self.build(rows), scores_bytes, info)
            write_pairs(b, self.build(rows), scores_bytes, info)
            for name in ["self.jsonl", "MANIFEST.json"]:
                self.assertEqual((Path(a) / name).read_bytes(), (Path(b) / name).read_bytes(), name)
            # src/dpo.py checks pairs/<file> in the manifest against the pair file
            import hashlib
            manifest = json.loads((Path(a) / "MANIFEST.json").read_text())
            self.assertEqual(manifest["sha256"]["pairs/self.jsonl"],
                             hashlib.sha256((Path(a) / "self.jsonl").read_bytes()).hexdigest())
            self.assertEqual(manifest["counts"]["self"], 2 * len(self.train_ids))
            # rebuilding the same pairs is fine, changing frozen ones is not
            write_pairs(a, self.build(rows), scores_bytes, info)
            other = self.score_rows(seed=1)
            other_bytes = b"".join(json.dumps(r).encode() + b"\n" for r in other)
            with self.assertRaises(AssertionError):
                write_pairs(a, self.build(other), other_bytes, info)


class TestSweepConfigs(unittest.TestCase):
    def test_seeds_threaded_and_outputs_separate(self):
        sft, ev, run, config_dir = make_configs(7, 1)
        self.assertEqual(run, "b100_split7_s1")
        self.assertEqual(sft["training"]["seed"], 1)
        self.assertEqual(ev["infer"]["seed"], 1)
        self.assertEqual(ev["sft_config"], f"{config_dir}/sft_modal.yaml")
        self.assertEqual(ev["paths"]["splits"], "/vol/data/b100_split7/splits.json")
        self.assertEqual(sft["paths"]["train_jsonl"], "/vol/data/b100_split7/sft_train_mixed.jsonl")
        outputs = lambda s, e: {s["paths"][k] for k in ["output_dir", "test_output_dir", "merged_dir"]} | \
            {e["paths"][k] for k in ["model_path", "preds_dir", "select_merged_root"]}  # noqa: E731
        a = outputs(sft, ev)
        self.assertTrue(all(f"/{run}/" in p or p.endswith(f"/{run}") for p in a), a)
        sft2, ev2, _, _ = make_configs(7, 2)
        self.assertFalse(a & outputs(sft2, ev2))
        # the default seeds still don't write where the existing b100 runs are
        sft42, ev42, run42, _ = make_configs(SEED, SEED)
        self.assertEqual(run42, "b100_s42")
        self.assertNotIn(sft42["paths"]["output_dir"], {"/vol/ckpt/sft_b100", "/vol/ckpt/sft_b100_mixed"})

    def test_everything_else_is_the_template(self):
        sft, ev, _, _ = make_configs(7, 1)
        from common import load_config
        tmpl = load_config(os.path.join(REPO_ROOT, "configs", "sft_modal_b100_mixed.yaml"))
        self.assertEqual(sft["lora"], tmpl["lora"])
        self.assertEqual(sft["processor"], tmpl["processor"])
        self.assertEqual({k: v for k, v in sft["training"].items() if k != "seed"},
                         {k: v for k, v in tmpl["training"].items() if k != "seed"})


if __name__ == "__main__":
    unittest.main()
