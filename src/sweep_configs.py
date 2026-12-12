"""Configs for one run of the seen/unseen pipeline on a given split seed and run seed.

  split seed  which 100 species are seen (src/b100.py --split-seed): data/<split>/, pairs/<split>/
  run seed    SFT training seed, DPO --seed, vLLM seed

Writes configs/sweep/<run>/sft_modal.yaml and eval_modal.yaml, with <run> = <split>_s<seed> (e.g. b100_s42,
b100_split7_s1; common.sweep_run_name). Copies of configs/sft_modal_b100_mixed.yaml and eval_modal_b100.yaml (the
setup DPO-b100 used) with every output under its own folder, so runs never overwrite each other or the old ones:
  /vol/ckpt/<run>/sft, sft_merged, select_merged, dpo_<variant>   /vol/preds/<run>/
Then prints the commands for the whole run.

    python src/sweep_configs.py --split-seed 7 --seed 1
"""
import argparse
import os

import yaml

from common import REPO_ROOT, SEED, b100_name, load_config, sweep_run_name

SFT_TEMPLATE = "configs/sft_modal_b100_mixed.yaml"
EVAL_TEMPLATE = "configs/eval_modal_b100.yaml"
VOL = "/vol"


def make_configs(split_seed, seed, sft_data="mixed"):
    """(sft config, eval config, run name, config dir) for one split seed + run seed"""
    split = b100_name(split_seed)
    run = sweep_run_name(split_seed, seed)
    config_dir = f"configs/sweep/{run}"
    train_file = "sft_train_mixed.jsonl" if sft_data == "mixed" else "sft_train.jsonl"

    sft = load_config(os.path.join(REPO_ROOT, SFT_TEMPLATE))
    sft["paths"].update({
        "train_jsonl": f"{VOL}/data/{split}/{train_file}",
        "val_jsonl": f"{VOL}/data/{split}/sft_val.jsonl",
        "output_dir": f"{VOL}/ckpt/{run}/sft",
        "test_output_dir": f"{VOL}/ckpt/{run}/sft_limit_test",
        "merged_dir": f"{VOL}/ckpt/{run}/sft_merged",
    })
    sft["training"]["seed"] = seed

    ev = load_config(os.path.join(REPO_ROOT, EVAL_TEMPLATE))
    ev["sft_config"] = f"{config_dir}/sft_modal.yaml"
    ev["paths"].update({
        "splits": f"{VOL}/data/{split}/splits.json",
        "model_path": f"{VOL}/ckpt/{run}/sft_merged",
        "preds_dir": f"{VOL}/preds/{run}",
        "select_merged_root": f"{VOL}/ckpt/{run}/select_merged",
    })
    ev["infer"]["seed"] = seed
    return sft, ev, run, config_dir


def commands(split_seed, seed, run, config_dir):
    split = b100_name(split_seed)
    sft_cfg, eval_cfg = f"{config_dir}/sft_modal.yaml", f"{config_dir}/eval_modal.yaml"
    ckpt, merged = f"{VOL}/ckpt/{run}", f"{VOL}/ckpt/{run}/sft_merged"
    dpo = (f"--model {merged} --seed {seed} --sft-weight 1.0 --batch-size 4 --no-gradient-checkpointing")
    lines = [
        f'TADPO_ROOT="tadpo 2" python src/b100.py --split-seed {split_seed}   # skip if data/{split}/ exists',
        "modal run modal_app.py::prepare_data",
        f"modal run --detach modal_app.py::train --config {sft_cfg}",
        f"modal run modal_app.py::merge --config {sft_cfg} --checkpoint final",
        f"modal run modal_app.py::self_negatives --config {eval_cfg} --model-path {merged} "
        f"--out-dir {VOL}/pairs/{split}/self_s{seed} --shards 4",
    ]
    for variant in ["random", "visual", "taxonomy", "self"]:
        pairs = f"{VOL}/pairs/{split}/self_s{seed}" if variant == "self" else f"{VOL}/pairs/{split}"
        lines.append(f"modal run --detach modal_app.py::dpo --variant {variant} --pairs-dir {pairs} "
                     f"--name {run}/dpo_{variant} {dpo}")
    lines += [
        f"modal run modal_app.py::select_checkpoint --config {eval_cfg} --base-model {merged} "
        f"--name select_dpo_self --checkpoints {ckpt}/dpo_self/checkpoint-100,...   # each variant",
        f"modal run modal_app.py::mcq_parallel --config {eval_cfg} --model-path {merged} --tag sft_b100_mixed --scoring path",
        f"modal run modal_app.py::mcq_parallel --config {eval_cfg} --model-path {ckpt}/select_merged/<best> "
        f"--tag dpo_self_b100 --scoring path   # tags as in src/eval/mcq_metrics.py",
        f"modal volume get tadpo-vol /preds/{run} ./preds_{run}",
        f"python src/eval/mcq_metrics.py --preds-dir preds_{run} --classes data/{split}/classes.json "
        f"--out-dir results/{run} --suffix _{run}",
    ]
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split-seed", type=int, default=SEED, help="which species are seen (src/b100.py)")
    p.add_argument("--seed", type=int, default=SEED, help="run seed: SFT, DPO, vLLM")
    p.add_argument("--sft-data", choices=["mixed", "path"], default="mixed",
                   help="mixed = sft_train_mixed.jsonl (what DPO-b100 started from), path = sft_train.jsonl")
    args = p.parse_args()

    split = b100_name(args.split_seed)
    if not os.path.exists(os.path.join(REPO_ROOT, "data", split, "classes.json")):
        print(f"data/{split}/ does not exist yet: run src/b100.py --split-seed {args.split_seed} first")

    sft, ev, run, config_dir = make_configs(args.split_seed, args.seed, args.sft_data)
    os.makedirs(os.path.join(REPO_ROOT, config_dir), exist_ok=True)
    header = f"# written by src/sweep_configs.py --split-seed {args.split_seed} --seed {args.seed}; don't edit\n"
    for name, cfg in [("sft_modal.yaml", sft), ("eval_modal.yaml", ev)]:
        path = os.path.join(REPO_ROOT, config_dir, name)
        with open(path, "w") as f:
            f.write(header + yaml.safe_dump(cfg, sort_keys=False))
        print("wrote", os.path.relpath(path, REPO_ROOT))

    print(f"\nrun {run}:")
    for line in commands(args.split_seed, args.seed, run, config_dir):
        print("  " + line)


if __name__ == "__main__":
    main()
