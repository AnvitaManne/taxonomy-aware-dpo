# taxonomy-aware-dpo

LoRA fine-tuning of Qwen2.5-VL-3B-Instruct to output a bird's taxonomic path
(`Order: ...; Family: ...; Genus: ...; Species: ...`) for CUB-200-2011 images. Runs on Modal, bf16, A100.

## Layout

Pipeline: data and pairs (A) -> features and classifier (B) -> SFT (C) -> DPO x3 (B's script; + `self` on b100) -> eval (D) -> analysis.

```
configs/            sft.yaml / eval.yaml (local or Drive paths), *_modal.yaml (same, volume paths);
                    sweep/<run>/ = written by src/sweep_configs.py
data/               taxonomy, splits, image list, SFT jsonl; data/mcq/ = the Bottleneck paper's CUB benchmark
pairs/              DPO preference pairs (random, visual, taxonomy) + MANIFEST.json;
                    b100*/ = seen/unseen splits, b100*/self_s<seed>/ = self pairs + their MANIFEST.json
src/
  common.py         shared prompts, image/processor/model helpers, paths, taxonomy tree
  data_and_pairs.py A: builds data/ and pairs/ (re-running reproduces them byte for byte)
  features.py       B: frozen vision-encoder features, one vector per image
  classifier.py     B: cross-fit classifier (scores the pairs are built from) + classifier baseline
  sft.py, merge.py  C: LoRA SFT, merge a LoRA checkpoint into its base model
  dpo.py            B: the one DPO script for every variant (random, visual, taxonomy, self)
  b100.py           seen/unseen split (--split-seed) + its data and random/visual/taxonomy pairs
  self_negatives.py self pairs: the SFT model's own top wrong seen species per training photo
  sweep_configs.py  configs + commands for one split seed / run seed
  eval/             D: infer.py, metrics.py, select_checkpoint.py, summarize.py;
                    mcq_eval.py, mcq_metrics.py (Bottleneck benchmark)
  analysis/         tree_distance.py, close_relatives.py
tests/              unit tests (python -m unittest discover -s tests -v)
test_preds/         final test predictions of every model, {tag}__{mode}__test.jsonl
results/            tables and figures made from test_preds/
smoke_tests/        side experiments and what came out of them (see smoke_tests/README.md)
modal_app.py        Modal functions: prepare_data, train, merge, select_checkpoint, evaluate, dpo, mcq_evaluate,
                    self_negatives
```

Model weights are not in git: `sft_merged` and every checkpoint are on the Modal volume (`/vol/ckpt/`) and on Drive.

## Shared contracts

Eval and DPO must use these, not their own copies:

- from `src/common.py`: `PATH_PROMPT`, `SPECIES_PROMPT`, `build_messages`, `load_processor`, `norm`, `clean`
- LoRA target regex: `lora.target_modules_regex` in `configs/sft.yaml`, read it from there, don't hardcode
- max pixels: 200704 (448*448), `processor.max_pixels` in the config, pass it to `load_processor`
- species matching: `norm(pred)` against `norm()` of the species name and its `aliases` in `data/taxonomy.json`. `norm` drops hyphens, so "Black-footed" and "Black footed" only match through the aliases. `TaxonomyEvaluator` in `src/eval/metrics.py` does this
- eval configs don't repeat precision / attention / max_pixels, they read them from `sft_config`

## How to run SFT on Modal

From the repo root. Modal copies your local `src/`, `configs/`, `data/`, `pairs/`, so pull first.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install modal
modal setup
```

```bash
# once; rerun if data/ changes
modal run modal_app.py::prepare_data

# test run, writes /vol/ckpt/sft_limit_test
modal run modal_app.py::train --limit 20
modal volume get tadpo-vol /ckpt/sft_limit_test/train_log.csv .
modal run modal_app.py::merge --sft-output-dir /vol/ckpt/sft_limit_test --checkpoint final --output-dir /vol/ckpt/sft_merged_limit_test

# full run, rerun the same command to resume
modal run --detach modal_app.py::train
modal app logs -f tadpo

modal run modal_app.py::merge
modal volume get tadpo-vol /ckpt/sft_merged ./sft_merged

# cleanup
modal volume rm -r tadpo-vol /ckpt/sft_limit_test
modal volume rm -r tadpo-vol /ckpt/sft_merged_limit_test
```

Check in the test run: `compute capability (8, 0), precision: bf16`, the label-masking output,
`[trainable] OK`, finite loss. After merge: `reloaded model dtypes: {torch.bfloat16}` and a non-empty answer.

Don't run two `train` jobs at once, they write the same volume dir.

GPU is set at the top of `modal_app.py`.

## Eval on Modal

```bash
# pick the sft checkpoint: merges each into /vol/ckpt/select_merged/<name>, scores val
modal run modal_app.py::select_checkpoint --limit 20
modal run --detach modal_app.py::select_checkpoint
modal run modal_app.py::select_checkpoint --checkpoints /vol/ckpt/sft/checkpoint-200,/vol/ckpt/sft/final

# test set with the best one (preds + scores in /vol/preds)
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split val --limit 20
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split test
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split test --mode species_only
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split val --limit 20 --backend hf

modal volume get tadpo-vol /preds ./preds

# taxonomy - visual, paired bootstrap on species accuracy (cpu, local preds)
python src/eval/metrics.py --config configs/eval.yaml compare --tag-a dpo_taxonomy --tag-b dpo_visual --split test --mode path

# unit tests
python -m unittest discover -s tests -v
```

`--limit` runs write `{tag}_limit{N}__...` so they never overwrite a full run.
In the `--limit 20` run check `image tokens ...: hf N, vllm N` match and the first output looks like a path.

## How to run DPO on Modal

Needs `/vol/ckpt/sft_merged` (from `merge` above) and `prepare_data` (copies `pairs/` to the volume). All three
runs use the same script and settings; only `--variant` changes. Each run writes its own `/vol/ckpt/<name>/`,
so different runs can go at the same time. Rerun the same command to resume.

The learning rate is fixed at **5e-6** in `src/dpo.py` (`DPO_LR`), so there is no `--lr` to get wrong.
It was picked by the LR check (150 steps of DPO-random from `sft_merged`, val species accuracy): SFT 82.67%,
lr 5e-6 83.50%, lr 5e-5 61.17% (5e-5 broke the answers: valid paths 96.5% -> 30%).

```bash
# full runs (675 steps, ~2.5 h each), written to /vol/ckpt/dpo_{variant}_s42
modal run --detach modal_app.py::dpo --variant random      # A
modal run --detach modal_app.py::dpo --variant visual      # B
modal run --detach modal_app.py::dpo --variant taxonomy    # C

# progress, and the results back to your machine
modal volume get tadpo-vol /ckpt/dpo_visual_s42/log.jsonl -
modal volume get tadpo-vol /ckpt/dpo_visual_s42 ./dpo_visual_s42
```

DPO checkpoints are LoRA adapters trained on top of `sft_merged`, so they are merged into **`sft_merged`**, not
the base model (`--base-model`). Merged dirs and preds are named `<run>_<checkpoint>`.

```bash
# SFT val accuracy: the baseline the LR check compares against
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/sft_merged --tag sft --split val

# pick a DPO run's checkpoint on val (example: visual; use your variant everywhere), then test with the best one
modal run --detach modal_app.py::select_checkpoint --base-model /vol/ckpt/sft_merged --name select_dpo_visual_s42 \
    --checkpoints /vol/ckpt/dpo_visual_s42/checkpoint-100,/vol/ckpt/dpo_visual_s42/checkpoint-200,/vol/ckpt/dpo_visual_s42/checkpoint-300,/vol/ckpt/dpo_visual_s42/checkpoint-400,/vol/ckpt/dpo_visual_s42/checkpoint-500,/vol/ckpt/dpo_visual_s42/checkpoint-600,/vol/ckpt/dpo_visual_s42/checkpoint-675
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/select_merged/dpo_visual_s42_<best> --tag dpo_visual --split test
```

Use the tags `dpo_random`, `dpo_visual`, `dpo_taxonomy` for the test preds: `src/eval/summarize.py` looks for them.
Then copy the test preds into the repo: `modal volume get tadpo-vol /preds/dpo_visual__path__test.jsonl test_preds/`.

## Results (CPU, from `test_preds/`)

```bash
python src/eval/summarize.py --split test                  # results/master_results_test.csv, paired_bootstrap_test.csv, poster chart
python src/analysis/tree_distance.py --split test         # results/analysis_B_*_test.csv, B_tree_distance_test.png
python src/analysis/close_relatives.py --split test --cub /path/to/CUB_200_2011   # results/analysis_A_*_test.csv, figures/
```

## Bottleneck-paper benchmark (multiple choice, on Modal)

4 questions per test image (order, family, genus, species), 4 options each, from `data/mcq/`. `letter` is the
paper's own protocol (the model writes a letter). `path` picks, level by level, the option the model finds most
likely as the next part of its path: the fair reading for our models, which were trained to write the full path.

```bash
modal run --detach modal_app.py::mcq_evaluate --model-path Qwen/Qwen2.5-VL-3B-Instruct --tag pretrained --scoring letter
modal run --detach modal_app.py::mcq_evaluate --model-path /vol/ckpt/sft_merged --tag sft --scoring path
modal run modal_app.py::mcq_parallel --model-path /vol/ckpt/sft_merged --tag sft --scoring path --shards 4   # 4 GPUs at once
modal volume get tadpo-vol /preds/sft__mcq_path__test.jsonl test_preds/
python src/eval/mcq_metrics.py                             # results/mcq_results_test.csv, mcq_bootstrap_test.csv
```

## Seen/unseen species (b100, like HiR²)

SFT and DPO on 100 of the 200 species (`src/b100.py`: random 100 with seed 42, `data/b100/`, `pairs/b100/`; every
wrong answer in the pairs is a seen species), tested on all 200 with the benchmark above, split into seen and unseen.
DPO here adds an SFT loss on the chosen answer (`--sft-weight 1.0`); `dpo_taxonomy_b100_plain` is plain DPO.

```bash
TADPO_ROOT="tadpo 2" python src/b100.py                    # data/b100/, pairs/b100/ (needs features/)
modal run modal_app.py::prepare_data                       # copies them to the volume
modal run --detach modal_app.py::train --config configs/sft_modal_b100.yaml
modal run modal_app.py::merge --config configs/sft_modal_b100.yaml --checkpoint final
modal run --detach modal_app.py::dpo --variant taxonomy --model /vol/ckpt/sft_b100_merged --pairs-dir /vol/pairs/b100 \
    --sft-weight 1.0 --batch-size 4 --no-gradient-checkpointing --name dpo_taxonomy_b100
modal run modal_app.py::select_checkpoint --config configs/eval_modal_b100.yaml --base-model /vol/ckpt/sft_b100_merged \
    --name select_dpo_taxonomy_b100 --checkpoints /vol/ckpt/dpo_taxonomy_b100/checkpoint-100,...
modal run --detach modal_app.py::mcq_evaluate --model-path <best> --tag dpo_taxonomy_b100 --scoring path
python src/eval/mcq_metrics.py --preds-dir smoke_tests/b100 --classes data/b100/classes.json --out-dir smoke_tests/b100 --suffix _b100 --by-sister
```

### DPO `self`: the model's own mistakes

Negatives = the 2 wrong **seen** species the SFT model itself scores highest for each training photo, collected once
before DPO (`src/self_negatives.py`). Score = the benchmark's `path` scoring (same code, `mcq_eval.scored_tokens` /
`mean_logprob`): mean log-prob of `Order: ...; Family: ...; Genus: ...; Species: ...<|im_end|>` after `Order:`, for
every seen species' path. 2 pairs per photo, 5396 for b100, every negative a seen species (asserted). The pairs only
depend on the saved `scores.jsonl`, so rebuilding gives the same file, and a rebuild that would change a frozen
`self.jsonl` fails against its `MANIFEST.json`. Score with the model DPO starts from (`sft_b100_mixed_merged`).

```bash
# test run, own dir (a build freezes its out dir)
modal run modal_app.py::self_negatives --model-path /vol/ckpt/sft_b100_mixed_merged --out-dir /vol/pairs/self_limit_test --limit 8
modal volume rm -r tadpo-vol /pairs/self_limit_test

# ~270k scored paths (2698 photos x 100 species), split over 4 GPUs; writes /vol/pairs/b100/self_s42/
modal run modal_app.py::self_negatives --model-path /vol/ckpt/sft_b100_mixed_merged --out-dir /vol/pairs/b100/self_s42

# into the repo, so the pairs are frozen with the rest (prepare_data copies them back to the volume)
modal volume get tadpo-vol /pairs/b100/self_s42 pairs/b100/

# DPO: same settings as the other b100 runs (lr 5e-6, beta 0.1, 1 epoch, batch 16, + SFT loss weight 1.0)
modal run --detach modal_app.py::dpo --variant self --model /vol/ckpt/sft_b100_mixed_merged \
    --pairs-dir /vol/pairs/b100/self_s42 --sft-weight 1.0 --batch-size 4 --no-gradient-checkpointing --name dpo_self_b100
modal run modal_app.py::select_checkpoint --config configs/eval_modal_b100.yaml --base-model /vol/ckpt/sft_b100_mixed_merged \
    --name select_dpo_self_b100 --checkpoints /vol/ckpt/dpo_self_b100/checkpoint-100,...
modal run modal_app.py::mcq_parallel --model-path /vol/ckpt/select_merged/dpo_self_b100_<best> --tag dpo_self_b100 --scoring path
```

### Sweeping the split and the seed

Two seeds, both parameters:
- **split seed** (`src/b100.py --split-seed N`): which 100 species are seen, plus the classifier folds, random
  pairs and mixed SFT rows built from it. 42 = the original `data/b100/`, `pairs/b100/`; any other N writes
  `data/b100_splitN/`, `pairs/b100_splitN/`.
- **run seed** (`--seed`): SFT `training.seed`, DPO `--seed`, vLLM seed. Self pairs depend on the SFT model, so they
  go in `pairs/<split>/self_s<seed>/`.

`src/sweep_configs.py` writes `configs/sweep/<run>/{sft,eval}_modal.yaml` (`<run>` = `b100_splitN_s<seed>`, or
`b100_s<seed>` on split 42) and prints every command of the run. Everything a run writes is under
`/vol/ckpt/<run>/` and `/vol/preds/<run>/`, so runs never overwrite each other or the runs above.

```bash
TADPO_ROOT="tadpo 2" python src/b100.py --split-seed 7      # data/b100_split7/, pairs/b100_split7/ (needs features/)
python src/sweep_configs.py --split-seed 7 --seed 1        # configs/sweep/b100_split7_s1/ + the commands below
git add data/b100_split7 pairs/b100_split7 configs/sweep/b100_split7_s1

modal run modal_app.py::prepare_data
modal run --detach modal_app.py::train --config configs/sweep/b100_split7_s1/sft_modal.yaml
modal run modal_app.py::merge --config configs/sweep/b100_split7_s1/sft_modal.yaml --checkpoint final
modal run modal_app.py::self_negatives --config configs/sweep/b100_split7_s1/eval_modal.yaml \
    --model-path /vol/ckpt/b100_split7_s1/sft_merged --out-dir /vol/pairs/b100_split7/self_s1
# one per variant: random / visual / taxonomy use --pairs-dir /vol/pairs/b100_split7
modal run --detach modal_app.py::dpo --variant self --pairs-dir /vol/pairs/b100_split7/self_s1 \
    --name b100_split7_s1/dpo_self --model /vol/ckpt/b100_split7_s1/sft_merged --seed 1 \
    --sft-weight 1.0 --batch-size 4 --no-gradient-checkpointing
modal run modal_app.py::select_checkpoint --config configs/sweep/b100_split7_s1/eval_modal.yaml \
    --base-model /vol/ckpt/b100_split7_s1/sft_merged --name select_dpo_self \
    --checkpoints /vol/ckpt/b100_split7_s1/dpo_self/checkpoint-100,...
modal run modal_app.py::mcq_parallel --config configs/sweep/b100_split7_s1/eval_modal.yaml \
    --model-path /vol/ckpt/b100_split7_s1/select_merged/dpo_self_<best> --tag dpo_self_b100 --scoring path
modal volume get tadpo-vol /preds/b100_split7_s1 ./preds_b100_split7_s1
python src/eval/mcq_metrics.py --preds-dir preds_b100_split7_s1 --classes data/b100_split7/classes.json \
    --out-dir results/b100_split7_s1 --suffix _b100_split7_s1
```

Same split, new run seed: skip `b100.py`, run `sweep_configs.py --split-seed 7 --seed 2` and the commands it prints.
Use the same tags as the b100 runs (`sft_b100_mixed`, `dpo_{random,visual,taxonomy,self}_b100`) inside each run's
preds dir; `mcq_metrics.py` looks for them.
