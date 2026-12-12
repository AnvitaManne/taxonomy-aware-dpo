"""DPO on top of the SFT model. The same script for every run; only --variant (which pair file) changes.

Variants: random, visual, taxonomy (pairs/, pairs/b100*/, from the cross-fit classifier) and self (the SFT model's
own top wrong seen species, src/self_negatives.py, in its own folder: --pairs_dir pairs/b100/self_s42).

- Starts from C's merged SFT model and adds a NEW LoRA with the same settings as SFT (the `lora` block of
  configs/sft.yaml: r=16, alpha=32, language model only). The vision encoder and projector stay frozen.
- Reference model = the same model with the LoRA turned off, i.e. the SFT model. TRL does this
  automatically when we pass a peft_config and no ref_model.
- bf16, beta=0.1, 1 epoch, effective batch 16, gradient checkpointing.
- Saves a checkpoint (the LoRA adapter + optimizer state) every 100 steps and at the end. Starting the
  same command again resumes from the last checkpoint.
- Writes every logged step (loss, reward accuracy, ...) to <out>/log.jsonl so teammates can watch progress.

The learning rate is fixed at DPO_LR (below), picked by the LR check, so all three runs use the same one.

On Modal (see README):  modal run --detach modal_app.py::dpo --variant visual
Directly:               python src/dpo.py --variant visual
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from datasets import Dataset, Image, List
from peft import LoraConfig
from transformers import Qwen2_5_VLForConditionalGeneration, TrainerCallback
from trl import DPOConfig, DPOTrainer

from common import (
    CKPT,
    CUB_DIR,
    LORA,
    MAX_PIXELS,
    MODEL_ID,
    PAIRS,
    SEED,
    load_processor,
    read_json,
    read_jsonl,
    write_json,
)

EFFECTIVE_BATCH = 16
# Picked by the LR check (Nov 29): 150 steps of DPO-random from the SFT model, val species accuracy
# SFT 82.67%, lr 5e-6 83.50%, lr 5e-5 61.17% (5e-5 broke the answers: valid paths 96.5% -> 30%).
DPO_LR = 5e-6


def check_inputs(args, pairs_file):
    """Fail in seconds, before any GPU time is spent, if an input is missing or not the frozen version."""
    assert args.model == MODEL_ID or (Path(args.model) / "config.json").exists(), f"model not found: {args.model}"
    assert pairs_file.exists(), f"pair file not found: {pairs_file}"
    rows = read_jsonl(pairs_file)
    assert rows and len(rows) % 2 == 0, f"{pairs_file} should have 2 pairs per image, has {len(rows)} rows"
    missing = [r["image_path"] for r in rows if not (CUB_DIR / r["image_path"]).exists()]
    assert not missing, f"{len(missing)} images missing under {CUB_DIR}, e.g. {missing[0]}"

    manifest = pairs_file.parent / "MANIFEST.json"  # written by A when the pair files were frozen
    if manifest.exists():
        expected = read_json(manifest)["sha256"][f"pairs/{pairs_file.name}"]
        assert hashlib.sha256(pairs_file.read_bytes()).hexdigest() == expected, f"{pairs_file} differs from MANIFEST"
    return rows


def check_same_settings(args, out):
    """A resumed run must use exactly the settings it started with (e.g. not a different LR by mistake)."""
    settings = {k: v for k, v in vars(args).items() if k != "name"} | {"lr": DPO_LR}
    # runs from before these options existed saved no such keys
    for key in ["sft_weight", "no_gradient_checkpointing"]:
        if not settings[key]:
            settings.pop(key)
    if settings["dpo_weight"] == 1.0:
        settings.pop("dpo_weight")
    saved = out / "run_args.json"
    if saved.exists():
        assert read_json(saved) == settings, f"{out} was started with {read_json(saved)}, now {settings}"
    else:
        write_json(settings, saved)


def last_complete_checkpoint(out):
    """Newest checkpoint that was fully written. trainer_state.json is the last file the Trainer saves, so a
    checkpoint without it was cut off (e.g. the job was killed while saving) and is skipped."""
    done = [c for c in out.glob("checkpoint-*") if (c / "trainer_state.json").exists()]
    return str(max(done, key=lambda c: int(c.name.split("-")[1]))) if done else None


def build_dataset(rows):
    """Pair file rows -> the conversational format TRL expects. Images are decoded lazily, one batch at a time.
    TRL puts the image before the prompt text in the user turn (same as a standard Qwen2.5-VL chat)."""
    ds = Dataset.from_dict({
        "images": [[str(CUB_DIR / r["image_path"])] for r in rows],
        "prompt": [[{"role": "user", "content": r["prompt"]}] for r in rows],
        "chosen": [[{"role": "assistant", "content": r["chosen"]}] for r in rows],
        "rejected": [[{"role": "assistant", "content": r["rejected"]}] for r in rows],
    })
    return ds.cast_column("images", List(Image()))


class LogToFile(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["random", "visual", "taxonomy", "self"])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--max_steps", type=int, default=-1, help="-1 = one full epoch")
    p.add_argument("--batch_size", type=int, default=2, help="per-device; grad accumulation makes it up to 16")
    p.add_argument("--model", default=str(CKPT / "sft_merged"))
    p.add_argument("--pairs_dir", default=str(PAIRS))
    p.add_argument("--name", default=None, help="output folder under ckpt/ (default dpo_{variant}_s{seed})")
    p.add_argument("--no_gradient_checkpointing", action="store_true",
                   help="faster, needs more GPU memory (with --batch_size 4: ~5.6 s/step and 23.5 GB on an A100-40GB, vs ~13 s/step with the defaults)")
    p.add_argument("--sft_weight", type=float, default=0.0,
                   help="weight of an extra SFT loss on the chosen answer (0 = plain DPO, as in the full runs)")
    p.add_argument("--dpo_weight", type=float, default=1.0,
                   help="weight of the DPO loss; 0 with --sft_weight 1 = control run: the same steps, SFT loss only")
    args = p.parse_args()
    assert EFFECTIVE_BATCH % args.batch_size == 0

    out = CKPT / (args.name or f"dpo_{args.variant}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    pairs_file = Path(args.pairs_dir) / f"{args.variant}.jsonl"
    print(f"model: {args.model}\npairs: {pairs_file}\noutput: {out}")
    rows = check_inputs(args, pairs_file)
    check_same_settings(args, out)
    last = last_complete_checkpoint(out)
    if last:
        state = read_json(Path(last) / "trainer_state.json")
        if state["global_step"] >= state["max_steps"]:  # resuming a finished run would train an extra step
            print(f"already finished at step {state['global_step']} ({last}); nothing to do")
            return

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16)
    peft_config = LoraConfig(
        r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
        target_modules=LORA["target_modules_regex"], task_type="CAUSAL_LM"
    )
    config = DPOConfig(
        output_dir=str(out),
        seed=args.seed,
        learning_rate=DPO_LR,
        num_train_epochs=1,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=EFFECTIVE_BATCH // args.batch_size,
        warmup_steps=0.1,  # < 1 means a fraction of all steps
        beta=0.1,
        # plain DPO, or DPO + an SFT loss on the chosen answer: keeps the correct answer likely (plain DPO pushed
        # it from ~54% to ~5% in the full runs, see README)
        loss_type=["sigmoid", "sft"] if args.sft_weight else ["sigmoid"],
        loss_weights=[args.dpo_weight, args.sft_weight] if args.sft_weight else None,
        max_length=None,  # never truncate: that could cut image tokens
        bf16=True,
        activation_checkpointing=not args.no_gradient_checkpointing,
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=config,
        train_dataset=build_dataset(rows),
        processing_class=load_processor(MODEL_ID, MAX_PIXELS),
        peft_config=peft_config,
        callbacks=[LogToFile(out / "log.jsonl")],
    )
    trainer.model.print_trainable_parameters()

    if last:
        print("resuming from", last)
    metrics = trainer.train(resume_from_checkpoint=last).metrics
    print(f"{metrics['train_runtime'] / max(1, trainer.state.global_step):.1f} s/step, "
          f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("done. checkpoints in", out)


if __name__ == "__main__":
    main()
