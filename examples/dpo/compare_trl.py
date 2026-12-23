"""Trains dpo.frugl with frugl and the same model with TRL's DPOTrainer and
compares the two: same weights, same LoRA start, same pairs in the same order.

    pip install torch transformers peft trl datasets safetensors huggingface_hub
    python examples/dpo/compare_trl.py

Needs a `frugl` newer than 0.5.13 on the PATH and downloads the model. Another
model of the same shape can be given, such as HuggingFaceTB/SmolLM2-135M.
Prints both losses of each step and exits with 1 if one is more than LOSS apart
or the trained weights are more than WEIGHTS apart, as a share of how far
training moved them.
"""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from datasets import Dataset
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer

HERE = Path(__file__).resolve().parent
INSTRUCT = "HuggingFaceTB/SmolLM2-135M-Instruct"
STEPS, PAIRS, T, LR = 50, 2, 128, 1e-4  # PAIRS in a batch, so B is twice that
LOSS, WEIGHTS = 1e-4, 1e-3


def frugl(directory, program, steps, out):
    """The LoRA params, by the names that PEFT gives them, and the log of a run."""
    command = ["frugl", "train", program, "--steps", str(steps), "--sample", "0"]
    command += ["--tokenizer", "tokenizer.json", "--save", out, "--log", f"{out}.jsonl"]
    subprocess.run(command, check=True, cwd=directory)
    log = (directory / f"{out}.jsonl").read_text().splitlines()
    return load_file(directory / out), [json.loads(line) for line in log]


def groups(ends):
    """The lengths by which frugl groups rows whose last counted token is at
    `ends` (`lengths_of` in crates/frugl-train/src/short.rs)."""
    unit = T // 16
    units = [-(-e // unit) for e in ends]

    def work(lengths):
        return sum(min(s for s in lengths if s >= min(k * unit, T)) for k in units) / (len(ends) * T)

    lengths = [T]
    for _ in range(3):
        now = work(lengths)
        saved, s = max((now - work([*lengths, s]), s) for s in range(unit, T, unit))
        if saved < 0.05 * now:
            break
        lengths.append(s)
    return sorted(lengths)


def order(pairs):
    """The pairs that frugl draws in its first pass with seed 0, for pairs of
    rows that end at `pairs` (`Trainer::pass` in crates/frugl-train/src/lib.rs)."""
    mask = 2**64 - 1

    def numbers(state):
        while True:
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            yield z ^ (z >> 31)

    def shuffle(v):
        for i in range(len(v) - 1, 0, -1):
            j = int((next(rng) >> 11) / 2**53 * (i + 1))
            v[i], v[j] = v[j], v[i]

    assert len(pairs) == STEPS * PAIRS
    rng = numbers(next(numbers(0x6A09E667F3BCC908)))
    lengths = groups([end for pair in pairs for end in pair])
    drawn = list(range(len(pairs)))
    shuffle(drawn)
    drawn.sort(key=lambda p: min(s for s in lengths if s >= max(pairs[p])))
    batches = [drawn[i : i + PAIRS] for i in range(0, len(drawn), PAIRS)]
    shuffle(batches)
    return sum(batches, [])


class Trainer(DPOTrainer):
    """DPOTrainer that takes the pairs in order and keeps the exact losses."""

    losses = []

    def _get_train_sampler(self, *_):
        return torch.utils.data.SequentialSampler(self.train_dataset)

    def compute_loss(self, *args, **kwargs):
        loss = super().compute_loss(*args, **kwargs)
        self.losses.append(loss.item())
        return loss


def trl(name, start, out):
    """The LoRA params and the losses of the same run in TRL."""
    tokenizer = AutoTokenizer.from_pretrained(INSTRUCT)
    rows, ends = [], []
    for line in open(HERE / "train.jsonl"):
        pair = json.loads(line)
        # frugl reads a prompt string as the user's message.
        user = [{"role": "user", "content": pair["prompt"]}]
        prompt = tokenizer.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
        rows.append({**pair, "prompt": prompt})
        # TRL ends each reply with the eos token, so that is the last one that counts.
        texts = [prompt + pair[k] + tokenizer.eos_token for k in ("chosen", "rejected")]
        ends.append([len(tokenizer(text)["input_ids"]) - 1 for text in texts])
    targets = [f"{p}_proj" for p in ("q", "k", "v", "o", "gate", "up", "down")]
    trainer = Trainer(
        model=AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32),
        args=DPOConfig(
            output_dir=out, max_steps=STEPS, per_device_train_batch_size=PAIRS, max_length=None,
            learning_rate=LR, lr_scheduler_type="constant", adam_beta2=0.95, max_grad_norm=0.0, beta=0.1,
            bf16=False, use_cpu=True, save_strategy="no", logging_strategy="no", report_to="none",
            disable_tqdm=True,
        ),
        train_dataset=Dataset.from_list([rows[p] for p in order(ends)]),
        processing_class=tokenizer,
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules=targets),
    )
    assert get_peft_model_state_dict(trainer.model).keys() == start.keys()
    set_peft_model_state_dict(trainer.model, start)
    trainer.train()
    return get_peft_model_state_dict(trainer.model), trainer.losses


def by_param(tensors):
    """The tensors of all layers as one, as frugl holds them."""
    params = {}
    for name in sorted(tensors):
        params.setdefault(re.sub(r"\.\d+\.", ".", name), []).append(tensors[name])
    return {name: torch.stack(layers) for name, layers in params.items()}


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else INSTRUCT
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for file in ("train.jsonl", "val.jsonl"):
            (tmp / file).symlink_to(HERE / file)
        (tmp / "model.safetensors").symlink_to(hf_hub_download(name, "model.safetensors"))
        for file in ("tokenizer.json", "tokenizer_config.json"):
            (tmp / file).symlink_to(hf_hub_download(INSTRUCT, file))
        source = (HERE / "dpo.frugl").read_text()
        assert "lr = 1e-4" in source
        (tmp / "dpo.frugl").write_text(source)
        # A step with a learning rate of 0 gives the params that a run starts from.
        (tmp / "still.frugl").write_text(source.replace("lr = 1e-4", "lr = 0.0"))
        start, _ = frugl(tmp, "still.frugl", 1, "start.safetensors")
        ours, log = frugl(tmp, "dpo.frugl", STEPS, "tuned.safetensors")
        theirs, want = trl(name, start, tmp / "trl")
    losses = [line["loss"] for line in log if line["step"] > 0]
    print("step    frugl      TRL")
    for k, (a, b) in enumerate(zip(losses, want, strict=True), 1):
        print(f"{k:4}  {a:.6f}  {b:.6f}")
    loss = max(abs(a - b) for a, b in zip(losses, want))
    ours, theirs, start = by_param(ours), by_param(theirs), by_param(start)
    far = max(((ours[k] - theirs[k]).norm() / (theirs[k] - start[k]).norm()).item() for k in ours)
    print(f"{name}")
    print(f"loss on the held-out pairs: {log[0]['val']:.4f} before, {log[-1]['val']:.4f} after {STEPS} steps")
    print(f"largest difference of a loss: {loss:.1e}")
    print(f"largest difference of a LoRA param, as a share of its change: {far:.1e}")
    sys.exit(loss > LOSS or far > WEIGHTS)


main()
