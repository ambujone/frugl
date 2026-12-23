"""Writes what TRL's GRPOTrainer computes on fixed replies, for the check in
crates/frugl-train/src/grpo.rs.

    python grpo_reference.py > grpo_golden.json

The model is the small Qwen3 of finetune_reference.py with LoRA from PEFT.
Each of 50 steps trains on the same group of 4 replies of different lengths,
in `one`, or on two such groups whose gradients it accumulates, in `two`.
TRL gets them from its `rollout_func` and computes the rest itself: the
advantages, the loss, how the groups weigh and the AdamW steps. The file holds
some of the weights at the end. Needs torch, transformers, peft, trl and datasets. The numbers are
from trl 1.20.0 with its default loss.
"""

import contextlib
import json
import sys
import tempfile

import torch
from datasets import Dataset
from finetune_reference import CONFIGS, base_name, build, probes
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from trl import GRPOConfig, GRPOTrainer

STEPS = 50
# The two prompts, each with its replies, which end with the stop token 1, and
# their rewards.
GROUPS = [
    ([5, 9, 13], [([20, 21, 1], 1.0), ([22, 1], 0.0), ([23, 24, 25, 26, 1], 0.5), ([27, 28, 29, 1], 0.0)]),
    (
        [7, 40, 41, 42, 8],
        [([30, 1], 0.0), ([31, 32, 33, 34, 35, 36, 1], 2.0), ([37, 1], 0.0), ([38, 39, 50, 51, 52, 53, 54, 1], 0.0)],
    ),
]


def run(steps, groups, **options):
    model = build(CONFIGS["qwen3"], True)
    vocab = Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0"))
    vocab.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=vocab, pad_token="0", eos_token="1", unk_token="0")
    text = {" ".join(map(str, p)): (p, replies) for p, replies in groups}

    def rollout(prompts, trainer):
        at = {p: iter(text[p][1]) for p in text}
        ids = [next(at[p])[0] for p in prompts]
        return {"prompt_ids": [text[p][0] for p in prompts], "completion_ids": ids, "logprobs": None}

    def reward(prompts, completion_ids, **_):
        scores = {(p, tuple(ids)): r for p in text for ids, r in text[p][1]}
        return [scores[p, tuple(ids)] for p, ids in zip(prompts, completion_ids)]

    with tempfile.TemporaryDirectory() as d:
        args = GRPOConfig(
            output_dir=d,
            use_cpu=True,
            bf16=False,
            report_to="none",
            save_strategy="no",
            disable_tqdm=True,
            logging_strategy="no",
            gradient_checkpointing=False,
            per_device_train_batch_size=4,
            num_generations=4,
            gradient_accumulation_steps=len(groups),
            max_completion_length=8,
            max_steps=steps,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            adam_beta2=0.95,
            weight_decay=0.0,
            max_grad_norm=0.0,
            **options,
        )
        data = Dataset.from_dict({"prompt": list(text)})
        trainer = GRPOTrainer(
            model, reward, args=args, train_dataset=data, processing_class=tok, rollout_func=rollout
        )
        trainer.train()
    return {base_name(n): p.detach() for n, p in model.named_parameters() if p.requires_grad}


def main():
    torch.set_num_threads(1)
    # TRL prints its log to stdout.
    with contextlib.redirect_stdout(sys.stderr):
        out = {"one": probes(run(STEPS, GROUPS[:1])), "two": probes(run(STEPS, GROUPS))}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
