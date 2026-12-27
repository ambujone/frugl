# Does the GGUF still have the training: the marks

Written on 2026-12-27, before the first weight was downloaded. A missed mark ends the claim "One command
tells you if your GGUF still has your training" and is not tried again with other settings. The models of
others are counted here and not named.

## The kill test

**Which 20.** Hugging Face lists the repos created in December 2026 with an adapter in PEFT form
(`adapter_model.safetensors`) and those with a GGUF file. A pair is an adapter and a GGUF file of the whole
model by the same author, in one repo, or where the one repo names the other as its base, or with the same name
but for words such as `lora` and `gguf`. The base has at most 3B params and can be downloaded without a form.
The name or the card says that it is for code, math, office paperwork, finance or support tickets. The newest
first, one for each author, the first 20 whose files can be read. A repo that gives several GGUF files counts
with its Q4_K_M file, or else with the smallest one.

**What is measured**, in PyTorch and not with frugl. The base, the base with the adapter in PEFT and the
base with the weights that the `gguf` package reads from the file get the same 8 prompts. The adapter writes 32
tokens to each, the likeliest each time. `D(x)` is the mean over those tokens of the KL divergence, in nats, of the
scores of `x` from those of the adapter. The file gets the prompt as its own chat template writes it.

**A difference that a user would notice:** `D(file)` is at least 0.1 and at least half of `D(base)`, and the
tensors or the metadata show the cause. If the file is from another training run than the adapter, which its
tensors show, the pair does not count as one that differs.

**Stop** if fewer than 2 of 20 differ so.

## The check

| | What is measured | Mark |
|---|---|---|
| 1 | Planted faults of five kinds in 4 small models of December 2026: scale lost, one target module missing, wrong tie of the output layer, wrong chat template, quantized too far | 20 of 20 found, each with its kind and its layer or tensor |
| 2 | Right exports of small models of December 2026, in f16, bf16, 8 bits and 4 to 5 bits | no alarm in 10 of 10 |
| 3 | The largest resident memory of the check | under the size of the larger model file plus 1 GB, in each run of 1 and 2 |
| 4 | Programs that have to be installed next to frugl | none |

A planted file of the last kind counts if `D(file)` is at least half of `D(base)`, and a right export if it is less
than a quarter. The limits of the check are set on other models than those of 1 and 2 and stay as they are
from the first run of 1 on.
