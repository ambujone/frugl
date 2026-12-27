# Qwen 3.5 in Ollama and llama.cpp: the marks

Written on 2026-12-27, before the first measurement. A missed mark ends the claim "Teach today's small
Qwen your job and run it in Ollama" and is not tried again with other settings.

llama.cpp is commit 3aac6b7107c80316abaf2920ec48f579485fca27, built for the CPU. The model for users is
SovereignStudio/Krill-0.8B, created 2026-12-25. Qwen/Qwen3.5-0.8B (2026-02-28) and Qwen/Qwen3-0.6B
(2025-04-27) are only for tests of the code. "Merged" is a LoRA that frugl trained, merged into the
weights.

| | What is measured | Mark |
|---|---|---|
| 1 | Tensors of the bf16 file and of `convert_hf_to_gguf.py --outtype bf16` from the same merged weights: names, shapes, types and bytes | all equal |
| 2 | The same first 30 greedy tokens in frugl and llama.cpp with the merged bf16 file, 20 prompts in `prompts.jsonl`. A tie counts as a miss and a reply that ends sooner has to end at the same token | at least 18 of 20 |
| 3 | Next-token scores after those prompts: mean over the prompts of the largest difference of a log probability among llama.cpp's top 10 | at most 2 times that of Qwen3-0.6B |
| 4 | The trained LoRA changes the same replies in both: prompts where "the reply differs from that of the model without LoRA" is the same in frugl and in llama.cpp | at least 18 of 20 |
| 5 | Commands from the trained model to `ollama run` | 1 |
| 6 | Peak memory of the bf16 export against that of a Qwen3 of the same size: random weights, 248,320 tokens, 1,024 channels, 32 layers, 757.7 million params | at most 1.2 times |

q8 and q4 have no mark of their own. They have to load, and `frugl export --check` has to pass.

## The way back: train a Qwen 3.5 from a GGUF file

Written before the first measurement, with SovereignStudio/Krill-0.8B (2026-12-25) and its bf16 file from
`convert_hf_to_gguf.py`.

1. `frugl new krill.gguf --chat -o new/chat.frugl` gives every tensor of the model's own `model.safetensors`
   that the program reads, bit for bit in bf16.
2. The tokenizer that it writes gives the same tokens as the model's own for all rows of `train.jsonl` and
   `val.jsonl` and for this repo's `docs/guide.md`.
3. The program trains from those files with the same loss in each of 3 steps as from the model's own.
