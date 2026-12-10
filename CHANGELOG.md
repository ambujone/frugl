# Changelog

User-visible changes in each release. A pull request that changes what users see adds a line under Unreleased.

## Unreleased

- `frugl serve` and `frugl chat` read a new part of a conversation in the chunks of the prefill, after the tokens that the KV cache holds, when that is faster than reading it a token at a time. Before, a new part was read a token at a time unless it was long next to the whole context, and then the whole conversation was read again from the start. On a Tesla T4 with Qwen3-0.6B at `--context 16384`, opencode's 552-token title request gave its first token after 15 s instead of 46 s. The logits are unchanged.
- `frugl serve --backend cuda` checks that the model fits in 9/10 of the memory the GPU has free, instead of 3/4 of the computer's memory, and makes the GPU copy of the weights, KV cache and buffers once, at its planned size. Before, Qwen3-0.6B at `--context 32768` on a 15 GB Tesla T4 passed the check against the computer's 31 GiB, and every long request then failed for lack of GPU memory. It now runs, with a peak of 9,465 MiB on the GPU for a 9.12 GiB plan. When a model directory does not fit, serve names a `--context` that does.
- The web page also plans running a model to generate text. Pick a Hugging Face model, a context up to the model's longest and f32, bf16, q8 or q4 weights, and it shows the weights, KV cache and temporary buffers that `frugl plan --sample` plans, and whether they fit your memory. With bf16 weights Llama 3.2 1B plans 2.63 GiB at 1K tokens and 3.81 GiB at 8K. A plan with a tensor of 2^31 values or more, as a model with 64 heads has at 128K tokens, is too large for the page's 32-bit WebAssembly, and `frugl plan --sample` plans it instead.
- Qwen3's chat template writes tools, tool calls and their results as transformers does, so conversations to fine-tune on may have `tools`, `tool_calls` and messages with the role `tool`, as in OpenAI's fine-tuning files. The loss counts the tool calls of a reply but not the results of the tools. For Qwen3-0.6B the tokens and masks are those of transformers on 9 conversations with tools. On a Kaggle CPU, Qwen3-0.6B with a get_weather tool at temperature 0 wrote the same tool call in `frugl sample` as in transformers' greedy `generate`, and after the tool's result the same answer. Other templates still refuse tools.
- `frugl chat` and fine-tuning on conversations work with Qwen3's chat template, with thinking off as transformers' `enable_thinking=False` writes it. A reply starts after an empty think block, which the loss does not count, and the replies before the last user message leave out their think blocks. For Qwen3-0.6B the tokens and masks are those of transformers on 18 conversations. On a Kaggle CPU, a two-message `frugl chat` with Qwen3-0.6B at temperature 0 gave the same replies as transformers' greedy `generate`. Templates that always think, such as QwQ's, are still an error.
- `frugl sample` and `frugl chat` read the prompt in chunks when the context is longer than 2048 tokens. Each chunk attends to the KV cache filled so far and to itself, so the prefill's attention scores are a chunk by T instead of T by T, and its memory grows linearly with the context. `frugl plan --sample` for Llama 3.2 1B with bf16 weights now plans 3.57 GiB at 4096 tokens instead of 6.72 GiB, 3.81 GiB at 8192 instead of 19.13 GiB and 6.31 GiB at 32768 instead of 261.62 GiB. SmolLM2-135M plans 732 MiB at 4096 tokens instead of 1.65 GiB. A short prompt then no longer computes all T positions. The logits are unchanged.
- Gemma 3: `frugl new` writes a training program from the config.json of a Gemma 3 text model, `Gemma3ForCausalLM`. For gemma-3-270m the logits are within 1.1e-4 of transformers', the gradients within 3.7e-3 and greedy decoding writes the same text for 4 prompts. frugl reads Gemma's tokenizer.json and gives the tokens and text of the tokenizers library for 1.8 million test strings. A prompt with the image token, which the text model has no row for, is refused. A full fine-tune at batch 4x128 fits in a 4.5 GiB plan, and 30 steps on tiny Shakespeare lowered the held-out loss from 5.813 to 3.916. A context longer than the sliding window, 512 tokens for gemma-3-270m, is refused.
- `frugl sample`, `frugl chat` and the samples of `frugl train` also stop at the tokens that `eos_token_id` names in a `generation_config.json` next to the tokenizer.json, as transformers' `generate` does. Qwen3-0.6B now ends a chat reply at `<|im_end|>` instead of writing on. Without the file, or for SmolLM2, Llama 3 and Qwen2.5, whose end tokens frugl already stopped at, nothing changes.
- Qwen3: `frugl new` writes a training program from a `Qwen3ForCausalLM` config.json, with RMSNorm on each query and key head before RoPE. Qwen3-0.6B loads from its Hugging Face files. On 4x128 tokens its logits are within 1.6e-4 of transformers', and greedy decoding gives the same 40 tokens for 4 prompts. A full fine-tune with bf16 activations and int8 optimizer state fits in a 4.5 GiB plan on a 16 GB MacBook Air, and 50 steps on tiny Shakespeare took the held-out loss from 4.640 to 3.966. `Qwen3MoeForCausalLM` is still refused.
- `frugl new` takes a config's `head_dim` when it differs from the hidden size over the heads, as transformers does, instead of refusing it.
- A Hugging Face weights file may hold a tensor that no param reads if it is a byte-for-byte copy of one that a param reads, such as the `lm_head.weight` that Qwen3-0.6B keeps next to the embedding it is tied to.
- `frugl sample`, `frugl chat` and `frugl plan --sample` take `--weights q8` and `--weights q4`. They quantize the weights as they load, in blocks of 32 values with one bf16 scale each, and every op still computes in f32. Llama 3.2 1B with a context of 256 plans 1.27 GiB with q8 and 707 MiB with q4, instead of 2.34 GiB with bf16. Its loss on held-out tiny Shakespeare is 3.320 with bf16 and with q8, and 3.494 with q4. On a fanless M4 MacBook Air it generates 26 tokens per second on Metal with q8 and 32 with q4, against 19 with bf16. On the CPU it is about as fast as with bf16, and loading takes longer. The CUDA backend does not run q8 or q4 yet.
- examples/chat fine-tunes SmolLM2-360M-Instruct with LoRA on 207 short conversations written for it, so that it answers like a pirate. On a fanless M4 MacBook Air the 100 steps took 1.7 minutes, the process peaked at 2.58 GB and the held-out loss fell from 3.42 to 1.30. The guide's Chat section shows the model before and after.
- `frugl chat` talks to an instruct model, from a Hugging Face model's directory or from a program and its checkpoint, such as a fine-tune. It writes each reply as it is generated, keeps the KV cache from one turn to the next and stops at the chat template's end token. It reads a message a line from stdin, so it also answers in a pipe. `--system`, `--temperature` and `--tokens` set the system message, the temperature and the longest reply.
- Fine-tuning on conversations: a data source can be a `.jsonl` file with one conversation a line, `{"messages": [...]}` with system, user and assistant messages. `frugl train --tokenizer` writes each one with the chat template of the model's tokenizer_config.json or chat_template.jinja. ChatML (SmolLM2 and Qwen2.5 Instruct) and Llama 3 (Llama 3 and 3.2 Instruct) are supported. Their tokens are those of transformers' `apply_chat_template` on 10 conversations for each of 4 models. `batch.mask` is 1 for the targets in the replies, so the loss can count only those. A bad line is an error with its line number.
- A fine-tune from a model file prints the held-out loss before its first step, as step 0.
- `frugl export --merge-lora` adds each LoRA update to the weight it adapts and leaves the LoRA params out, so a model tuned with LoRA loads as the plain Hugging Face model. frugl finds the updates in the program: each sum `x @ w.T + (x @ a.T) @ b.T * s` turns `w` into `w + s * b @ a`. Export refuses a program with no such sum, or one that reads `w`, `a` or `b` anywhere else. After 10 LoRA steps on SmolLM2-135M (examples/lora), transformers' logits on the merged file were within 1.3e-4 of frugl's with the LoRA program, and greedy decoding gave the same 40 tokens.
- `frugl train` and `frugl plan` keep the params that `freeze` names in bf16 by default, and every op still computes in f32. So do the steps of `frugl build`, `frugl grad` and the web page. Weights from a bf16 file keep their exact values, and f32 weights are rounded to nearest even. On a fanless M4 MacBook Air, LoRA on SmolLM2-135M (examples/lora) plans 1.10 GiB instead of 1.35 GiB and peaks at 1.26 GB instead of 1.54 GB, with the same losses. A step on its CPU takes about the same time as before. The same LoRA on Llama 3.2 1B at batch 1x256 plans 3.45 GiB instead of 5.75 GiB. `frugl train --backend cuda` keeps frozen params in f32 by default, since its bf16 matmuls do not use cuBLAS yet. `--weights f32` keeps the old behavior.
- frugl reads the SentencePiece `tokenizer.json` of Llama 2 and Mistral: `▁` for spaces, byte fallback for characters without a token and `<s>` at the start. TinyLlama 1.1B loads from Hugging Face with logits within 5.3e-5 of transformers' and the same greedy text for 6 prompts. On 1.2 million test strings frugl gives the same tokens and text as the tokenizers library for TinyLlama, Llama 2 7B and Mistral 7B v0.1. Fine-tuning on conversations works with these tokenizers too: for NeuralHermes-2.5-Mistral-7B's ChatML, frugl gives the tokens and masks of transformers for the 10 test conversations.
- `frugl sample` and `frugl plan --sample` keep the params in bf16 by default, and every op still computes in f32. Weights from a bf16 file keep their exact values, and f32 weights are rounded to nearest even. On a fanless M4 MacBook Air, SmolLM2-135M plans 267 MiB instead of 524 MiB, peaks at 372 MB instead of 640 MB and takes 5.7 ms per token instead of 10.1 ms on the CPU (7.4 ms instead of 11.3 ms on Metal). Greedy text is unchanged. `--weights f32` keeps the old behavior.
- C backend: a GCC bug in releases such as 13.3 and 14.1 could skip a kernel that reads bf16 values, so `frugl sample` with bf16 weights gave wrong text when `cc` was one of them. The generated C now marks each kernel so that GCC makes no assumptions about it across calls.
- Metal: a matmul with at most 8 rows of output, as each matmul is when `frugl sample` generates one token at a time, runs as matrix-vector products whose threads read neighbouring weights together. On a fanless M4 MacBook Air, SmolLM2-135M generates 70 tokens per second on Metal instead of 54 with f32 weights and 100 instead of 86 with bf16 weights. The text is unchanged.
- Attention over the KV cache stops at the slots filled so far instead of reading all T of them, and grouped-query attention no longer copies each key/value head for its query heads. On a fanless M4 MacBook Air, generating a token of SmolLM2-135M on Metal runs 849 kernels instead of 939 and takes 4.7 ms of GPU time instead of 5.2 ms. `frugl plan --sample` plans 4.26 MiB for the next token of Llama 3.2 1B instead of 16.27 MiB. The text is unchanged.
- Metal: generating one token at a time leaves the GPU idle less. A step encodes its next command buffer while the GPU runs, the KV cache write stores only the new slot instead of rewriting the whole cache, kernels that do not depend on each other are ordered to wait less, and small kernels that wait for each other, such as a residual add and a norm, run as one kernel. A token of SmolLM2-135M runs 638 kernels instead of 849. On a fanless M4 MacBook Air it generates 244 tokens per second instead of 206 with bf16 weights, 343 instead of 261 with q8 and 352 instead of 278 with q4. The text is unchanged.
- Metal: generating at temperature 0 no longer leaves the GPU waiting for the host between tokens. The GPU picks each token and feeds it to the next step itself, and `frugl sample` and `frugl chat` queue the next token's step while the current one runs. On a fanless M4 MacBook Air, SmolLM2-135M generates 246 tokens per second instead of 234 with bf16 weights, 371 instead of 337 with q8 and 399 instead of 332 with q4, measured in one run. The text is unchanged. Sampling with a temperature works as before.
- `frugl new --lora RANK` writes a program that trains LoRA and keeps the model's own params frozen, for every model `frugl new` takes. By default it adapts all seven linear layers of each layer (q, k, v, o, gate, up and down) with alpha twice the rank. `--lora-targets` and `--lora-alpha` change them. For SmolLM2-135M at batch 4x128, `--lora 16` plans 1.31 GiB against 2.59 GiB for a full fine-tune, and 20 steps on tiny Shakespeare took the held-out loss from 3.5663 to 3.3268, against 3.4011 with rank 8 on q and v. `frugl export --merge-lora` merges every adapted layer: the plain program with the merged file gave logits within 3.3e-4 of the LoRA program's and the same greedy text.
- `frugl sample` takes `--prompt` more than once and generates the texts several at once: each prompt gets a row of the model with its own KV cache, and the weights are read once per step for all the rows. Rows can have prompts of different lengths and end at different times. With the portable GEMM each text has the same tokens as when it is generated alone. `--rows N` sets how many rows run at once, and text `k` draws with seed `--seed + k`. A row ends when its context is full. On a fanless M4 MacBook Air, SmolLM2-135M with bf16 weights generates 675 tokens per second in all with 4 rows on Metal and 739 with 16, against 257 for one text, and 284 and 612 on the CPU against 183. With 8 rows it is 517 on Metal and 295 on the CPU: the matmul kernels for a few rows are not tuned for rows yet.
- `frugl serve` answers OpenAI's chat completions API on 127.0.0.1 with a model directory or a program and its checkpoint, so coding agents and OpenAI clients can use it. It serves `/v1/models` and `/v1/chat/completions` with streaming, `max_tokens`, `temperature`, `top_p`, `stop`, `seed` and usage counts, plus `top_k` and `min_p`. Requests run one at a time in the order they came. Before it loads the weights it checks that the planned memory fits in 3/4 of the computer's memory, or `--budget`, and says what to change if not. It keeps the KV cache of the last conversation, so a request that continues it reads only the new tokens: on a fanless M4 MacBook Air, the second turn of a 465-token SmolLM2-135M conversation gave its first token after 77 ms instead of 252 ms.
- `frugl serve` answers requests with `tools` for models with Qwen3's chat template. A reply that calls tools comes back as OpenAI's `tool_calls` with `finish_reason` `"tool_calls"`, streamed or not, and conversations may hold earlier calls and the results of tools.

## 0.4.0 (2026-12-08)

frugl now fine-tunes with LoRA, and `frugl sample` matches transformers on the prompt and allocates only the memory that `frugl plan --sample` plans.

- LoRA: examples/lora adds rank-8 LoRA to the program `frugl new` writes for SmolLM2-135M. Its step plans 1.35 GiB against 2.59 GiB for a full fine-tune, and the model's weights keep their exact values.
- `freeze wte, *_w;` in a train block keeps those params as they are. They get no gradient and no optimizer state, so `frugl plan` shows the smaller step. Gradients still flow through them to the params that train.
- A param that the weights file does not hold starts from its initializer, drawn with the run's seed. A program can add params to a Hugging Face model this way, such as those of LoRA. `frugl train` and `frugl sample` name these params in one line, so a typo shows.
- `frugl sample --prompt` with a Hugging Face tokenizer.json now starts from the tokens that `tokenizer(prompt)` gives in transformers. Before, the prompt always came after `<|endoftext|>`, so the text could differ from transformers' `generate`, as it did for Qwen2.5-3B. Llama 3 still gets `<|begin_of_text|>` first. llm.c's GPT-2 tokenizer is unchanged.
- Docs: the web page ends with how to run frugl and who made it, keeps lines to about 70 characters, gives touch screens 44px targets and makes the labels in the memory bar readable. The README bullets start with their results.
- `frugl sample` allocates only what `frugl plan --sample` plans, plus a 64-byte header. It no longer runs in the training step's memory with its optimizer state or keeps a second copy of the weights. Sampling Llama 3.2 1B on the CPU of an M4 peaks at 5.68 GiB instead of 9.32 GiB, and it now runs on Metal, where it failed before.
- `frugl plan --sample` plans the memory of generating text: the params, a KV cache of the program's T tokens and the transient memory of the prefill and next-token models. With `--budget` it says whether they fit, with no weights to download.
- The KV cache of a model with grouped-query attention holds each key/value head once, not once for each query head. For Llama 3.2 1B it is 4 times smaller, 64 KiB per token instead of 256 KiB. Its logits do not change.
- Docs: the web page and README lead with the main results: GPT-2 124M trained in 3.13 GiB against 6.90 GiB for eager PyTorch, a full fine-tune of Llama 3.2 1B on a 16 GB MacBook Air and the T4 times against torch.compile and llm.c. While the compiler loads, the page says what it is doing instead of showing empty values. Qwen2.5-3B loads from its split weight files and was checked against transformers on a Kaggle CPU machine, so the page now lists it among the models frugl can train.
- Docs: the README names the glibc the Linux binary needs.
- Weights split across several safetensors files load through their index: `model M from "model.safetensors.index.json"`, or `--load` with the index. `frugl new` names the index when it is next to the config.json and `model.safetensors` is not. Loading SmolLM2-135M split into two files gives the same params as its one file, bit for bit.
- The web page plans any Llama, Mistral or Qwen2 model on Hugging Face by its id, such as `Qwen/Qwen2.5-Coder-1.5B`. It reads only the model's config.json, so gated models such as Meta's own Llama repos cannot be planned there.
- Docs: the CUDA numbers on the Tesla T4 now include torch.compile and llm.c. `bench/torch_compile_gpt2.py` times the PyTorch side.

## 0.3.0 (2026-12-07)

frugl now loads and fine-tunes Llama 3.2 1B from Hugging Face.

- Llama 3: `frugl new` writes a training program from a Llama 3 config.json, with Llama 3's RoPE scaling. Llama 3.2 1B loads from its Hugging Face files. Its logits are within 1.1e-4 of transformers' and greedy decoding gives the same tokens. A full fine-tune with bf16 activations and int8 optimizer state fits in an 8.25 GiB plan on a 16 GB MacBook Air. The web page also plans Llama 3.2 1B, Llama 3.2 3B and Llama 3.1 8B.
- Llama 3's tokenizer.json loads. It gives the same tokens as Hugging Face's tokenizers on 1,324,062 test strings.
- Byte-level BPE tokenizers class characters by Unicode 16, as Hugging Face's tokenizers does. Before, some characters that newer Unicode counts as digits were split differently.

## 0.2.0 (2026-12-07)

frugl now trains models from Hugging Face. `frugl new` writes a training program from a model's config.json, and Qwen2.5-0.5B and SmolLM2-135M load from their own files. This release also adds a CUDA backend, a web page that says whether a full fine-tune fits your memory and faster planning. The downloads now also have names without the version, so the README's curl commands always get the latest release.

- `frugl new config.json -o model.frugl` writes a training program for a Llama, Mistral or Qwen2 model from its Hugging Face config.json, with the tensor names of its model.safetensors. `frugl plan --budget` then says whether a full fine-tune fits, with no weights to download. A config that asks for something frugl cannot compute exactly, such as Llama 3's rope_scaling, is refused with the field that asks for it.
- Qwen2.5-0.5B: examples/qwen2.5 loads the model and its tokenizer.json from Hugging Face. Its logits are within 2.8e-4 of transformers' and greedy decoding gives the same tokens. It fine-tunes in a 4.5 GiB plan on a 16 GB MacBook Air. Token ids are now 32 bits, so vocabularies over 65,536 tokens load. Qwen2's tokenizer gives the same tokens as Hugging Face's on 1,311,558 test strings.
- SmolLM2-135M: examples/smollm2 reads the model's model.safetensors and tokenizer.json as they come from Hugging Face. A param names its tensor in the file with `from`, and `frugl export` writes the same names back. Its logits are within 1.4e-4 of transformers'. `frugl encode` writes a token file from your own text with a model's tokenizer.
- Planning is faster. A search skips the plans that a lower bound on their size rules out, so a budget that nothing fits no longer makes every plan. It also keeps the sizes of the plans it has made, so planning the same step at another budget only makes the new ones. Finding in-place updates, packing buffers and scheduling also do less repeated work.
- The [web page](https://ambujone.github.io/frugl/) says whether a full fine-tune of a Hugging Face model fits a budget. Pick SmolLM2, Qwen2.5 up to 7B or Mistral 7B with a batch and a context, then drag the budget. It writes the program as `frugl new` does and plans it in your browser, with no weights to download. It also plans a GPT-2 124M training step live as you move a budget slider and shows what each layer recomputes. Nothing to install.
- `--backend cuda` runs the step on an NVIDIA GPU, with the matrix products in cuBLAS. It needs `nvcc` and the NVIDIA driver. On a Tesla T4 a GPT-2 124M step at batch 4x64 took 82.5 ms, against 156 ms for eager PyTorch 2.11.0 on the same GPU. On a 3.2M-param GPT eager PyTorch was a little faster: 9.7 ms against 10.9 ms. It has only been measured on that one GPU.
- Param groups: `optimizer AdamW(lr = 3e-3, wd = 0.1) with wd = 0 for ln*, *_b;` gives the matching params their own optimizer arguments, as a PyTorch param group does. This is how GPT scripts leave biases and LayerNorm weights out of weight decay. `frugl check` lists the params of each group.
- `clip_grad_norm 1.0;` and `accumulate 4;` in a train block clip the gradients by their global norm and average them over several batches per optimizer step. Both are checked against PyTorch.
- With a tokenizer, sampling stops at the end-of-text token. Before, a TinyStories sample printed the token and ran on into a second story.
- Saving and sampling after training use less memory. `frugl train --save` writes int8 optimizer state without expanding it to f32, and sampling runs on the trained params where they are instead of on a copy. For SmolLM2-1.7B with int8 AdamW state, saving no longer grows 9.6 GiB of params and state to about 19 GiB, and sampling no longer holds its 6.4 GiB of params twice.

Fixes:
- `frugl train --save` writes the checkpoint before it samples. Before, a failed or interrupted sample lost the trained run.
- Checkpoints, safetensors exports and token files go to a temporary file that then replaces the old one. A crash while saving over a checkpoint no longer loses it.
- `frugl train ... | head` no longer ends with a Rust panic.
- `frugl train --backend metal` names the GEMM kernel it ran instead of always saying Accelerate.
- The README in the tarball links to the docs on GitHub and has its images.

## 0.1.2 (2026-12-06)

Uses less real memory: GPT-2 124M now peaks at 2.12 GB, close to its 2.07 GB plan. Models trained on GPT-2 token files can continue a prompt with `frugl sample --prompt`. Adds `concat`, and the downloads now include the examples.

Pull requests:

- docs: download the trained TinyStories model and sample it (#28)
- Start the README from the release tarball (#29)
- Add concat, and order -0 below +0 in max and min (#30)
- Cut the real GPT-2 peak from 3.64 GB to 2.12 GB (#31)
- Continue a prompt with models trained on GPT-2 token files (#32)
- Release 0.1.2 (#33)

## 0.1.1 (2026-12-06)

The first release with prebuilt binaries: `frugl` for macOS arm64 and Linux x86_64. The macOS binary is not notarized, so run `xattr -d com.apple.quarantine frugl` first.

`stories.ck` is the 7.6M-param GPT from the README, trained on TinyStories in 85 minutes on a MacBook CPU. `gpt2_tokenizer.bin` is the GPT-2 tokenizer file from llm.c. With both next to `examples/tinystories/stories.frugl`, `frugl sample stories.frugl --load stories.ck --tokenizer gpt2_tokenizer.bin` prints its stories.

Pull requests:

- docs: name prior art, define planned memory and fix stale outputs (#5)
- feat: read and write safetensors, including Hugging Face GPT-2 (#6)
- fix: clearer first-run errors, SI budget units and memory-mapped token files (#7)
- perf: keep one gradient buffer for a tied embedding (#8)
- Faster Metal steps, and the llm.c GPT-2 check on Metal (#9)
- docs: add a contributing guide and issue and pull request templates (#10)
- feat(sample): generate text with a KV cache (#11)
- docs: add a language reference (#13)
- fix(train): train an optimizer that ignores the step number in the interpreter (#12)
- docs: shorten the README and move the detail into docs (#14)
- fix(cli): clearer errors and help for every command (#15)
- Language fixes: max/min, int arguments and clearer errors (#16)
- Clearer budget report, a sturdier browser demo and docs fixes (#17)
- Release tarballs on version tags, and a grouped-query attention example (#18)
- Cut GPT-2 training memory from 5.6 GB to 2.3 GB (#19)
- Metal: optional GEMM through Metal Performance Shaders (#20)
- Launch fixes: budget in bytes, plan in the demo, README aim and limits (#21)
- perf(sched): fuse values whose every use ends up in one kernel (#22)
- test, docs: update the tiny plan numbers after the fusion change (#24)
- Add dropout (#23)
- feat(c): use OpenBLAS for GEMMs on Linux (#25)
- fix(cli): sample and export without the token files (#26)
- Release 0.1.1 (#27)

## 0.1.0 (2026-12-05)

First tagged release. frugl compiles a small language for GPT training to C: it derives the backward pass, plans the memory of every buffer in the step, fits a memory budget by recomputing activations or says why it cannot, and trains on the CPU or, on Apple silicon, the GPU.

Install with `cargo install --git https://github.com/ambujone/frugl --tag v0.1.0 frugl-cli`, or clone the repository for the examples. See the README to train the tiny model in three commands.
