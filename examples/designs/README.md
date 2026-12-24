# Eight designs of today's open models

The ideas behind today's open models in eight programs of at most 150 lines
each, that you can train on your own text today.

| Design | Used in | Lines | Largest difference |
| --- | --- | --- | --- |
| [Gated DeltaNet and gated attention](deltanet.frugl) | [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | 137 | 1.1e-8 |
| [Kimi Delta Attention and latent attention](kda.frugl) | [Kimi Linear](https://arxiv.org/abs/2510.26692) | 108 | 6.6e-9 |
| [Mamba-2 with one attention layer](mamba.frugl) | [Nemotron-H](https://arxiv.org/abs/2504.03624) | 89 | 1.5e-7 |
| [Sliding window and full layers, a learned bias in the softmax](window.frugl) | [gpt-oss](https://arxiv.org/abs/2508.10925) | 81 | 2.2e-9 |
| [Sparse attention by a top-k indexer](sparse.frugl) | [DeepSeek-V3.2](https://arxiv.org/abs/2512.02556) | 92 | 2.9e-9 |
| [Mixture of experts with a shared expert](moe.frugl) | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | 82 | 6.5e-9 |
| [Multi-token prediction](mtp.frugl) | [DeepSeek-V3](https://arxiv.org/abs/2412.19437) | 66 | 8.9e-16 |
| [Masked diffusion](diffusion.frugl) | [LLaDA](https://arxiv.org/abs/2502.09992) | 60 | 8.9e-16 |

Each program is a small model of the design, not the model that uses it.
The difference is the largest one between its losses and those of a PyTorch
model of the design over 3 steps of Adam in float64, from the same small
weights on the same batch.
[designs.rs](../../crates/frugl-train/tests/designs.rs) checks them.
The references are the models of Hugging Face transformers 5.27 at the
same small size. For multi-token prediction and diffusion they are short
PyTorch versions of the papers' equations, with the masks of frugl's
`dropout`. Mamba's reference gives its loss as a float32.

The loss gives no gradient to the indexer of sparse.frugl and the routing
bias of moe.frugl, so they keep their first values. DeepSeek trains the
indexer with a loss of its own and moves the bias by the load of each
expert.

Train one on nursery rhymes from the folder that holds `examples`:

```sh
frugl train examples/designs/moe.frugl --save moe.ck
```

To train on your own text, put its file in the `data` line. If it has more
characters than `V`, `frugl train` says how large to make `V`. In
[diffusion.frugl](diffusion.frugl) make it one larger, since its last
token is the mask.
