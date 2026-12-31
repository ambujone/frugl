# Add a new LLM architecture in about 100 lines

<a id="add-a-model-in-an-evening"></a>
**The model came out this morning. Tonight you have it as one text file that you can train.**
[Spark-X2.6-4B](https://huggingface.co/daydreamwarrior/Spark-X2.6-4B) (2026-12-17) took
[99 lines](../examples/new-model/spark-x2.6-4b.frugl). Its logits are within 5.4e-6 of the PyTorch code and
its gradients within 1.9e-6. A coding agent that had only this page wrote
[olmicro-2.7b](../examples/new-model/olmicro-2.7b.frugl) ([2026-12-03](https://huggingface.co/salyamq/olmicro-2.7b-instruct))
in 123 lines and it matched on the first comparison. Both were compared at small sizes with random
weights. See what the real one needs on your computer:

```sh
frugl plan examples/new-model/spark-x2.6-4b.frugl --weights q4 --budget 8GiB
```

This page is for you and for your coding agent. You need [frugl](install.md#install), Python with
`pip install torch transformers` and the folder `examples`. You change nothing in the compiler.

## 1. Try the short way

```sh
frugl new OWNER/NAME --chat --lora 16 -o model.frugl
```

If frugl knows the design, this writes the program and you are done. If not, the error names what it does
not know and often the nearest model that works. Keep that name for step 3.

## 2. Make a small original

The big model is slow to compare with. Make a small one with the same code and random weights:

```sh
python3 examples/new-model/original.py OWNER/NAME small vocab_size=64 hidden_size=32 \
    num_attention_heads=4 num_key_value_heads=2 head_dim=16 num_hidden_layers=4 intermediate_size=48
```

Each `FIELD=VALUE` changes the model's config.json. The folder `small` then holds that config.json, the
weights in `model.safetensors` and `original.safetensors` with two rows of 12 tokens, their logits and the
gradient of every weight.

- Keep enough layers to have every kind of layer: with one special layer in four take 8 layers and cut
  `layer_types` to 8 names too, written as JSON: `'layer_types=["full_attention", ...]'`.
- Make a `sliding_window` 3, so that 12 tokens are longer than it.
- Keep `head_dim` even after each split. A RoPE on a quarter of the channels needs 16 or more.
- Give sizes that differ from each other. Then a wrong axis is an error and not a wrong number.
- Look for other sizes in the config.json, such as `linear_key_head_dim`, and make them small too.
- If transformers does not have the model, the script puts the Python files of its repository in
  `small/code` and stops. That code can do anything on your computer, so read it. Then add `--code` and the
  script runs those files. An agent asks its person before it adds `--code`. If the files ask for another
  version of transformers, change the import in them.

## 3. Write the program

Copy the example that is nearest and change it:

| The model has | Start from |
|---|---|
| a window, RoPE on a part of the channels, a gate on the heads | [spark-x2.6-4b.frugl](../examples/new-model/spark-x2.6-4b.frugl) |
| Mamba-2, experts with a shared expert, kinds of layers in any order | [cascade-3.frugl](../examples/nemotron/cascade-3.frugl) |
| Gated DeltaNet, layers of two kinds with their own weights | [olmicro-2.7b.frugl](../examples/new-model/olmicro-2.7b.frugl) |
| experts and a learned bias in the softmax | [window.frugl](../examples/designs/window.frugl) |
| something close to a model that frugl knows | the program that `frugl new` writes for that model |

Go through the PyTorch code from `forward` of the `...ForCausalLM` class down and write one function for each
module. A program has four parts:

1. **Sizes.** One `const` for each number of the config.json. `B` is the rows and `T` the tokens of a batch.
2. **Weights.** The arrow next to a safetensors file on the model's page shows all names and shapes. So does
   `small/model.safetensors` at the small sizes. Each gets a `param` with its name in the file:

   ```frugl
   param up_w: f32[L, H, C] = normal(0.02) from "model.layers.{}.mlp.up_proj.weight";
   ```

   `{}` is the layer. Layers of one kind have a list: `model.layers.{3,7,11}.` or `{0..3,4..7}`, without
   the end of each range. A linear
   layer of PyTorch is stored as `[out, in]`, so it is `x @ m.up_w[l].T`.
3. **The model.** `forward` takes the tokens `i32[B, T]` and gives the logits `f32[B, T, V]`. `if` and `for`
   over layers run when the program compiles, as in `if l % 4 == 3 { ... }`. With its own weights for every
   fifth layer, layer `l` reads `m.q_w[floor(l / 5)]`. A state that decays from token to token is
   [`decay_mul` and `decay_solve`](language.md#recurrences-with-decay_mul-and-decay_solve).
4. **Training.** The `train` block of the example works for every model that reads text. `freeze` names the
   model's own weights and only LoRA trains.

The [language reference](language.md) has every function. `frugl check model.frugl` names the line of a
mistake and says what to write. `frugl fmt model.frugl` lines up the columns.

## 4. Compare with the original

Copy the program to `small/small.frugl`. Change its sizes to those of step 2, with `B = 2` and `T = 12`, and
the file after `from` in the `train` block to `model.safetensors`. Then:

```sh
frugl check small/small.frugl --like small/original.safetensors
```

```
small.frugl: ok: logits within 5.4e-6 of the original and 66 gradients within 1.9e-6 of their norm
```

It passes if every logit is within 1e-4 and every gradient within 1e-3 of its norm. PyTorch code that
rounds to float32 on the way gives up to 6e-5 here. If it does not pass, it says
which token is the first that differs or which weight has another gradient:

- **Token 0 differs.** It sees no other token. Look at the norms, the MLP and what scales the values.
- **Token 0 is right and token 1 is not.** Look at RoPE, the mask and the scale of the attention.
- **The first few are right.** The window has another length.
- **It is hard to find.** Make the original with `num_hidden_layers=1`, get that right and add the next kind.

Change a program only after you know which line of the PyTorch code it does not follow. Fix the program and
never the limits.

## The usual traps

| In the PyTorch code | In frugl |
|---|---|
| `"hidden_act": "gelu"` is the exact GELU | the part `gelu` is the tanh form. Copy the exact one from the Spark example |
| `rms_norm_eps`, `layer_norm_eps` | write the number of the config.json, `1e-5` and `1e-6` differ. A norm inside a layer can have one of its own in the code |
| `rope_parameters` for each kind of layer | one base for each kind, as in the Spark example |
| `rotate_half` turns channel `i` with `i + D/2`, `view_as_complex` turns `2i` with `2i + 1` | slice for the first and reshape to `[.., D/2, 2]` for the second |
| `sliding_window=N` | `causal_mask(x, window = N)`: the token itself counts too |
| fewer key heads than query heads | the shape `[B, KEY_HEADS, GROUP, T, HD]` for queries and a 1 for `GROUP` in keys |
| `chunk`, `split`, one matrix for q, k and v | slices of one `param`, in the order of the code |
| `tie_word_embeddings` is true | no `param` for `lm_head`: `x @ m.wte.T` |
| `conv1d` with left padding | `shift(x, j, axis = 1)` in a loop over the filter, whose last weight is for the newest token |
| a norm after attention and after the MLP | start its weight from `normal(0.1)`: a deep model of random full-size layers is too rough for the check that `frugl train` makes first. The weights in the file replace it |
| a buffer, such as the bias of a router | a `param` too, named in `freeze` |
| `sigmoid`, `silu`, `softplus` | `0.5 + 0.5 * tanh(0.5 * x)`, `x` times that and `max(x, 0.0) + log(1.0 + exp(-abs(x)))` |
| numbers that multiply the embedding, the residuals or the logits | search the config.json for `scale` and `multiplier` |

## 5. Train it

Go back to the program with the big sizes. `frugl check` prints how many values are frozen, which is the
number of params on the model's page:

```sh
frugl check model.frugl
frugl plan model.frugl --weights q4 --budget 8GiB
```

Download the model's safetensors files with their index and `tokenizer.json` next to the program. Put your
chats in `train.jsonl` and a few others in `val.jsonl`, one on each line as
`{"messages": [{"role": "user", "content": "..."}, ...]}`:

```sh
frugl train model.frugl --tokenizer tokenizer.json --weights q4 --save tuned.ck
```

If the error names the tokenizer or the chat template, let the model's own tokenizer write the tokens. Then
write `train.bin` in place of `train.jsonl` in the program and leave out `--tokenizer`:

```sh
python3 examples/new-model/tokens.py OWNER/NAME train.jsonl train.bin
frugl train model.frugl --weights q4 --save tuned.ck
```

`frugl export model.frugl --load tuned.ck --merge-lora -o tuned.safetensors` writes the tuned model under the
names of the original, so its PyTorch code reads it.

## Share it

A pull request with the program in `examples/new-model` gives the model to everybody.
[families_reference.py](../crates/frugl-train/tests/families_reference.py) holds the config of the small model
and [families.rs](../crates/frugl-train/tests/families.rs) a test of a few lines, as `spark` has. That test also
compares the C and the CUDA code with the interpreter. [CONTRIBUTING.md](../CONTRIBUTING.md) has the rest.
