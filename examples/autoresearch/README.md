# The GPT of autoresearch

[autoresearch](https://github.com/karpathy/autoresearch) lets an AI change the
GPT in its `train.py` overnight. [autoresearch.frugl](autoresearch.frugl) is
that GPT in frugl, line for line, at a size that learns nursery rhymes on a
CPU. Train it from the folder that holds `examples`:

```sh
frugl train examples/autoresearch/autoresearch.frugl --save autoresearch.ck
frugl sample examples/autoresearch/autoresearch.frugl --load autoresearch.ck --prompt "mary "
```

Its layers are not all alike. Every other layer adds a value embedding of the
tokens to its values. The layers see half of the context, except every fourth
and the last, which see all of it. One loop writes them all:

```
fn has_ve(l: int) {
  return l % 2 == (L - 1) % 2;
}
```

```
  if has_ve(l) {
    let i = floor(l / 2);                 // value_embeds[str(l)]
    let ve = reshape(m.ve[i][idx], B, T, H, D);
    let gate = 2.0 * sigmoid(linear(x[:, :, :GATE], m.ve_gate[i]));
    v = v + reshape(gate, B, T, H, 1) * ve;
  }
```

```
    var window = T / 2 + 1;
    if l % 4 == 3 or l == L - 1 {
      window = T;
    }
```

The rest is there too: rotary tables rounded to bf16, the norm of the queries
and the keys, a ReLU squared, a weight for each layer on the residual and on
the first embedding and the soft cap of the logits.

## Does it match?

Yes. A [test](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/autoresearch.rs)
trains the program for 12 steps from the same weights on the same batch as
the model of `train.py` itself. In f64 the losses differ by less than
0.000000000000001 and in the C backend by less than 0.0000004. The test also
checks that a change of the value embeddings, the windows or the rotary
tables shows. The other side is autoresearch at commit 228791f and PyTorch
2.16.0. [autoresearch_reference.py](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/autoresearch_reference.py)
runs it.

## Where it differs

- The data is the nursery rhymes of [tiny](../tiny) by characters, with 6
  layers of 32 channels and a context of 32.
- Every param is f32. The original keeps its embeddings in bf16.
- The weights start from a normal distribution of the same variance as the
  uniform one of the original. The param `x0` holds `x0_lambdas - 0.1`, so
  that it can start at zero.
- AdamW takes the learning rates and betas of autoresearch and Muon is the
  one of [examples/muon](../muon). The rate stays for the first half of the
  steps and then falls to 0, where the original counts time instead of steps.

The program follows `train.py` of autoresearch, which is under the MIT
license.
