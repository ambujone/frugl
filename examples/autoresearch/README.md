# The GPT of autoresearch

[autoresearch](https://github.com/karpathy/autoresearch) lets an AI change the
GPT in its `train.py` overnight. [autoresearch.frugl](autoresearch.frugl) is
that GPT in frugl at a size that learns nursery rhymes on a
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

The model does. A [test](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/autoresearch.rs)
trains the program for 12 steps from fixed weights on a fixed batch.
[autoresearch_reference.py](https://github.com/ambujone/frugl/blob/main/crates/frugl-train/tests/autoresearch_reference.py)
does the same in PyTorch 2.16.0 with the model code of `train.py` at commit
228791f of autoresearch. It runs that code in f64 with three changes:

- The FA3 kernel needs a GPU, so `fa3.flash_attn_func` is replaced by an
  attention in plain PyTorch with the same causal window.
- The line `logits = logits.float()` is left out, since it would round the
  f64 logits to f32.
- The optimizers are those of this example and not the MuonAdamW of
  `train.py`. The next part lists how they differ.

The test passes when the losses differ by less than 1e-9 in f64 and by less
than 2e-5 in the C backend, which computes in f32. It also checks that a
change of the value embeddings, the windows or the rotary tables shows in
the losses.

## Where it differs

- The data is the nursery rhymes of [tiny](../tiny) by characters, with 6
  layers of 32 channels and a context of 32.
- Every param is f32. The original keeps its embeddings in bf16.
- The weights start from a normal distribution of the same variance as the
  uniform one of the original. The param `x0` holds `x0_lambdas - 0.1`, so
  that it can start at zero.
- AdamW takes the learning rates, betas and epsilon of autoresearch. The
  rates of the head and the embeddings grow by sqrt(768 / C) as in the
  original.
- Muon is the one of [examples/muon](../muon) with the rate schedule of
  the other optimizers and no weight decay. The Muon of `train.py` differs
  in five ways:
  - Its 5 steps of orthogonalization use other coefficients at each step
    (Polar Express). Here every step uses 3.4445, -4.7750 and 2.0315.
  - It divides the update by 1.02 times its norm plus 1e-6 and works in
    bf16. Here it is the norm plus 1e-7 in f32.
  - It keeps a second moment of the update with beta2 0.95 and scales the
    update by it (NorMuon). Here there is none.
  - It has a cautious weight decay of 0.2 that falls to 0. Here there is no
    weight decay.
  - Its momentum grows from 0.85 to 0.95 over 300 steps. Here it is 0.95
    from the first step.
- The rate stays for the first half of the steps and then falls to 0, where
  the original counts time instead of steps.

The program follows `train.py` of autoresearch, which is under the MIT
license.
