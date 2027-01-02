# Write your own model with frugl

This page is for coding agents. `frugl skill model` prints it. frugl is a language of its own, so start
from this program and not from memory.

This program is complete. Save it as `model.frugl` next to a `train.txt` and a
`val.txt` with any text and change the parts you need:

```frugl
// A small GPT that learns train.txt one character at a time.
const V = 128;                         // at least the distinct characters in the data
const C = 64;  const L = 2;            // channels and layers
const H = 4;   const D = C / H;        // heads and the size of each
const B = 8;   const T = 32;           // rows of a batch and tokens in a row

model GPT {
  param wte:  f32[V, C]      = normal(0.02);
  param qkv:  f32[L, 3*C, C] = normal(0.02);   // [layer, out, in]
  param out:  f32[L, C, C]   = normal(0.02 / sqrt(2*L));
  param up:   f32[L, 4*C, C] = normal(0.02);
  param down: f32[L, C, 4*C] = normal(0.02 / sqrt(2*L));
  param n1:   f32[L, C]      = ones;
  param n2:   f32[L, C]      = ones;
  param nf:   f32[C]         = ones;
}

fn heads(x: f32[B, T, C]) -> f32[B, H, T, D] {
  return x.reshape(B, T, H, D).permute(0, 2, 1, 3);
}

fn rope(x: f32[B, H, T, D]) -> f32[B, H, T, D] {
  let freq = exp(arange(D / 2) * (-log(10000.0) / (D / 2)));
  let angle = arange(T).reshape(T, 1) * freq;  // [T, D/2]
  let a = x[:, :, :, 0:D/2];
  let b = x[:, :, :, D/2:D];
  return concat(a * cos(angle) - b * sin(angle), a * sin(angle) + b * cos(angle), axis = -1);
}

fn forward(m: GPT, idx: i32[B, T]) -> f32[B, T, V] {
  var x = m.wte[idx];                          // var can change, let is fixed
  for l in 0..L {
    let h = linear(norm(x, m.n1[l]), m.qkv[l]);    // linear(x, w) is x @ w.T
    let q = rope(heads(h[:, :, 0:C]));
    let k = rope(heads(h[:, :, C:2*C]));
    let v = heads(h[:, :, 2*C:3*C]);
    var score = q @ k.T / sqrt(D);             // .T swaps the last two axes
    if l % 2 == 0 {                            // picks a block by fixed numbers only
      score = causal_mask(score, window = 8);  // sees the last 8 tokens
    } else {
      score = causal_mask(score);              // without it the model sees the answers
    }
    let seen = (softmax(score, -1) @ v).permute(0, 2, 1, 3).reshape(B, T, C);
    x = x + linear(seen, m.out[l]);
    let y = norm(x, m.n2[l]);
    x = x + linear(silu(linear(y, m.up[l])), m.down[l]);
  }
  return linear(norm(x, m.nf), m.wte);         // logits
}

train gpt {
  model     GPT;                               // or: GPT from "init.safetensors"
  data      train = tokens("train.txt", B, T),
            val   = tokens("val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  steps     300;
  eval      every 100 on val batches 4;
}
```

```
frugl check model.frugl
frugl train model.frugl --save model.ck
frugl score model.frugl --load model.ck
frugl sample model.frugl --load model.ck --tokens 300
```

`frugl score` compares it on the text in `val` with a table of letter pairs. Tell the person if it is no better, also
after you only repaired their program.

- `linear`, `norm`, `layernorm`, `gelu`, `silu`, `attention` and `AdamW` come with frugl. `frugl parts` lists them. A function of your own with the same name is used in place of the part.
- `loss` sees only `model`, `batch.idx`, `batch.tgt`, `batch.step`, your functions and constants and the `let` lines of the train block. There is no `logits` there: call `forward`, as in `let logits = forward(model, batch.idx);`.
- A teacher, an average of the weights or a running mean is a `state`: `state teacher = model;` with `update teacher = 0.99 * teacher + 0.01 * model;`. `log accuracy, grad_norm;` prints the values of `let` lines. Two optimizers are two blocks: `step critic { loss ...; optimizer AdamW(lr = 4e-4) for critic_*; }` and `step generator every 5 { ... }`. See [a training method from a paper](https://ambujone.github.io/frugl/write-your-own-loss.md#write-a-training-method-from-a-paper).
- A function can return two values: `fn f(x: f32[B, T, C]) -> f32[B, T, V], f32 { ... return logits, aux; }` and `let logits, aux = f(x);`.
- A learning rate schedule goes in the train block: `optimizer AdamW(lr = 3e-3 * min(batch.step / 100, 1.0));`. `batch.step` is 1 in the first step.
- `rand(B, T)` and `randn(B, T)` give new random numbers in each step. `stop_gradient(x)` is `x.detach()`.
- There is no `+=` and no `sigmoid` or `relu`. A ReLU is `max(x, 0.0)`.
- There is no `while`. Use `where(x > 0.0, a, b)` to choose between the values of a tensor. `floor(l / 2)` is `l // 2` in Python.
- All shapes are fixed. One dim of `reshape` may be `-1`. `@` and `+` repeat an axis of size 1, so one key can serve all heads.
- An optimizer such as Muon is written in the program. Its `step[M, N](p: f32[M, N], g, t)` sees the whole matrix and may use `@`. `optimizer AdamW(lr = 3e-3) with Muon(lr = 0.02) for up, down;` updates those params with Muon. See [optimizers that see the whole param](https://ambujone.github.io/frugl/language.md#optimizers-that-see-the-whole-param).

The rest is in the [language reference](https://ambujone.github.io/frugl/language.md).

`frugl train` takes the flag `--save`. A program has no `save` and no `batch_size`. The learning rate falls towards the
`steps` of the program, so change them there and not with `--steps`. If a number on top changes after the training
the saved model no longer fits: train again.
