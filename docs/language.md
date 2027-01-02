# The frugl language

frugl is a special-purpose language for LLMs, like SQL is for databases. With SQL
you say what data you want and the database plans how to get it. With frugl you
write the model, the loss and the optimizer. The compiler works out the rest of
the training step and plans its memory.

A `.frugl` program describes one training run: a model, its forward pass,
an optimizer and a `train` block that ties them to data. The compiler
evaluates the whole program with concrete shapes before anything runs, so a
shape or dtype mistake is a compile error with a source location.

If you know PyTorch, the parts map like this. A `param` is an
`nn.Parameter`. A `fn` is a function of tensors. An `optimizer` is the
update rule for one param, written out by hand. The `train` block is the
training script. There is no autograd tape and no Python: the compiler
derives the backward pass from the loss.

The examples on this page were checked with `frugl check`. The full
programs to read next are [examples/tiny/tiny.frugl](../examples/tiny/tiny.frugl)
(GPT-2 at toy size) and [llama.frugl](../crates/frugl-train/tests/models/llama.frugl)
(RMSNorm, RoPE, SwiGLU and a learning rate schedule).

## A complete program

This is a character model with one hidden layer. Save it as
`examples/tiny/chars.frugl`, next to the data files it names.

```frugl
// A character model with one hidden layer: each character predicts the next.
const V = 30;                          // distinct characters in the data
const C = 32;                          // channels
const B = 8;  const T = 16;            // batch rows and tokens per row

model Chars {
  param emb:   f32[V, C] = normal(0.1);
  param out_w: f32[V, C] = normal(0.1);
  param out_b: f32[V]    = zeros;
}

fn forward(m: Chars, idx: i32[B, T]) -> f32[B, T, V] {
  let h = tanh(m.emb[idx]);            // gather: f32[B, T, C]
  return h @ m.out_w.T + m.out_b;      // f32[B, T, V]
}

optimizer SGD(lr: f32) {
  step(p, g, t) {
    p = p - lr * g;
  }
}

train chars {
  model     Chars;
  data      train = tokens("rhymes.txt", B, T),
            val   = tokens("rhymes_val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt));
  optimizer SGD(lr = 1.0);
  steps     500;
  eval      every 100 on val batches 4;
}
```

```
$ frugl check examples/tiny/chars.frugl
examples/tiny/chars.frugl: ok: train `chars`: 3 params (1950 values), loss f32[], 14 nodes, optimizer SGD
  not checked: the files. `frugl train` checks before it starts
$ frugl train examples/tiny/chars.frugl
1950 params, 30 characters in the vocabulary, 3594 training tokens, batch 8x16
...
step  loss
   1  3.3997
...
 100  2.3319  val 2.6490
...
 500  2.2526  val 2.5027
```

A program is a list of items: `const`, `model`, `fn`, `optimizer` and
`train`. Items may come in any order, except that a constant must be
defined above the constants that use it. All items share one namespace,
except the `train` block, whose name may repeat another item's.

## Write it as in PyTorch and get the repaired line

`frugl check` shows the line to write when it knows the call you mean:

```
$ frugl check mine.frugl
mine.frugl:2:19: error: unknown function `matmul`, write `x @ w`
  2 |     let y = torch.matmul(x, w) * 0.5;
    |                   ^^^^^^
  = repaired line: let y = (x @ w) * 0.5;
```

Put the line in the place of yours and check again. It covers `matmul`,
`view`, `cat`, `clamp`, `relu`, `sigmoid`, `keepdim=True` and many
more calls from PyTorch, NumPy and JAX.

## A GPT in 84 lines

Here are two parts of the tiny GPT example. `forward` computes the model's
output and the `train` block says how to train it:

```frugl
fn forward(m: GPT2, idx: i32[B, T]) -> f32[B, T, Vp] {
  var x = m.wte[idx] + m.wpe[0:T];                     // gather + broadcast
  for l in 0..L {                                      // static: unrolled, nodes tagged layer=l
    let h = layernorm(x, m.ln1_w[l], m.ln1_b[l]);
    x = x + linear(attention(linear(h, m.qkv_w[l], m.qkv_b[l])), m.attn_w[l], m.attn_b[l]);
    let h = layernorm(x, m.ln2_w[l], m.ln2_b[l]);
    x = x + linear(gelu(linear(h, m.fc_w[l], m.fc_b[l])), m.proj_w[l], m.proj_b[l]);
  }
  return layernorm(x, m.lnf_w, m.lnf_b) @ m.wte.T;     // tied LM head
}

train tiny {
  model     GPT2;
  data      train = tokens("rhymes.txt", B, T),
            val   = tokens("rhymes_val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  steps     200;
  eval      every 50 on val batches 4;
  budget    64 MiB;
  allow     store bf16 for activations, store int8 for optimizer;
}
```

The whole program with the params, `layernorm`, `attention` and AdamW is
[examples/tiny/tiny.frugl](../examples/tiny/tiny.frugl): 84 lines or 72
without comments and blank lines.

To train it from scratch on nursery rhymes and sample from it:

```
frugl train examples/tiny/tiny.frugl --save tiny.bin
frugl sample examples/tiny/tiny.frugl --load tiny.bin --prompt "mary "
```

Compiling takes a few seconds and the 200 steps well under a second. The
[guide](quick-start.md#the-tiny-example) shows the output.

## Lexical rules

- `//` starts a comment that runs to the end of the line. There are no
  block comments.
- Integers are written `42`, floats `0.02` or `1e-5`. A float needs a digit
  on both sides of the point. There are no hex literals and no `_`
  separators.
- Strings use double quotes. They are the file names, the `answer_after` text
  and the `reward` and `agent` commands of a `train` block and the tensor names
  after `from` in a `param`. The escapes are `\"`, `\\` and `\n`.
- Names are made of letters, digits and `_`. The reserved words are
  `const`, `model`, `param`, `fn`, `let`, `return`, `for`, `in`,
  `optimizer`, `train` and `as`. `state`, `step`, `log` and `update` may be
  names too, also in an optimizer.
- A constant or function may not take the name of a builtin. A local
  variable may. Any item may take the name of a part that comes with frugl.
- `and`, `or`, `not`, `if` and `else` are words of the language only where
  a value cannot stand, so they may still name a value. A program with its
  own `fn not` or `fn if` calls it with `not(c)` or `if(x)`. `true` and `false` are conditions
  unless the program declares the names.

## Constants and compile-time numbers

```frugl
const C = 768;  const NH = 12;
const HS = C / NH;                  // 64, an integer
const SCALE = 1.0 / sqrt(HS);       // 0.125, a float
const STD = 0.02 / sqrt(2 * NH);
```

A compile-time number is an integer or a float. Shape dims, loop bounds,
indices, slice bounds and constants are compile-time numbers.

- `+`, `-`, `*`, `/` and `**` work on numbers. Integer arithmetic stays
  integral and must be exact: `7 / 2` is an error, `7 / 2.0` is `3.5`.
- `floor(a / b)` divides two integers and rounds down, as `a // b` in
  Python: `floor(7 / 2)` is 3 and `floor(-7 / 2)` is -4. `floor(x)` of a
  float is the integer below it, for a float between -2^63 and 2^63.
  `//` starts a comment.
- `a % b` is the remainder of two integers. It has the sign of `b`, as in
  Python, so `l % 4` is 0, 1, 2 or 3 for every `l`.
- The math builtins (`sqrt`, `exp`, `log` and the rest) fold numbers and
  give a float. `abs` of an integer stays an integer.
- A dim or a loop bound must be an integer. `sqrt(16)` is the float `4.0`
  and cannot be a dim.
- A comparison of two numbers, such as `l % 2 == 0`, is a compile-time
  condition: true or false. `and`, `or` and `not` join conditions as in
  Python. The right side of `and` and `or` is read only when the left side
  does not decide, so `n > 0 and 8 % n == 0` is false for `n = 0`. A `let`
  can name a condition and a function can return one. A comparison of
  tensors is a `bool` tensor. `and`, `or` and `not` join those too, see
  [Comparisons, `where` and `as`](#comparisons-where-and-as).
- `as` gives a number the value that a tensor of that dtype holds: `1.5 as i32`
  is 1, `7 as f32 / 2` is 3.5 and `2 as bool` is a condition that is true.
- `pi` is the float 3.141592653589793.

## Types and shapes

A tensor type is a dtype and a shape: `f32[B, T, C]`. A bare dtype such as
`f32` is a scalar (rank 0). Every dim is a compile-time integer of at least
1, so every shape in a program is static. To change the batch size, change
the constant and compile again.

| dtype | Use |
| --- | --- |
| `f32` | Params, activations and all arithmetic. |
| `bf16`, `f16` | 16-bit float storage. Arithmetic is still computed in f32 and rounded on store. |
| `i32` | Token ids and other whole numbers: indices for a gather and targets for `cross_entropy`. |
| `i8` | 8-bit integer storage. |
| `bool` | The result of a comparison. Read by `where`, `and`, `or`, `not` and `as`. |

`+`, `-` and `*` work on float tensors and on `i32` tensors. An `i32`
result wraps when it does not fit in 32 bits. `/`, `**`, unary `-`, `@`
and the math builtins need float tensors. An `i32` tensor can be
compared, used as an index, passed to `where` or converted with `as`.
`idx + 1` works. `idx / 2` is an error. Arithmetic on `i32` tensors needs
[the newest code](install.md#the-newest-code).

There is no implicit dtype promotion between tensors. `f32 + f16` is an
error and `x as f16` converts. A compile-time number next to a tensor
takes the tensor's dtype, so `x * 2` and `0.5 * x` work on a float `x`, and
`idx == 0` works on an `i32` tensor.

Binary operators and `where` broadcast as NumPy and PyTorch do: shapes are
aligned from the right and a dim of 1 stretches to the other side's dim.

```frugl
fn add_bias(x: f32[8, 16, 32], pos: f32[16, 32], b: f32[32]) -> f32[8, 16, 32] {
  return x + pos + b;               // [8,16,32] + [16,32] + [32]
}
```

## Models

```frugl
const Vp = 32;  const C = 32;  const L = 2;

model GPT2 {
  param wte:    f32[Vp, C]      = normal(0.02);
  param ln1_w:  f32[L, C]       = ones;
  param ln1_b:  f32[L, C]       = zeros;
  param attn_w: f32[L, C, C]    = normal(0.02 / sqrt(2*L));
}
```

A model is a named list of params. Each param has an `f32` tensor type
and the values that it starts from: `zeros`, `ones`, a number such as `-3.0` or
`log(10.0)` for every value, `normal(std)`, a normal distribution with mean 0, or `uniform(a)`, any value from
`-a` to `a` alike. `frugl train --seed N` seeds the draws. Params
that train are stored in f32, or in bf16 with
[`store bf16 for params;`](#the-train-block). `allow store bf16 for params` is
accepted but ignored. The planner says so when it fits a budget. Params that a
[`freeze` clause](#the-train-block) keeps as they are take less memory.

A model has no methods and no nested modules. The forward pass is a
function that takes the model as an argument and reads `m.wte`. Per-layer
weights are stacked in one param with the layer as the first axis. The
layer loop picks one with `m.attn_w[l]`. A model holds params and nothing
else, so a batch norm uses the mean and the variance of the batch it sees,
in training and in `eval`. A [`state`](#values-that-stay-from-step-to-step) keeps their running means. For a `[B, T, C]` input that is
`mean(mean(x, 0, keep), 1, keep)` and the same for the squares around it.

Params are stored in declaration order.
[gpt2.frugl](../examples/gpt2-124m/gpt2.frugl) declares its params in the
order of llm.c's GPT-2 model file so that it can load one.

A param can name its tensor in a safetensors model file with `from`:

```frugl
const V = 49152;  const C = 576;  const H = 1536;  const L = 30;

model SmolLM2 {
  param wte:    f32[V, C]    = normal(0.02) from "model.embed_tokens.weight";
  param up_w:   f32[L, H, C] = normal(0.02) from "model.layers.{}.mlp.up_proj.weight";
  param norm_w: f32[C]       = ones         from "model.norm.weight";
}
```

When `model SmolLM2 from "model.safetensors"` or `--load` reads a
safetensors file, each param takes the tensor it names. A name with `{}`
stands for one tensor for each index of the param's first axis, here
`model.layers.0.mlp.up_proj.weight` to `model.layers.29.mlp.up_proj.weight`,
each of shape `[H, C]`. A name may hold several `{}`, one for each of the
param's first axes in order: `f32[L, E, H, C] from
"model.layers.{}.mlp.experts.{}.up_proj.weight"` reads one `[H, C]` tensor
for each layer and expert. A list in the braces gives the indices, as in
`"model.layers.{0..3,4..7}.linear_attn.out_proj.weight"` for a param of the
6 layers among the first 7 that are not layer 3. A param without `from`
reads the tensor with its own name. Every shape must match and the file must
hold no tensor that no param names. `frugl export` writes the params back
under the same names. The names say nothing about layout: a linear weight
must be stored as `[out, in]`, as `torch.nn.Linear` stores it. Weights split
across several safetensors files read the same way from their index, as in
`model Qwen2 from "model.safetensors.index.json"`.
[smollm2.frugl](../crates/frugl-train/tests/models/smollm2.frugl) loads a Hugging Face
Llama model this way.

A param whose tensor is not in the file starts from its initializer, drawn
with the run's `--seed`. This is how a program adds params to a model it
loads, such as the low-rank params of [LoRA](lora.md#lora). `frugl
train` names these params in one line after `starting from`, so a typo in
a name shows. A param with `{}` needs the tensors of all its layers or of
none.

## Functions

```frugl
fn linear[..N, I, O](x: f32[..N, I], w: f32[O, I], b: f32[O]) -> f32[..N, O] {
  return x @ w.T + b;
}

fn layernorm[..N, D](x: f32[..N, D], w: f32[D], b: f32[D]) -> f32[..N, D] {
  let mu  = mean(x, -1, keep);
  let xc  = x - mu;
  let var = mean(xc * xc, -1, keep);
  return xc * rsqrt(var + 1e-5) * w + b;
}
```

A parameter's type is a tensor type, a model name or `int`. The return
type is optional and it is checked when given. A function can return more
than one value: list their types after `->` and return them with commas.
The body must end with `return` and that is the only `return` allowed.

The names in brackets are shape variables. Each call binds them from the
shapes of its arguments, left to right:

- `I` stands for one dim. Its first use must be a whole dim, as in
  `f32[I]`. Later uses may sit inside expressions such as `f32[2*I]` and
  they are checked against the bound value. In the body `I` is a
  compile-time integer.
- `..N` stands for any number of leading dims, including none. It must be
  the first dim of a type and a function may have one. This is how
  `linear` above takes `[B, T, I]`, `[B, NH, T, I]` or `[T, I]`.
- Dims may also be constants or literals: `fn attention(qkv: f32[B, T, 3*C])`.

A parameter of type `int` takes a compile-time integer, such as a loop
index, and stays one in the body. Pass the layer index this way, so that
`m.w[l]` in the function reads one layer of a stacked param:

```frugl
const L = 4;  const C = 64;
model M { param w: f32[L, C, C] = normal(0.02); }

fn block(m: M, x: f32[8, C], l: int) -> f32[8, C] {
  return x + tanh(x @ m.w[l].T);
}

fn forward(m: M, x: f32[8, C]) -> f32[8, C] {
  var h = x;
  for l in 0..L { h = block(m, h, l); }
  return h;
}
```

An `int` parameter can also size the parameters after it, as in
`fn rows(n: int, x: f32[n, C])`.

A call of your function takes positional arguments first and then named
ones. `linear(h, m.w, b = m.b)` fills `b` by name. Each parameter is
filled once. `x.f(a)` is another way to write `f(x, a)`, for builtins and
for your own functions. A number can be passed where the parameter is a
scalar such as `s: f32`. Named arguments and defaults need
[the newest code](install.md#the-newest-code).

An `int` or a scalar parameter can have a default, as the parameters of an
optimizer do, and a call may leave it out:

```frugl
fn scale(x: f32[2], s: f32 = 1.0, add: f32 = 0.0) -> f32[2] {
  return x * s + add;
}

fn same(x: f32[2]) -> f32[2] {
  return scale(x);
}

fn moved(x: f32[2]) -> f32[2] {
  return scale(x, add = 3.0);
}
```

A default is a number or reads constants of the program, such as `C / 2`. It
cannot use the other parameters, the shape variables or a function of yours.
Each parameter after one with a default needs a default too.

`let` names each value of a function that returns more than one, in order.
This one turns both halves of a head by the angles of rotary position
embeddings:

```frugl
const T = 16;  const R = 8;

fn rope(x: f32[T, 2*R], c: f32[T, R], s: f32[T, R]) -> f32[T, R], f32[T, R] {
  let lo = x[:, 0:R];
  let hi = x[:, R:2*R];
  return lo * c - hi * s, hi * c + lo * s;
}

fn score(q: f32[T, 2*R], k: f32[T, 2*R], c: f32[T, R], s: f32[T, R]) -> f32[T, T] {
  let q_lo, q_hi = rope(q, c, s);
  let k_lo, k_hi = rope(k, c, s);
  return q_lo @ k_lo.T + q_hi @ k_hi.T;
}
```

Every call is inlined with its concrete shapes, so there is no recursion
and no cost to small helper functions. A function without shape variables
is checked on its own. The body of a generic function is checked at each
call and an error names the call and what it bound:

```frugl
fn nudge[I](x: f32[I]) -> f32[I] { return x + arange(3); }
fn g(x: f32[2]) -> f32[2] { return nudge(x); }
```

```
error: shape mismatch in `+`: f32[2] and f32[3] differ at axis 0 (2 vs 3)
note: in this call to `nudge` with I = 2
```

## Statements

```frugl
const L = 3;  const C = 8;

fn layers(x: f32[4, C], w: f32[L, C, C]) -> f32[4, C] {
  var h = x;                        // mutable
  for l in 0..L {                   // l = 0, 1, 2
    let y = tanh(h @ w[l].T);       // immutable, local to this iteration
    h = h + y;
  }
  return h;
}
```

- `let x = e;` binds a name once. A second `let x` shadows the first.
- `let x: f32[B, T] = e;` also checks that `e` has that type. The
  annotation may use the function's shape variables and a mismatch names
  both shapes. `var` takes an annotation the same way.
- `var x = e;` binds a name that `x = e;` can assign later. An assignment
  must keep the type, also in every turn of a loop. A block that changes the
  shape, such as one that halves the length, takes a `let` of its own. To
  join one tensor for each turn, write the `concat` out, or add up the
  products that the joined tensor would give:
  `concat(a, b, axis = -1) @ w.T` is `a @ w[:, 0:C].T + b @ w[:, C:2*C].T`.
  There is no `+=`.
- `for l in a..b { ... }` runs with `l = a` up to `b - 1`. The bounds are
  compile-time integers and the loop is unrolled, so `l` is a compile-time
  integer in the body and can index a param or appear in a slice bound.
- Names bound inside a loop body end with each iteration. To carry a value
  from one iteration to the next, declare a `var` before the loop. A sum
  over the layers starts as a number: `var aux = 0.0;` and in the loop
  `aux = aux + mean(p * p);`.
- `if c { ... } else { ... }` runs one of its blocks, as the next part
  shows.
- `let a, b = f(x);` names the values of a function that returns two.
- `return e;` ends a function. `return a, b;` returns two values and `return f(x);` all the values of `f`.

### Layers that differ with `if`

`if` lets the layers of one loop differ. Here the even layers use a ReLU
and the odd layers a tanh:

```frugl
const L = 4;  const C = 64;

model M {
  param w: f32[L, C, C] = normal(0.02);
}

fn forward(m: M, x: f32[8, C]) -> f32[8, C] {
  var h = x;
  for l in 0..L {
    let y = h @ m.w[l].T;
    if l % 2 == 0 {
      h = h + max(y, 0.0);
    } else {
      h = h + tanh(y);
    }
  }
  return h;
}
```

The condition uses numbers known before training, such as the layer `l`
and the constants. It is a
[compile-time condition](#constants-and-compile-time-numbers), so each
layer builds only its own block. Write it with `==`, `!=`, `<`, `<=`, `>`,
`>=`, `%`, `and`, `or`, `not`, `true` and `false`. `else` is optional and
`else if` adds another condition. Names bound in a block end with it. To
keep a value, assign a `var` declared before the `if`. To choose between
the values of a tensor, write `where(c, a, b)`. There is no `while`.

A param can belong to some of the layers only. Here each odd layer has a
gate:

```frugl
const L = 4;  const C = 64;

model M {
  param w:    f32[L, C, C]  = normal(0.02);
  param gate: f32[L / 2, C] = zeros;          // one for each odd layer
}

fn forward(m: M, x: f32[8, C]) -> f32[8, C] {
  var h = x;
  for l in 0..L {
    h = h + tanh(h @ m.w[l].T);
    if l % 2 == 1 {
      h = h * (1.0 + m.gate[(l - 1) / 2]);
    }
  }
  return h;
}
```

Both blocks are checked for names and functions that exist, for the params
of a model that a function takes, for the number of arguments of a call of a
function of the program and for assignments to a `let`, a parameter, a
loop variable or a constant. Shapes and values
are checked in the block that is built, so the block above may compute
`(l - 1) / 2`, which is exact for odd `l` only.
[examples/autoresearch](../examples/autoresearch/README.md) is a GPT whose
layers differ in what they see and what they add.

## Expressions

Operators, from loosest to tightest:

| Operators | Notes |
| --- | --- |
| `or` | Joins compile-time conditions or `bool` tensors. Both sides of a tensor `or` are evaluated. |
| `and` | Joins compile-time conditions or `bool` tensors. Both sides of a tensor `and` are evaluated. |
| `not` | `not a < b` is `not (a < b)`. On a `bool` tensor it flips each value. Before a `-` write the parentheses: `not (-1 < l)`, since `not -1` subtracts from a value named `not`. |
| `==` `!=` `<` `<=` `>` `>=` | Give a `bool` tensor, or a compile-time condition for two numbers. They do not chain: `a < x < b` is an error. |
| `+` `-` | |
| `*` `/` `%` `@` | `@` is matrix multiply. `%` takes integers. |
| `as` | `x as f32`. |
| unary `-` | |
| `**` | Power, right associative. `-x ** 2` is `-(x ** 2)`. |
| `f(a)` `x.f(a)` `x.T` `m.w` `x[i]` | Calls, methods, fields and indexing. |

### `@` and `.T`

`a @ b` multiplies `[.., M, K]` by `[.., K, N]`. Both sides must be float
tensors of rank 1 or more. Leading dims broadcast and a rank 2 operand is
shared across the other side's batch. `x.T` swaps the last two axes, at any
rank. As an operand of `@` it costs nothing: the compiler sets a flag on
the matmul and makes no transposed copy.

If two constants have the same value, a square param such as `f32[Vp, C]`
fits with and without its `.T`. `frugl train` and `frugl check` warn you when
the names of the axes say that a `.T` is missing or too many.

```frugl
fn scores(q: f32[8, 4, 16, 8], k: f32[8, 4, 16, 8]) -> f32[8, 4, 16, 16] {
  return q @ k.T * (1.0 / sqrt(8));
}
```

A vector on the left is a row and a vector on the right is a column, as in
NumPy. `f32[K] @ f32[K]` is a scalar, `f32[K] @ f32[K, M]` is `f32[M]` and
`f32[M, K] @ f32[K]` is `f32[M]`. With batch axes the extra axis of size 1
drops the same way, so `f32[K] @ f32[B, K, M]` is `f32[B, M]`. A scalar
still needs a reshape first. Vectors in `@` need [the newest code](install.md#the-newest-code).

```frugl
fn dots(v: f32[4], w: f32[4, 3], x: f32[2, 5, 3]) -> f32[2, 5] {
  let row = v @ w;
  return x @ row;
}
```

### Indexing and slicing

```frugl
fn pick(x: f32[4, 6, 8], table: f32[10, 3], idx: i32[2, 5], cols: i32[4]) -> f32[2, 5, 3] {
  let row   = x[1];                 // f32[6, 8]: an integer drops the axis
  let part  = x[:, 2:4];            // f32[4, 2, 8]: a slice keeps it
  let tail  = x[1:, 5, :3];         // f32[3, 3]
  let first = x[0, 0, 0];           // f32, a scalar
  let along = x[:, cols];           // gather axis 1: f32[4, 4, 8]
  return table[idx];                // gather axis 0: f32[2, 5, 3]
}
```

- An integer index drops its axis, `a:b` keeps the elements `a` to `b - 1`
  and `:` keeps the whole axis. Axes without an index are kept whole.
- Indices and bounds are compile-time integers. A negative one counts from
  the end, as in Python: `x[:, -1]` is the last element of axis 1. Strides
  are not supported and a slice cannot be empty.
- An `i32` tensor index gathers along its axis. `table[idx]` gathers axis 0,
  as in PyTorch. `x[:, cols]` gathers axis 1. The result puts the shape of
  the index in place of that axis. The other axes stay whole. An index
  takes one tensor. This is the embedding lookup for axis 0. An axis other than 0
  needs [the newest code](install.md#the-newest-code).

### Reductions and `keep`

```frugl
fn stats(x: f32[4, 6]) -> f32[4, 1] {
  let total = sum(x);               // f32: every axis
  let rows  = sum(x, 1);            // f32[4]
  let flat  = sum(x, 0, 1);         // f32: axes 0 and 1
  let top   = max(x, axis = 0);     // f32[6]
  let all   = mean(x, keep);        // f32[1, 1]
  return mean(x, -1, keep);         // f32[4, 1]
}
```

`sum`, `mean`, `max` and `min` take a float tensor. With no axis they
reduce every axis. `sum` and `mean` take one axis or several, written
`sum(x, 1)`, `sum(x, 0, 1)` or `sum(x, axis = 1)`. A negative axis counts
from the end. The axes may come in any order. The word `keep` as the last
argument keeps each reduced axis with size 1, like `keepdim=True` in
PyTorch. A local or constant named `keep` is a value instead. `mean`
divides by the product of the sizes of the axes it reduces. Several axes need
[the newest code](install.md#the-newest-code).

`max` and `min` take the axis only as `axis = n`. They reduce one axis or
every axis. With a float or a tensor as the second argument they are
elementwise: `max(x, 0.0)` is a ReLU and `max(a, b)` broadcasts like `+`.
`max(x, 0)` is an error, since it could mean either.

If one operand of `max` or `min` is NaN, the result is the other one, and
-0 counts as less than +0. Every backend gives the same bits. Where the
two operands are equal, each gets half of the gradient, as with
`torch.maximum`. With `axis` the largest values share it evenly, as with
`torch.amax`. For a ReLU with the gradient 0 at 0, as `torch.relu` has,
write `where(x > 0.0, x, 0.0)`.

### Joining tensors with `concat`

```frugl
fn rotate(x: f32[8, 6], c: f32[3], s: f32[3]) -> f32[8, 6] {
  let x1 = x[:, :3];
  let x2 = x[:, 3:];
  return concat(x1 * c - x2 * s, x2 * c + x1 * s, axis = -1);
}
```

`concat(a, b, ..., axis)` joins two or more tensors along one axis, in
order, like `torch.cat`. They need one dtype and the same size on every
other axis and they do not broadcast. The axis is required and it may be
written `axis = n`. An elementwise value that only `concat` reads is
computed straight into its part of the result, so the two halves above
take no memory of their own.

### Stacking tensors with `stack`

`stack` needs [the newest code](install.md#the-newest-code).

```frugl
fn pair(x: f32[8, 6], y: f32[8, 6]) -> f32[2, 8, 6] {
  return stack(x, y, axis = 0);
}
```

`stack(a, b, ..., axis)` joins two or more tensors of one shape and dtype
along a new axis, like `numpy.stack`. The new axis has as many places as
there are tensors. `axis = 0` puts it first and `axis = -1` last. The
axis is required and it may be written `axis = n`. The result is the same
as reshaping each tensor with a size of 1 on that axis and joining them
with `concat`.

### Recurrences with `decay_mul` and `decay_solve`

```frugl
fn linear_attention(q: f32[8, 64, 16], k: f32[8, 64, 16], v: f32[8, 64, 32], g: f32[8, 64]) -> f32[8, 64, 32] {
  return decay_mul(q, k, v, g);
}

fn delta_rule(q: f32[8, 64, 16], k: f32[8, 64, 16], v: f32[8, 64, 32], g: f32[8, 64], b: f32[8, 64]) -> f32[8, 64, 32] {
  let w = k * reshape(b, 8, 64, 1);
  return decay_mul(q, w, decay_solve(k, w, v, g), g);
}
```

Both walk along time, the axis before the last of `a`, `b` and `x` and the
last of `g`. They keep a matrix `s` that starts at 0. At each step `t` it
first decays to `exp(g[t]) * s`, where `g[t]` is at most 0.

- `decay_mul(a, b, x, g)` adds the outer product of `b[t]` and `x[t]` to
  `s` and returns `a[t] @ s` for each step. With `a`, `b` and `g` from a
  query, a key and a gate it is linear attention with a decay.
- `decay_solve(a, b, x, g)` returns `e[t] = x[t] - a[t] @ s` for each step
  and adds the outer product of `b[t]` and `e[t]` to `s`. This is what the
  delta rule writes into its state.

`a` and `b` have the shape `[.., T, K]`, `x` has `[.., T, V]` and `g` has
`[.., T]`. The axes before time broadcast. The result has the shape of
`x`. Memory does not grow with `T` beyond the result: `s` takes `K * V`
values for each index of the axes before time. A decay or a decayed value closer
to 0 than 2^-100 counts as 0. On CUDA and Metal one thread
runs the steps of each column of `x`. The backward pass is made of the same scans, from the last step to the
first.

A decay of its own for each channel needs no other builtin. Move the channel to
an axis before time, so each one is a scan of its own:

```frugl
// y[t] = exp(g) * y[t - 1] + x[t], with a g for each channel.
fn leak(x: f32[8, 64, 32], g: f32[32]) -> f32[8, 64, 32] {
  let one = ones(8, 32, 64, 1);
  let each = x.permute(0, 2, 1).reshape(8, 32, 64, 1);
  let y = decay_mul(one, one, each, g.reshape(1, 32, 1) * ones(8, 32, 64));
  return y.reshape(8, 32, 64).permute(0, 2, 1);
}
```

### Picking the largest with `topk`

```frugl
const B = 2;  const T = 8;  const E = 4;  const K = 2;

// The K experts with the highest router logits and their weights.
fn router(s: f32[B, T, E]) -> f32[B, T, K] {
  return softmax(topk(s, K).values, -1);
}

fn experts(s: f32[B, T, E]) -> i32[B, T, K] {
  return topk(s, K).indices;
}

// Each query keeps the scores of the K keys it rates highest.
fn sparse(s: f32[B, T, T]) -> f32[B, T, T] {
  return where(s >= min(topk(s, K).values, axis = -1, keep), s, -1e30);
}
```

`topk(x, k)` looks at the last axis of a float tensor `x` and `k` is a
compile-time integer from 1 to its size. `.values` holds the `k` largest
values, largest first, and `.indices` their places along the axis. Of two
equal values the one at the lower place comes first. A NaN counts as
larger than every number. `x.topk(k)`, `topk(x, k, -1)` and
`topk(x, k, axis = -1)` mean the same. To pick along another axis, move
it last with `permute`. The gradient of `.values` goes to the values
picked. `.values` and `.indices` of the same `x` and `k` are computed
once.

### Convolutions with `conv2d`

```frugl
fn features(x: f32[8, 3, 96, 96], w: f32[16, 3, 3, 3], b: f32[16]) -> f32[8, 16, 48, 48] {
  return max(conv2d(x, w, b, stride = 2, padding = 1), 0.0);
}
```

`conv2d(x, w, b, stride = S, padding = P, groups = G)` slides filters over a
batch of images, as `torch.nn.functional.conv2d` does. It gives the same
numbers as PyTorch up to rounding.

- `x` has the shape `[N, C, H, W]`: images, channels, rows and columns. For
  images with the channels last write `permute(x, 0, 3, 1, 2)` first.
- `w` has the shape `[O, C, KH, KW]`: a filter of `KH` by `KW` for each of `O`
  output channels. With `groups = G` it is `[O, C/G, KH, KW]`. `b` is `f32[O]`
  and optional.
- `stride`, `padding` and `groups` are compile-time integers, 1, 0 and 1 if
  you leave them out. Stride and padding are used for the rows and the
  columns. The padding is zeros on all four sides.
- With `groups = G`, `C` and `O` are multiples of `G` and `w` has the shape
  `[O, C/G, KH, KW]`. Each group of `C/G` channels is a convolution of its
  own. `groups = C` with `O` a multiple of `C` is a depthwise convolution.
  `groups` needs [the newest code](install.md#the-newest-code).
- The result has `(H + 2 * P - KH) / S + 1` rows, rounded down. The columns
  follow the same rule.

```frugl
fn depthwise(x: f32[8, 16, 32, 32], w: f32[16, 1, 3, 3]) -> f32[8, 16, 32, 32] {
  return conv2d(x, w, padding = 1, groups = 16);
}
```

There is no dilation and no transposed convolution. To average over
the whole image write `mean(reshape(x, N, C, H * W), -1)`. To make the image
smaller use a `stride` of 2 or [pool](#pooling-with-max_pool2d-and-avg_pool2d).
`conv2d` runs in the interpreter and on the C and CUDA backends.
[examples/cnn](../examples/cnn/cnn.frugl) is a whole program that learns to
read handwritten digits.

### Pooling with `max_pool2d` and `avg_pool2d`

The pools need [the newest code](install.md#the-newest-code).

```frugl
fn smaller(x: f32[8, 16, 32, 32]) -> f32[8, 16, 16, 16] {
  return max_pool2d(x, 2);
}
```

`max_pool2d(x, K, stride = S, padding = P)` keeps the largest number of each
window of `K` by `K` on images `[N, C, H, W]`. `avg_pool2d` takes the mean of
the window. Both give the same layout as `conv2d`.

- `K`, `S` and `P` are compile-time integers. `S` is `K` if you leave it out
  and `P` is 0. Each is used for the rows and the columns.
- `P` is at most half of `K`, as in PyTorch. The padding of `max_pool2d` is
  negative infinity, so a pad never wins over a larger value of the image.
  The padding of `avg_pool2d` is 0 and counts in the mean, as
  `count_include_pad` does in PyTorch.
- `K` is at most 32. `avg_pool2d` without padding and with `S` equal to `K`
  takes any size.
- The result has `(H + 2 * P - K) / S + 1` rows, rounded down. The columns
  follow the same rule.
- Of equal values `max_pool2d` keeps the first, as `where(z > y, z, y)` does.
  It skips a NaN that is not the first value of its window, where PyTorch
  gives NaN.

There is no dilation and no `ceil_mode`. Pooling lowers to slices,
comparisons and sums, so it runs wherever those ops run.

### Comparisons, `where` and `as`

```frugl
fn relu[..S](x: f32[..S]) -> f32[..S] {
  return where(x > 0.0, x, 0.0);
}

fn clamp01[..S](x: f32[..S]) -> f32[..S] {
  return where(x < 0.0, 0.0, where(x > 1.0, 1.0, x));
}

fn count_pad(idx: i32[8, 16]) -> f32 {
  return sum((idx == 0) as f32);
}
```

`where(c, a, b)` takes a `bool` tensor and picks `a` where it is true and
`b` elsewhere. The branches are tensors of one dtype or numbers. All
three arguments broadcast. `and`, `or` and `not` join `bool` tensors as
well as [compile-time conditions](#constants-and-compile-time-numbers).
`x > 0.0 and x < 1.0` is true where both hold, `x < 0.0 or x > 1.0` where
either holds and `not (x > 0.0)` where the comparison is false. The
shapes broadcast as `where` does. Both sides of a tensor `and` or `or`
are evaluated. Compile-time `and` and `or` still read the right side only
when the left side does not decide.

One side can be a compile-time condition such as the number of the layer:
`where(l > 0 and x > 0.0, x, y)` picks `y` everywhere for `l = 0`. A
compile-time condition alone, as in `where(l > 0, x, y)`, works too. This and
`and`, `or` and `not` on tensors need [the newest code](install.md#the-newest-code).

```frugl
fn inside(x: f32[2, 4]) -> f32[2, 4] {
  return where(x > 0.0 and x < 1.0, x, 0.0);
}
```

`x as dtype` converts a tensor. A `bool` becomes 0 or 1. A float
converted to an integer is truncated toward zero.

## Builtins

This is the full list, taken from `BUILTINS` in
[check.rs](../crates/frugl-front/src/check.rs) and `math_fn` in
[num.rs](../crates/frugl-front/src/num.rs).

| Builtin | Meaning |
| --- | --- |
| `exp(x)` `log(x)` `sqrt(x)` `tanh(x)` `abs(x)` `sin(x)` `cos(x)` | Elementwise, on a float tensor or a compile-time number. `log` is the natural logarithm. |
| `rsqrt(x)` `recip(x)` | `1 / sqrt(x)` and `1 / x`, elementwise. |
| `sum(x, axes, keep)` `mean(x, axes, keep)` | Reductions. The axes and `keep` are optional. One axis may be written `axis = n`. Several axes are written `sum(x, 0, 1)`. |
| `max(x, axis = n, keep)` `min(x, axis = n, keep)` | Reductions, with `axis` and `keep` optional. They take one axis. |
| `max(a, b)` `min(a, b)` | Elementwise, where `b` is a float or a tensor. Both broadcast. |
| `softmax(x)` `softmax(x, axis)` | Softmax over `axis`. Without `axis` it is the last axis. `softmax(x, -1)` means the same. The axis may be negative. Another axis than the last needs [the newest code](install.md#the-newest-code). |
| `topk(x, k).values` `topk(x, k).indices` | The `k` largest values of the last axis of a float `x`, largest first, and their places as `i32`, see [below](#picking-the-largest-with-topk). |
| `causal_mask(x, window = W)` | For `x` of shape `[.., T, T]`: sets every entry whose column is greater than its row to negative infinity. Use it on attention scores before `softmax`. Without it your model sees the tokens it has to guess and `frugl train` and `frugl check` [warn you](#the-train-block). With `window = W`, a compile-time integer of at least 1, it also sets the entries `W` or more columns left of the diagonal, so each query sees only the last `W` keys up to its own: a sliding window. `window` is optional. A window of `T` or more changes nothing. |
| `rand(d0, d1, ...)` `randn(d0, d1, ...)` | An `f32` tensor of that shape with random numbers: uniform from 0 to below 1, and normal with mean 0 and standard deviation 1. Each size is a compile-time integer. Each call and each step gives other numbers, as `dropout` does. Evaluation draws them as in the step it follows and sampling as in step 0. Not allowed in `step`. |
| `stop_gradient(x)` | `x`, but no gradient flows back through it: the backward pass takes it as a constant. Use it for a target that the model computes itself, as in distillation from its own outputs. Not allowed in `step`. |
| `dropout(x, p)` | For a float `x` and a compile-time number `p` with `0 <= p < 1`: sets each element to 0 with probability `p` and multiplies the others by `1 / (1 - p)`. Every training step drops a different set of elements. Evaluation and sampling run without dropout. `dropout(x, 0.0)` is `x`. Not allowed in `step`. |
| `cross_entropy(logits, targets, classes = V)` | `logits` is float `[..N, V]` and `targets` is `i32` `[..N]`. Gives the loss of each position, shape `[..N]`, from raw logits. With `classes = K` only the first `K` logit columns take part, for a vocabulary padded to a round size. |
| `where(c, a, b)` | Elementwise choice. |
| `concat(a, b, ..., axis)` | Joins tensors along an axis. The axis may be written `axis = n`. |
| `stack(a, b, ..., axis)` | Joins tensors of one shape along a new axis. The axis may be written `axis = n`. Not allowed in `step`. |
| `shift(x, n, axis)` | Moves `x` by `n` places toward the end of an axis and fills the first `n` places with 0. `n` is a compile-time integer of at least 0. The axis may be written `axis = k`. Use it for a causal convolution. Not allowed in `step`. |
| `decay_mul(a, b, x, g)` `decay_solve(a, b, x, g)` | Sums over earlier steps with a decay, see [above](#recurrences-with-decay_mul-and-decay_solve). |
| `conv2d(x, w, b, stride = S, padding = P, groups = G)` | 2D convolution of images `[N, C, H, W]` with filters `[O, C, KH, KW]`, see [below](#convolutions-with-conv2d). `b`, `stride`, `padding` and `groups` are optional. With `groups = G` the filters are `[O, C/G, KH, KW]`. Not allowed in `step`. |
| `max_pool2d(x, K, stride = S, padding = P)` `avg_pool2d(x, K, stride = S, padding = P)` | The largest value or the mean of each window of `K` by `K` on images `[N, C, H, W]`, see [below](#pooling-with-max_pool2d-and-avg_pool2d). `stride` and `padding` are optional. Not allowed in `step`. |
| `reshape(x, d0, d1, ...)` | Same elements, new shape. One dim may be `-1`: that size is the number of elements divided by the other dims. The `-1` needs [the newest code](install.md#the-newest-code). |
| `permute(x, a0, a1, ...)` | Reorders the axes, as `permute` does in PyTorch. |
| `arange(n)` | `f32[n]` holding `0, 1, ..., n - 1`. |
| `zeros(d0, d1, ...)` `ones(d0, d1, ...)` | An `f32` tensor of that shape full of 0 or 1. Each size is a compile-time integer. To give a tensor the shape of another, multiply it by `ones(...)`, as in `sink.reshape(1, H, 1, 1) * ones(B, H, T, 1)`. |
| `zeros` `ones` `normal(std)` | First values after `=` in a `param` or `state` declaration. A number such as `0.5` stands for itself. |
| `tokens("file", B, T)` `lines("file", B, T, answer_after = " > ")` | Data sources. Allowed only in a `data` clause. `tokens` of data with pictures also takes `image = C` and `tokens` of data with n-gram embeddings takes `grams = P, eos = TOKEN`. |
| `columns("file.safetensors")` | A data source of [named columns](#data-in-columns). Allowed only in a `data` clause. |

There is no `sigmoid` and no `relu`. `relu(x)` is `max(x, 0.0)`. Write a
sigmoid as a function:

```frugl
fn sigmoid[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 + 0.5 * tanh(0.5 * x);
}
```

`dropout` keeps no random state while the program runs. Which elements a
call drops follows from four numbers: the seed of the run, the step
number, the position of the element and a number the compiler gives each
call after loops are unrolled and functions are inlined. So every layer of
a loop drops different elements, two runs with the same `--seed` drop the
same ones and another seed drops others. Only the low 24 bits of the seed
count. The backward pass computes the mask again instead of storing it.

```frugl
fn hidden[..S, I, O](x: f32[..S, I], w: f32[O, I]) -> f32[..S, O] {
  return dropout(tanh(x @ w.T), 0.1);
}
```

The step number is the one the optimizer's `step` receives, under the same
name. A program that calls `dropout`, `rand` or `randn` cannot have a param
with that name. `rand` and `randn` draw their numbers the same way, so
`noise` below is new in every step and the same in every run with the same
`--seed`:

```frugl
fn noise(x: f32[4, 8]) -> f32[4, 8] {
  return x + 0.1 * randn(4, 8);
}
```

A loop over the layers draws the same numbers as the layers written out, and
a run that goes on from a checkpoint draws those of a run that never stopped.
The C backend gives the numbers of the interpreter bit for bit. CUDA and
Metal make them with the same code as the masks of `dropout`, but no GPU has
run `rand` or `randn` yet.

## Parts that come with frugl

You can call these without writing them. There is nothing to import:

| Part | What it does |
| --- | --- |
| `linear(x, w)` | `x @ w.T`: turns the last axis of `x` from `I` into `O` numbers with a table `w` of shape `[O, I]`. No bias. |
| `norm(x, scale)` | RMSNorm over the last axis with an epsilon of `1e-5`, times `scale`. |
| `layernorm(x, scale, bias)` | LayerNorm over the last axis with an epsilon of `1e-5`, times `scale` plus `bias`, as in GPT-2. |
| `gelu(x)` | GELU in its tanh form, as in GPT-2. |
| `silu(x)` | `x * sigmoid(x)`, as in the SwiGLU of Llama. |
| `attention(query, key, value, heads)` | Causal attention with `heads` heads over three tensors `[B, T, C]`. It never sees later places. `C` has to be a multiple of `heads`. |
| `AdamW(lr, b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.0)` | The [optimizer](#optimizers) of the same name. |

```frugl
const C = 64;

fn block(x: f32[8, 32, C], qkv: f32[3*C, C], out: f32[C, C], scale: f32[C]) -> f32[8, 32, C] {
  let h = linear(norm(x, scale), qkv);
  let look = attention(h[:, :, 0:C], h[:, :, C:2*C], h[:, :, 2*C:3*C], 4);
  return x + linear(look, out);
}
```

`nn.GELU()` in PyTorch is the exact GELU and not this tanh form, which is
`nn.GELU(approximate="tanh")` there. The two differ by up to 0.0005. To port a
model with the exact one put this function in your program and it is used in place
of the part:

```frugl
fn gelu[..S](x: f32[..S]) -> f32[..S] {
  let z = abs(x) * sqrt(0.5);
  let u = recip(1.0 + 0.3275911 * z);
  let poly = 0.254829592 + u * (-0.284496736 + u * (1.421413741 + u * (-1.453152027 + u * 1.061405429)));
  let tail = 0.5 * u * poly * exp(-z * z);
  return x * where(x < 0.0, tail, 1.0 - tail);
}
```

It is within 0.0000003 of the exact value.
[examples/nanogpt](../examples/nanogpt/README.md) uses it to match nanoGPT.

They are frugl source and not a black box. `frugl parts` lists them and
`frugl parts attention` prints one. To change a part copy it into your
program: your own function or optimizer of the same name is used in its
place. An error inside a part points to your call.

What a part computes never changes, so a program gives the same results with
a later frugl. [examples/names/names.frugl](../examples/names/names.frugl)
uses five of them and [docs/teach/names.frugl](teach/names.frugl) is the same
program with every part written out. Both compile to the same step.

## Optimizers

```frugl
optimizer AdamW(lr: f32, b1: f32 = 0.9, b2: f32 = 0.999, eps: f32 = 1e-8, wd: f32 = 0.0) {
  state m = zeros;
  state v = zeros;
  step(p, g, t) {
    m = b1 * m + (1.0 - b1) * g;
    v = b2 * v + (1.0 - b2) * g * g;
    let mh = m / (1.0 - b1 ** t);
    let vh = v / (1.0 - b2 ** t);
    p = p - lr * (mh / (sqrt(vh) + eps) + wd * p);
  }
}
```

An optimizer is the update for one param. The compiler copies it for every
param of the model, at that param's shape. `wd` is 0 unless you give it.
`torch.optim.AdamW` has 0.01, so `AdamW(lr = 1e-3, wd = 0.01)` trains as
PyTorch does. This AdamW
[comes with frugl](#parts-that-come-with-frugl), so a program that uses it as
it is can leave it out.

- The hyperparameters in parentheses all have type `f32`. One with a
  default is a compile-time constant and the `train` block may give it
  another value. One without a default, such as `lr`, is a runtime scalar
  and the `train` block must give it a value.
- `state m = zeros;` declares one tensor for each param, with the param's
  shape. The initializers are those of a `param`. States come before
  `step`.
- `step(p, g, t)` names the param, its gradient and the step number. The
  names are yours. `t` is an `f32` scalar that is 1 in the first step.
- The body assigns `p` and the states. A value it does not assign stays as
  it was. `g`, `t` and the hyperparameters cannot be assigned. A `let` or
  `var` cannot take the name of `p` or of a state.
- The body may use `let`, `var`, `for`, the elementwise builtins, `where`
  and calls to your functions.

The body is elementwise. The compiler checks it with every value as a
scalar, so `g[0]` is an error, and so is a reduction such as `sum(g * g)`:
`step` sees one element at a time and cannot compute a norm. To clip by
the norm of all gradients, use the `clip_grad_norm` clause of the
[train block](#the-train-block). `g` is then the clipped gradient.

A `step` that gives its param a type sees the whole param and can compute
its norm, as [Muon](#optimizers-that-see-the-whole-param) does.

A value that depends only on `t` and the hyperparameters is computed once
in a step and shared by all params.

A learning rate schedule goes in the `train` block: a value given to the
optimizer there can read the step number as `batch.step`, which is 1 in the
first step. This one warms up for 200 steps and then follows a cosine down
to a tenth:

```frugl
const STEPS = 12000;  const WARMUP = 200;

fn rate(t: f32) -> f32 {
  return where(t < WARMUP, t / WARMUP, 0.55 + 0.45 * cos(3.14159265 * (t - WARMUP) / (STEPS - WARMUP)));
}
```

The `train` block then says `optimizer AdamW(lr = 3e-3 * rate(batch.step), b2 = 0.95);`,
as [llama.frugl](../crates/frugl-train/tests/models/llama.frugl) does. Any
hyperparameter can follow a schedule in the same way.

### Optimizers that see the whole param

Muon makes the update of a weight matrix nearly orthogonal. It needs the
whole matrix, so its `step` gives its param a type:

```frugl
// Muon (Keller Jordan, 2024): momentum, then 5 Newton-Schulz steps that
// turn the update into a nearly orthogonal matrix of the same shape.
optimizer Muon(lr: f32, mu: f32 = 0.95, wd: f32 = 0.0) {
  state m = zeros;
  step[M, N](p: f32[M, N], g, t) {                     // typed: sees the whole matrix
    m = mu * m + (1.0 - mu) * g;
    let u = (1.0 - mu) * g + mu * m;                   // Nesterov
    var x = u / (sqrt(sum(u * u)) + 1e-7);             // Frobenius norm 1
    for i in 0..5 {
      let a = x @ x.T;
      x = 3.4445 * x + (-4.7750 * a + 2.0315 * (a @ a)) @ x;
    }
    p = p - lr * (sqrt(max(1.0, 1.0 * M / N)) * x + wd * p);
  }
}
```

Muon is for the weight matrices of the layers. A group gives it to them
and AdamW updates the embeddings, the head, the norms and the biases:

```frugl
  optimizer AdamW(lr = 3e-3, wd = 0.1) with Muon(lr = 0.02) for qkv_w, attn_w, fc_w, proj_w;
```

[examples/muon/muon.frugl](../examples/muon/muon.frugl) is the tiny GPT
with these lines. The optimizer takes 13 lines.

- `step[M, N](p: f32[M, N], g, t)` declares shape variables and the type
  of the param as the signature of a [function](#functions) does. `..N`
  works too. The gradient and every state have the type of the param and
  `t` is an `f32` scalar.
- The compiler lowers the body for each type of param that the optimizer
  updates. In the body `M` and `N` are compile-time integers, so
  `1.0 * M / N` is a number and `sqrt(max(1.0, 1.0 * M / N))` is folded.
- The body may use `@`, `.T`, the reductions, `reshape`, `permute` and
  loops of a fixed count.
- A stacked param such as `qkv_w: f32[L, 3*C, C]` that the model reads one
  layer at a time as `m.qkv_w[l]` is [split](#what-the-planner-sees) into one
  param for each layer. The step then sees one layer, `f32[3*C, C]`.
- `frugl check` builds the step for each param of a group, each layer of
  a stacked param included. When a param needs another optimizer, it names
  the param and says what to do:

```
muon.frugl:94:94: error: optimizer `Muon` cannot update param `lnf_w` of type f32[32]: argument `p` of `Muon` must have rank 2, got f32[32]
 94 |   optimizer AdamW(lr = 3e-3, wd = 0.1) with Muon(lr = 0.02) for qkv_w, attn_w, fc_w, proj_w, lnf_w;
    |                                                                                              ^^^^^
muon.frugl:77:17: note: parameter declared here as `p: f32[M, N]`
 77 |   step[M, N](p: f32[M, N], g, t) {                     // typed: sees the whole matrix
    |                 ^^^^^^^^^
  = note: leave `lnf_w` out of the params of `Muon` to update it with another optimizer
```

This Muon iterates on each matrix as it is, in f32. Keller Jordan's
version first turns a tall matrix so that `x @ x.T` is the smaller
product, and computes in bf16. Both give the same update up to rounding.
The interpreter, the C backend and the CUDA backend run a `step` that sees
the whole param. On a Mac, train it with `--backend c`.

With the portable GEMM the C step gives the bits of the interpreter. A GEMM
library such as OpenBLAS adds the products in another order. Newton-Schulz
scales up the small singular values of the update by about 3.4 in each
iteration, so these differences grow more than they do in a step of AdamW.

## The train block

```frugl
train tiny {
  model     GPT2;
  data      train = tokens("rhymes.txt", B, T),
            val   = tokens("rhymes_val.txt", B, T);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V));
  optimizer AdamW(lr = 3e-3, wd = 0.1);
  steps     200;
  eval      every 50 on val batches 4;
  budget    64 MiB;
  allow     store bf16 for activations, store int8 for optimizer;
}
```

Two more clauses change the gradient that the optimizer reads:

```frugl
  clip_grad_norm 1.0;
  accumulate     4;
```

A program has at most one `train` block. Its clauses may come in any
order, each at most once but `data` and the
[lines for your own training method](#values-that-stay-from-step-to-step). `model`, `data`, `loss` and `optimizer`
are required.

**`model NAME;`** picks the model to train. `model NAME from "file";`
starts from the params in a file instead of the initializers: a frugl
checkpoint, an llm.c GPT-2 model file or a safetensors file. For a
safetensors file, the params may [name their tensors](#models).

A param of the model that the loss does not use learns nothing. `frugl train`
and `frugl check` warn you with its line, unless a `freeze` clause keeps it.

**`data NAME = tokens("file", B, T), ...;`** names the data sources. File
paths are relative to the program. A `.txt` file is read as one token for
each character and the vocabulary is the sorted set of characters in all
the text sources. A `.bin` file is a file of tokens in llm.c's format,
which `frugl encode` writes from a text. A `.jsonl` file holds
conversations, one on each line as `{"messages": [{"role": "user",
"content": "..."}, ...]}`, with the roles `system`, `user` and
`assistant`. Every conversation needs at least one assistant message.
`frugl train --tokenizer` writes them as tokens with the chat template of
the instruct model's tokenizer. A `.jsonl` file of preference pairs, each
with a chosen and a rejected reply, gives each pair two rows of a batch for
[DPO](preferences.md#training-on-preferences-dpo). A program cannot mix these kinds of
files. The first source is the one trained on. To hold out part of a text for
`eval`, cut it into two files, one for each source. Every source must use
the same `B` and `T`. Each source may also have a `data` line of its own:

```frugl
  data train = tokens("rhymes.txt", B, T);
  data val   = tokens("rhymes_val.txt", B, T);
```

The other sources are for an `eval` clause. Without one `frugl check` and
`frugl train` say so and give the line to add.

**`data NAME = lines("file.txt", B, T, answer_after = " > "), ...;`** makes
each line of a `.txt` file one example: a question and its answer with the
text of `answer_after` between them.

```
capital of peru? > lima
day after monday? > tuesday
```

Each row of a batch is one line from its start, so the order of the lines
does not matter. Only the answer and the line break that ends it count in
the loss. `loss mean(X)` with a value of `X` for each target is then the mean
over the answers, the same as `sum(X * batch.mask) / sum(batch.mask)`. Any
other loss has to read `batch.mask` or the program is an error.

- The answer starts after the place where the text of `answer_after` comes up
  in the line for the first time. Spaces around the question and the answer
  are left out and blank lines are skipped.
- A line without a question or an answer is an error with its number. So is a
  line of more than `T` characters.
- A short line is filled up to `T` with line breaks that do not count. A batch
  takes the same memory whatever the lines are, so a `T` just above the longest
  line takes the least.
- Every source of the program must be `lines` with the same `answer_after`.

`frugl chat` then [answers questions](from-questions-to-chat.md) and
`frugl sample` ends its text with the line.

This loss can come close to 0. With a fixed learning rate it can then jump up
again in the last steps and the model gives wrong answers. Let the rate fall
to 0 in the `train` block, as in
`optimizer AdamW(lr = 3e-3 * max(1.0 - batch.step / STEPS, 0.0));`.

**`data NAME = columns("file.safetensors"), ...;`** reads named columns of
numbers, with a **`batch`** clause that gives each column its type. See
[data in columns](#data-in-columns).

**`loss EXPR;`** is the value to minimize, a float scalar. It is one
expression: a loss that names values with `let`, such as the two values of
a `forward` that also gives an extra loss, calls a function of your own that
returns one number. Two names are in scope in it, here for data of tokens:

- `model` is the model of the `model` clause.
- `batch.step` is the step number, an `f32` scalar that is 1 in the first
  step, for a loss that changes during the run. Evaluation reads the number
  of the step it follows.
- `batch.idx` and `batch.tgt` are `i32[B, T]`. Each row of `batch.idx` is a
  window of `T` consecutive tokens from the data and `batch.tgt` is the
  same window moved one token ahead, so `batch.tgt[b, i]` is the token
  that follows `batch.idx[b, i]`. A training step draws `B` windows at
  random positions. With `lines` and conversations each row is one example
  and each example is used once before any comes again. With preference
  pairs row `2i` holds the conversation with the chosen reply and row
  `2i + 1` the one with the rejected reply, so `B` is even.
- `batch.mask` is `f32[B, T]`, 1 where a target counts in the loss and 0
  where it does not. `tokens` of a `.txt` or a `.bin` file counts every
  target. With `lines` only the answers count. With conversations,
  each row is one conversation and only the replies count, so this loss is
  the mean over the targets that count:
  `sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask)`.
- `batch.adv` is `f32[B, T]`, a weight for each target. It is 1 for every
  target unless the trainer is given other weights, such as the advantage
  of each reply in GRPO, which is 0 outside the replies. Then this loss
  pushes up the replies that did better than their group and pushes down
  the others, averaged over the tokens that count:
  `sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.adv) / sum(batch.mask)`.
- `batch.reward` is `f32[B, T]`, the reward that the `reward` command gave the
  reply of each target and 0 outside the replies. With it your loss sets the
  scale and the baseline itself. Multiply the baseline by `batch.mask`, so that
  the prompts and the padding stay at 0:
  `sum(cross_entropy(forward(model, batch.idx), batch.tgt) * (batch.reward - 0.5 * batch.mask)) / sum(batch.mask)`.
- `batch.image` is `f32[B, T, C]` and `batch.at` is `f32[B, T, 3]`. Only data
  with pictures has them: `tokens("file", B, T, image = C)`. `batch.image`
  holds the vector that a picture puts in the place of a token and 0 for the
  other tokens. `batch.at` holds three positions of each token: its time, its
  height and its width. For text all three are the position of the token. Each
  token of a picture has the same time, and its row and column in the picture
  added to it. `frugl new --chat --images` writes such a program and
  `frugl train` fills both from the
  [pictures in your conversations](teach-your-data.md#train-on-your-scanned-pages).
- `batch.grams` is `f32[B, T, P]`. Only data with n-gram embeddings has it:
  `tokens("file", B, T, grams = P, eos = TOKEN)`. It holds for each token the
  rows that the token and the two before it pick from a table in the file of
  `model M from "file"`. The table stays in that file and frugl reads the
  rows it needs. `eos` is the token that ends a text: no n-gram reaches
  across it.

With `tokens` and `lines` the loss must call `cross_entropy`. The trainer
takes the vocabulary size from its `classes` and every token in the data must be below it. The loss
may read the logits of every token or of only some, such as the last ones.
With a row of logits for every token of `batch.idx`, as `[B, T, V]`, as
`[T, B, V]` or on one axis, the model also writes text.

**`optimizer NAME(lr = 1e-4, ...);`** picks the optimizer. The arguments
are named and their values are compile-time numbers.

**`with ARGS for PARAMS`** after the arguments gives some params other
values, as a param group does in PyTorch. This line decays the weight
matrices and the embeddings, but not the biases and the LayerNorm weights,
as nanoGPT does:

```frugl
  optimizer AdamW(lr = 3e-3, wd = 0.1) with wd = 0 for ln*, *_b;
```

The group's arguments replace those of the call for its params and the
other arguments stay as the call gives them. A param name may contain
`*`, which matches any run of characters: `ln*` matches `ln1_w` and
`lnf_b`, and `*_b` matches every name that ends in `_b`. Names are those
the model declares, so `ln1_w` covers every layer of a stacked param. Pick
params by name, not by shape: a stacked LayerNorm weight `f32[L, C]` has
two axes. More groups can follow, as in
`with wd = 0 for ln*, *_b with lr = 1e-3 for wte`. A name that matches no
param is an error and so is a param in two groups. `frugl check` lists
the params of each group. A group that gives a runtime hyperparameter a
value reads it from its own runtime scalar, such as `lr.2` in the second
group.

**`with OPTIMIZER(ARGS) for PARAMS`** gives some params another optimizer,
as Muon above. It takes its own arguments. Every runtime hyperparameter
of such a group has its own runtime scalar, such as `lr.1` in the first
group. Its `step` reads the step number of the train block's optimizer.
Groups of both kinds can follow each other, as in `with Muon(lr = 0.02) for fc_w, proj_w with wd = 0 for *_b`.
`frugl check` names the optimizer of such a group:

```
  group 1 with Muon: qkv_w, attn_w, fc_w, proj_w
```

**`freeze PARAMS;`** keeps some params as they are, as `requires_grad =
False` does in PyTorch. It picks params by name as a group does:

```frugl
  freeze wte, ln*, *_b;
```

A frozen param gets no gradient, no update and no optimizer state, so the
step plans less memory. It is also stored in bf16, which halves its memory,
and each op still reads it as f32. Weights from a bf16 file keep their
values and f32 values are rounded to nearest even. `frugl train --backend
cuda` stores it in f16, which takes the same memory.
`store q4 for frozen;` stores them otherwise, also when `frugl sample`,
`frugl chat` and `frugl serve` run the program. `--weights` on these
commands and on `frugl train` and `frugl plan` overrides it. Gradients
still flow through it to the params that train. A frozen param cannot be
in a group, a name that matches no param is an error and at least one
param must train. `frugl check` lists the frozen params. Checkpoints and `frugl export` still hold
them. A group with `lr = 0` is not the same: its params keep their
gradients and optimizer state. [LoRA](lora.md#lora) freezes every param of
the model it loads.

**`store DTYPE for frozen;`** stores the frozen params in `bf16` (the
default), `f16`, `f32`, `q8`, `q4`, `k4` or `ternary`. f16 rounds every weight to nearest
even and holds magnitudes from 2^-24 to 65504. A CUDA training step
multiplies by f16 weights as they are stored. That is why `frugl train
--backend cuda` stores them in f16 when the program has no such clause. The C
backend reads f16 weights through a copy in f32. q8 and q4 quantize the weights of matmuls
and the token embedding in blocks of 32 values with a scale each, as
`frugl sample --weights` does, and keep the other frozen params in bf16.
Training LoRA on such a model is QLoRA. The forward pass and the backward
pass read the same quantized values, and the params that train stay f32.
ternary holds weights that are -1, 0 or 1 times a scale of each 128 values of a row, in 2.125
bits a weight and without rounding. It is for models that come that way, and frugl stops at a
weight that has other values. Rows whose length is not a multiple of 128 and the other frozen
params stay f32.
`frugl train --weights` and `frugl plan --weights` override the clause.
`store q4 for frozen except router_w, *_gate;` never quantizes the params that it
names, also with `--weights q8` or `q4`, and stores them in bf16 then, or in f32
after `store ternary`. With
f16 or f32 in the clause it stores them like the others and `frugl check`
warns. `*` matches any run of characters, as in `freeze`. With
`store q4 for frozen, q8 for wte, *_v;` the params after `q8 for` are in 8 bits and the
others in 4. The params after `, fp4 for up_w, down_w` are in 4 bits that hold the values of
weights released in MXFP4 exactly and round others, with any `DTYPE` for the others and also with `--weights`,
and they run with `--backend c`, `cuda` and `vulkan`. The params after `, f32 for norm_w` are not rounded at all, whatever the others are
stored in.

`store k4 for frozen;` keeps the 16 levels that each block of a weight in Q4_K, Q4_0 or Q4_1
has in a GGUF file, in 5 bits per value. It is q4 with one more number for each block of 32
values, the low value in bf16, that q4 does not have to hold. `x @ m.w.T` then computes
`x @ w.T + blocks(x) @ low.T`, where `blocks` adds up each 32 values of `x`.
`frugl new model.gguf --lora 16` writes the line that fits the file. Other weights get the 16
levels between the lowest and the highest value of each block.

**`store bf16 for params;`** trains params that are stored in bf16, which
takes half the memory of f32. Every op reads them as f32. Each param `p` gets a
state `p.rest` in f16 with what its last update rounded off, and the next
update reads the param and its rest together. So updates of two millionths of a
param still add up, or of 6e-8 for a param below 0.03, where bf16 alone needs
four thousandths. Checkpoints hold
the rest, so a run goes on exactly. Frozen params are stored in bf16 too. A
train block has one `store` clause: this one or `store DTYPE for frozen`.
`frugl new --weights bf16` writes this line.

**`clip_grad_norm MAX;`** clips the gradients by their global norm, as
`torch.nn.utils.clip_grad_norm_` does. The norm is the square root of the
sum of squares over the gradients of all params. If it is above `MAX`,
every gradient is multiplied by `MAX / (norm + 1e-6)` before `step` reads
it. `MAX` is a positive compile-time number. nanoGPT uses 1.0. The norm
needs every gradient at once, so the step keeps them all until the last
one is done. `clip_grad_norm 1.0 for critic_*;` clips only these params, by their own
norm, and can come more than once. The plan counts that memory. On CUDA they can
[wait in host memory](more-than-your-card-holds.md#optimizer-states-in-host-memory).

**`accumulate N;`** makes each optimizer step read `N` batches instead of
one. The step graph runs once for each batch and adds the gradients into a
sum for each param. On the last batch, `step` reads the gradient of all
`N * B` rows, so `N` batches of `B` rows train like one batch of `N * B`
rows, in the memory of a batch of `B`. With `clip_grad_norm`, the norm is
that of this gradient. The sums are f32 and take as many bytes as the
params. They count against the `budget` and a plan report lists them with
the optimizer state. Checkpoints do not hold them.

If the loss divides by the targets that count, every target weighs the same,
however many count in each batch, as with the Trainer of transformers and TRL.
Write the loss as for one batch and divide by the count in one of these ways:

- `sum(batch.mask)`
- `max(sum(batch.mask), 1.0)`, which also takes batches where no target counts
- `sum(batch.mask) + 1e-8`, or another constant from 0 to 1
- `mean(batch.mask)`, under a `mean` of the losses times the mask

The mask can also be one of 0 and 1 that the program makes, such as
`where(batch.tgt == 0, 0.0, 1.0)`. The division can follow the sum, as in
`sum(X * batch.mask) / sum(batch.mask)`, be inside it, as in
`sum(X * batch.mask / sum(batch.mask))`, or be a factor
`(1.0 / sum(batch.mask))`. The step adds up what is divided and the targets `D`
that count over all `N` batches and divides once. The loss may have constant
factors and more terms. A term that has no divisor, such as a penalty on the
params, is weighed by `D` too: the step reads its mean over the batches with the
weights `D`.

Any other loss is averaged: the step reads the mean of the `N` gradients. So it
is for a `mean` over a text, a constant divisor such as `(B * T)`, the count of
each row, as in `sum(batch.mask, 1)`, and terms that divide by the sums of
different masks. A loss that is divided by another number of the whole batch,
such as `sum(batch.adv)` or `sum(batch.mask) + 2.0`, is an error with
`accumulate`.

<sub>Changed after frugl 0.5.13, where each batch weighed the same. With
`accumulate`, a loss that divides by the count in one of these ways now gives
other losses and weights when the batches differ in how many targets count. GRPO
and training on conversations or `lines` do so, also in programs that
`frugl app` and `frugl new DATA` wrote with an `accumulate` line. A program with
`accumulate` and a divisor that is refused no longer builds until it divides by
one of those above. All other programs train as before. Old checkpoints
load.</sub>

**`steps N;`** is the number of optimizer steps. `frugl train --steps N`
overrides it. With `accumulate`, each step reads all its batches. The loss
printed for a step is that of all its rows, the step number `t` and `eval`
count optimizer steps, and each batch has its own dropout masks.

**`eval every N on SOURCE batches K;`** prints the mean loss of `K`
batches of one `SOURCE` after every `N`th step. The batches are spread evenly
over the source and are the same each time.

A good score should mean a good model. So before the first step `frugl train`
names the questions of `SOURCE` that are also in the training file:

```
grpo.frugl:141:3: warning: 3 of the 20 questions of val.jsonl are also in train.jsonl (lines 2, 7, 11 of val.jsonl), so `val` will look better than your model is
  = note: take them out of one of the two files, then `val` asks only what the model has not seen
```

It compares conversations and the prompts of a `reward`. Capitals and spaces do
not make a question another one.

**`budget 64 MiB;`** limits the memory of one training step: params,
optimizer state, activations and gradients. The size is a number, a
constant or an expression such as `2 * 8`, then a unit: `B`, `KB`, `MB`,
`GB`, `KiB`, `MiB` or `GiB`. The space before the unit is optional and
case does not matter, so `64MiB` and `64 mib` mean the same.
`budget none;` and no `budget` clause both mean no limit. If the step does
not fit, the compiler recomputes activations in the backward pass to make
it fit, and if no plan fits it rejects the program with a report.
`--budget SIZE` on the command line overrides the clause and it reads
sizes the same way, as in `--budget 64MiB` or `--budget "64 MiB"`. It also
takes a number of bytes without a unit, as in `--budget 594304`, so you can
paste a byte count from a plan report.

**`allow store DTYPE for CLASS, ...;`** lets the planner store some
buffers in lower precision when the budget needs it. This changes results
a little, so it is off unless the program allows it. The planner uses
`store bf16 for activations` (or `f16`) and `store int8 for optimizer`. It
accepts the classes `params` and `grads` too, but ignores them with a
note. [How the planner works](how-the-planner-works.md#lower-precision-activations) explains both formats.

**`reward "COMMAND";`** and **`sample group G, tokens N, temperature X;`**
set up GRPO training. For each prompt, it draws `G` replies of at most `N`
tokens at temperature `X`, and `COMMAND` scores them. The command starts
once, in the program's directory, and reads one JSON line for each group
of replies, `{"task": ..., "replies": [...]}`, and answers with one line,
`{"rewards": [...]}`, one finite number for each reply. Each clause needs
the other. The task is the prompt's JSON line as it is in the file, so the
line can carry what the command needs to score a reply, such as tests.

With a `reward` clause, `frugl train` reads prompts from `.jsonl` files, in the
format of `frugl sample --prompts`, and `G` must be the batch size `B`, at least 2.
Without an `agent` clause `X` must be above 0. A reply
stops early where it would not fit in `T` after its prompt, so the loss trains
on all of it. Each step draws a group of replies to each of `accumulate`
prompts, as many at once as the `budget` holds, and runs the loss on each group
with `batch.adv` set to each reply's advantage: how far its reward is above the
group's mean, in standard deviations. A group whose replies all get the same
reward adds nothing to the gradient of a loss that `batch.adv` multiplies, and
the log counts these groups. A loss of `batch.reward` learns from them too. The
optimizer takes its step also when every group ties, as in TRL, so AdamW still
moves the params by its momentum. An `eval` clause reports the mean reward of a
group of replies to each of its prompts. The command has 300 seconds to score a
group, and training stops with its error if it fails.
Before the first step a second copy of the command scores at most 16 replies that
[show a broken reward](reward.md#find-a-broken-reward-before-the-first-step).

**`agent "COMMAND";`** trains the model on the runs of a program that you
already have, next to a `reward` clause. For each prompt `frugl train` starts
`COMMAND` `G` times in the program's directory, with the prompt on stdin.
The command finds the address of the model in the environment variable
`OPENAI_BASE_URL`, asks it through OpenAI's chat API as often as it likes, with
tools or without, and prints its answer. `reward` gets the answers as the
`replies` and scores each whole run once.

```
  reward     "python3 reward.py";
  agent      "python3 agent.py";
  sample     group 8, tokens 96, temperature 1.0;
  accumulate 2;
```

The weights being trained answer the requests, in the memory of the training
step. `sample` sets the temperature, whatever the request asks for, and the most
tokens of a reply. The loss trains on the token ids that were read and written
and counts only those that the model wrote. `T` has to hold a request and its
reply, `G` can be any number of at least 2, `accumulate` is 2 or more and the
run needs `--tokenizer`. The model has to write several replies at once, which
those with recurrent layers such as Qwen3.5 cannot.

A run may take 600 seconds with the replies of the model. Then frugl stops it and
`reward` scores what it printed so far. The environment variable
`FRUGL_AGENT_SECONDS` sets another limit. A run ends when `COMMAND` exits. On Linux
and macOS frugl also stops the processes that it left behind.

For each step frugl prints how many runs failed and why one of them did: `COMMAND`
exited with an error, its time was up or frugl refused a request. `reward` scores
these runs too. A `response_format` or a `tool_choice` of a request does not bind the
model while it trains. Check its replies in the agent.

**`draft N;`** makes a model that writes up to `N` tokens a pass. Its loss
reads a second set of logits, `[B, T, V]` against `batch.idx`, in which the
row of each token guesses that token from the tokens before its block of
`N`. `T` is a multiple of `N` and at least `2 * N`. `frugl sample` and
`frugl train` then write text by blocks: each pass reads the guesses of the
last pass after the text, keeps them while the next-token logits agree and
guesses the rest of the block. So the text is the model's own, at
`--temperature 0` the text of greedy decoding while it fits in `T`, and
every guess that is kept saves a pass.
[examples/blocks](../examples/blocks/README.md) writes 1.68 letters a pass
on code that it never saw:

```frugl
// The two halves of the logits: the next tokens, then the guesses.
fn both[B, T, V](next: f32[B, T, V], guesses: f32[B, T, V], idx: i32[B, T], tgt: i32[B, T]) -> f32 {
  return mean(cross_entropy(next, tgt)) + mean(cross_entropy(guesses, idx));
}
```

```frugl
  draft     16;
```

A model must not see the token it has to guess. Otherwise the loss looks good
and the text is nonsense. `frugl check` and `frugl train` look for this before
the first step. They run a model that could do it once with random weights and
change a token. If a guess moves that must not you get a warning with the line
to change:

```
gpt.frugl:47:11: warning: your model can see the letters it has to guess, so the loss will look good and the text will be nonsense
 47 |   let p = softmax(q @ k.T * (1.0 / sqrt(HS)), -1);
    |           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  = note: write `softmax(causal_mask(...), -1)`, with the mask inside the softmax
```

It is not an error and training goes on. A model that is too large for this
run gets no warning.

They also warn of a loss that compares every guess with every answer, has a
softmax too many or skips a token.
This [needs the newest code](install.md#the-newest-code).

`frugl check` reads no files and does not fit the budget. Its last line says
so. A missing data file, a missing `steps` clause, a loss on tokens without
`cross_entropy` and a budget that is too small are reported by `frugl train`.

### Values that stay from step to step

A `state` line keeps a value from one step to the next and no optimizer trains it. `update`
gives it its next value. These lines need [the newest code](install.md#the-newest-code).

```frugl
  state     teacher = model;
  state     usual: f32[C] = zeros;
  let       x = model.wte[batch.idx];
  let       drift = mean((model.wte - teacher.wte) ** 2);
  loss      mean(cross_entropy(forward(model, batch.idx), batch.tgt, classes = V)) + 0.1 * drift;
  log       drift, grad_norm;
  update    teacher = 0.99 * teacher + 0.01 * model;
  update    usual = 0.9 * usual + 0.1 * mean(x, 0, 1);
```

**`state NAME = model;`** is a copy of the params of the model, as they are when the run starts. Every function that
takes the model takes the copy too, such as `forward(teacher, batch.idx)`, and no gradient flows into it.
`state NAME = model for PARAMS;` copies only these. The copies of frozen params take no memory.

**`state NAME: TYPE = INIT;`** is an `f32` tensor with a start value as in a [model](#models).

A run that starts from a checkpoint of `--save` goes on with the states and copies that it holds, and one that starts from a
safetensors file with its tensors of the same names. `frugl predict`, `frugl sample` and `frugl score` read them from the checkpoint too.

**`update NAME = EXPR;`** runs after the optimizer. In it `model` is the model after the step and every state has
its value from before the updates, so their order does not matter. For a copy, each copy and `model` stand for one param at a
time and the line runs for all of them. Both can read `batch`, `batch.step` and every `let`. An average that starts later is
`update teacher = where(batch.step > 100, 0.99 * teacher + 0.01 * model, model);`. With `accumulate` an update reads
no batch and no `let` with random numbers, as the step has several of them.

**`let NAME = EXPR;`** names a value for the lines of the block below it and `let a, b = f(x);` takes the results of a function. An
optimizer value may read a `let` that needs only `batch.step` and constants.

**`log NAME, NAME;`** prints the value of these `let`s after the loss of each step and `--log FILE` writes them. Each is one
float: take the `mean` of a tensor. `grad_norm` is the norm of all gradients before `clip_grad_norm`.

Checkpoints hold every state, so a run goes on exactly. `frugl export FILE.frugl --load run.ck --state teacher -o
teacher.safetensors` writes the model with the params of the copy.

### Several optimizers in one step

A `step` block is one update of some params. The blocks run in order and each reads the params that the one
before it left. This is the critic and the generator of a GAN:

```frugl
const B = 4;  const D = 8;

model Nets {
  param gen_w:    f32[D, D] = normal(0.1);
  param critic_w: f32[D]    = uniform(0.1);
}

fn make(m: Nets, z: f32[B, D]) -> f32[B, D] {
  return tanh(z @ m.gen_w);
}

fn score(m: Nets, x: f32[B, D]) -> f32[B] {
  return x @ m.critic_w;
}

train gan {
  model Nets;
  data  train = columns("train.safetensors");
  batch x: f32[B, D], z: f32[B, D];
  state average = model for gen_*;
  steps 1000;
  step critic {
    let       fake = score(model, make(model, batch.z));
    loss      mean(fake) - mean(score(model, batch.x));
    optimizer AdamW(lr = 4e-4) for critic_*;
    clip_grad_norm 1.0;
    log       grad_norm;
  }
  step generator every 5 {
    loss      -mean(score(model, make(model, batch.z)));
    optimizer AdamW(lr = 1e-4) for gen_*;
    update    average = 0.999 * average + 0.001 * model;
  }
}
```

- `loss`, `optimizer`, `clip_grad_norm`, `let`, `log` and `update` go into the blocks and all other lines stay
  outside. A `let` counts in its own block.
- `optimizer AdamW(lr = 4e-4) for critic_*` names the params that it trains. The others stay as they are in this block.
  `for` also works without `step` blocks, and `with wd = 0 for critic_b` can follow it.
- `every 5` runs the block in steps 5, 10 and 15, `every 5 from 1` in steps 1, 6 and 11, and `from 1000` in every step from
  1000 on. An optimizer counts the steps of its own block. `batch.step` is the step of the run.
- The `loss` of the log is that of the first block, which has to run in step 1. The loss of another block has the name of
  the block and its values are `critic.grad_norm`.
- A block can be only `update` lines.

All blocks run in the same memory, one after another. `frugl plan` names them and `--part generator` shows one.

## Data in columns

A model can train on any numbers: a table of features, a class or a grade for
each row, a weight for each example, two texts side by side or the logits of
another model. Write them to a safetensors file with one array for each column
and one row for each example. In Python with NumPy arrays:

```python
from safetensors.numpy import save_file
save_file({"x": x.copy(), "y": y.copy()}, "train.safetensors")
```

Keep the `.copy()`. Without it `save_file` writes wrong numbers for a part of a
table such as `t[:, :-1]` and for `t.T` and gives no error.

Then name the columns that the program reads and give each one a type:

```frugl
const B = 32;  const F = 8;

model Line {
  param w: f32[F, 1] = zeros;
  param b: f32       = zeros;
}

train line {
  model     Line;
  data      train = columns("train.safetensors"), val = columns("val.safetensors");
  batch     x: f32[B, F], y: f32[B];
  loss      mean((reshape(batch.x @ model.w, B) + model.b - batch.y) ** 2);
  optimizer AdamW(lr = 1e-2);
  steps     500;
  eval      every 100 on val batches 4;
}
```

`batch.x` is then the column `x` of the file for the `B` rows of a batch, here
`f32[32, 8]`, and `batch.y` the column `y` for the same rows. A batch has the
columns of the `batch` clause and no others. They go by name, so their order in
the file does not matter and the file may have more of them.

- The first size of every column is the batch and is the same for all. The
  other sizes are those of a row: `x: f32[B, F]` needs an array of
  `[rows, F]` and `y: f32[B]` one of `[rows]`.
- A column is `f32` or `i32`. An `f32` column reads every float and whole number
  type of NumPy, such as `float64`, and an `i32` column every whole number
  type, such as `int64`. An `f32` holds every whole number up to 16,777,216
  exactly. A larger one that it would round is an error. Use an `i32` column for
  those, such as the number of a customer.
- The loss is any float scalar. It needs no `cross_entropy`. What the model gives
  and the column to compare it with need the same shape: `f32[B]` minus
  `f32[B, 1]` is a table of every guess minus every value.
- Every source has the same columns. The first one trains: each of its rows is
  used once before any comes again, in a new order each time that follows from
  `--seed`. If `B` does not divide the number of rows, other rows of the same
  pass fill its last batch. `eval` spreads its batches evenly over the rows of its source. With
  `B` times the number of batches equal to the number of rows, each row counts
  once. A run that goes on with `--load` reads the files as they are then, so you
  can add rows in between. The first pass after that can leave some rows for the
  next one. The file that trains cannot be the file of another source.

`frugl train` checks every column before the first step, also the part that a
slice such as `batch.text[:, 0:T]` picks with. Numbers that the program computes
to pick with are checked in each step. An error names the file, the column and the
row, counted from 0, and says what to write:

```
$ frugl train digits.frugl
error: train.safetensors: row 42 of `label`, counted from 0, holds 10, but `cross_entropy` has 10 classes. Write a number from 0 to 9
```

`frugl predict` asks the trained model about new rows:

```
frugl predict line.frugl --load line.ck new.safetensors -o out.safetensors
```

`out.safetensors` gets one `f32` array, `predicted`, with a row for each row of
`new.safetensors` in the same order. The prediction is the value that the loss compares
with a column: the logits of a `cross_entropy` or what the loss subtracts from the
column. So the new file needs `x` and no `y`. A weight for each row, a `where`, a
quantile loss or the loss for several labels changes nothing about that. If the loss
reads parts of one array, such as a mean and a variance, you get the whole array.
Dropout is off and every row counts, also if `B` does not divide their number: the
first rows of the file fill the last batch. A model that mixes the rows of a batch, as a
batch norm does, gives answers that depend on the other rows in it.

[Your own columns](train-on-numbers.md#your-own-columns) in the guide has the columns and the
loss of ten common tasks.

## One style with `frugl fmt`

`frugl fmt FILE.frugl` writes a program in frugl's one style. It sets the
indentation and the spaces between words and lines up the columns of params,
constants and `train` clauses. It keeps your comments, your blank lines and
your line breaks inside a statement and the program compiles to the same graph.

```
$ frugl fmt model.frugl
model.frugl: formatted
$ frugl fmt --check model.frugl other.frugl
```

With `--check` it changes nothing, names the files that are not in this style
and exits with 1, which is the form for CI.

You steer a few things by how you write them:

- `*` and `/` with no space on either side stay so, so `2*C` and `2 * C`
  both stay and `3*C + 1` can show what belongs together. Every other
  operator gets one space on each side: `(k+1)*C` becomes `(k + 1)*C` and
  `x/ 2.0` becomes `x / 2.0`.
- Two or more spaces before the `=` of a `let` line up the `=` of the `let`
  lines around it.
- The space between the columns of a table is the smallest one that you left.
- A comment after code stays in its column. If the code grows into it, the
  comments that share the column move together.

## Shapes while you type

[Set up your editor](../editors/README.md) and it shows the errors of
`frugl check` as you type and the shape of every `let`:

```frugl
let q: f32[B, NH, T, HS] = qkv[:, :, 0:C].reshape(B, T, NH, HS).permute(0, 2, 1, 3);
```

Hover over an expression for its sizes and the memory it takes.

## What the planner sees

The compiler inlines every call and unrolls every loop, so the planner
gets one flat graph with static shapes. Each node keeps where it came
from: a scope path, a layer number and a source span. `frugl lower` prints
them:

```
$ frugl lower examples/tiny/tiny.frugl
...
%17 = sub(%6, %16) : f32[8,16,32] loc("fwd/forward/l0/layernorm", layer=0, span=0:1409..1415)
%18 = mul(%17, %17) : f32[8,16,32] loc("fwd/forward/l0/layernorm", layer=0, span=0:1434..1441)
...
```

**A layer is one iteration of an outermost `for` loop.** Iteration `l` of
`for l in 0..L` in `forward` is layer `l`. Everything that iteration
reaches belongs to that layer: nested loops and the bodies of the
functions it calls. Nodes outside any loop, such as the embedding lookup
and the final norm, have no layer. A second outermost loop, or one that
starts below 0, continues the numbering after the layers already used, so
two loops never share a layer.

Layers matter under a `budget`. The planner frees the activations of whole
layers and recomputes them in the backward pass, first the cheap ops of
layer 0, then of layers 0 and 1, and so on, then the ops that cost up to 16
and then 256 FLOPs for each byte they free, then with `--backend cuda` large
scores of attention in a quarter of the layers, in half of them and so on,
then every op of a layer except the values the next layer reads. If nothing
else fits, it recomputes a short stretch of a layer at a time. `frugl plan`
reports the choice in these terms, for example `recomputing cheap ops in layer
1 and outside the layers, every op in layer 0`.

So write the model as the examples do:

- Put the repeated blocks in one `for` loop over the layers, at the top
  level of the forward function. A model whose blocks are written out by
  hand has no layers and the planner treats it as one group, which it can
  only recompute whole or a short stretch at a time.
- Use one such loop for the blocks. A second loop gets its own layer
  numbers, but they no longer match its loop index.
- Stack per-layer weights as `f32[L, ...]` and read them as `m.w[l]`,
  passing `l` to a function as `l: int` if the block is a function. A
  param that is only read this way is split into one param for each layer,
  each with its own gradient and optimizer state, and no gradient of the
  full stacked shape is built.

## Not supported yet

Data and training:

- `tokens`, `lines` and `columns` are the only data sources and a program uses
  one of them. With `tokens` and `lines` the target is always the next token.
- Image files are training data only as pictures in conversations, with
  `image = C`. A small image can also be a line of text with a letter for each pixel, as
  in [examples/cnn](../examples/cnn/cnn.frugl).
- Conversations are not packed. Each takes one row, cut at `T` tokens and
  [padded](teach-your-data.md#fine-tuning-on-conversations).
- One model and one `train` block for each program. Two `step` blocks do not
  share the state of one optimizer. `accumulate`, `reward` and several GPUs need
  a program with one `step`, and a program with a copy or an average trains on one GPU and
  keeps the state of its optimizer in `f32`.
- `frugl score` counts right answers after the training, and
  `frugl score --choices` scores multiple-choice benchmarks such as ARC.
- A param starts from `zeros`, `ones`, one number, `normal(std)` or `uniform(a)`.

Language:

- No `while`, recursion or `+=`.
- Integer tensors take `+`, `-`, `*` and comparisons. `/` and `**` still
  need float tensors.
- `conv2d` has no dilation. Pooling has no dilation and no `ceil_mode`. There
  is no transposed convolution.
- `max` and `min` take one axis or all axes.
- A slice has no strides. An index takes one tensor.
- `@` needs rank 1 or more on both sides. A scalar must be reshaped first.
- No dynamic shapes. Batch size and context length are fixed at compile
  time.
