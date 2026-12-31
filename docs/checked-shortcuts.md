# One shortcut of a compiler and the check that keeps your numbers

**frugl joins two loops of your formula and a machine checks that the answer keeps every bit.** This
page shows that shortcut, its rule and the check. The formula is `exp(x * y)`: multiply two tables
of numbers, then take the exponential. Save it as `exp.fgir`:

```
input x: f32[2,3]
input y: f32[2,3]

%x = input(x) : f32[2,3]
%y = input(y) : f32[2,3]
%v = mul(%x, %y) : f32[2,3]
%z = exp(%v) : f32[2,3]

output z = %z
```

```
frugl plan exp.fgir | grep kernels
```

```
1 kernels, 3 buffers
```

A kernel is a piece of work with its own loops. A buffer is a place in memory. Two steps became one
kernel, with buffers for `x`, `y` and `z` alone.

## Word for word

A compiler turns a formula into loops. Taken word for word, this one stores each product `v` and
reads it back for the exponential. You get that if you ask for `v` too:

```
{ cat exp.fgir; echo 'output v = %v'; } > both.fgir
frugl plan both.fgir | grep kernels
```

```
2 kernels, 4 buffers
```

```
frugl build both.fgir -o word-for-word
grep -A19 'void k0_loops' word-for-word/both.c
```

```c
FRUGL_KERNEL void k0_loops(uint8_t *g0, const float *restrict b1, float *restrict b2)
{
    const float *b0 = (const float *)g0;
    float *b3 = (float *)g0;
    for (ptrdiff_t i0 = 0; i0 < 2; i0++) {
        for (ptrdiff_t i1 = 0; i1 < 3; i1++) {
            {
                float r0 = b0[i0 * 3 + i1];
                float r1 = b1[i0 * 3 + i1];
                float r2 = r0 * r1;
                b2[i0 * 3 + i1] = r2;
            }
            {
                float r3 = b2[i0 * 3 + i1];
                float r4 = frugl_expf(r3);
                b3[i0 * 3 + i1] = r4;
            }
        }
    }
}
```

`b2` holds `v`. The first inner block writes each product there and the second reads it again. frugl
put both kernels under one pair of `for` and gave `z` the memory of `x`, which nothing reads later.

## Joined

```
frugl build exp.fgir -o one-loop
grep -A11 'void k0_loops' one-loop/exp.c
```

```c
FRUGL_KERNEL void k0_loops(const float *restrict b0, const float *restrict b1, float *restrict b2)
{
    for (ptrdiff_t i0 = 0; i0 < 2; i0++) {
        for (ptrdiff_t i1 = 0; i1 < 3; i1++) {
            float r0 = b0[i0 * 3 + i1];
            float r1 = b1[i0 * 3 + i1];
            float r2 = r0 * r1;
            float r3 = frugl_expf(r2);
            b2[i0 * 3 + i1] = r3;
        }
    }
}
```

The product stays in `r2` and never goes to memory. LLVM calls this loop fusion. In Julia the dots in
`exp.(x .* y)` ask for it.

## The rule

Get the rules with `git clone --depth 1 https://github.com/ambujone/frugl && cd frugl` and read this one:

```
grep -A1 '^fuse-elementwise' proofs/rules.txt
```

```
fuse-elementwise bits shapes
  if: only the kernel that computes it reads the value, which is no output, no update and not stored narrower
```

`bits` is the promise: the same bits. `shapes` is the kind of check, which goes through many shapes.
The `if` is the side condition. In `both.fgir` the value `v` is an output, so frugl stored it.

## The check

Trying numbers shows only the numbers that you tried. So the check puts in symbols: `x[0]` is the
first element of `x`, whatever it is. frugl has an interpreter, which does one op after the other.
It runs on the symbols and so do the kernels. Each leaves a formula for every element of the result:

```
Unary(Exp)(Binary(Mul)(x[0], y[0]))
```

Equal formulas mean the same ops on the same values in the same order. That gives the same f32 bits
for every input at that shape. Only the payload of a NaN, the spare bits in "not a number", may differ.

Try it in the same folder:

```
cargo test -p frugl-rewrites fuse_elementwise -- --nocapture
```

```
fuse-elementwise: 40632 programs, it acts in 6262, 55 of 55 mistakes refused
```

These programs have every shape with up to 3 axes of 1 to 3 and random larger ones, for a
processor, two kinds of GPU and a microcontroller. In 6262 of them frugl joined loops. All
formulas were equal.

## A planted mistake

A check that never says no shows nothing. So the test also turns the `*` of a kernel into a `+`
and the check has to refuse it. For our program it says:

```
o0[0] has
  Binary(Add)(x[0], y[0])
and not
  Binary(Mul)(x[0], y[0])
```

It names the first element that is wrong and the place where the two formulas part.

This check compares the kernels, before frugl writes them as C or CUDA. It covers the shapes above
and no larger ones. 129 of the 146 shortcuts on frugl's list have a check of this or another kind
and 17 have tests on examples. [The list](../proofs/README.md) says what each check covers. [What
frugl checks, tests and trusts](trust.md) has the rest.
