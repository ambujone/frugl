# Train on your laptop, finish on a server

**Start training on one computer, stop, go on on another kind of computer and get the model of a run that
never stopped: 0 of 1,382,400 trained numbers differ.** Linux, Windows, x86 and ARM write the same file. Try it on
any of them:

```
frugl train examples/tiny/tiny.frugl --steps 50 --portable-gemm --save my.ck
```

This trains a small GPT for 50 steps. The SHA-256 of `my.ck` is

```
1b94e66271319e8d2179bb95e26a8535c8c4acbe350bd6502e907d486eaa5172
```

`sha256sum my.ck` shows yours on Linux, `shasum -a 256 my.ck` on a Mac and `certutil -hashfile my.ck SHA256` on
Windows.

<a id="move-your-own-run"></a>
## Move a training run to another computer

1. Train on the first computer. Ctrl-C stops the run whenever you like and saves it:

   ```
   frugl train my.frugl --steps 1000 --portable-gemm --save my.ck
   ```

2. Copy the folder with your program, your data and `my.ck` to the other computer, with the same version of
   frugl.
3. Go on there. `frugl status my.ck` tells you which step the run is at, so you know how many are left:

   ```
   frugl train my.frugl --steps 400 --portable-gemm --load my.ck --save my.ck
   ```

Give both parts the same options. The number of threads can differ and so can the compiler: a computer
without one uses frugl's own kernels, which give the same bits. This is for training on the processor.

It works for a LoRA too, with the model's own file in the folder. `my.ck` then holds only what you trained.

<a id="why-it-works"></a>
## Why the model is the same to the bit

```
 laptop   step 1 -----> 30   stop, copy my.ck
 server                                         31 -----> 50   model A
 one run  step 1 -----------------------------------> 50       model A, the same to the bit
```

A processor rounds every sum and product as the IEEE 754 standard says, so those are the same everywhere.
What differs is the order of the sums and functions such as `exp`, `log` and `sin`, where each system has its
own last bit. With `--portable-gemm` frugl adds in one fixed order on every computer, for any number of
threads. It has its own `exp`, `log`, `sin`, `cos`, `tanh` and `pow`, made of nothing but sums, products and
quotients.

<sub>Test: [same_bits.rs](../crates/frugl-cli/tests/same_bits.rs) trains the program above and a small LoRA for
50 steps, in one go and with a stop after step 30, and compares the SHA-256 with one stored value. Our CI runs
it on Linux, Windows and macOS. The number at the top is from 50 steps of a LoRA of SmolLM2-135M on Linux on
x86-64, on Linux for ARM in QEMU and with the Windows program in Wine, and from 30 steps on Linux with 20 more in
Wine.</sub>
