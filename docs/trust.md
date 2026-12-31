# What frugl checks, tests and trusts

129 of the 146 rewrites that frugl lists are checked by machine. For 82 a solver
proves a model of the rewrite, most of them written by hand. For 37 the compiler
runs on unknown numbers, up to a size, and 10 are tried on every input. 66 of the
129 are checked in real numbers, where rounding is nothing. The other 17 have
tests on examples. [proofs](../proofs/README.md) lists them all and [one
shortcut](checked-shortcuts.md) shows how a check works.
frugl is pre-alpha with one author. This page says what you can rely on:

- **Checked** means that frugl stops with an error when the check fails.
- **Tested** means that it worked in the cases we tried.
- **Trusted** means that frugl takes it as it is.

## Checked on every run

- **Shapes and types.** All shapes are fixed when a program is compiled. A
  wrong shape or type is an error with its line and column before anything
  runs. frugl cannot tell whether your model or loss makes sense.
- **What frugl made of your program.** Before the first step `frugl train`
  makes a small copy of your program, with the same structure and smaller sizes,
  and compares:
  - the gradient of each param with differences of the loss, in 64 bits,
  - the sums over batches, the clipping and each update with your optimizer run
    on single numbers,
  - the planned step, with what it recomputes, stores in fewer bits or cuts in
    pieces, with the step before the plan,
  - its C code, compiled at `-O0` with frugl's own matrix multiply, with the
    interpreter, bit for bit. Without a C compiler frugl's own kernels take the
    place of the C code.

  Try it with `frugl train examples/tiny/tiny.frugl`. The line `checked on a
  small copy of the program` says how many of the gradients were compared and
  what ran. A difference stops the run, names the param and says how to go on.
  If frugl cannot check a program within a few seconds a note says why and the
  run starts. `--no-check` trains without the check.

  The next start of the same job begins to train without a second check. frugl
  keeps a record that the check passed beside the compiled steps, and the line
  then says `by an earlier run`. The check runs again after any change of the
  program, its plan, the C or CUDA code, frugl, the compiler and its flags, the
  processor, the number of threads, the NVIDIA driver or the GPU. A check that
  failed leaves no record.

  The check does not run the Metal and CUDA kernels, the matrix library, what
  two GPUs send each other or anything that only a large size does. With
  `--backend vulkan` it also runs the kernels on your graphics card. It takes
  the program as the front end read it, so it cannot see a mistake there. For
  CUDA it compares no compiled code.
- **The memory plan.** A separate check goes over every plan that reuses
  memory. Two values that are needed at the same time may not share memory. The
  check reads the plan and not the generated code.
- **The budget.** frugl refuses a step whose plan is over the budget. The whole
  process takes more than the plan. On an M4 Mac a 3.2M-param GPT planned 143
  MiB and the process peaked at 159 MiB. No budget counts what CUDA keeps for
  itself. `frugl plan --backend cuda` adds 512 MiB for that in its last line.
- **Precision.** The planner stores activations in 16 bits or optimizer state
  in 8 bits when the program has an `allow` line for it. Two things are rounded
  without one. Frozen weights are kept in 16 bits by default. On CUDA the
  training matmuls that read them also round their inputs to 16 bits.
  `--weights f32` turns both off.
- **Token numbers.** The generated code checks each token number while it runs.
  One outside the table stops the run with an error.
- **Models that see the answer.** Before training frugl checks that no guess
  can read the token it has to guess or a later one, as attention without a
  causal mask does. If one can you get a warning. A model that it can neither
  prove right nor run in a few seconds gets none.
- **Files from others.** The sizes in a safetensors file must match the file
  and its tensors may not overlap. A kind of tokenizer that frugl does not
  support is refused. The PNG and JPEG reader has no unsafe code and checks the
  size of a picture first.

## Tested

- **Gradients.** The backward rules are compared with central differences in
  64 bits on small random inputs. So are toy Llama-style models. Rounding to 16
  bits cannot be checked this way.
- **The C code.** An interpreter written in Rust is the reference. With
  frugl's own matrix multiply a small GPT trains for 50 steps to the same bits
  in both. The kernels that run without a C compiler give these bits too. Some
  tests of single ops ask for the same bits and others allow a relative
  difference of 1e-5. Accelerate and OpenBLAS add in another order, so their
  results are close but not the same.
- **Every computer.** A small GPT and a small LoRA train for 50 steps, in one go
  and with a stop after step 30. CI compares the SHA-256 of the files with one
  stored value on Linux, Windows and macOS. [Try it on
  yours](train-here-finish-there.md).
- **What each kernel touches.** On Linux a test runs the C of 60 random programs
  and of every graph in `crates/frugl-codegen-c/tests/graphs` and watches each
  load and store in the planned memory. A kernel that touches a byte there that
  belongs to none of its elements stops the test. A kernel that mixes up its own
  elements does not: comparing the results is the test for that. The C is built
  at `-O0` with frugl's own matrix multiply and runs on one thread.
- **Memory reuse.** Test models give the same bits with and without reusing
  memory and with and without recomputing values.
- **Metal.** Over 50 steps the losses of a small GPT stay within 0.01% of the
  interpreter's. Those of the 3.2M-param GPT stay within 1% of the C code's.
- **CUDA.** Our CI has no NVIDIA GPU. It compiles the CUDA code as C and runs
  it on the CPU. The same tests on a real GPU are started by hand.
- **The browser.** The trainer of the web page gives the same losses as
  `frugl train` in the interpreter when both run as native code. A model that
  `frugl build --target web` makes trains 5 steps in WebAssembly in Node and has
  the losses and the bits of the native C step. CI builds the WebAssembly file of
  the web page and checks the memory plans of the published one against stored
  answers.
- **A microcontroller.** The C of `frugl build --target c` gives the bits of the
  interpreter for 100 inputs of each test model, on this computer and on a
  Cortex-M33 in QEMU where it is installed. The three models in
  `examples/chip` also do on the ESP32-S3 of Espressif's QEMU.
- **Real models.** CI compares small made-up models with stored answers from
  Hugging Face transformers. It also fine-tunes a small Qwen3, Llama, Qwen2,
  Gemma 3 and Qwen3 mixture of experts for 300 steps. With LoRA the losses stay
  within 1e-5 of those of PEFT and the weights within 2e-5. With every weight
  training the limits against transformers are the same, but for 1e-4 for the
  weights of Qwen2 and Gemma 3 and 5e-4 for the losses of Gemma 3, which start
  at 16. 20 steps that accumulate two batches of conversations with replies of
  different lengths stay within 1e-5 and 2e-5 too. 50 GRPO steps on one and on
  two groups of replies end within 1e-4 of the weights of TRL. The [comparisons
  with real weights](use-a-model-from-hugging-face.md#models-checked-against-transformers) need large
  files, so they are run by hand.
- **Damaged files.** The picture reader gets test pictures cut at every length
  and 500 damaged copies of each. Weights and tokenizers get a list of bad
  files and no random damage, so a broken one may still crash frugl.

## Trusted

- **Tools and drivers.** Your C compiler, `nvcc`, NVRTC or Apple's Metal compiler
  builds each step and frugl runs it in its own process. frugl also trusts the
  GPU driver, the C library and the matrix libraries: Accelerate, OpenBLAS and
  cuBLAS.
- **The generated code.** Apart from token numbers it has no bounds checks. Our
  tests do not run it under a memory checker such as AddressSanitizer.
- **Unsafe Rust.** Four of the 14 crates use it: `frugl-cli`, `frugl-kernels`,
  `frugl-train` and `frugl-web`. The Rust compiler cannot check those parts.
- **The program you run.** A `.frugl` file can have a `reward` and an `agent`
  line and `frugl train` runs them as commands on your computer. Read a file from
  a stranger before you train with it. The `agent` command gets your environment
  and runs with your rights.
- **Downloads.** The large files of a model that frugl downloads must match the
  SHA-256 that Hugging Face lists. For small files frugl checks the size.
  Neither says that a model is good or honest.
- **The cache.** Compiled steps are kept in `~/.cache/frugl` and loaded again
  without a check of their contents. The kernels of CUDA steps are kept there
  too, with a checksum that finds damaged files. So are the rounded weights of
  large models, where frugl finds a file that is cut short but not a changed
  byte. On Linux and macOS only you can open that folder if frugl created it
  after 0.5.9. An older one keeps its permissions.
- **Your chats on the disk.** This [needs the newest code](install.md#the-newest-code):
  `frugl serve` keeps long chats in `~/.cache/frugl/chats` to go on with them after a restart. They are not
  encrypted. On Linux and macOS only your user can read the files. A checksum finds a
  damaged one, not one that somebody with your rights wrote on purpose.
  `frugl serve --disk none` writes none and leaves those that are there.

Wrong numbers and a plan that uses more memory than it says are bugs. Please
[report them](https://github.com/ambujone/frugl/issues).

Do you build a compiler too? [Loss Zero, Wrong
Model](https://www.alphaxiv.org/abs/2612.loss-zero-wrong-model) gives you five steps to find the bugs that
your tests miss, with [77 bugs to try them on](https://github.com/ambujone/compiler-bug-checks).
