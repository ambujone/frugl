# Train a GPT on the Coral NPU, in its simulator

**You train a tiny GPT on Google's [Coral NPU](https://github.com/google-coral/coralnpu) for 100 steps in its public
simulator and every loss is within 4e-6 of the interpreter's.** A coding agent wrote this backend in 22 minutes with
the pages of the chip, its simulator, the test kit and the frugl repo. It passes all 3,147 kernels of the kit. You
need Rust, [Bazel](https://bazel.build) 8.6.0, clang and Java. On Ubuntu 24.04 the last two are
`sudo apt install clang default-jre-headless`. Build the simulator and train, from the folder that
`git clone --depth 1 https://github.com/ambujone/frugl && cd frugl` makes:

```sh
git clone https://github.com/google-coral/coralnpu-mpact
git -C coralnpu-mpact checkout 6e9e3041e97d3d9279549b89e4112027782d4f51
cp examples/new-chip/coral-npu/runner.cc coralnpu-mpact/sim/
cat examples/new-chip/coral-npu/BUILD.runner >> coralnpu-mpact/sim/BUILD
(cd coralnpu-mpact && bazel build -c opt //sim:runner)
cargo build --release --manifest-path examples/new-chip/coral-npu/Cargo.toml
cargo run --release -p frugl-kit -- examples/new-chip/coral-npu/target/release/backend \
  coralnpu-mpact/bazel-bin/sim/runner --steps 100
```

The code runs on the variant RvvCoreMini with 1 MB of ITCM and 1 MB of DTCM. `runner.cc` puts the code at address 0 and
the memory of the step at 0x20000000, the external memory of 4 MB.
With `--all` in place of `--steps 100` you run every kernel.
[Add a backend](../../../docs/add-a-backend.md) shows how to do the same for your chip.
