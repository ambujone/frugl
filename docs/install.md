# Install frugl

You get frugl on Linux, on a Mac or on Windows, also without internet.

## Install

On Linux, on Windows and on a Mac with Apple silicon Python brings frugl:

```
pip install frugl
```

If Ubuntu says `externally-managed-environment`, make a place for it first with
`python3 -m venv ~/.frugl-py && . ~/.frugl-py/bin/activate`. Write the second half of that
line again in each new terminal.

Many pages use the example programs. This gets them into the folder you are in, on any computer:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
tar -xzf frugl-linux-x86_64.tar.gz --strip-components=1 frugl-linux-x86_64/examples
```

frugl trains, answers and opens its page on the CPU with nothing else
installed. It uses the matrix library of macOS or, if it is there, OpenBLAS on
Linux. With a C compiler frugl compiles each step for your computer, which trains
faster:
`xcode-select --install` on macOS or
`sudo apt update && sudo apt install build-essential libopenblas-dev` on
Ubuntu and Debian. The GPUs need the compiler.

With Homebrew on an Apple silicon Mac or on Linux x86_64 or arm64:

```
brew install ambujone/tap/frugl
cp -R "$(brew --prefix)/share/frugl/examples" .
```

The last line copies the examples to the folder you are in.

Without Homebrew on macOS with Apple silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
export PATH="$PWD:$PATH"
```

If you download it in your browser instead, macOS says it cannot verify frugl
because Apple has not checked (notarized) it yet. Run
`xattr -d com.apple.quarantine frugl` in the unpacked folder and try again.

Or on Linux x86_64 with glibc 2.34 or newer (Ubuntu 22.04, Debian 12 or later):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

On Linux arm64, such as AWS Graviton, NVIDIA DGX Spark or a Jetson with Ubuntu
22.04, write `frugl-linux-arm64` in place of `frugl-linux-x86_64` in these lines.
`uname -m` prints `aarch64` there. Every test of frugl runs on a 64-bit ARM server
without an NVIDIA card. The CUDA steps compile with `nvcc` for arm64 but we have
not run them on an NVIDIA card in an ARM computer yet.

### Windows

frugl runs on 64-bit Windows with an Intel or AMD processor. It uses the CPU
only. Training on an NVIDIA card needs [WSL 2](#windows-with-wsl-2).

A C compiler makes training faster. To install it open PowerShell and run:

```
winget install MartinStorsjo.LLVM-MinGW.UCRT
```

It takes about 720 MB on the disk. Then close PowerShell and open it again so
that Windows finds the compiler. Download frugl and start its page:

```
curl.exe -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-windows-x86_64.zip
tar -xf frugl-windows-x86_64.zip
cd frugl-windows-x86_64
$env:Path = "$PWD;$env:Path"
frugl app
```

The `$env:Path` line lasts until you close the window. To check the download,
compare the output of `Get-FileHash frugl-windows-x86_64.zip` with the line in
[SHA256SUMS](https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS).

To build frugl [from source](#from-source) on Windows, Rust also needs
Microsoft's C++ Build Tools. Its installer offers them.

The frugl commands in this guide are the same on Windows. They are written for
the shells of macOS and Linux, so the easiest way is to run them in Git Bash,
which comes with [Git for Windows](https://gitforwindows.org). In PowerShell
write a command that has `\` at the end of a line as one line. Python is often
called `python` on Windows and not `python3`, also in the `reward` line of a
program.

We tested this on Windows Server 2025 (build 26100). The tiny example trained,
saved, loaded and sampled. A LoRA fine-tune of SmolLM2-135M-Instruct ran 3 steps
and answered in `frugl chat`. `frugl serve` answered two requests. `frugl app`
trained the same model for 3 steps from the zip and kept what it had learned when
we stopped it. The losses of these runs were the same as on Linux in every digit
that frugl prints.

### Windows with WSL 2

WSL 2 is the Linux that Microsoft makes for Windows. The Linux download of frugl
runs in it. WSL 2 needs Windows 11 or Windows 10 version 2004 or newer. Open
PowerShell as administrator and run:

```
wsl --install -d Ubuntu-24.04
```

Restart the computer if it asks for that. Then open Ubuntu from the Start menu
and run these lines in its window. They are the [Linux steps](#install) for an
Intel or AMD processor. Keep your files in the Linux home folder.

```
sudo apt update && sudo apt install build-essential libopenblas-dev
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

WSL gives Linux half of the computer's memory, so `frugl fit` plans for that
half. To change it, see `memory` in
[Microsoft's page on .wslconfig](https://learn.microsoft.com/en-us/windows/wsl/wsl-config).

We tested these Linux steps with frugl 0.5.7 on Windows Server 2025 (build
26100) in Ubuntu 24.04. The tiny example trained, saved and sampled. A LoRA
fine-tune of SmolLM2-135M-Instruct ran 3 steps and answered in `frugl chat`.
`frugl serve` answered two requests.

With an NVIDIA card these lines in the Ubuntu window come next. Then add
`--backend cuda` to `frugl train`, `frugl chat` and `frugl serve`:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

NVIDIA says that CUDA works in WSL 2 with GeForce and RTX cards. Install the
NVIDIA driver in Windows only, as
[its guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) shows. The lines above
install the rest in Ubuntu. [CUDA](use-your-graphics-card.md#cuda) has the details. We
have not tested frugl on an NVIDIA card in WSL yet.

### From source

Install Rust 1.88 or newer from
[rustup.rs](https://rustup.rs) and run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

To try a change without installing it, run `cargo build --release` and
`export PATH="$PWD/target/release:$PATH"`. `cargo test --release` runs the
tests. To install only the `frugl` binary, without the examples, run
`cargo install --git https://github.com/ambujone/frugl frugl-cli`.

Older versions are on the
[releases page](https://github.com/ambujone/frugl/releases).

### Without internet

[Train and use your own AI on a computer without internet](air-gapped.md) has every step to
paste. These are the details.

- **The model.** `frugl download MODEL` prints the folder of the model. Copy all its
  files to `~/.cache/frugl/hf/MODEL` on the other computer. Then every command finds
  the model by its id and `frugl app` can train it. If you use Hugging Face's Python
  library the folder can be in its cache, where the files are links, so copy with
  `cp -RL`. A copy at any other place works too if you give its path instead of the id,
  as in `frugl new tickets.csv --job labels --model ./model -o tickets`.
- **The C compiler.** On Ubuntu the packages are `build-essential` and
  `libopenblas-dev`. Get them and all that they need on a computer with the same Ubuntu
  version and the same kind of processor:

  ```
  mkdir -p debs/partial
  sudo apt-get install --download-only -o Dir::State::status=/dev/null -o Dir::Cache::archives="$PWD/debs" build-essential libopenblas-dev
  ```

  Copy the folder `debs` and run `sudo dpkg -iGE debs/*.deb` on the other computer. It
  keeps the packages that are there in the same or a newer version. If it ends with
  errors run it once more, as some packages need others first.

If frugl does not find a model by its id, the error names what is missing and the
folder to copy it to. [Check frugl before you bring it in](air-gapped.md#does-it-call-home)
says when frugl goes online and how to turn that off.
