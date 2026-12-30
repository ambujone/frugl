# Install frugl

<a id="install"></a>
One line installs frugl on Linux, on Windows and on a Mac with Apple silicon. It needs Python:

```
pip install frugl
```

`frugl --version` then prints the version that you have. That is all you need to train and to chat on the
processor.

Does your computer say `externally-managed-environment`? Then `pip` may not install for the whole computer. Make a
folder for frugl and install it there:

```
python3 -m venv ~/.frugl-py && . ~/.frugl-py/bin/activate
pip install frugl
```

Run `. ~/.frugl-py/bin/activate` again in each new terminal. If the first line fails on Ubuntu, run
`sudo apt install python3-venv` before it.

## Get the examples

Many pages use programs from the folder `examples`. These lines put it into the folder that you are in. The
examples are the same for every kind of computer:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
tar -xzf frugl-linux-x86_64.tar.gz --strip-components=1 frugl-linux-x86_64/examples
```

Stay in this folder when a page starts a command with `frugl train examples/`.

## Train faster with a C compiler

With a C compiler frugl turns each training step into code for your processor. It also uses OpenBLAS, a library
that multiplies matrices fast. macOS already has such a library. A graphics card needs the compiler too.

| Your computer | Run this once |
|---|---|
| Mac | `xcode-select --install` |
| Ubuntu or Debian | `sudo apt update && sudo apt install build-essential libopenblas-dev` |
| Windows | the `winget` line [below](#windows) |

Do you have an NVIDIA card? Then set up [CUDA](use-your-graphics-card.md#cuda), the software that computes on it.

## With Homebrew

This works on a Mac with Apple silicon and on Linux. The second line copies the examples to the folder that you are
in:

```
brew install ambujone/tap/frugl
cp -R "$(brew --prefix)/share/frugl/examples" .
```

## Without Python and Homebrew

Download frugl, check the file and unpack it. You are then in a folder with frugl and the examples. On Linux with
an Intel or AMD processor:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
```

The `export` line works until you close the terminal. You need Ubuntu 22.04, Debian 12 or newer. On another Linux
`ldd --version` has to print 2.34 or more. If `uname -m` prints `aarch64`, write `frugl-linux-arm64` in place of
`frugl-linux-x86_64`. That file is for AWS Graviton, NVIDIA DGX Spark and a Jetson with Ubuntu 22.04. The tests of
frugl run on an ARM server without an NVIDIA card. The code for the card compiles there and has not run on a card
yet.

On a Mac with Apple silicon:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-macos-arm64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
shasum -a 256 -c --ignore-missing SHA256SUMS
tar -xzf frugl-macos-arm64.tar.gz && cd frugl-macos-arm64
export PATH="$PWD:$PATH"
```

If you download it in your browser, macOS says that it cannot verify frugl, because Apple has not checked it yet.
Run `xattr -d com.apple.quarantine frugl` in the unpacked folder and try again.

## Windows

frugl runs on 64-bit Windows with an Intel or AMD processor. It trains on the processor there. For an NVIDIA card
take [WSL 2](#windows-with-wsl-2). `pip install frugl` works in PowerShell. No Python? Run this. The last line
opens the page of frugl in your browser:

```
curl.exe -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-windows-x86_64.zip
tar -xf frugl-windows-x86_64.zip
cd frugl-windows-x86_64
$env:Path = "$PWD;$env:Path"
frugl app
```

The `$env:Path` line lasts until you close the window. To check the download run
`Get-FileHash frugl-windows-x86_64.zip`. Its output has to match the line in
[SHA256SUMS](https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS).

A C compiler makes training faster. It takes about 720 MB on the disk. Open a new window after this line:

```
winget install MartinStorsjo.LLVM-MinGW.UCRT
```

The commands in these pages are written for macOS and Linux. The easiest way is to run them in Git Bash, which
comes with [Git for Windows](https://gitforwindows.org). In PowerShell write `curl.exe` in place of `curl`. If a
line ends with `\`, delete the `\` and join it with the next line. Write `python` in place of `python3`, also in
the `reward` line of a program.

Tested on Windows Server 2025: training, saving, chatting, `frugl serve` and `frugl app`. In that test the losses
matched Linux in every digit that frugl prints.

## Windows with WSL 2

WSL 2 is the Linux that Microsoft makes for Windows. It needs Windows 11 or Windows 10 version 2004 or newer. Open
PowerShell as administrator and run:

```
wsl --install -d Ubuntu-24.04
```

Restart the computer if it asks for that. Then open Ubuntu from the Start menu and install frugl there [as on
Linux](#install), with the compiler. Keep your files in the Linux home folder.

WSL gives Linux half of the memory of your computer and frugl sees only that half. [Microsoft's page on
.wslconfig](https://learn.microsoft.com/en-us/windows/wsl/wsl-config) shows how to change it under `memory`.

For an NVIDIA card install the driver in Windows only, as [NVIDIA's
guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) shows. Then run this in Ubuntu:

```
sudo apt install build-essential python3-venv
python3 -m venv ~/.frugl-cuda
~/.frugl-cuda/bin/python3 -m pip install nvidia-cublas-cu12
```

Now add `--backend cuda` to `frugl train`, `frugl chat` and `frugl serve`. NVIDIA says that CUDA works in WSL 2
with GeForce and RTX cards. frugl was tested in WSL on the processor and not on a card yet.
[CUDA](use-your-graphics-card.md#cuda) shows how to train and chat on the card.

## From source

Install Rust 1.88 or newer from [rustup.rs](https://rustup.rs) and run:

```
git clone https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli
```

Without the examples one line is enough: `cargo install --git https://github.com/ambujone/frugl frugl-cli`. Rust on
Windows also needs Microsoft's C++ Build Tools. The installer of Rust offers them.

Did you change the code? Run `cargo build --release` and `export PATH="$PWD/target/release:$PATH"`.
`cargo test --release` runs the tests. Older versions are on the [releases
page](https://github.com/ambujone/frugl/releases).

## Without internet

[Train and use your own AI on a computer without internet](air-gapped.md) has every step to paste. These are the
details.

- **The model.** `frugl download MODEL` prints the folder of the model. Copy all its files to
  `~/.cache/frugl/hf/MODEL` on the other computer. Then every command finds the model by its id and `frugl app` can
  train it. The folder can be in the cache of Hugging Face's Python library. The files there are links and `cp -RL`
  copies what they lead to. A copy at any other place works too if you give its path instead of the id, as in
  `frugl new tickets.csv --job labels --model ./model -o tickets`.
- **The C compiler.** On Ubuntu the packages are `build-essential` and `libopenblas-dev`. Use a computer with the
  same Ubuntu version and kind of processor to download them with all that they need:

  ```
  mkdir -p debs/partial
  sudo apt-get install --download-only -o Dir::State::status=/dev/null -o Dir::Cache::archives="$PWD/debs" build-essential libopenblas-dev
  ```

  Copy the folder `debs` and run `sudo dpkg -iGE debs/*.deb` on the other computer. It skips packages that the
  computer has in the same or a newer version. If it ends with errors run it once more, as some packages need others
  first.

If frugl does not find a model by its id, the error names what is missing and the folder to copy it to. [Check
frugl before you bring it in](air-gapped.md#does-it-call-home) says when frugl goes online and how to turn that
off.
