# Train and use your own AI on a computer without internet

**467 of 500 new reviews sorted right, by an AI that learned from 60 examples on a Linux
computer with no network.** You bring one folder of about 300 MB. The other computer needs no
Python, no C compiler and no account. Your data stays on it.

## 1. Fill a folder on a computer with internet

Paste this on a Linux computer (x86_64). For arm64 write `linux-arm64` in place of
`linux-x86_64` here and below.

```
mkdir frugl-offline && cd frugl-offline
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz
cp -RL "$(frugl-linux-x86_64/frugl download HuggingFaceTB/SmolLM2-135M-Instruct)" model
curl -fLO https://ambujone.github.io/frugl/own-your-ai/reviews.csv
curl -fLO https://ambujone.github.io/frugl/own-your-ai/new-reviews.csv
chmod -R a+rX .
```

`sha256sum` prints `frugl-linux-x86_64.tar.gz: OK`. Copy the whole folder `frugl-offline` to
your home folder on the other computer. Its files are all that you need:

| In the folder | What it is |
|---|---|
| `frugl-linux-x86_64/frugl` | the program, one file |
| `model` | the open model that learns your job, SmolLM2-135M-Instruct |
| `reviews.csv` | 60 customer reviews, each with its label |
| `new-reviews.csv` | 500 other reviews for the test |

## 2. Teach it on the computer without internet

Install frugl and make a job from the table:

```
cd ~/frugl-offline
sha256sum -c --ignore-missing SHA256SUMS
sudo install -m 755 frugl-linux-x86_64/frugl /usr/local/bin/frugl
export HF_HUB_OFFLINE=1
frugl new reviews.csv --job labels --model ./model -o reviews
```

If you may not use `sudo`, run `export PATH="$PWD/frugl-linux-x86_64:$PATH"` in place of that
line. With `HF_HUB_OFFLINE=1` frugl never tries the network. It names a file that you forgot at
once.

Train it and test it on the 500 reviews that it never saw:

```
frugl train reviews/job.frugl --tokenizer reviews/tokenizer.json --save reviews/learned.safetensors
frugl score reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json --test new-reviews.csv
```

```
467 of 500 right
always "happy": 257 of 500
before training: 0 of 500. It had not learned your answers yet.
counting words: 281 of 500, your model: 467 of 500, +37.2 points
```

`train` says how long it takes and `score` how far it is. Both go faster with a C compiler and
OpenBLAS. The guide shows how to [bring them as files](guide.md#without-internet).

## 3. Use it

Ask it one thing:

```
echo 'The food was terrible.' | frugl chat reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json --system "$(cat reviews/system.txt)" --temperature 0
```

```
unhappy
```

Or give your own programs an address on this computer. It answers like OpenAI's API:

```
frugl serve reviews/job.frugl --load reviews/learned.safetensors --tokenizer reviews/tokenizer.json
```

It prints a `curl` command that you can paste in a second terminal. The answer has
`"content":"unhappy"` for a bad review.

**Your own table.** Save it as CSV with the names of the columns in the first line and put its
name in place of `reviews.csv`. [Build an AI that you own](own-your-ai.md#now-with-your-own-file)
shows the jobs: sort texts, pull out fields or answer questions.

## 4. Bring more later

**A second model.** Download it on the computer with internet and copy the new folder:

```
cp -RL "$(frugl-linux-x86_64/frugl download HuggingFaceTB/SmolLM2-360M-Instruct)" model-360m
chmod -R a+rX model-360m
```

Then give its folder to `frugl new`, as in `--model ./model-360m`.

**A new frugl.** Get the archive and `SHA256SUMS` as in step 1, copy both and run in their folder:

```
sha256sum -c --ignore-missing SHA256SUMS
tar -xzf frugl-linux-x86_64.tar.gz
sudo install -m 755 frugl-linux-x86_64/frugl /usr/local/bin/frugl
frugl version
```

This also works while the old frugl serves. Start `frugl serve` again to use the new one. Your
jobs and models stay as they are.

## If something is not there

| What frugl says | What to do |
|---|---|
| `tokenizer.json` or another file of the model is missing | copy the whole folder `model` again |
| it may not read the model | run `chmod -R a+rX model` as the user who copied it |
| `Read-only file system` or `Permission denied` for what it writes | go to a folder of your own or name one with `-o` and `--save` |
| `no C compiler` | nothing: frugl uses its own kernels |

# Check frugl before you bring it in

Your security team can answer four questions itself. Run the commands on the Linux computer with
internet, in the folder `frugl-offline`. The output is that of frugl 0.5.14.

## Where does it come from?

`SHA256SUMS` in step 1 shows that the archive is the published one. `attestation.json` says which
repository, commit and workflow made it, signed by GitHub. You check it with
[GitHub's command-line tool](https://cli.github.com):

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/attestation.json
gh attestation trusted-root > trusted_root.jsonl
gh attestation verify frugl-linux-x86_64.tar.gz --repo ambujone/frugl \
  --bundle attestation.json --custom-trusted-root trusted_root.jsonl && echo verified
```

It prints `verified` at the end if the workflow made this file. The check needs no login and no
internet, so you can run the last command again on the other computer with the same three files if
that has the tool too.

This checks the container image if you are logged in to GitHub:

```
gh attestation verify oci://ghcr.io/ambujone/frugl:latest --repo ambujone/frugl
```

## What is inside?

frugl uses no Rust crates from elsewhere. This counts them in a clone of the
repository:

```
git clone https://github.com/ambujone/frugl
grep -c 'source = ' frugl/Cargo.lock
```

```
0
```

The release also has a list of parts in the SPDX 2.3 format. It has frugl, the Rust standard
library, the code and data from others that
[NOTICE.md](https://github.com/ambujone/frugl/blob/main/NOTICE.md) names and the files
that the linker adds. It also has what your computer adds, such as the C
compiler. This prints the names:

```
curl -fLO https://github.com/ambujone/frugl/releases/latest/download/frugl.spdx.json
jq -r '.packages[] | "\(.name) \(.versionInfo // "")"' frugl.spdx.json
```

```
frugl 0.5.14
frugl for linux-x86_64 0.5.14
frugl for linux-arm64 0.5.14
frugl for macos-arm64 0.5.14
frugl for windows-x86_64 0.5.14
Rust standard library 1.101.0
Unicode Character Database 9.0.0
Unicode Character Database 16.0.0
libjpeg-turbo
Pillow
MASSIVE 1.0
GCC startup files 11.4.0-1ubuntu1~22.04.4
glibc startup files
Microsoft Visual C++ runtime
GNU C library
libgcc_s
libSystem
Windows system libraries
C compiler
OpenBLAS
NVIDIA CUDA
Accelerate
Metal
curl
```

## Does it call home?

frugl sends no usage data and looks for no updates. It starts `curl` to get models
from Hugging Face and opens no connection to another computer itself:

| When | What goes to huggingface.co |
|---|---|
| a command gets the id of a model that is not on this computer, such as `frugl chat OWNER/NAME` | the name of the model |
| you pick a model or train one in `frugl app` that is not on this computer | the name of the model |
| you search in `frugl app` | the words you typed |

Hugging Face sends large files from other servers, such as `us.aws.cdn.hf.co`. `curl`
follows it there. Each request also has the version of frugl. A request for a model
has your Hugging Face token if you have one. The search never has it. `HF_ENDPOINT`
names another server than huggingface.co.

Set `HF_HUB_OFFLINE=1`, the switch of Hugging Face's own library, and frugl never
starts `curl`.

`frugl serve` and `frugl app` listen on 127.0.0.1, which only programs on the same
computer reach.

frugl also starts programs that may connect to other computers themselves:

- the commands in the `reward` and `agent` lines of a program that you train
- Ollama when you copy a model to it from `frugl app`
- your browser when you start `frugl app` without `--no-open`
- llama.cpp when you run `frugl export --check`

You can watch all of this with `strace`. Do step 2 with it, on any Linux computer with the folder
`frugl-offline`:

```
export PATH="$PWD/frugl-linux-x86_64:$PATH"
trace() { strace -f -qq -s 300 -e trace=network,execve -o "$1.log" frugl "$@"; }
trace new reviews.csv --job labels --model ./model -o traced
trace train traced/job.frugl --tokenizer traced/tokenizer.json --save traced/learned.safetensors
trace score traced/job.frugl --load traced/learned.safetensors --tokenizer traced/tokenizer.json
echo 'The food was terrible.' | trace chat traced/job.frugl --load traced/learned.safetensors --tokenizer traced/tokenizer.json
trace serve traced/job.frugl --load traced/learned.safetensors --tokenizer traced/tokenizer.json
```

`serve` runs until you press Ctrl-C. This prints every internet address that frugl or a program
it started connected to or listened on:

```
for c in new train score chat serve; do
  echo "$c: $(grep -oE '(connect|bind)\(.*sa_family=AF_INET.*' $c.log)"
done
```

```
new: 
train: 
score: 
chat: 
serve: bind(3, {sa_family=AF_INET, sin_port=htons(8080), sin_addr=inet_addr("127.0.0.1")}, 16) = 0
```

`bind` is the port that the command listens on. There is no `connect`. The logs also name every
program that ran. Next to `frugl` these are the C compiler with its parts and the test programs
that find OpenBLAS, if the computer has a C compiler:

```
grep -ohE 'execve\("[^"]+".* = 0$' *.log | cut -d'"' -f2 | sort -u
```

## Can we build it ourselves and get the same file?

Yes, for Linux on x86_64. Run this in the clone with Docker running:

```
cd frugl
scripts/rebuild-release.sh v0.5.14
```

```
building v0.5.14 with Rust 1.101.0 and the files of GCC 11.4.0-1ubuntu1~22.04.4
8ff719ea360d09fb8380aa0973475c0c58d7c9623fae9ec52b8d569943141bca  published
8ff719ea360d09fb8380aa0973475c0c58d7c9623fae9ec52b8d569943141bca  built here
the two binaries are the same
```

It builds the source of the tag in a fresh Ubuntu 22.04 and compares the result with
the published binary byte for byte. The build downloads Rust, GCC and Ubuntu packages.
The first hash is that of the file `frugl` in the archive, so you can compare it with
the one that you unpacked:

```
sha256sum ../frugl-linux-x86_64/frugl
```

On an arm64 computer the script builds the arm64 binary.

To build on a computer without internet, bring the clone and Rust 1.88 or newer
with a C compiler. There is nothing to download:

```
cargo build --release --locked -p frugl-cli
```
