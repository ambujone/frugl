# Check frugl before you bring it in

You can answer four questions yourself before frugl goes on a computer without
internet. Run the commands on a Linux computer that is online. The output below is
that of frugl 0.5.13. The [README](https://github.com/ambujone/frugl#train-on-an-air-gapped-computer)
shows how to train on the other computer.

## Where does it come from?

Every release has a file with the checksums of its downloads:

```
curl -fLO https://github.com/ambujone/frugl/releases/download/v0.5.13/frugl-linux-x86_64.tar.gz
curl -fLO https://github.com/ambujone/frugl/releases/download/v0.5.13/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
```

```
frugl-linux-x86_64.tar.gz: OK
```

**From the next release on** there is also `attestation.json`. 0.5.13 does not have
it. GitHub signs it and it says which repository, commit and workflow made the files.
You check it with [GitHub's command-line tool](https://cli.github.com). Download the
archive and `attestation.json` of the same release to one folder and run:

```
gh attestation trusted-root > trusted_root.jsonl
gh attestation verify frugl-linux-x86_64.tar.gz --repo ambujone/frugl \
  --bundle attestation.json --custom-trusted-root trusted_root.jsonl
```

The second command ends with an error if the file is not the one that the
workflow made. It needs no login and no internet, so you can run it again on the
other computer with the same three files if that has the tool too.

The next release is also the first with a container image. This checks it if you are
logged in to GitHub:

```
gh attestation verify oci://ghcr.io/ambujone/frugl:latest --repo ambujone/frugl
```

## What is inside?

frugl uses no Rust crates from elsewhere. This counts them in a clone of the
repository:

```
git clone https://github.com/ambujone/frugl && cd frugl
grep -c 'source = ' Cargo.lock
```

```
0
```

You can also get a list of parts in the SPDX 2.3 format. From the next release on it
is the file `frugl.spdx.json` of the release. For 0.5.13 make it in the clone:

```
for f in linux-x86_64.tar.gz linux-arm64.tar.gz macos-arm64.tar.gz windows-x86_64.zip; do
  curl -fLO https://github.com/ambujone/frugl/releases/download/v0.5.13/frugl-$f
done
scripts/sbom.py v0.5.13 > frugl.spdx.json
```

The list has frugl, the Rust standard library, the code and data from others that
[NOTICE.md](https://github.com/ambujone/frugl/blob/main/NOTICE.md) names and the files
that the linker adds. It also has what your computer adds, such as the C
compiler. This prints the names:

```
jq -r '.packages[] | "\(.name) \(.versionInfo // "")"' frugl.spdx.json
```

```
frugl 0.5.13
frugl for linux-x86_64 0.5.13
frugl for linux-arm64 0.5.13
frugl for macos-arm64 0.5.13
frugl for windows-x86_64 0.5.13
Rust standard library 1.100.1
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

- the command in the `reward` line of a program that you train
- Ollama when you copy a model to it from `frugl app`
- your browser when you start `frugl app` without `--no-open`
- from the next release on llama.cpp for `frugl export --check`

You can watch all of this with `strace`. It needs a C compiler too. Go back to the
folder with the archive and see which addresses `curl` gets for a download:

```
tar -xzf frugl-linux-x86_64.tar.gz && cd frugl-linux-x86_64
export PATH="$PWD:$PATH"
strace -f -qq -s 300 -e trace=execve -o download.log frugl download HuggingFaceTB/SmolLM2-135M-Instruct
grep -ohE 'https://[^"]+' download.log | sort -u
```

```
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/config.json
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/generation_config.json
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/model.safetensors
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer.json
https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/12fd25f77366fa6b3b4b768ec3050bf629380bac/tokenizer_config.json
https://huggingface.co/api/models/HuggingFaceTB/SmolLM2-135M-Instruct?blobs=true
```

Then copy the model to a folder. Start `frugl app` once so that it gets the settings
of its models and stop it with Ctrl-C after ten seconds:

```
cp -r "$(frugl download HuggingFaceTB/SmolLM2-135M-Instruct)" smollm2
frugl app --no-open
```

Now trace each command on these files:

```
trace() { strace -f -qq -s 300 -e trace=network,execve -o "$1.log" frugl "$@"; }
trace train examples/questions/questions.frugl --steps 200 --save q.bin
trace score examples/questions/questions.frugl --load q.bin
trace export examples/questions/questions.frugl --load q.bin -o q.safetensors
trace fit ./smollm2
echo "What is the capital of France?" | trace chat ./smollm2
trace serve ./smollm2
trace app --no-open
```

`serve` and `app` run until you press Ctrl-C. This prints every internet
address that frugl or a program it started connected to or listened on:

```
for c in train score export fit chat serve app; do
  echo "$c: $(grep -oE '(connect|bind)\(.*sa_family=AF_INET.*' $c.log)"
done
```

```
train: 
score: 
export: 
fit: 
chat: 
serve: bind(3, {sa_family=AF_INET, sin_port=htons(8080), sin_addr=inet_addr("127.0.0.1")}, 16) = 0
app: bind(3, {sa_family=AF_INET, sin_port=htons(8090), sin_addr=inet_addr("127.0.0.1")}, 16) = 0
```

`bind` is the port that the command listens on. There is no `connect`. If you train a
model in `app` and talk to it you also see a `connect` to 127.0.0.1, because `app`
starts `frugl serve` for that. A model or a search that is not on this computer starts
`curl`. The logs also name every program that ran. Next to `frugl` these are
the C compiler with its parts, the test programs that find OpenBLAS and the `curl` of the download:

```
grep -ohE 'execve\("[^"]+".* = 0$' *.log | cut -d'"' -f2 | sort -u
```

## Can we build it ourselves and get the same file?

Yes, for Linux on x86_64. Run this in the clone with Docker running:

```
scripts/rebuild-release.sh v0.5.13
```

```
building v0.5.13 with Rust 1.100.1 and the files of GCC 11.4.0-1ubuntu1~22.04.4
8b0f4476f08176c8403de3c6a287d573f017407f08da3a83479028a394220242  published
8b0f4476f08176c8403de3c6a287d573f017407f08da3a83479028a394220242  built here
the two binaries are the same
```

It builds the source of the tag in a fresh Ubuntu 22.04 and compares the result with
the published binary byte for byte. The build downloads Rust, GCC and Ubuntu packages.
The first hash is that of the file `frugl` in the archive, so you can compare it with
the one that you unpacked:

```
sha256sum frugl-linux-x86_64/frugl
```

On an arm64 computer the script builds the arm64 binary. We have not compared that one
yet. There is no such script for macOS and Windows.

To build on a computer without internet, bring the clone and Rust 1.88 or newer
with a C compiler. There is nothing to download:

```
cargo build --release --locked -p frugl-cli
```
