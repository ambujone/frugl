"""Checks the CUDA backend on a Kaggle GPU. scripts/kaggle-cuda.sh runs this
file as a kernel, with four lines in front of it that set SHA, the commit,
BASE, a commit on GitHub, CHANGES, the diff from BASE to SHA as base64 of xz,
and STAGES, the checks to run:

    test    the tests of frugl-codegen-cuda and the CUDA tests of
            frugl-train and the CLI, built with nvcc
    tiny    examples/tiny/tiny.frugl, CUDA step against the C step
    gpt3m   bench/gpt_3m.frugl, the same
    gpt2    GPT-2 124M at batch 4x64 for a few steps, the same
    torch   bench/torch_gpt.py on the same GPU

A line starting with `RESULT` sums up each check. The script exits with an
error if a check fails.
"""

import base64
import lzma
import os
import shutil
import subprocess
import sys
import time

REPO = "https://github.com/ambujone/frugl"
WORK = "/tmp/frugl"
TRAIN = "target/release/examples/cuda_train"
RHYMES = "examples/tiny/rhymes.txt"

failed = []


def sh(cmd, env=None, check=True):
    """Runs a shell command in the source tree and prints what it prints."""
    print(f"$ {cmd}", flush=True)
    start = time.time()
    code = subprocess.run(cmd, shell=True, cwd=WORK, env={**os.environ, **(env or {})}).returncode
    print(f"[{time.time() - start:.0f} s, exit {code}]", flush=True)
    if code != 0 and check:
        sys.exit(f"`{cmd}` failed")
    return code


def stage(name, cmd, env=None):
    code = sh(cmd, env, check=False)
    print(f"RESULT {name}: {'ok' if code == 0 else 'FAILED'}", flush=True)
    if code != 0:
        failed.append(name)


def unpack():
    """Puts the source in WORK."""
    print(f"commit {SHA}", flush=True)
    os.makedirs(WORK)
    sh(f"git init -q && git fetch -q --depth 1 {REPO} {BASE} && git checkout -q FETCH_HEAD")
    changes = lzma.decompress(base64.b64decode(CHANGES))
    if changes:
        subprocess.run(["git", "apply"], input=changes, cwd=WORK, check=True)


def main():
    stages = STAGES.split()
    unpack()
    sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv")
    sh("nvcc --version | tail -2; nproc; cc --version | head -1")
    if not shutil.which("cargo"):
        sh("curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal -q")
        os.environ["PATH"] = os.path.expanduser("~/.cargo/bin") + ":" + os.environ["PATH"]
    # With OpenBLAS the C step runs its default GEMM on Linux.
    sh("apt-get install -y -q libopenblas-dev > /dev/null 2>&1", check=False)
    sh("cargo build --release -q -p frugl-codegen-cuda --example cuda_train")
    if "test" in stages:
        env = {"FRUGL_CUDA_NVCC": "1", "FRUGL_REQUIRE_TOOLS": "1"}
        run = "-- --test-threads=1 --nocapture"
        stage("test", f"cargo test --release -q -p frugl-codegen-cuda {run}", env)
        stage("test train", f"cargo test --release -q -p frugl-train --test cuda {run}", env)
        stage("test cli", f"cargo test --release -q -p frugl-cli --test cli cuda_backend {run}", env)
    if "tiny" in stages:
        stage("tiny", f"{TRAIN} examples/tiny/tiny.frugl")
    if "gpt3m" in stages:
        # The losses of this model are sensitive to rounding: the two steps
        # agree to 1e-6 at first and drift apart over the 200 steps.
        stage("gpt3m", f"{TRAIN} bench/gpt_3m.frugl --tol 5e-2")
    if "gpt2" in stages:
        stage("gpt2", f"{TRAIN} examples/gpt2-124m/gpt2.frugl --text {RHYMES} --steps 8")
    if "torch" in stages:
        sh("python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'", check=False)
        stage("torch 3m", "python bench/torch_gpt.py --device cuda --config 3m")
        stage("torch 124m", "python bench/torch_gpt.py --device cuda --config gpt2-4x64 --steps 12 --warmup 2 --eval-every 10")
    if failed:
        sys.exit(f"failed: {', '.join(failed)}")


main()
