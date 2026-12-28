"""The loss of a GGUF file in llama.cpp on the held-out rows of one_t4.py, the number
that MARKS.md compares frugl with.

    pip install llama-cpp-python numpy
    cargo build --release -p frugl-train --example chat_tokens
    python3 bench/dense-32b/reference.py MODEL_DIR MODEL.gguf

MODEL_DIR has the tokenizer.json, tokenizer_config.json and config.json of the model. frugl
makes the tokens and says which of them a reply wrote. llama.cpp computes the logits of the
first 512 and this file the mean of the losses of what the replies wrote.
"""

import json
import pathlib
import subprocess
import sys
import tempfile

import numpy as np

import one_t4

T = one_t4.CONTEXT


def rows(model):
    """The tokens of the held-out rows and the places whose next token a reply wrote."""
    look = one_t4.ROOT / "target/release/examples/chat_tokens"
    for chat in one_t4.chats("val", one_t4.VAL_ROWS):
        with tempfile.TemporaryDirectory() as dir:
            file = pathlib.Path(dir) / "chat.json"
            file.write_text(json.dumps(chat))
            row = json.loads(subprocess.check_output([look, model, file]))
        tokens, learned = row["train"], row["views"]["frugl"]["learned"]
        if len(tokens) <= T:
            sys.exit(f"a row has {len(tokens)} tokens and needs {T + 1}")
        yield tokens[: T + 1], np.flatnonzero(learned[1 : T + 1])


def loss(logits, tokens, at):
    """The mean loss of the tokens after the places `at`, whose logits these are."""
    logits = logits.astype(np.float64)
    top = logits.max(1)
    want = logits[np.arange(len(at)), np.array(tokens)[at + 1]]
    return (np.log(np.exp(logits - top[:, None]).sum(1)) + top - want).mean()


def show(losses, places):
    for i, (one, at) in enumerate(zip(losses, places)):
        print(f"row {i + 1}: {len(at)} tokens count, loss {one:.4f}")
    print(f"mean {np.mean(losses):.4f}")


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    model, gguf = sys.argv[1:]
    import llama_cpp

    llama = llama_cpp.Llama(gguf, n_ctx=T, n_batch=T, n_ubatch=T, logits_all=True, verbose=False)
    losses, places = [], []
    for tokens, at in rows(model):
        llama.reset()
        llama.eval(tokens[:T])
        losses.append(loss(np.asarray(llama.scores)[at], tokens, at))
        places.append(at)
    show(losses, places)


if __name__ == "__main__":
    main()
