#!/usr/bin/env python3
"""Makes a small copy of a Hugging Face model with random weights and writes what
its PyTorch code computes, for `frugl check FILE.frugl --like original.safetensors`.

    python3 examples/new-model/original.py OWNER/NAME DIR hidden_size=32 num_hidden_layers=2

OWNER/NAME is an id or a directory with the config.json and the code. Each FIELD=VALUE changes a
field of the config.json. A field in another one is `text_config.hidden_size`. DIR
gets the config.json, the weights in model.safetensors and original.safetensors with
two rows of 12 tokens, their logits and the gradient of every weight.

If transformers has no code for the model, this puts the Python files of its repository
in DIR/code and stops. Read them. With --code it runs those files and downloads no
others. Needs torch and transformers.
"""

import json
import pathlib
import sys
import tempfile

import torch
import transformers
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file, save_file

ROWS, TOKENS = 2, 12


def config_of(model, changes):
    """The config.json of `model` with the fields of `changes`."""
    path = pathlib.Path(model, "config.json")
    if not path.exists():
        path = hf_hub_download(model, "config.json")
    config = json.loads(pathlib.Path(path).read_text())
    for change in changes:
        name, _, value = change.partition("=")
        *parents, last = name.split(".")
        fields = config
        for parent in parents:
            fields = fields[parent]
        if last not in fields:
            print(f"note: the config.json had no `{name}`", file=sys.stderr)
        fields[last] = json.loads(value)
    # The ids of tokens that the small vocabulary has no more.
    for fields in (config, config.get("text_config", {})):
        for name in [k for k in fields if k.endswith("token_id")]:
            if isinstance(fields[name], int) and fields[name] >= fields.get("vocab_size", fields[name] + 1):
                fields[name] = None
    return config


def code_of(model, config, out, code):
    """The directory with the Python files of `model`, which a person has read if `code`."""
    other = [v for v in config["auto_map"].values() if "--" in str(v)]
    if other:
        sys.exit(f"the code of {model} is in another repository: {other[0]}. Download it to a folder with the config.json")
    folder = pathlib.Path(model)
    if not folder.is_dir():
        folder = out / "code"
        if not folder.is_dir():
            snapshot_download(model, local_dir=folder, allow_patterns=["*.py"])
            code = False
    if "--" in str(folder.resolve()):
        sys.exit(f"transformers cannot read code from {folder.resolve()}. Choose a path without --")
    if not code:
        sys.exit(f"transformers has no code for this model. Read the Python files in {folder}. Then add --code to run them")
    return folder.resolve()


def build(model, config, out, code):
    """The model of `config` with the code of transformers or of its repository."""
    name = config["architectures"][0]
    how = {"attn_implementation": "eager"}
    known = transformers.models.auto.configuration_auto.CONFIG_MAPPING
    if config["model_type"] in known:
        # The repository may write the name of the class in another way.
        kind = getattr(transformers, name, transformers.AutoModelForCausalLM)
        config = known[config["model_type"]].from_dict(config)
        # The faster code for experts takes no float64.
        config._experts_implementation = "eager"
        make = getattr(kind, "_from_config", None) or kind.from_config
        return make(config, **how)
    auto = [k for k, v in config.get("auto_map", {}).items() if str(v).endswith(f".{name}")]
    if not auto:
        sys.exit(f"transformers {transformers.__version__} has no {name} and the repository has no code for it")
    folder = code_of(model, config, out, code)
    with tempfile.TemporaryDirectory() as path:
        # The names of the code's files get the folder that has them.
        whole = {k: f"{folder}--{v}" for k, v in config["auto_map"].items()}
        text = json.dumps({**config, "auto_map": whole})
        pathlib.Path(path, "config.json").write_text(text)
        config = transformers.AutoConfig.from_pretrained(path, trust_remote_code=True)
    return getattr(transformers, auto[0]).from_config(config, trust_remote_code=True, **how)


def saved(model):
    """The tensors of `model` under the names and in the shapes of its file."""
    with tempfile.TemporaryDirectory() as path:
        model.save_pretrained(path)
        return load_file(pathlib.Path(path, "model.safetensors"))


def main():
    code = "--code" in sys.argv
    args = [a for a in sys.argv[1:] if a != "--code"]
    if len(args) < 2 or args[0].startswith("-"):
        sys.exit(__doc__)
    name, out, changes = args[0], pathlib.Path(args[1]), args[2:]
    config = config_of(name, changes)
    torch.manual_seed(0)
    model = build(name, config, out, code).float().eval()
    with torch.no_grad():
        # What the file has, which can be more than what is trained.
        kept = model.state_dict().keys()
        buffers = [b for name, b in model.named_buffers() if name in kept and b.is_floating_point()]
        for p in [*model.parameters(), *buffers]:
            # Values that no other number is by chance. Norms are near 1.
            p.copy_(0.2 * torch.randn_like(p) + (1.0 if p.dim() == 1 else 0.0))
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(saved(model), out / "model.safetensors", {"format": "pt"})

    text = config.get("text_config", config)
    vocab = min(text["vocab_size"], model.get_input_embeddings().weight.shape[0])
    idx, tgt = torch.randint(vocab, (2, ROWS, TOKENS))
    for m in model.modules():
        # PyTorch leaves out the gradient of the token that fills short rows.
        if isinstance(m, torch.nn.Embedding):
            m.padding_idx = None
    model.double()
    logits = model(input_ids=idx, use_cache=False).logits
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), tgt.flatten()).backward()
    # The model writes its gradients as it writes its weights, which also splits
    # what its code holds in one tensor. Those that no text reaches are NaN.
    with torch.no_grad():
        for b in model.buffers():
            if b.is_floating_point():
                b.fill_(float("nan"))
        for p in model.parameters():
            p.copy_(p.grad if p.grad is not None else torch.full_like(p, float("nan")))
    grads = {f"grad.{k}": v.float() for k, v in saved(model).items() if not v.isnan().any()}
    tokens = {"idx": idx.float(), "tgt": tgt.float(), "logits": logits.detach().float()}
    save_file({**tokens, **grads}, out / "original.safetensors")
    print(f"wrote {out}/config.json, model.safetensors and original.safetensors with {len(grads)} gradients")


main()
