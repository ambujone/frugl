"""Exports a model of Hugging Face for `frugl new`: REPO BATCH CONTEXT OUT.

The code of the model is that of the transformers library. No code of the
repository runs and its weights are read from safetensors, never from a pickle.
The last line that it prints is what the model gives.
"""

import sys

sys.path = [p for p in sys.path if p]  # No Python file of the folder that it runs in.
import json
import os
import re

frugl = os.getppid()
repo, batch, context, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
try:
    import torch
    import transformers
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError
    from safetensors.torch import load_file
    from torch.utils._python_dispatch import TorchDispatchMode
    from torch.utils._pytree import tree_leaves
except ImportError as e:
    sys.exit(f"{e}. Run `pip install torch transformers` and then this command again")
torch.manual_seed(0)


def read(name):
    """A small JSON file of the repository, if it has one."""
    try:
        with open(hf_hub_download(repo, name)) as f:
            return json.load(f)
    except LocalEntryNotFoundError:
        # Offline the cache may know from before that there is no such file.
        if isinstance(try_to_load_from_cache(repo, name), str | None):
            sys.exit(f"cannot download its {name}")
        return None
    except EntryNotFoundError:
        return None


def modules():
    """The parts of a model of sentence-transformers as pairs of a kind and a folder."""
    known = ("Transformer", "Pooling", "Dense", "Normalize")
    parts = []
    for part in read("modules.json") or []:
        kind = part["type"].split(".")[-1]
        if kind not in known or not part["type"].startswith("sentence_transformers."):
            sys.exit(f"its modules.json has a {part['type']}, which frugl does not know")
        parts.append((kind, part["path"]))
    order = " ".join(kind for kind, _ in parts)
    if parts and not re.fullmatch("Transformer( Pooling( Dense)*( Normalize)?)?", order):
        sys.exit(f"its modules.json has the order {order}, which frugl does not know")
    return parts


class Dense(torch.nn.Module):
    """A matrix after the pooling."""

    def __init__(self, folder):
        super().__init__()
        c = read(f"{folder}/config.json")
        self.linear = torch.nn.Linear(c["in_features"], c["out_features"], bias=c.get("bias", True))
        kind = c.get("activation_function", "torch.nn.modules.activation.Tanh").split(".")[-1]
        if kind not in ("Tanh", "Identity"):
            sys.exit(f"its {folder} has a {kind}, which frugl does not know")
        self.act = getattr(torch.nn, kind)()
        self.load_state_dict(load_file(hf_hub_download(repo, f"{folder}/model.safetensors")))

    def forward(self, x):
        return self.act(self.linear(x))


class Wrapped(torch.nn.Module):
    def __init__(self, model, run, dense):
        super().__init__()
        self.model, self.run = model, run
        self.dense = torch.nn.ModuleList(dense)

    def forward(self, **inputs):
        x = self.run(self.model, **inputs)
        for dense in self.dense:
            x = dense(x)
        return torch.nn.functional.normalize(x, dim=-1) if gives == "vectors" else x


class Seen(TorchDispatchMode):
    """All sizes of the tensors that a model computes."""

    def __init__(self):
        super().__init__()
        self.sizes = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_leaves(out):
            self.sizes.update(t.shape if isinstance(t, torch.Tensor) else ())
        return out


def load():
    kind = (read("config.json") or {}).get("model_type")
    if kind and kind not in transformers.models.auto.configuration_auto.CONFIG_MAPPING:
        sys.exit(
            f"transformers {transformers.__version__} does not know the model type `{kind}`. "
            "frugl runs no code of a repository"
        )
    config = transformers.AutoConfig.from_pretrained(repo, trust_remote_code=False)
    name = (getattr(config, "architectures", None) or [""])[0]
    parts = modules()
    if config.model_type == "timm_wrapper":
        name = "TimmWrapperForImageClassification"
    elif any(kind == "Pooling" for kind, _ in parts) and re.search("For|LMHead", name):
        name = re.split("For|LMHead", name)[0] + "Model"
    elif not name:
        known = transformers.models.auto.modeling_auto.MODEL_FOR_MASKED_LM_MAPPING_NAMES
        name = known.get(config.model_type) or sys.exit("its config.json has no `architectures`")
    # The name comes from the repository, so it has to be that of a model.
    kind = getattr(transformers, name, None)
    if not isinstance(kind, type) or not issubclass(kind, transformers.PreTrainedModel):
        sys.exit(f"transformers {transformers.__version__} has no model {name}. frugl runs no code of a repository")
    model, info = kind.from_pretrained(
        repo,
        dtype=torch.float32,
        use_safetensors=True,
        trust_remote_code=False,
        output_loading_info=True,
    )
    lost = [k for k in sorted(info["missing_keys"]) if name[-5:] != "Model" or "pooler" not in k]
    if lost:
        sys.exit(f"its weights have no `{lost[0]}`, so PyTorch would start it from random numbers")
    model.config.use_cache = False
    return config, name, parts, model.eval()


def free(n, model, seen=frozenset()):
    """The first prime from `n` on that divides no size of a param and none of
    `seen`, so that frugl can tell this size from the others."""
    sizes = {d for p in model.parameters() for d in p.shape} | seen
    while any(n % k == 0 for k in range(2, int(n**0.5) + 1)) or any(d and d % n == 0 for d in sizes):
        n += 1
    return n


def example(config, name, parts, model):
    """What the model takes, in two rows, how to run it and what it gives."""
    text = getattr(config, "text_config", None) or config
    longest = getattr(text, "max_position_embeddings", None) or getattr(text, "n_positions", None)
    # These count the places of a text from the id of its padding on.
    way = "create_position_ids_from_input_ids"
    counts = any(hasattr(m, way) or hasattr(sys.modules[type(m).__module__], way) for m in model.modules())
    if counts and config.pad_token_id is None:
        sys.exit("its config.json has no `pad_token_id`, from which it counts places")
    offset = config.pad_token_id + 1 if counts else 0
    longest = (longest or 1 << 30) - offset
    if config.model_type == "clip":
        t = longest  # The rows of its texts have one length.
    elif context > longest:
        sys.exit(f"it reads at most {longest} tokens. Write `--context {longest}`")
    else:
        t = free(max(context, 13), model)
        t = context if t > longest else t
    ids, ones = torch.zeros(2, t, dtype=torch.long), torch.ones(2, t, dtype=torch.long)

    def at(idx):
        n = idx.shape[1]
        return {"position_ids": (torch.arange(n) + offset).expand(len(idx), n)} if offset else {}

    def pixels():
        size = getattr(config, "vision_config", config)
        side = getattr(size, "image_size", 224)
        if config.model_type == "timm_wrapper":
            side = config.pretrained_cfg["input_size"][-2:]
        side = side if isinstance(side, (list, tuple)) else (side, side)
        return torch.zeros(2, getattr(size, "num_channels", 3), *side)

    if name.endswith(("ForCausalLM", "LMHeadModel")):
        return {"idx": ids}, lambda m, idx: m(idx, use_cache=False).logits, "tokens"
    learns = "logits"
    if name.endswith(("ForSequenceClassification", "ForImageClassification")):
        kinds = {"multi_label_classification": "tags", "regression": "numbers"}
        learns = kinds.get(getattr(config, "problem_type", None), "logits")
    if name.endswith("ForImageClassification"):
        return {"image": pixels()}, lambda m, image: m(image).logits, learns
    if name.endswith("ForSequenceClassification") and getattr(config, "type_vocab_size", 0) > 1:
        # 0 at the tokens of the first text of a pair and 1 at those of the second.
        run = lambda m, idx, mask, kind: m(idx, attention_mask=mask, token_type_ids=kind, **at(idx)).logits
        return {"idx": ids, "mask": ones, "kind": ids.clone()}, run, learns
    if name.endswith(("ForMaskedLM", "ForSequenceClassification", "ForTokenClassification")):
        run = lambda m, idx, mask: m(idx, attention_mask=mask, **at(idx)).logits
        return {"idx": ids, "mask": ones}, run, learns
    if name == "CLIPModel":
        run = lambda m, image, idx, mask: m(idx, image, attention_mask=mask).logits_per_text
        return {"image": pixels(), "idx": ids, "mask": ones}, run, "pairs"
    reads = getattr(model, "main_input_name", "") == "input_ids" and not hasattr(config, "vision_config")
    if name.endswith(("ForConditionalGeneration", "MTModel")) and reads:
        run = lambda m, idx, mask, before: m(
            idx, attention_mask=mask, decoder_input_ids=before, use_cache=False
        ).logits
        return {"idx": ids, "mask": ones, "before": ids.clone()}, run, "logits"
    if name.endswith("Model") and reads and not hasattr(model, "decoder"):
        folder = next((path for kind, path in parts if kind == "Pooling"), None)
        pool = read(f"{folder}/config.json") if folder else {}
        if pool is None:
            sys.exit(f"its {folder} has no config.json")
        if pool.get("include_prompt") is False:
            sys.exit("its vectors leave out the prompt before a text, which frugl does not know")
        ways = [k[13:] for k, v in pool.items() if k.startswith("pooling_mode_") and v is True]
        old = any(k.startswith("pooling_mode_") for k in pool)
        ways = ways or [pool.get("pooling_mode", "nothing" if old else "mean")]
        first = ways in (["cls_token"], ["cls"])
        if not first and ways not in (["mean_tokens"], ["mean"]):
            sys.exit(f"its vectors come from {ways}. frugl knows the mean and the first token")

        def run(m, idx, mask):
            x = m(idx, attention_mask=mask, **at(idx)).last_hidden_state
            there = mask.unsqueeze(-1).float()
            return x[:, 0] if first else (x * there).sum(1) / there.sum(1)

        # Without a norm of its own a model says how it compares two vectors.
        by = (read("config_sentence_transformers.json") or {}).get("similarity_fn_name")
        if by not in (None, "cosine", "dot"):
            sys.exit(f"it compares vectors by `{by}`. frugl knows `cosine` and `dot`")
        free_size = by == "dot" and not any(kind == "Normalize" for kind, _ in parts)
        return {"idx": ids, "mask": ones}, run, "dots" if free_size else "vectors"
    sys.exit(
        f"frugl does not know what a {name} takes. Export it in Python as the guide shows "
        "under `A model of your own from PyTorch` and run `frugl new MODEL.pt2`"
    )


def same_when_shorter(net, inputs):
    """Whether a text gives in `context` places what it gives in more, with the rest
    of them filled up. If not, frugl cannot make its tables shorter."""
    if "idx" not in inputs or context >= inputs["idx"].shape[1]:
        return True
    pad = getattr(model.config, "pad_token_id", None)
    long = {k: v.clone() for k, v in inputs.items()}
    text = getattr(model.config, "text_config", None) or model.config
    words = min(100, getattr(text, "vocab_size", 100))
    for k in {"idx", "before"} & set(long):
        long[k][:, :context] = torch.arange(2 * context).view(2, -1) % max(words - 3, 1) + min(3, words - 1)
        long[k][:, context:] = pad if isinstance(pad, int) and pad >= 0 else 0
    if "mask" in long:
        long["mask"][:, context:] = 0
    a = net(**long)
    b = net(**{k: v[:, :context] if v.dim() == 2 else v for k, v in long.items()})
    a = a[:, :context] if a.dim() == 3 else a
    return torch.allclose(a, b, rtol=1e-3, atol=1e-3 * b.abs().max().item())


config, name, parts, model = load()
inputs, run, gives = example(config, name, parts, model)
net = Wrapped(model, run, [Dense(path) for kind, path in parts if kind == "Dense"]).eval()
with torch.no_grad():
    if name != "CLIPModel" and not same_when_shorter(net, inputs):
        inputs = {k: v[:, :context] if v.dim() == 2 else v for k, v in inputs.items()}
    with Seen() as seen:
        net(**inputs)
    b = free(11, model, seen.sizes)  # Then no size is a multiple of the batch by chance.
    inputs = {k: v[:1].repeat(b, *[1] * (v.dim() - 1)) for k, v in inputs.items()}
    program = torch.export.export(net, (), inputs, strict=False)
try:
    # PyTorch writes to the file that a link leads to, so there is a new one first.
    if os.path.lexists(out):
        os.remove(out)
    os.close(os.open(out, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666))
    torch.export.save(program, out)
finally:
    # Ctrl-C ends frugl first. Then nobody is left who removes the file.
    if os.getppid() != frugl and os.path.exists(out):
        os.remove(out)
print(gives, flush=True)
os._exit(0)  # At once, so that frugl takes the file.
