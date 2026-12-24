"""Exports two small models with torch.export, for the checks in
crates/frugl-train/tests/from_torch.rs.

    python from_torch_reference.py

Writes from_torch.pt2, an exported language model, from_torch_image.pt2, a model
that compares images with texts, and for each a file `_golden.json` with the
inputs of a batch and the `logits` that PyTorch computes for it in f64. Needs
torch 2.9 or newer.

The archive is packed again with less in it: no sample input, and of the stack
of each op only the last line in this file, without its folder.
"""

import json
import pathlib
import tempfile
import zipfile

import torch
import torch.nn as nn
import torch.nn.functional as F

B, T, V, C, H, L = 2, 6, 12, 8, 2, 2


class Block(nn.Module):
    """Attention with distances and a gated MLP next to each other."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(C)
        self.qkv = nn.Linear(C, 3 * C, bias=False)
        self.gate = nn.Linear(C, 4 * C)
        self.out = nn.ModuleDict({"attn": nn.Linear(C, C), "mlp": nn.Linear(2 * C, C)})
        self.heat = nn.Parameter(torch.linspace(0.5, 1.5, H))
        self.register_buffer("mask", torch.ones(T, T).tril())
        self.register_buffer("slope", torch.tensor([0.7, 0.2]))

    def forward(self, x):
        h = self.norm(x)
        q, k, v = self.qkv(h).view(B, T, 3, H, -1).permute(2, 0, 3, 1, 4).unbind(0)
        far = torch.arange(T)[None, :] - torch.arange(T)[:, None]
        scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * self.heat.view(1, H, 1, 1)
        scores = scores + far * self.slope[:, None, None]
        scores = scores.masked_fill(self.mask[:T, :T] == 0, float("-inf"))
        attn = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).flatten(2)
        a, b = self.gate(h).chunk(2, dim=-1)
        x = x + self.out["attn"](attn)
        x += self.out["mlp"](F.gelu(a) * torch.sigmoid(b))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(V, C)
        self.places = nn.Embedding(T, C)
        self.blocks = nn.ModuleList([Block() for _ in range(L)])
        self.scale = nn.Parameter(torch.ones(C))
        # Names that the program has for itself and a param that does not train.
        self.lr = nn.Parameter(torch.linspace(0, 1, C))
        self.table_0 = nn.Parameter(torch.linspace(-1, 1, C), requires_grad=False)

    def forward(self, idx):
        x = self.tokens(idx) + self.places(torch.arange(T))
        for block in self.blocks:
            x = block(x)
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * self.scale
        near = (torch.arange(C).to(torch.uint8) - 3) / 256  # Starts at 253.
        x = x + (self.lr.expand(3, C) * near).sum(0) + F.relu(self.table_0)
        return F.linear(x, self.tokens.weight)


class Seen(nn.Module):
    """A block of a small image net."""

    def __init__(self):
        super().__init__()
        self.wide = nn.Conv2d(8, 16, 1, bias=False)
        self.norm = nn.BatchNorm2d(16)
        self.each = nn.Conv2d(16, 16, 3, padding=1, groups=16)
        self.back = nn.Conv2d(16, 8, 1)

    def forward(self, x):
        y = F.silu(self.norm(self.wide(x)), inplace=True)
        return x + self.back(F.relu(self.each(y)))


class Read(nn.Module):
    """A layer of a small text net, with a bias for each distance."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(8, 24)
        self.out = nn.Linear(8, 8)

    def forward(self, x, seen, bias):
        b, t, c = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, 2, 4).permute(2, 0, 3, 1, 4).unbind(0)
        seen = seen.expand(b, 1, t, t)
        y = F.scaled_dot_product_attention(q, k, v + bias.sum(), attn_mask=seen, scale=0.5)
        return x + self.out(y.transpose(1, 2).reshape(b, t, c))


class Match(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 8, 3, stride=2, bias=False)
        self.blocks = nn.ModuleList([Seen() for _ in range(3)])
        self.pool = nn.MaxPool2d(3, stride=2, padding=1)
        self.up = nn.ConvTranspose2d(8, 8, 2, stride=2)
        self.shrink = nn.MaxPool2d(2)
        self.tokens = nn.Embedding(12, 8, padding_idx=0)
        self.kinds = nn.Embedding(2, 8)
        self.far = nn.Embedding(4, 2)
        self.layers = nn.ModuleList([Read() for _ in range(2)])
        self.register_buffer("late", torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5.0]).view(1, 9, 1) / 8)
        self.register_buffer("kind", torch.zeros(1, 32, dtype=torch.long))

    def forward(self, x, idx, mask):
        y = F.relu6(self.stem(F.pad(x, (0, 1, 0, 1))) + 1)
        for block in self.blocks:
            y = block(y)
        y = self.shrink(F.relu(self.up(self.pool(y)))) + F.adaptive_avg_pool2d(y, 1)
        x = y + x.mean((1, 2, 3), keepdim=True)  # The input again, after the loop.
        image = F.normalize(x.mean((2, 3)), dim=-1)
        b, t = idx.shape
        at = torch.arange(t)
        kind = torch.gather(self.kind.expand(b, -1), 1, at.expand(b, t))
        x = self.tokens(idx) + self.kinds(kind)
        near = (at[:, None] - at[None, :]).abs()
        bias = self.far.weight[near.clamp(max=3)] + self.late[:, 9 - t : 9].square()
        near = near <= 2
        seen = near & mask.bool()[torch.arange(b)[:, None, None, None], at[None, None, None, :]]
        for layer in self.layers:
            x = layer(x, seen, bias)
        text = F.normalize(x[torch.arange(b), idx.argmax(-1)], dim=-1)
        return text @ image.T * 4.0


def pack(old, new):
    with zipfile.ZipFile(old) as a, zipfile.ZipFile(new, "w", zipfile.ZIP_STORED) as b:
        for name in a.namelist():
            data = a.read(name)
            if name.endswith("models/model.json"):
                j = json.loads(data)
                j["graph_module"]["module_call_graph"] = []
                j["guards_code"] = []
                for node in j["graph_module"]["graph"]["nodes"]:
                    m = node["metadata"]
                    lines = m.get("stack_trace", "").split("\n")
                    at = [i for i, line in enumerate(lines) if pathlib.Path(__file__).name in line]
                    trace = "\n".join(lines[at[-1] : at[-1] + 2]) if at else ""
                    trace = trace.replace(str(pathlib.Path(__file__).parent) + "/", "")
                    stack = m.get("nn_module_stack", "")
                    node["metadata"] = {"stack_trace": trace, "nn_module_stack": stack}
                data = json.dumps(j, separators=(",", ":")).encode()
            if "sample_inputs" not in name:
                info = zipfile.ZipInfo("model/" + name.split("/", 1)[1])
                b.writestr(info, data)


def write(name, model, inputs):
    """The archive `name` of the exported model and what it gives."""
    here = pathlib.Path(__file__).resolve().parent
    model.eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((p * 16).round() / 16)  # Short numbers make a small file.
    exported = torch.export.export(model, tuple(inputs.values()))
    with tempfile.TemporaryDirectory() as d:
        torch.export.save(exported, f"{d}/model.pt2")
        pack(f"{d}/model.pt2", here / f"{name}.pt2")
    inputs = {k: v.double() if v.is_floating_point() else v for k, v in inputs.items()}
    with torch.no_grad():
        logits = model.double()(*inputs.values()).flatten().tolist()
    golden = {k: v.flatten().tolist() for k, v in inputs.items()}
    golden["logits"] = [float(f"{x:.12g}") for x in logits]
    (here / f"{name}_golden.json").write_text(json.dumps(golden) + "\n")


def main():
    torch.manual_seed(0)
    idx = torch.tensor([(i * 7 + 3) % V for i in range(B * T)]).view(B, T)
    write("from_torch", Model(), {"idx": idx})
    model = Match()
    with torch.no_grad():
        for block in model.blocks:
            block.norm.running_mean.copy_(torch.linspace(-1, 1, 16))
            block.norm.running_var.copy_(torch.linspace(0.5, 2, 16))
    b, t = 5, 7
    image = (torch.arange(b * 3 * 144) * 37 % 65 / 32 - 1).view(b, 3, 12, 12)
    idx = (torch.arange(b * t) * 5 % 11 + 1).view(b, t)  # Some rows have two largest.
    mask = (torch.arange(t) < torch.tensor([7, 3, 5, 0, 2])[:, None]).long()
    write("from_torch_image", model, {"x": image, "idx": idx, "mask": mask})


if __name__ == "__main__":
    main()
