"""Exports a small model with torch.export, for the checks in
crates/frugl-train/tests/from_torch.rs.

    python from_torch_reference.py

Writes from_torch.pt2, the exported model, and from_torch_golden.json
with the tokens `idx` of a batch and the `logits` that PyTorch computes
for it in f64.
Needs torch 2.9 or newer.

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


def main():
    here = pathlib.Path(__file__).resolve().parent
    torch.manual_seed(0)
    model = Model().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.copy_((p * 16).round() / 16)  # Short numbers make a small file.
    idx = torch.tensor([(i * 7 + 3) % V for i in range(B * T)]).view(B, T)
    exported = torch.export.export(model, (idx,))
    with tempfile.TemporaryDirectory() as d:
        torch.export.save(exported, f"{d}/model.pt2")
        pack(f"{d}/model.pt2", here / "from_torch.pt2")
    with torch.no_grad():
        logits = model.double()(idx).flatten().tolist()
    golden = {"idx": idx.flatten().tolist(), "logits": [float(f"{x:.12g}") for x in logits]}
    (here / "from_torch_golden.json").write_text(json.dumps(golden) + "\n")


if __name__ == "__main__":
    main()
