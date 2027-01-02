"""Trains small PyTorch models with frugl and without. See pytorch.rs."""

import copy
import gc
import importlib
import os
import sys
import tempfile
import warnings
from unittest import mock

import frugl
import torch
import torch.nn.functional as F
from torch import nn

warnings.filterwarnings("ignore")
torch.manual_seed(0)


class Fn(nn.Module):
    """A function of the input and of parameters of the given shapes."""

    def __init__(self, f, *shapes):
        super().__init__()
        self.f = f
        self.p = nn.ParameterList(nn.Parameter(torch.randn(s)) for s in shapes)

    def forward(self, x):
        return self.f(x, *self.p)


class First(nn.Module):
    """A module whose output is the first value that `m` gives."""

    def __init__(self, m, n=1):
        super().__init__()
        self.m, self.n = m, n

    def forward(self, x):
        return self.m(*[x] * self.n)[0]


class Second(nn.Module):
    def forward(self, x):
        return x[0].nan_to_num(neginf=0) + x[1]


def after(m, *more):
    """`more` after a convolution, so that they have an input with a gradient."""
    return nn.Sequential(nn.Conv2d(3, 4, 1), m, *more)


def set_places(x, a):
    y = (x * a).clone()
    y[:, 0] = a[0]
    y[1:3] = x[:2]
    y[:, AT[0, :2]] = a[:, :2]
    y[::2] = y[::2] * 3
    return y


r = torch.randn
INF = float("inf")
AT = torch.tensor([[5, 0, 2, 1], [3, 1, 0, 4], [2, 2, 3, 5]])
LABELS = torch.tensor([0, 1, 2, 3, 3, 1])
PICTURE = r(2, 3, 9, 8)
LAST = torch.channels_last

OPERATIONS = {
    "conv": (nn.Conv2d(3, 4, 3, padding=1), PICTURE),
    "conv, stride": (nn.Conv2d(3, 4, 3, stride=2, padding=1), PICTURE),
    "conv, dilation": (nn.Conv2d(3, 4, 3, dilation=(1, 2), padding=2), PICTURE),
    "conv, stride and dilation": (nn.Conv2d(3, 4, 3, dilation=2, stride=2, padding=2), PICTURE),
    "conv, groups": (nn.Conv2d(4, 8, 3, groups=4, padding=1, bias=False), r(2, 4, 7, 7)),
    "conv1d": (nn.Conv1d(3, 5, 3, dilation=4, padding=8), r(2, 3, 20)),
    "conv, transposed": (nn.ConvTranspose2d(4, 3, 3, 2, 1, 1), r(2, 4, 5, 6)),
    "channels_last": (after(nn.BatchNorm2d(4)).to(memory_format=LAST), PICTURE.to(memory_format=LAST)),
    "max pool": (after(nn.MaxPool2d(3, 2, 1), nn.MaxPool2d(2, ceil_mode=True)), PICTURE),
    "max pool of -inf": (after(Fn(lambda x: x - INF), nn.MaxPool2d(3, 2, 1, return_indices=True), Second()), PICTURE),
    "mean pool": (after(nn.AvgPool2d(3, 2, 1), nn.AdaptiveAvgPool2d((5, 1))), PICTURE),
    "mean pool, sizes": (
        after(nn.AvgPool2d(3, 2, 1, count_include_pad=False), nn.AvgPool2d(2, ceil_mode=True)),
        PICTURE,
    ),
    "mean pool, a border": (after(nn.AvgPool2d(3, 2, 1, ceil_mode=True)), PICTURE),
    "mean pool, 1d": (nn.Sequential(nn.Conv1d(3, 4, 1), nn.AvgPool1d(3, 2, 1)), r(2, 3, 10)),
    "mirror": (after(nn.ReflectionPad2d((1, 2, 3, 0)), nn.ReplicationPad2d((0, 2, 1, 1))), PICTURE),
    "upsample": (after(nn.Upsample(scale_factor=2), nn.Upsample(scale_factor=2, mode="bilinear")), PICTURE),
    "batch norm": (after(nn.BatchNorm2d(4)), PICTURE),
    "group norm": (after(nn.GroupNorm(2, 4)), PICTURE),
    "layer norm": (nn.Sequential(nn.LayerNorm([4, 5]), nn.RMSNorm(5)), r(3, 4, 5)),
    "weight norm": (nn.utils.parametrizations.weight_norm(nn.Linear(5, 6)), r(3, 5)),
    "lstm": (First(nn.LSTM(4, 5, 2, batch_first=True)), r(3, 4, 4)),
    "lstm, a small batch": (First(nn.LSTM(4, 60, 2)), r(6, 2, 4)),
    "lstm, dropout": (First(nn.LSTM(4, 5, 3, dropout=0.4, bidirectional=True)), r(3, 4, 4)),
    "gru": (First(nn.GRU(4, 5)), r(3, 4, 4)),
    "attention": (First(nn.MultiheadAttention(6, 2, batch_first=True), 3), r(2, 4, 6)),
    "transformer": (nn.TransformerEncoderLayer(6, 2, 8, 0.1, batch_first=True), r(2, 4, 6)),
    "gelu": (nn.Sequential(nn.Linear(6, 7), nn.GELU(), nn.Linear(7, 7), nn.GELU("tanh")), 3 * r(5, 6)),
    "activations": (
        Fn(
            lambda x, a: sum(
                f(x * a)
                for f in (F.silu, F.relu, F.elu, F.leaky_relu, F.hardtanh, F.softplus, F.mish)
                + (F.hardswish, F.logsigmoid, torch.erf, torch.tanh, torch.sigmoid)
            ),
            6,
        ),
        2 * r(5, 6),
    ),
    "math": (
        Fn(
            lambda x, a: torch.sin(x * a) + torch.cos(a) * x + (x * a).abs().sqrt() + (a * a + 1).log()
            + (a * a + 1).rsqrt() + 1 / (a * a + 1) + (x * a) ** 3 + (a * a + 1) ** 1.5 + 2**a
            + (x * a * 1e-3).expm1() + (x * a * 1e-5).abs().log1p(),
            6,
        ),
        r(5, 6),
    ),
    "rounding": (Fn(lambda x, a: x * a - (x * 9).floor() * a + (a * 9).ceil() + (x * 9).trunc(), 6), r(5, 6)),
    "largest": (
        Fn(
            lambda x, a: torch.maximum(x, a) + torch.minimum(x * a, a) + (x * a).max(-1, keepdim=True)[0]
            + (x * a).min(0)[0] + (x * a).amax(1, keepdim=True) + (x * a).clamp(-0.5, 0.7),
            6,
        ),
        r(5, 6),
    ),
    "nan": (
        Fn(lambda x, a: torch.maximum(x / x, a) * 0 + (x * a).amax(1, keepdim=True), 4),
        torch.tensor([[1, 0, 2, 3.0], [1, 2, 3, 4]]),
    ),
    "largest, several": (Fn(lambda x, a: (x * a).topk(3, 0, largest=False)[0] + (x * a).topk(3, 0)[0], 6), r(5, 6)),
    "largest, with a mask": (
        Fn(lambda x, a: (x * a).topk(4)[0].nan_to_num(neginf=0) + (x * a).topk(4)[1], 6),
        torch.tensor([[1.0, 5, INF, INF, INF, INF], [3, INF, 1, 2, INF, 7]]).neg(),
    ),
    "sums so far": (Fn(lambda x, a: (x * a).cumsum(0) + (x > 0).cumsum(1), 6), r(5, 6)),
    "small chances": (
        Fn(lambda x, a: torch.sigmoid(x * a).log() + torch.erf(x * a * 1e-4) * 1e4, 4),
        torch.tensor([[-30.0, -17, -2, 5]]),
    ),
    "sums": (
        Fn(
            lambda x, a: (x * a).var(-1) + (x * a).std(1) + (x * a).mean(1) + (x * a).sum(1)
            + (x * a).norm(dim=1) + (x * a).logsumexp(1),
            6,
        ),
        r(5, 6),
    ),
    "index": (Fn(lambda x, a: a[x] + a[x - 6] + a[:, 1][x][..., None] + a[x, AT][..., None], (6, 6)), AT),
    "integers": (Fn(lambda x, a: a[(x - 9) % 6] + a[x * 7 // 9] + a[torch.div(x - 5, 2, rounding_mode="trunc")], (6, 6)), AT),
    "bytes": (Fn(lambda x, a: a * (1.0 * x).byte() + a * ((x == 3).byte() + 1), (3, 4)), AT),
    "a long sum": (Fn(lambda x, a: ((x + 1) * a).mean() + (x + 1).sum() * a, 1), torch.zeros(3, 6_000_001)),
    "gather": (Fn(lambda x, a: a.gather(1, x) + a.scatter_add(0, x, a[:3])[:3], (6, 4)), AT % 4),
    "write": (Fn(set_places, (6, 6)), r(6, 6)),
    "mask": (Fn(lambda x, a: (x * a).masked_fill(x > 0, 2.0) + torch.where(x > 0.3, a, x).tril(), (6, 6)), r(6, 6)),
    "views": (
        Fn(
            lambda x, a: (x * a)[::2, 1:].flatten().sum() + torch.stack([x * a, a], 1)[:, 1].T
            + torch.cat([a, x * a], 0)[1:7] + (x * a).flip(0) + a.repeat(2, 1)[3:9] + (x * a).roll(1, 0)
            + F.pad(a * x, (-1, 1, 2, -2), value=1.5),
            (6, 6),
        ),
        r(6, 6),
    ),
    "softmax": (Fn(lambda x, a: (x * a).softmax(0) + (x * a).log_softmax(1), 6), r(4, 5, 6)),
    "cross entropy": (
        Fn(
            lambda x, a: F.cross_entropy(a, x, ignore_index=3, label_smoothing=0.1)
            + F.cross_entropy(a, x, weight=torch.arange(4.0) + 1),
            (6, 4),
        ),
        LABELS,
    ),
    "losses": (
        Fn(
            lambda x, a: F.mse_loss(a, x) + F.l1_loss(a, x) + F.smooth_l1_loss(a, x) + F.huber_loss(a, x)
            + F.binary_cross_entropy_with_logits(a, (x > 0).float())
            + F.kl_div(a.log_softmax(1), x.softmax(1), reduction="batchmean"),
            (6, 4),
        ),
        r(6, 4),
    ),
    "embedding": (nn.Embedding(7, 5, padding_idx=2), AT),
    "dropout": (Fn(lambda x, a: F.dropout(x @ a, 0.3) + F.dropout((x @ a).transpose(0, 1), 0.3).T, (6, 50)), r(5, 6)),
    "noise": (Fn(lambda x, a: torch.rand_like(x) * a + torch.randn(5, 6) * x, 6), r(5, 6)),
}  # fmt: skip


def results(m, f, x):
    """What `f`, which is `m`, gives for `x` and the gradients of a loss."""
    x = x.clone().requires_grad_() if x.is_floating_point() else x
    torch.manual_seed(1)
    y = f(x)
    (y * torch.randn(y.shape)).sum().backward()
    return [y.detach(), x.grad, *(p.grad for p in m.parameters()), *(b.float() for b in m.buffers())]


def operations():
    for name, (m, x) in OPERATIONS.items():
        torch._dynamo.reset()
        other = copy.deepcopy(m)
        steps = len(frugl.summary())
        want, got = results(m, m, x), results(other, frugl.compile(other), x)
        assert len(frugl.summary()) == steps + 1, name
        most = max(float(t.nan_to_num().abs().max()) for t in want if t is not None)
        for i, (a, b) in enumerate(zip(want, got)):
            assert (a is None) == (b is None), f"{name}: result {i}"
            if a is not None:
                assert torch.equal(a.isnan(), b.isnan()), f"{name}: result {i}"
                a, b = a.nan_to_num(), b.nan_to_num()
                far = float((a - b).abs().max()) / (float(a.abs().max()) + 0.02 * most)
                assert far < 1e-4, f"{name}: result {i} is off by {far}"


def net():
    torch.manual_seed(0)
    sizes = (64, 256, 256, 256, 4)
    layers = [nn.Sequential(nn.Linear(a, b), nn.Tanh()) for a, b in zip(sizes, sizes[1:])]
    return nn.Sequential(*layers)


X, Y = r(2048, 64), torch.randint(0, 4, (2048,))


def train(model, batches=1):
    optimizer = torch.optim.Adam(model.parameters())
    for _ in range(3):
        optimizer.zero_grad()
        for i in range(batches):
            (F.cross_entropy(model(X + i), Y) / batches).backward()
        optimizer.step()
    return [p.detach() for p in model.parameters()]


def close(a, b):
    return all(float((x - y).abs().max()) < 1e-5 for x, y in zip(a, b))


def fails(kind, *words):
    """Checks that the block raises `kind` and says `words`. Gives a list for the text."""

    class Check:
        def __enter__(self):
            self.said = []
            return self.said

        def __exit__(self, got, e, _):
            assert got is not None, f"no error with {words}"
            assert issubclass(got, kind), repr(e)
            assert all(w in str(e) for w in words), str(e)
            self.said.append(str(e))
            return True

    return Check()


def script():
    plain = train(net())
    assert close(plain, train(frugl.compile(net())))
    free = frugl.summary()[-1]
    assert free["more_work"] == 0

    # Less memory and the same numbers.
    budget = free["promised"] * 9 // 10
    assert close(plain, train(frugl.compile(net(), budget=budget)))
    small = frugl.summary()[-1]
    assert small["promised"] <= budget and small["more_work"] > 0, small
    with fails(MemoryError, "does not fit in 2.00 MiB", "The least that frugl found is"):
        train(frugl.compile(net(), budget="2MiB"))
    with fails(ValueError, 'budget="6GiB"'):
        frugl.compile(net(), budget="six")

    # The gradients of several batches.
    plain = train(net(), batches=3)
    assert close(plain, train(frugl.compile(net()), batches=3))
    with fails(MemoryError, "gradients", "accumulate=True"):
        train(frugl.compile(net(), budget=small["promised"]), batches=3)
    more = frugl.compile(net(), budget=budget, accumulate=True)
    assert close(plain, train(more, batches=3))

    # A saved file fits the model with and without frugl.
    saved, model = net().state_dict(), net()
    compiled = frugl.compile(model)
    assert list(compiled.state_dict()) == list(saved) == list(nn.ModuleList([compiled])[0].state_dict())
    compiled.load_state_dict({k: v + 1 for k, v in saved.items()})
    assert all(torch.equal(v + 1, model.state_dict()[k]) for k, v in saved.items())

    # The loss can be a part of the step.
    a, b = net(), net()
    step = frugl.compile(lambda x, y: F.cross_entropy(b(x), y))
    step(X, Y).backward()
    F.cross_entropy(a(X), Y).backward()
    assert close([p.grad for p in a.parameters()], [p.grad for p in b.parameters()])

    # Without gradients it is PyTorch.
    with torch.no_grad():
        assert torch.equal(frugl.compile(net())(X), net()(X))

    # What would give a wrong number is an error.
    model = frugl.compile(net())
    loss = model(X).sum()
    with torch.no_grad():
        list(model.parameters())[2].add_(1)
    with fails(RuntimeError, "changed in place"):
        loss.backward()
    loss = model(X).sum()
    loss.backward(retain_graph=True)
    with fails(RuntimeError, "once"):
        loss.backward()
    with fails(IndexError, "out of range"):
        frugl.compile(nn.Embedding(9, 4))(torch.tensor([3, 9]))
    with fails(IndexError, "a label"):
        frugl.compile(lambda a: F.cross_entropy(a, torch.full((6,), 7)))(r(6, 4).requires_grad_())
    with fails(IndexError, "32 bits"):
        frugl.compile(Fn(lambda x, a: (x * x).float() * a, 1))(torch.tensor([10**5]))
    with fails(IndexError, "fit its type"):
        frugl.compile(Fn(lambda x, a: (x * 2).float() * a, 1))(torch.tensor([200], dtype=torch.uint8))
    with fails(Exception, "reduce='multiply'"):
        frugl.compile(Fn(lambda x, a: torch.scatter(x, 1, AT, x[:3, :4], reduce="multiply") * a, 6))(r(6, 6))
    with fails(Exception, "the bits of one type as another"):
        frugl.compile(Fn(lambda x, a: x.view(torch.uint8) * a, 1))(torch.tensor([-1], dtype=torch.int8))
    g, n = frugl.ops.Builder(), 2**15
    x = frugl.ops.Value("x", (2, 1, n, n), "f32")
    half = [frugl.ops.Value("", (2, 1, n // 2, n // 2), kind) for kind in ("f32", "i32")]
    two = dict(kernel_size=[2, 2], stride=[2, 2], padding=[0, 0], dilation=[1, 1], ceil_mode=False)
    with fails(Exception, "2^31 elements"):
        frugl.ops.LOWER["max_pool2d_with_indices"](g, frugl.ops.Args(self=x, **two), half)
    with fails(Exception, "the number 300"):
        frugl.compile(Fn(lambda x, a: torch.full((1,), 300).to(torch.uint8) * a * x, 1))(r(1))
    with fails(Exception, "_linalg_svd", "pytorch.py", "torch.linalg.svd(x @ a)"):
        frugl.compile(Fn(lambda x, a: torch.linalg.svd(x @ a)[1], (64, 4)))(X)
    with fails(Exception, "torch.bfloat16", "autocast"), torch.autocast("cpu", torch.bfloat16):
        frugl.compile(net())(X)


class Lookahead(torch.optim.Optimizer):
    """An optimizer that holds another one."""

    def __init__(self, base):
        self.base = base
        super().__init__(base.param_groups, {})

    def step(self, closure=None):
        self.base.step(closure)


class Average(nn.Module):
    """Changes a large buffer whose old value the backward pass needs."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.register_buffer("b", r(512, 1024))
        self.a, self.c = nn.Parameter(torch.ones(1024)), nn.Parameter(torch.ones(1024))

    def forward(self, x):
        with torch.no_grad():
            k = self.b.sin()
            self.b.mul_(0.9).add_(x, alpha=0.1)
        h = ((x * self.a * k).tanh() * self.c * k).tanh()
        return (h * self.a * k.cos()).pow(2).mean()


def promises():
    """What the promise counts and what keeps it."""

    # To count what an optimizer takes must not train the weights.
    def ahead(wrap):
        model = net()
        given, opt = wrap(model), Lookahead(torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9))
        for _ in range(3):
            loss = F.cross_entropy(given(X), Y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        return list(model.parameters())

    assert close(ahead(lambda m: m), ahead(frugl.compile))

    # The statistics of a batch norm are not what goes into the loss.
    def dense(*norm):
        model = frugl.compile(nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), *norm, nn.Conv2d(16, 21, 1)))
        F.cross_entropy(model(r(2, 3, 64, 64)), torch.randint(0, 21, (2, 64, 64))).backward()
        return frugl.summary()[-1]["promised"]

    # The batch norm itself keeps a few tensors of 16 channels.
    plain, picture = dense(), 4 * 2 * 16 * 64 * 64
    assert plain <= dense(nn.BatchNorm2d(16)) < plain + 4 * picture

    # An optimizer after the first step counts with all that its step takes,
    # and a script that goes on after the error gets it again.
    def late(budget=None):
        model = net()
        given = frugl.compile(model, budget=budget)
        given(X).sum().backward()
        first = frugl.summary()[-1]["promised"]
        opt = torch.optim.LBFGS(model.parameters(), history_size=1)
        model.zero_grad()
        for _ in range(3 if budget else 1):
            if budget:
                with fails(MemoryError, "the optimizer takes more"):
                    given(X)
            else:
                given(X).sum().backward()
        del opt
        return first, frugl.summary()[-1]["promised"]

    first, more = late()
    size = sum(p.nbytes for p in net().parameters())
    assert more >= (8 + 5) * size and more > first
    late(first + 1000)

    # The step wants the old value of a buffer after the model changed it.
    x = r(512, 1024)
    want = Average()
    want(x).backward()
    with fails(MemoryError) as said:
        frugl.compile(Average(), budget=1)(x)
    least = float(said[0].split("found is ")[1].split()[0])
    for more in (0.1, 1, 2, 4):
        model = Average()
        frugl.compile(model, budget=int((least + more) * 2**20))(x).backward()
        assert close([want.a.grad, want.c.grad, want.b], [model.a.grad, model.c.grad, model.b])

    # A step goes with its model.
    del model
    torch._dynamo.reset()
    gc.collect()
    assert not any(type(o) is frugl.run.Compiled for o in gc.get_objects())


def install():
    """What a new user can meet."""
    with tempfile.TemporaryDirectory() as folder:
        own = os.path.join(folder, "frugl.exe")
        open(own, "w").close()
        # Only the folder of `pip install --user` has it, as on Windows.
        scripts = lambda name, scheme=None: folder if scheme else os.path.join(folder, "none")
        with (
            mock.patch.dict(os.environ, {"PATH": ""}),
            mock.patch("sysconfig.get_path", scripts),
            mock.patch("sysconfig.get_config_var", lambda name: ".exe"),
        ):
            del os.environ["FRUGL"]
            assert frugl.run.command() == own
    with mock.patch("torch.__version__", "2.15.1+cpu"), fails(ImportError, "2.15.1", "torch==2.16.0"):
        importlib.reload(frugl)


{"operations": operations, "script": script, "promises": promises, "install": install}[sys.argv[1]]()
