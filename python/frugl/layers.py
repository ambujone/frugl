"""Where to cut a forward pass into the layers that frugl computes again.

frugl keeps the values that go from one layer to a later one and can compute
the others again in the backward pass. So a good cut has little that crosses
it, and a good layer has little that it needs inside."""

# These give another view of the memory of their input.
VIEWS = {
    "alias", "detach", "expand", "permute", "reshape", "select", "slice", "split", "split_with_sizes", "squeeze",
    "t", "transpose", "unbind", "unsqueeze", "view",
}  # fmt: skip


def layers(nodes, name_of, size_of, read_later):
    """The layer of each of `nodes`, the forward pass in order, so that what is
    kept between the layers and the most that one layer needs take the least
    together. `read_later` holds the nodes whose values the backward pass reads."""
    first, last, saved = {}, {}, set()
    base = {}
    for at, n in enumerate(nodes):
        known = [base[i] for i in n.all_input_nodes if i in base]
        for b in known:
            last[b] = at
        name = name_of(n)
        base[n] = known[0] if known and (name in VIEWS or name == "getitem") else n
        first.setdefault(base[n], at)
        last.setdefault(base[n], at)
        if n in read_later:
            saved.add(base[n])
    values = [(first[v], last[v], size_of(v), v in saved) for v in last if size_of(v)]
    # Cut `c` is before node `c`. Only those matter that less crosses than their neighbors.
    change = [0] * (len(nodes) + 2)
    for start, end, size, _ in values:
        change[start + 1] += size
        change[end + 1] -= size
    across, live = [], 0
    for c in range(len(nodes) + 1):
        live += change[c]
        across.append(live)
    cuts = [0]
    for c in range(1, len(nodes)):
        if across[c] < across[c - 1] or across[c] <= across[c + 1] and across[c] != across[c - 1]:
            cuts.append(c)
    cuts.append(len(nodes))
    starts = {}
    for start, end, size, keep in values:
        starts.setdefault(start, []).append((end, size, keep))

    # For each cut `p` the later cuts `c`, what crosses `c` of the values made
    # between both and what the backward pass needs of the others.
    table = []
    for k, p in enumerate(cuts):
        row, here, open_, inside = [], p, {}, 0
        for c in cuts[k + 1 :]:
            for at in range(here, c):
                for end, size, keep in starts.get(at, ()):
                    a, b = open_.get(end, (0, 0))
                    open_[end] = (a + size, b + size * keep)
            here = c
            for end in [e for e in open_ if e < c]:
                inside += open_.pop(end)[1]
            row.append((sum(a for a, _ in open_.values()), inside))
        table.append(row)

    def best(most):
        """The least that crosses if no layer needs more than `most` inside."""
        cost = [0] + [None] * (len(cuts) - 1)
        before = [None] * len(cuts)
        for k, row in enumerate(table):
            if cost[k] is None:
                continue
            for j, (new, inside) in enumerate(row, k + 1):
                if inside > most:
                    break
                if cost[j] is None or cost[k] + new < cost[j]:
                    cost[j], before[j] = cost[k] + new, k
        if cost[-1] is None:
            return None
        ends = [len(cuts) - 1]
        while before[ends[-1]] is not None:
            ends.append(before[ends[-1]])
        widest = max((table[a][b - a - 1][1] for b, a in zip(ends, ends[1:])), default=0)
        return cost[-1] + widest, [cuts[k] for k in ends[::-1]]

    whole = table[0][-1][1]
    tries = [best(whole * 0.8**k) for k in range(24)]
    chosen = min((t for t in tries if t), key=lambda t: t[0])[1]
    out, k = {}, 0
    for at, n in enumerate(nodes):
        while at >= chosen[k + 1]:
            k += 1
        out[n] = k
    return out
