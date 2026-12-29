//! The graphs of an attention that reads a prompt and of attentions that
//! learn with masks of their own.

/// A prompt of `t` new tokens over an f16 cache of `keys`, in 2 batches of
/// `heads` heads that share the keys, whose queries and keys come in two
/// halves of 16 and 8 values as RoPE makes them. A token sees itself, the
/// `window` - 1 before it and the `ahead` after it that the cache holds.
pub fn attention(t: usize, heads: usize, keys: usize, window: usize, ahead: usize) -> String {
    let all = format!("2,{heads},{t},{keys}");
    let half = |i: usize, k: usize| {
        format!(
            "input q{i}: f32[2,{heads},{t},{k}]\ninput k{i}: f32[2,1,{keys},{k}]\n\
             %q{i} = input(q{i}) : f32[2,{heads},{t},{k}]\n\
             %k{i} = input(k{i}) : f32[2,1,{keys},{k}]\n\
             %h{i} = cast(%k{i}) : f16[2,1,{keys},{k}]\n\
             %w{i} = cast(%h{i}) : f32[2,1,{keys},{k}]\n\
             %b{i} = broadcast(%w{i}) : f32[2,{heads},{keys},{k}]\n\
             %s{i} = matmul(%q{i}, %b{i}, tb) : f32[{all}]\n"
        )
    };
    let halves = half(0, 16) + &half(1, 8);
    let (inputs, nodes): (Vec<&str>, Vec<&str>) =
        halves.lines().partition(|l| l.starts_with("input"));
    format!(
        "{}\ninput v: f32[2,1,{keys},40]\ninput pos: i32[1]\n{}\n\
         %v = input(v) : f32[2,1,{keys},40]\n\
         %vh = cast(%v) : f16[2,1,{keys},40]\n\
         %vw = cast(%vh) : f32[2,1,{keys},40]\n\
         %vb = broadcast(%vw) : f32[2,{heads},{keys},40]\n\
         %pos = input(pos) : i32[1]\n\
         %at = cast(%pos) : f32[1]\n\
         %row = iota(axis=0) : f32[{t},{keys}]\n\
         %key = iota(axis=1) : f32[{t},{keys}]\n\
         %from = broadcast(%at) : f32[{t},{keys}]\n\
         %own = add(%row, %from) : f32[{t},{keys}]\n\
         %ahead = const({ahead}) : f32[{t},{keys}]\n\
         %seen = add(%own, %ahead) : f32[{t},{keys}]\n\
         %past = le(%key, %seen) : bool[{t},{keys}]\n\
         %width = const({window}) : f32[{t},{keys}]\n\
         %end = add(%key, %width) : f32[{t},{keys}]\n\
         %near = lt(%own, %end) : bool[{t},{keys}]\n\
         %no = const(0) : bool[{t},{keys}]\n\
         %keep = where(%near, %past, %no) : bool[{t},{keys}]\n\
         %keeps = broadcast(%keep) : bool[{all}]\n\
         %more = const({}) : f32[1]\n\
         %stop = add(%at, %more) : f32[1]\n\
         %last = cast(%stop) : i32[1]\n\
         %count = iota(axis=3) : i32[{all}]\n\
         %until = broadcast(%last) : i32[{all}]\n\
         %filled = le(%count, %until) : bool[{all}]\n\
         %low = const(-inf) : f32[{all}]\n\
         %by = const(0.5) : f32[{all}]\n\
         %sum = add(%s0, %s1) : f32[{all}]\n\
         %s = mul(%sum, %by) : f32[{all}]\n\
         %m = where(%keeps, %s, %low) : f32[{all}]\n\
         %n = where(%filled, %m, %low) : f32[{all}]\n\
         %p = softmax(%n) : f32[{all}]\n\
         %o = matmul(%p, %vb) : f32[2,{heads},{t},40]\n\
         output o = %o\n",
        inputs.join("\n"),
        nodes.join("\n"),
        t - 1
    )
}

/// Two attentions of `t` tokens in 2 batches of 2 heads, whose loss trains
/// their weights. They share the keys, of `k` values, and the values, of `n`.
/// A token of the first sees those whose tiles of 64 have the same `tile` as
/// its own, and one of the second itself and those with the same `id`.
pub fn masked(t: usize, k: usize, n: usize) -> String {
    let all = format!("2,2,{t},{t}");
    let one = format!("2,1,{t},{t}");
    let c = 2 * (2 * k + k + n);
    let heads = |name: &str, first: usize, k: usize| {
        let to = first + 2 * k;
        format!(
            "%{name}0 = slice(%y, start=[0,0,{first}], end=[2,{t},{to}]) : f32[2,{t},{}]\n\
             %{name}1 = reshape(%{name}0) : f32[2,{t},2,{k}]\n\
             %{name} = permute(%{name}1, perm=[0,2,1,3]) : f32[2,2,{t},{k}]\n",
            2 * k
        )
    };
    let look = |i: usize, q: &str, mask: &str| {
        format!(
            "%s{i} = matmul(%{q}, %k, tb) : f32[{all}]\n\
             %z{i} = mul(%s{i}, %by) : f32[{all}]\n\
             %w{i} = where({mask}, %z{i}, %low) : f32[{all}]\n\
             %p{i} = softmax(%w{i}) : f32[{all}]\n\
             %o{i} = matmul(%p{i}, %v) : f32[2,2,{t},{n}]\n"
        )
    };
    let same = |name: &str, len: usize| {
        format!(
            "%{name} = input({name}) : i32[2,{len}]\n\
             %{name}q = reshape(%{name}) : i32[2,1,{len},1]\n\
             %{name}k = reshape(%{name}) : i32[2,1,1,{len}]\n\
             %{name}r = broadcast(%{name}q) : i32[2,1,{len},{len}]\n\
             %{name}c = broadcast(%{name}k) : i32[2,1,{len},{len}]\n\
             %{name}s = eq(%{name}r, %{name}c) : bool[2,1,{len},{len}]\n"
        )
    };
    let tiles = t / 64;
    format!(
        "param w: f32[{c},32] = normal(0.2)\ninput x: f32[2,{t},32]\n\
         input tile: i32[2,{tiles}]\ninput id: i32[2,{t}]\n\
         %x = input(x) : f32[2,{t},32]\n%w = param(w) : f32[{c},32]\n\
         %y = matmul(%x, %w, tb) : f32[2,{t},{c}]\n{}{}{}{}{}{}\
         %tile5 = reshape(%tiles) : bool[2,1,{tiles},1,{tiles},1]\n\
         %tile6 = broadcast(%tile5) : bool[2,1,{tiles},64,{tiles},64]\n\
         %one = reshape(%tile6) : bool[{one}]\n\
         %row = iota(axis=2) : i32[{one}]\n%col = iota(axis=3) : i32[{one}]\n\
         %self = eq(%row, %col) : bool[{one}]\n%yes = const(1) : bool[{one}]\n\
         %two = where(%self, %yes, %ids) : bool[{one}]\n\
         %ones = broadcast(%one) : bool[{all}]\n%twos = broadcast(%two) : bool[{all}]\n\
         %by = const(0.2) : f32[{all}]\n%low = const(-inf) : f32[{all}]\n{}{}\
         %o = add(%o0, %o1) : f32[2,2,{t},{n}]\n%sq = mul(%o, %o0) : f32[2,2,{t},{n}]\n\
         %loss = reduce_sum(%sq, axes=[0,1,2,3]) : f32[]\noutput loss = %loss\n",
        heads("q", 0, k),
        heads("r", 2 * k, k),
        heads("k", 4 * k, k),
        heads("v", 6 * k, n),
        same("tile", tiles),
        same("id", t),
        look(0, "q", "%ones"),
        look(1, "r", "%twos"),
    )
}
