//! The graph of an attention that reads a prompt.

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
