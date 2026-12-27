// pipeline 0, 1 workgroups, at [80, 224, 144, 16, 208, 112, 176, 48]

// pipeline 0
@group(0) @binding(0) var<storage, read_write> mem: array<u32>;
fn word(i: i32) -> u32 { return mem[i]; }
fn put(i: i32, v: u32) { mem[i] = v; }

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) w: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>,
    @builtin(local_invocation_index) l: u32) {
  let t = i32((w.y * nw.x + w.x) * 64u + l);
  if (t >= 32) { return; }
  let b0 = at(0u);
  let b1 = at(1u);
  let b2 = at(2u);
  let b3 = at(3u);
  let b4 = at(4u);
  let b5 = at(5u);
  let b6 = at(6u);
  let b7 = at(7u);
  let i0 = t / 8;
  let i1 = t % 8;
  let r0 = bitcast<f32>(word(b0 + i0 * 8 + i1));
  let r1 = bitcast<f32>(word(b1));
  let r2 = r0 * r1;
  let r3 = bitcast<f32>(word(b2 + i0 * 8 + i1));
  let r4 = r2 + r3;
  put(b0 + i0 * 8 + i1, bitcast<u32>(r4));
  let r5 = bitcast<f32>(word(b3 + i0 * 8 + i1));
  let r6 = bitcast<f32>(word(b0 + i0 * 8 + i1));
  let r7 = bitcast<f32>(word(b4));
  let r8 = r6 * r7;
  let r9 = r5 - r8;
  put(b3 + i0 * 8 + i1, bitcast<u32>(r9));
  let r10 = bitcast<f32>(word(b5 + i0 * 8 + i1));
  let r11 = bitcast<f32>(word(b1));
  let r12 = r10 * r11;
  let r13 = bitcast<f32>(word(b6 + i0 * 8 + i1));
  let r14 = r12 + r13;
  put(b5 + i0 * 8 + i1, bitcast<u32>(r14));
  let r15 = bitcast<f32>(word(b7 + i0 * 8 + i1));
  let r16 = bitcast<f32>(word(b5 + i0 * 8 + i1));
  let r17 = bitcast<f32>(word(b4));
  let r18 = r16 * r17;
  let r19 = r15 - r18;
  put(b7 + i0 * 8 + i1, bitcast<u32>(r19));
}

