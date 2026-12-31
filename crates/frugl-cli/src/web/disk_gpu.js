  // The memory through which the weights go to the chip, a part at a time.
  const stages = [1, 2, 3].map(() => buffer(64 << 20, MAP_WRITE | COPY_SRC));
  let turn = 0, stage, space, filled, encoder, pass;
  const start = async () => {
    stage = stages[turn++ % stages.length];
    await stage.mapAsync(GPUMapMode.WRITE);
    [space, filled, encoder] = [new Uint8Array(stage.getMappedRange()), 0, device.createCommandEncoder()];
  };
  const copy = (...what) => {
    pass?.end();
    pass = undefined;
    encoder.copyBufferToBuffer(...what);
  };
  const submit = () => {
    pass?.end();
    pass = undefined;
    stage.unmap();
    queue.submit([encoder.finish()]);
  };
  // Sends `size` bytes to the arena. `put` stores those from `at` on in a part of the memory.
  const send = async (to, size, put) => {
    for (let at = 0; at < size;) {
      if (filled === space.length) {
        submit();
        await start();
      }
      const n = Math.min(size - at, space.length - filled), whole = Math.ceil(n / 4) * 4;
      put(space.subarray(filled, filled + n), at);
      copy(stage, filled, arena, to + at, whole);
      filled += whole, at += n;
    }
  };
  // Brings `each` bytes from every place `from` on the disk, one after another.
  const bring = (to, from, each) => send(to, from.length * each, (part, at) => {
    for (let done = 0; done < part.length;) {
      const row = Math.floor((at + done) / each), skip = at + done - row * each;
      const n = Math.min(each - skip, part.length - done);
      weights.read(part.subarray(done, done += n), from[row] + skip);
    }
  });
  // Brings the experts that the next kernels pick and tells them the slot of
  // each. Those that were not used for the longest time make room.
  const slotOf = new Map(), picked = buffer(1 << 16, COPY_DST | MAP_READ);
  const keep = async (at, stride, batch, first, bound, to) => {
    const size = 4 * ((batch - 1) * stride + 1);
    copy(arena, at, picked, 0, size);
    submit();
    const got = new Int32Array(await read(picked, size));
    await start();
    const want = Array.from({ length: batch }, (_, p) => got[p * stride]);
    if (want.some((e) => !(e >= 0 && e < bound))) throw new RangeError("the model has no numbers for one of these tokens");
    const use = (e, slot) => (slotOf.delete(e), slotOf.set(e, slot));
    for (const e of want) if (slotOf.has(first + e)) use(first + e, slotOf.get(first + e));
    for (const e of want.map((e) => first + e)) {
      if (slotOf.has(e)) continue;
      let slot = slotOf.size;
      if (slot === experts.slots) {
        const [oldest] = slotOf.keys();
        slot = slotOf.get(oldest);
        slotOf.delete(oldest);
      }
      use(e, slot);
      for (const [from, to, each] of experts.tables) await bring(to + slot * each, [from + e * each], each);
    }
    const slots = new Uint8Array(new Int32Array(want.map((e) => slotOf.get(first + e))).buffer);
    await send(to, slots.length, (part, at) => part.set(slots.subarray(at, at + part.length)));
  };
