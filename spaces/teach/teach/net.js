// Lets talk.js and talk-worker.js use the modules that `frugl build --target web` writes.
// nets.look(seed) and nets.count(seed) give a new model that starts from the random numbers of the seed.
"use strict";
const Nets = (() => {
  const { WORDS, LINE } = Talk, WIDTH = 32, STATES = 2;
  // A module loads its .wasm for each new model. The page keeps the file, so it goes on without a network.
  const files = new Map(), load = self.fetch.bind(self);
  self.fetch = async (url) => {
    const key = String(url);
    if (!files.has(key)) {
      const r = await load(url);
      if (!r.ok) return r;
      files.set(key, await r.arrayBuffer());
    }
    return new Response(files.get(key));
  };

  // count: how many numbers the model learns. In a saved model they stand before the two states of AdamW.
  function net(model, count) {
    const batch = 8, size = batch * LINE, memory = { buffer: new ArrayBuffer(4 * (size * (2 + WORDS) + count)) };
    const idx = new Int32Array(memory.buffer, 0, size), tgt = new Int32Array(memory.buffer, 4 * size, size), scores = new Float32Array(memory.buffer, 8 * size, size * WORDS), numbers = new Uint8Array(memory.buffer, scores.byteOffset + scores.byteLength);
    const start = (saved) => saved.length - 4 * count * (1 + STATES);
    return {
      memory,
      init: () => 0,
      sync() {},
      idx_ptr: () => idx.byteOffset,
      tgt_ptr: () => tgt.byteOffset,
      count: () => count,
      // The program has the learning rate of each step.
      step: () => model.train(Array.from({ length: batch }, (_, i) => [...idx.subarray(i * LINE, (i + 1) * LINE), tgt[(i + 1) * LINE - 1]])),
      // The scores after the last word of each row. Sign 0 stands only at the start of a row and after its end.
      forward() {
        for (let i = 0; i < batch; i++) {
          const row = idx.subarray(i * LINE, (i + 1) * LINE), last = row.findLastIndex((k) => k !== 0);
          if (last >= 0) scores.set(model.predict(row.subarray(0, last + 1)), (i * LINE + last) * WORDS);
        }
        return scores.byteOffset;
      },
      // A copy. put() is the way to change them.
      numbers() { const saved = model.save(), at = start(saved); numbers.set(saved.subarray(at, at + 4 * count)); return numbers.byteOffset; },
      put(all) {
        const saved = model.save();
        saved.set(new Uint8Array(all.buffer, all.byteOffset, all.byteLength), start(saved));
        model.load(saved);
      },
    };
  }

  return async () => {
    const [count, look] = await Promise.all([import("./count.js"), import("./look.js")]), words = 2 * WORDS * WIDTH;
    const nets = { count: async (seed) => net(await count.create(seed), words + WIDTH), look: async (seed) => net(await look.create(seed), words + 2 * WIDTH + 4 * WIDTH * WIDTH) };
    await Promise.all([nets.count(0), nets.look(0)]);
    return nets;
  };
})();
