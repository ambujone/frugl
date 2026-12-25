
    /** As `train`, on the graphics chip through WebGPU. It gives a promise.
     * Wait for it before you use the model again. Then `predict`, `save` and
     * `load` work as after `train`. If it fails, for example because the
     * browser has no WebGPU, the model is as before and `train` still works. */
    async trainOnGpu(rows, steps = 1) {
      if (busy) throw new Error("trainOnGpu still runs: wait for its promise before you call it again");
      checkRows(rows, steps);
      busy = true;
      const run = new BigUint64Array(memory, c.piece(1), 2), [seed, before] = run;
      try {
        const g = await (gpu ??= openGpu(JSON.parse(new TextDecoder().decode(section("gpu")))));
        const inputs = { idx, tgt, mask }, params = pieces.slice(2);
        const scalars = { seed: () => Number(seed & 0xffffffn), step: () => Number(run[1]) };
        params.forEach((p, i) => g.write(g.kept[i], p));
        let loss;
        for (let s = 1; s <= steps; s++) {
          fill(rows);
          run[1]++;
          for (const [at, name] of g.inputs) g.write(at, inputs[name]);
          for (const [at, value] of g.scalars) g.write(at, new Float32Array([scalars[value]?.() ?? value]));
          g.step();
          if (s % g.room === 0 || s === steps) loss = await g.losses();
        }
        const trained = await g.params();
        params.forEach((p, i) => p.set(new Uint8Array(trained, g.kept[i], p.length)));
        return loss;
      } catch (e) {
        run[1] = before;
        gpu = null;
        throw e;
      } finally {
        busy = false;
      }
    },
