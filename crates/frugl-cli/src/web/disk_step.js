    // The kernels run in order. What comes from the disk goes through memory
    // that the chip copies from, and kernels start when a part of it is full.
    // So this reads on for later kernels while the chip works.
    async step() {
      let k = 0, r = 0;
      await start();
      for (let i = 0; i < kernels.length; i++) {
        for (; reads[r]?.[0] === i; r++) {
          const [, to, from, each, input, rows] = reads[r];
          const place = (p) => {
            if (!(p >= 0 && p < rows)) throw new RangeError("the model has no numbers for one of these tokens");
            return from + p * each;
          };
          await bring(to, input < 0 ? [from] : Array.from(picks(input), place), each);
        }
        if (calls[k]?.[0] === i) await keep(...calls[k++].slice(1));
        const [pipeline, groups] = kernels[i];
        pass ??= encoder.beginComputePass();
        pass.setPipeline(compiled[pipeline]);
        pass.setBindGroup(0, group, [row * i]);
        if (groups > 65535) pass.dispatchWorkgroups(65535, Math.ceil(groups / 65535));
        else pass.dispatchWorkgroups(groups);
      }
      copy(arena, loss, seen, 8 * steps, 4);
      copy(arena, 0, seen, 8 * steps + 4, 4);
      submit();
      steps++;
    },
    /** Brings weights from the disk to the arena, each as its place there, its place on the disk and its bytes. */
    async fill(all) {
      await start();
      for (const [to, from, size] of all) await bring(to, [from], size);
      submit();
    },
    /** Sets all bytes of these places to 0. */
    clear(places) {
      const encoder = device.createCommandEncoder();
      for (const [at, size] of places) encoder.clearBuffer(arena, at, Math.ceil(size / 4) * 4);
      queue.submit([encoder.finish()]);
    },
