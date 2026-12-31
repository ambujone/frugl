    step() {
      const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
      kernels.forEach(([pipeline, groups], i) => {
        pass.setPipeline(compiled[pipeline]);
        pass.setBindGroup(0, group, [row * i]);
        // At most 65535 workgroups fit in one direction.
        if (groups > 65535) pass.dispatchWorkgroups(65535, Math.ceil(groups / 65535));
        else pass.dispatchWorkgroups(groups);
      });
      pass.end();
      encoder.copyBufferToBuffer(arena, loss, seen, 8 * steps, 4);
      encoder.copyBufferToBuffer(arena, 0, seen, 8 * steps + 4, 4);
      queue.submit([encoder.finish()]);
      steps++;
    },
