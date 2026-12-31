
// Compiles the step for the graphics chip and gives what trainOnGpu calls.
// Everything that a step reads or writes is in one buffer.
async function openGpu(step, weights, picks) {
  const { bytes } = step;
  const adapter = await globalThis.navigator?.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("this browser has no WebGPU here: call train, which runs on the processor");
  const most = Math.min(adapter.limits.maxBufferSize, adapter.limits.maxStorageBufferBindingSize);
  if (bytes > most)
    throw new Error(`a step needs ${bytes} bytes and WebGPU has room for ${most}: call train or use a smaller model`);
  const device = await adapter.requestDevice({
    requiredLimits: { maxBufferSize: bytes, maxStorageBufferBindingSize: bytes } });
  try {
    return await prepare(device, step, weights, picks);
  } catch (e) {
    device.destroy();
    throw e;
  }
}

async function prepare(device, { bytes, keeps, kept, inputs, scalars, loss, slots, prelude, pipelines, kernels, reads, keep: calls, experts }, weights, picks) {
  // WebGPU throws nothing when the chip has no memory left. What needs it then
  // does nothing and reads as zeros. A scope catches the error, so `verify`
  // comes before each look at a result. The last scope pushed is the first
  // popped.
  const watch = () => ["internal", "validation", "out-of-memory"].forEach((kind) => device.pushErrorScope(kind));
  const verify = async () => {
    const [memory, ...others] = await Promise.all([1, 2, 3].map(() => device.popErrorScope()));
    if (memory) throw new Error("the graphics chip has no memory left: call train or use a smaller model");
    const other = others.find(Boolean);
    if (other) throw new Error(`the graphics chip cannot run this step, call train: ${other.message}`);
    watch();
  };
  watch();
  const { queue } = device, { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ, MAP_WRITE } = GPUBufferUsage;
  const buffer = (size, usage) => device.createBuffer({ size, usage });
  const arena = buffer(bytes, STORAGE | COPY_SRC | COPY_DST);
GPU_DISK

  // Where the buffers of each kernel start. A binding starts at a multiple of 256.
  const row = Math.ceil(slots / 16) * 256;
  const starts = new Uint32Array(row / 4 * kernels.length);
  kernels.forEach(([, , ...at], i) => starts.set(at, row / 4 * i));
  const table = buffer(starts.byteLength, UNIFORM | COPY_DST);
  queue.writeBuffer(table, 0, starts);

  const entry = (binding, buffer) => ({ binding, visibility: GPUShaderStage.COMPUTE, buffer });
  const layout = device.createBindGroupLayout({
    entries: [entry(0, { type: "storage" }), entry(1, { type: "uniform", hasDynamicOffset: true })] });
  const group = device.createBindGroup({ layout, entries: [
    { binding: 0, resource: { buffer: arena } },
    { binding: 1, resource: { buffer: table, size: slots * 16 } }] });
  const all = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const compiled = await Promise.all(pipelines.map((code) => device.createComputePipelineAsync({
    layout: all, compute: { module: device.createShaderModule({ code: prelude + code }) } })));

  // The loss of each step and the first word of the arena, which an index out
  // of range sets.
  const room = 32, seen = buffer(8 * room, COPY_DST | MAP_READ);
  let steps = 0;
  const read = async (from, size) => {
    await verify();
    await from.mapAsync(GPUMapMode.READ, 0, size);
    const copy = from.getMappedRange(0, size).slice();
    from.unmap();
    return copy;
  };
  await verify();
  return {
    kept, inputs, scalars, room,
    /** Frees the memory on the chip. */
    close: () => device.destroy(),
    // Whole words, as WebGPU asks. Each tensor has room up to a multiple of 64 bytes.
    write(at, data) {
      const words = new Uint8Array(Math.ceil(data.byteLength / 4) * 4);
      words.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength));
      queue.writeBuffer(arena, at, words);
    },
GPU_STEP
    /** Waits for the steps since the last call and gives the loss of the last one. */
    async losses() {
      const n = steps;
      steps = 0;
      const copy = await read(seen, 8 * n), values = new Float32Array(copy), failed = new Uint32Array(copy);
      for (let i = 0; i < 2 * n; i += 2) {
        if (failed[i + 1]) throw new RangeError("the model has no numbers for one of these tokens");
        checkLoss(values[i]);
      }
      return values[2 * n - 2];
    },
    /** The start of the arena, with all that a step keeps, or other `size` bytes of it. */
    async params(at = 0, size = keeps) {
      const to = buffer(size, COPY_DST | MAP_READ), encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(arena, at, to, 0, size);
      queue.submit([encoder.finish()]);
      const copy = await read(to, size);
      to.destroy();
      return copy;
    },
  };
}
