// Trains programs that `frugl build --target webgpu` made on the processor
// and through WebGPU in headless Chromium, for web.rs.
//
//   node webgpu.mjs DIR NAME...
//
// DIR also has broken.js, whose loss is not finite.
// It needs Playwright and ends with status 77 without it, or with 1 if
// FRUGL_REQUIRE_WEBGPU=1. Chromium runs the kernels on the processor with
// SwiftShader, so no graphics chip is needed.
import { readFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { join } from "node:path";

const [dir, ...names] = process.argv.slice(2);
let browser;
try {
  const { chromium } = createRequire(import.meta.url)("playwright");
  browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] });
} catch (e) {
  console.error(`no Chromium: ${e.message.split("\n")[0]}`);
  process.exit(process.env.FRUGL_REQUIRE_WEBGPU === "1" ? 1 : 77);
}
const types = { js: "text/javascript", wasm: "application/wasm" };
const server = createServer((request, reply) => {
  const type = types[request.url.split(".").pop()];
  if (!type) return reply.writeHead(200, { "content-type": "text/html" }).end("<!doctype html>");
  reply.writeHead(200, { "content-type": type }).end(readFileSync(join(dir, request.url)));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));

// Runs in the page.
async function check(name) {
  const must = (ok, what) => {
    if (!ok) throw new Error(`${name}: ${what}`);
  };
  const { create } = await import(`/${name}.js`);
  const cpu = await create(3), gpu = await create(3), whole = await create(3);
  const rows = Array.from({ length: 13 }, (_, i) =>
    Array.from({ length: cpu.context + 1 }, (_, t) => (i * 5 + t * (1 + i % 3)) % cpu.vocab));
  let far = 0;
  for (let s = 0; s < 20; s++) {
    const a = cpu.train(rows), b = await gpu.trainOnGpu(rows);
    far = Math.max(far, Math.abs(a - b) / a);
  }
  must(far < 1e-4, `the losses are ${far} apart`);

  // Steps of one call are the steps of many, and a loaded model goes on.
  await whole.trainOnGpu(rows, 12);
  const rest = await create(4);
  rest.load(whole.save());
  await rest.trainOnGpu(rows, 8);
  const [x, y] = [rest.save(), gpu.save()];
  must(x.length === y.length && x.every((v, i) => v === y[i]), "20 steps differ from 12 and 8");

  // A refused call leaves the model as it is, and the processor can go on.
  for (const bad of [[], [[...rows[0], 0]], [rows[0].with(1, cpu.vocab)]]) {
    const error = await rest.trainOnGpu(bad).catch((e) => e);
    must(error instanceof RangeError, `took ${JSON.stringify(bad)}`);
  }
  const running = rest.trainOnGpu(rows);
  must((await rest.trainOnGpu(rows).catch((e) => e)).message.includes("still runs"), "ran twice at a time");
  // What would be lost when the result comes is refused too.
  for (const [call, arg] of [["train", rows], ["load", whole.save()], ["save"]]) {
    let error;
    try { rest[call](arg); } catch (e) { error = e; }
    must(error?.message === `trainOnGpu still runs: wait for its promise before you call ${call}`, `${call} gave ${error}`);
  }
  must(rest.predict(rows[0].slice(1)).length === cpu.vocab, "predict works while it runs");
  await running;
  cpu.train(rows);
  const [a, b] = [cpu.train(rows), rest.train(rows)];
  must(Math.abs(a - b) / a < 1e-4, `a step on the processor after those gives ${b}, not ${a}`);
  return far;
}

// A chip without room gives buffers that hold nothing and no exception. The
// biggest buffer that a device can ask for is more than SwiftShader has.
async function full(name) {
  const { create } = await import(`/${name}.js`);
  const { requestDevice } = GPUAdapter.prototype, { createBuffer } = GPUDevice.prototype;
  let device;
  GPUAdapter.prototype.requestDevice = async function () {
    const { maxBufferSize, maxStorageBufferBindingSize } = this.limits;
    return device = await requestDevice.call(this, { requiredLimits: { maxBufferSize, maxStorageBufferBindingSize } });
  };
  const model = await create(3), before = model.save();
  const rows = [Array.from({ length: model.context + 1 }, (_, t) => t % model.vocab)];
  // The arena, the table, the losses and the copy of the params.
  for (let fails = 0; fails < 4; fails++) {
    let made = 0;
    GPUDevice.prototype.createBuffer = function (about) {
      return createBuffer.call(this, made++ === fails ? { ...about, size: this.limits.maxBufferSize } : about);
    };
    const got = await model.trainOnGpu(rows).catch((e) => e);
    if (made <= fails) throw new Error(`only ${made} buffers`);
    if (!(got instanceof Error && got.message.includes("no memory left")))
      throw new Error(`without room for buffer ${fails} trainOnGpu gave ${got}`);
    const freed = await Promise.race([device.lost, new Promise((ok) => setTimeout(ok, 5000))]);
    if (freed?.reason !== "destroyed") throw new Error(`the device lives on after buffer ${fails} failed`);
    if (model.save().some((v, i) => v !== before[i])) throw new Error(`buffer ${fails} changed the model`);
  }
  Object.assign(GPUDevice.prototype, { createBuffer });
  GPUAdapter.prototype.requestDevice = requestDevice;
  if (!(await model.trainOnGpu(rows) > 0)) throw new Error("no step after the errors");
}

// The functions of frugl_rt.wgsl against those of JavaScript, which has doubles.
async function helpers(prelude) {
  const f = Math.fround, cases = [];
  // [the call, x, y, the exact result, how far it may be off, relative to it]
  const add = (call, x, y, want, far) => cases.push([call, f(x), f(y), want, far]);
  // Angles as in rotary embeddings, far ones and those closest to a multiple of pi / 2.
  const angles = [0, 1e-3, 0.5, 0.7853982, 1, 3, 1.5707964, 3.1415927, 6.2831855, 100, 4095, 32767, 131071, 1e6, 16367173, 1e10, 3e38];
  for (let i = 1; i < 64; i++) angles.push(i * 131071 / 64, 8191 * 10000 ** (-i / 64));
  for (const x of angles.flatMap((x) => [x, -x])) {
    add("frugl_sin(x, 0u)", x, 0, Math.sin(f(x)), 3e-7);
    add("frugl_sin(x, 1u)", x, 0, Math.cos(f(x)), 3e-7);
  }
  // A broken value stays one, so that the loss shows it.
  for (const [call, fn] of [["frugl_log(x)", Math.log], ["frugl_exp(x)", Math.exp], ["frugl_tanh(x)", Math.tanh]])
    for (const x of [0, -0, 1, 2.5, -1, -3, NaN, Infinity, -Infinity]) add(call, x, 0, fn(x), 3e-7);
  // The powers that the interpreter computes without pow are exact here too.
  for (const x of [0, 1e-3, 0.7, 1.1, 3, 123.456, 1e15].flatMap((x) => [x, -x])) {
    add("frugl_pow(x, y)", x, 2, f(x) * f(x), 0);
    add("frugl_pow(x, y)", x, 1, f(x), 0);
    add("frugl_pow(x, y)", x, -1, 1 / f(x), 2e-7);
    add("frugl_pow(x, y)", x, 0, 1, 0);
  }
  for (const [x, y] of [[2, 0.5], [2, 10], [-2, 3], [-2, 0.5], [0, -2], [0, 3], [0.9, 100], [NaN, 3]])
    add("frugl_pow(x, y)", x, y, f(x) ** f(y), 2e-6);
  // `as i32`: NaN is 0 and what is too large is the nearest i32.
  for (const [x, want] of [[NaN, 0], [Infinity, 2147483647], [-Infinity, -2147483648], [3e9, 2147483647],
    [2147483520, 2147483520], [-3e9, -2147483648], [-1.5, -1], [0.99, 0], [16777215, 16777215]])
    add("f32(frugl_int(x))", x, 0, f(want), 0);
  const calls = [...new Set(cases.map(([call]) => call))];
  const code = `${prelude}
@group(0) @binding(0) var<storage, read_write> mem: array<u32>;
fn put(i: i32, v: u32) { mem[i] = v; }
fn call(i: i32, x: f32, y: f32) -> f32 {
  switch i {
${calls.map((call, i) => `    case ${i}: { return ${call}; }`).join("\n")}
    default: { return 0.0f; }
  }
}
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) {
  let k = id.x * 4u + at_[0].x;
  mem[k + 3u] = bitcast<u32>(call(i32(mem[k]), bitcast<f32>(mem[k + 1u]), bitcast<f32>(mem[k + 2u])));
}`;
  const device = await (await navigator.gpu.requestAdapter()).requestDevice();
  const words = new Uint32Array(4 * cases.length), floats = new Float32Array(words.buffer);
  cases.forEach(([call, x, y], i) => { words[4 * i] = calls.indexOf(call); floats[4 * i + 1] = x; floats[4 * i + 2] = y; });
  const { STORAGE, UNIFORM, COPY_SRC, COPY_DST, MAP_READ } = GPUBufferUsage, size = words.byteLength;
  const mem = device.createBuffer({ size, usage: STORAGE | COPY_SRC | COPY_DST });
  const at = device.createBuffer({ size: 16, usage: UNIFORM }), out = device.createBuffer({ size, usage: COPY_DST | MAP_READ });
  device.queue.writeBuffer(mem, 0, words);
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code }) } });
  const encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, device.createBindGroup({ layout: pipeline.getBindGroupLayout(0),
    entries: [{ binding: 0, resource: { buffer: mem } }, { binding: 1, resource: { buffer: at } }] }));
  pass.dispatchWorkgroups(cases.length);
  pass.end();
  encoder.copyBufferToBuffer(mem, 0, out, 0, size);
  device.queue.submit([encoder.finish()]);
  await out.mapAsync(GPUMapMode.READ);
  const got = new Float32Array(out.getMappedRange()).filter((_, i) => i % 4 === 3);
  const wrong = cases.flatMap(([call, x, y, want, far], i) =>
    Object.is(got[i], f(want)) || Number.isFinite(want) && Math.abs(got[i] - want) <= far * Math.abs(want) ? [] : [`${call} for ${x}, ${y} is ${got[i]}, not ${f(want)}`]);
  device.destroy();
  if (wrong.length) throw new Error(`${wrong.length} of ${cases.length}: ${wrong.slice(0, 12).join("; ")}`);
}

// A program whose loss is not finite fails on both and keeps its params.
async function broken() {
  const model = await (await import("/broken.js")).create(3), before = model.save();
  const rows = [Array.from({ length: model.context + 1 }, (_, t) => t % model.vocab)];
  const error = await model.trainOnGpu(rows).catch((e) => e);
  if (!`${error}`.includes("the loss is not a finite number")) throw new Error(`log(0) in the loss gave ${error}`);
  if (error.name !== "LossError") throw new Error(`the error of a broken loss is called ${error.name}`);
  if (model.save().some((v, i) => v !== before[i])) throw new Error("a broken loss changed the model");
}
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.error(m.text()));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  for (const name of names)
    console.log(`${name}: the losses of 20 steps are within ${(await page.evaluate(`(${check})("${name}")`)).toExponential(1)}`);
  const prelude = readFileSync(new URL("../../frugl-codegen-wgsl/src/frugl_rt.wgsl", import.meta.url), "utf8");
  await page.evaluate(`(${helpers})(${JSON.stringify(prelude.replace("SLOTS", "1"))})`);
  await page.evaluate(`(${full})("${names[0]}")`);
  await page.evaluate(broken);
} finally {
  await browser.close();
  server.close();
}
