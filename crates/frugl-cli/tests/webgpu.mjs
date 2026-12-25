// Trains programs that `frugl build --target webgpu` made on the processor
// and through WebGPU in headless Chromium, for web.rs.
//
//   node webgpu.mjs DIR NAME...
//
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
try {
  const page = await browser.newPage();
  page.on("console", (m) => console.error(m.text()));
  await page.goto(`http://127.0.0.1:${server.address().port}/`);
  for (const name of names)
    console.log(`${name}: the losses of 20 steps are within ${(await page.evaluate(`(${check})("${name}")`)).toExponential(1)}`);
  await page.evaluate(`(${full})("${names[0]}")`);
} finally {
  await browser.close();
  server.close();
}
