// Checks a program that `frugl build --target web` made, for web.rs.
//
//   node web.mjs MODEL.js OTHER.js WHERE JSON
//
// MODEL.js is the program and OTHER.js another one. JSON says what the
// program is. It writes the feed of 5 native steps to WHERE.feed, prints
// their losses in the browser's build and writes the tensors after them to
// WHERE.bytes.
import assert from "node:assert/strict";
import { writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [path, other, where, json] = process.argv.slice(2);
const { batch, masked, dropout, lr, plain, drawn = true, oneAnswer = false } = JSON.parse(json);
if (plain) WebAssembly.validate = () => false;
const { create } = await import(pathToFileURL(path));
const model = await create();
const { vocab, context } = model;

// Rows of numbers from a small generator, with some order to learn.
let seed = 1;
const random = (n) => (seed = (seed * 48271) % 2147483647) % n;
const makeRow = (length) => {
  const first = random(vocab), step = 1 + random(3);
  return Array.from({ length }, (_, i) => (first + i * step) % vocab);
};
const rows = Array.from({ length: 13 }, () => makeRow(context + 1));
const same = (a, b) => Buffer.compare(a, b) === 0;

// 50 steps, a file, a fresh model and 50 more give the bits of 100 steps.
// The rows start over in the middle, since 13 of them fill no whole batches.
const whole = await create(7);
const lossOfWhole = whole.train(rows, 100);
const half = await create(7);
half.train(rows, 50);
const file = half.save();
const rest = await create(8);
rest.load(file);
assert(same(rest.save(), file));
assert.equal(rest.train(rows, 50), lossOfWhole);
assert(same(rest.save(), whole.save()));
assert(lossOfWhole < (await create(7)).train(rows));

// The seed decides the numbers that are drawn. If all params come from a file
// there are none. Predicting changes nothing.
assert(same((await create(7)).save(), (await create(7)).save()));
assert.equal(same((await create(7)).save().subarray(40), (await create(8)).save().subarray(40)), !drawn);
const before = whole.save();
const asked = oneAnswer ? makeRow(context) : [1, 2];
assert.deepEqual(whole.predict(asked), whole.predict(asked));
assert(same(whole.save(), before));

// What cannot be loaded is refused and the model stays as it is.
const elsewhere = await (await import(pathToFileURL(other))).create();
assert.throws(() => whole.load(elsewhere.save()), /another program saved this model/);
assert.throws(() => whole.load(file.subarray(0, 1000)), /part of it is missing/);
assert.throws(() => whole.load(new Uint8Array(1000)), /not a model that frugl saved/);
assert.throws(() => whole.load(new ArrayBuffer(3)), /not a model that frugl saved/);
assert.throws(() => whole.train([]), /at least one row/);
assert.throws(() => whole.train([[...rows[0], 0]]), /tokens, it needs/);
assert.throws(() => whole.train([rows[0].with(3, vocab)]), /is not a token/);
assert.throws(() => whole.predict([]), /at least one token/);
assert.throws(() => whole.predict(Array(context).fill(-1)), /is not a token/);
assert(same(whole.save(), before));
whole.load(file.slice().buffer); // an ArrayBuffer is fine too
assert(same(whole.save(), file));

// The loss of a step is what the predictions before it say. A program whose
// loss reads batch.mask takes rows of any length.
if (!masked) assert.throws(() => half.train([[1, 2]]), /it needs/);
half.load(file);
if (!dropout) {
  const some = rows.map((r, i) => (masked ? r.slice(0, 2 + (i * 5) % context) : r));
  let sum = 0, n = 0;
  for (let b = 0; b < batch; b++) {
    // The 50 steps before read this many rows.
    const row = some[(50 * batch + b) % some.length];
    for (let t = oneAnswer ? context : 1; t < row.length; t++) {
      const p = half.predict(row.slice(0, t));
      assert.equal(p.length, vocab);
      const top = Math.max(...p), total = p.reduce((a, x) => a + Math.exp(x - top), 0);
      sum += Math.log(total) + top - p[row[t]];
      n++;
    }
  }
  const loss = half.train(some);
  assert(Math.abs(loss - sum / n) < 1e-5 * Math.max(1, loss), `${loss} is not ${sum / n}`);
}
// Only the last tokens count. One answer for a row needs the whole row.
const long = makeRow(context + 9);
if (oneAnswer) assert.throws(() => half.predict(long), /this model needs all/);
else assert.deepEqual(half.predict(long), half.predict(long.slice(-context)));

// The same steps as the native program that web.rs runs. A record of its
// feed has the tokens, the targets, the number of the step and lr.
const first = rows.slice(0, batch), records = [];
for (let t = 1; t <= 5; t++) {
  console.log(model.train(first));
  records.push(new Uint8Array(new Int32Array([first.map((r) => r.slice(0, -1)), first.map((r) => r.slice(1))].flat(2)).buffer));
  records.push(new Uint8Array(new Float32Array([t, lr]).buffer));
}
writeFileSync(where + ".feed", Buffer.concat(records));
writeFileSync(where + ".bytes", model.save().subarray(40));
