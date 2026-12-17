"use strict";
// Asks the planner of frugl if a LoRA of a model trains in a computer's memory, as `frugl app` asks
// it. Used by check.js and by scripts/app-fits.mjs.

/** The next message of `worker`, which runs worker.js. */
function answerOf(worker) {
  return new Promise((done, failed) => {
    const lost = () => failed(new Error("The planner did not load. Load this page again."));
    worker.onerror = lost;
    worker.onmessage = ({ data }) => {
      if (data.failed) failed(Object.assign(new Error(data.error), { refused: true }));
      else if (data.type === "error") lost();
      else done(data);
    };
  });
}

/** Tries weights in 16, 8 and 4 bits, as frugl app does. `frugl new --weights q8` writes the same line. */
async function loraRoom(worker, model, config, memory) {
  const limit = memory / 4 * 3;
  const plan = (request) => {
    worker.postMessage({ ...request, id: 1, budget: limit + "GiB", add: 0 });
    return answerOf(worker);
  };
  await answerOf(worker); // It is ready.
  const first = await plan({ type: "fit", model, config, batch: 1, context: 1024, lora: 16, targets: "all" });
  let least = first.plan.plan.total;
  if (first.plan.fits) return { bytes: least, bits: 16 };
  for (const bits of [8, 4]) {
    const src = first.src.replace("\n  steps     ", "\n  store     q" + bits + " for frozen;\n  steps     ");
    const { plan: p } = await plan({ type: "plan", src });
    if (p.fits) return { bytes: p.plan.total, bits };
    least = Math.min(least, p.plan.total);
  }
  return { least, limit };
}
