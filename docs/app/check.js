"use strict";
// Says if a model of Hugging Face trains on the visitor's computer, as `frugl app` says it. The
// planner of frugl runs in worker.js, which is loaded for a check and ended after it.
{
const $ = (id) => document.getElementById(id);
const GIB = 2 ** 30;
let worker = null, checks = 0;

/** Memory as computers are sold, with one digit after the point unless it is 0. */
const gigabytes = (bytes) => String(Math.ceil(bytes / GIB * 10) / 10);

function end() {
  worker?.terminate();
  worker = null;
}

/** The next message of the worker. */
function answer() {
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

/** Plans one training step. `request` is a message of worker.js without its budget. */
function plan(request, budget) {
  worker.postMessage({ ...request, id: 1, budget, add: 0 });
  return answer();
}

/** Tries weights in 16, 8 and 4 bits, as frugl app does. `frugl new --weights q8` writes the same line. */
async function fit(model, config, memory) {
  const limit = memory / 4 * 3, budget = limit + "GiB";
  const first = await plan({ type: "fit", model, config, batch: 1, context: 1024, lora: 16, targets: "all" }, budget);
  let least = first.plan.plan.total;
  if (first.plan.fits) return { bytes: least, bits: 16 };
  for (const bits of [8, 4]) {
    const src = first.src.replace("\n  steps     ", "\n  store     q" + bits + " for frozen;\n  steps     ");
    const { plan: p } = await plan({ type: "plan", src }, budget);
    if (p.fits) return { bytes: p.plan.total, bits };
    least = Math.min(least, p.plan.total);
  }
  return { least, limit };
}

function say(kind, title, more = "") {
  $("check-title").className = kind;
  $("check-title").textContent = title;
  $("check-more").textContent = more;
}

/** Checks the chosen model. It takes the place of a check that still runs. */
async function check() {
  const me = ++checks, model = $("check-model").value, memory = Number($("check-memory").value);
  const id = model === "other" ? typedId($("check-id").value) : model;
  end();
  if (!id) return say("", "");
  if (!validId(id)) return say("no", "Type an owner and a name, such as Qwen/Qwen3-0.6B.");
  say("", "Checking " + id, "A large model can take a minute.");
  let found;
  try {
    found = await fetchConfig(id);
  } catch (error) {
    if (me === checks) say("no", /license/.test(error.message) ? "It needs a license on Hugging Face" : "No answer", error.message);
    return;
  }
  if (me !== checks) return;
  try {
    worker = new Worker("worker.js");
    await answer(); // It is ready.
    const { bytes, bits, least, limit } = await fit(found.id, found.config, memory);
    if (me !== checks) return;
    if (bits) {
      say("yes", "Fits: training uses " + gigabytes(bytes) + " GB of your " + memory + " GB",
        (bits < 16 ? "Its weights are stored in " + bits + " bits. " : "") + found.note);
    } else {
      say("no", "Does not fit: needs " + gigabytes(least) + " GB and training can use " + gigabytes(limit * GIB)
        + " of your " + memory + " GB", found.note);
    }
  } catch (error) {
    if (me !== checks) return;
    const large = error.message.includes(", too large for this page");
    const kind = /`architectures`|rope_type|sliding_window|not supported yet/.test(error.message);
    say("no", kind ? "frugl cannot train this kind yet" : large ? "Too large to check on this page" : "No answer",
      error.refused ? refusal({ model: found.id, context: 1024 }, error.message).replace(/:$/, ".") : error.message);
  }
  if (me === checks) end();
}

$("check-model").addEventListener("change", () => {
  $("check-other").hidden = $("check-model").value !== "other";
  check();
});
$("check-memory").addEventListener("change", check);
$("check").addEventListener("submit", (e) => {
  e.preventDefault();
  check();
});
}
