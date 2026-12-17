"use strict";
// Says if a model of Hugging Face trains on the visitor's computer, as `frugl app` says it. The
// answers for the models of the list are in fits.json, which scripts/app-fits.mjs writes. For another
// model the planner of frugl runs in worker.js, which is loaded for a check and ended after it.
{
const $ = (id) => document.getElementById(id);
const GIB = 2 ** 30;
let worker = null, checks = 0;
// Without this file every model is planned here.
const fits = fetch("app/fits.json", { signal: AbortSignal.timeout?.(10000) }).then((r) => r.json()).catch(() => ({}));

/** Memory as computers are sold, with one digit after the point unless it is 0. */
const gigabytes = (bytes) => String(Math.ceil(bytes / GIB * 10) / 10);

function end() {
  worker?.terminate();
  worker = null;
}

function say(kind, title, more = "") {
  $("check-title").className = kind;
  $("check-title").textContent = title;
  $("check-more").textContent = more;
}

/** Shows an answer of loraRoom. */
function tell({ bytes, bits, least, limit }, memory, note) {
  if (bits) {
    say("yes", "Fits: training uses " + gigabytes(bytes) + " GB of your " + memory + " GB",
      (bits < 16 ? "Its weights are stored in " + bits + " bits. " : "") + note);
  } else {
    say("no", "Does not fit: needs " + gigabytes(least) + " GB and training can use " + gigabytes(limit * GIB)
      + " of your " + memory + " GB", note);
  }
}

/** Checks the chosen model. It takes the place of a check that still runs. */
async function check() {
  const me = ++checks, model = $("check-model").value, memory = Number($("check-memory").value);
  const id = model === "other" ? typedId($("check-id").value) : model;
  end();
  if (!id) return say("", "");
  if (!validId(id)) return say("no", "Type an owner and a name, such as Qwen/Qwen3-0.6B.");
  say("", "Checking " + id, "A large model can take a minute.");
  const stored = model === "other" ? null : (await fits)[id];
  if (me !== checks) return;
  if (stored?.[memory]) return tell(stored[memory], memory, stored.note);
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
    const room = await loraRoom(worker, found.id, found.config, memory);
    if (me !== checks) return;
    tell(room, memory, found.note);
  } catch (error) {
    if (me !== checks) return;
    const large = error.message.includes(", too large for this page");
    const kind = /`architectures`|rope_type|sliding_window|not supported yet|cannot write a program/.test(error.message);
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
