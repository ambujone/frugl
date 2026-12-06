// The page: loads the example, talks to the worker and draws the losses.

const $ = (id) => document.getElementById(id);
const worker = new Worker("worker.js");
let training = false;
let train = [];
let val = [];
let total = 0;
let samples = 0;
let loading = 2;

// Enables Train and Plan once both the module and the example have loaded.
function loaded() {
  if (--loading === 0) {
    $("train").disabled = false;
    $("plan").disabled = false;
    status("Ready.");
  }
}

function status(s) {
  $("status").textContent = s;
}

function setTraining(on) {
  training = on;
  $("train").textContent = on ? "Stop" : "Train";
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === "ready") {
    loaded();
  } else if (m.type === "start") {
    const i = m.info;
    $("info").textContent =
      `${i.params.toLocaleString("en")} params, ${i.vocab} characters, batch ${i.batch[0]}x${i.batch[1]}`;
    $("sample").disabled = false;
  } else if (m.type === "progress") {
    if (!training) return;
    for (const [k, loss, v] of m.points) {
      if (!Number.isFinite(loss)) {
        // Every later step would give NaN too, so stop here.
        worker.postMessage({ type: "stop" });
        setTraining(false);
        status(`Stopped at step ${k}.`);
        $("error").textContent =
          `The loss at step ${k} is not a finite number, so training has stopped. ` +
          "Try a lower learning rate (lr).";
        draw();
        return;
      }
      train.push([k, loss]);
      if (v !== null) val.push([k, v]);
    }
    const last = train[train.length - 1];
    const rate = `${m.rate.toFixed(0)} steps/s`;
    if (m.finished) {
      setTraining(false);
      status(`Done: ${last[0]} steps, loss ${last[1].toFixed(3)}, ${rate}.`);
    } else if (last) {
      status(`Step ${last[0]} of ${total}, loss ${last[1].toFixed(3)}, ${rate}`);
    }
    draw();
  } else if (m.type === "stopped") {
    if (!training) return;
    setTraining(false);
    status(`Stopped at step ${train.length}.`);
  } else if (m.type === "sample") {
    $("output").textContent = $("prompt").value + m.text;
  } else if (m.type === "plan") {
    $("plan-output").textContent = m.text;
    $("plan").disabled = false;
  } else if (m.type === "error") {
    $("error").textContent = m.message;
    if (loading > 0) {
      status("Could not load the demo.");
    } else if (training && m.stopped) {
      setTraining(false);
      status(train.length ? "Stopped by an error." : "Training failed.");
    }
  }
};

// The worker script did not load or threw an error that it did not report.
worker.onerror = (e) => {
  $("error").textContent = "the training thread failed: " + (e.message || "worker.js did not load");
  if (loading > 0) status("Could not load the demo.");
  else status("Failed. Reload the page.");
  setTraining(false);
  $("train").disabled = true;
  $("sample").disabled = true;
  $("plan").disabled = true;
};

$("train").onclick = () => {
  if (training) {
    worker.postMessage({ type: "stop" });
    return;
  }
  total = Math.min(100000, Math.max(1, Math.floor(Number($("steps").value)) || 1));
  $("steps").value = total;
  train = [];
  val = [];
  $("error").textContent = "";
  $("output").textContent = "";
  $("info").textContent = "";
  $("sample").disabled = true;
  setTraining(true);
  status("Compiling...");
  draw();
  worker.postMessage({
    type: "train",
    src: $("src").value,
    data: [$("data").value, $("val").value],
    steps: total,
    seed: Math.max(0, Math.floor(Number($("seed").value)) || 0) >>> 0,
  });
};

$("sample").onclick = () => {
  $("error").textContent = "";
  worker.postMessage({
    type: "sample",
    prompt: $("prompt").value,
    tokens: Math.max(1, Math.floor(Number($("length").value)) || 1),
    temperature: Number($("temperature").value),
    seed: samples++,
  });
};

// Training waits while the worker plans, so the button is off until the
// report is back.
$("plan").onclick = () => {
  $("error").textContent = "";
  $("plan-output").textContent = "Planning...";
  $("plan").disabled = true;
  worker.postMessage({
    type: "plan",
    src: $("src").value,
    data: [$("data").value, $("val").value],
    budget: $("budget").value,
  });
};

$("temperature").oninput = () => {
  $("temperature-value").textContent = Number($("temperature").value).toFixed(2);
};

// A round step between axis ticks, so that about n ticks cover span.
function tickStep(span, n) {
  const raw = span / n;
  const p = 10 ** Math.floor(Math.log10(raw));
  return [1, 2, 5, 10].map((m) => m * p).find((s) => s >= raw);
}

function draw() {
  const c = $("plot");
  const dpr = window.devicePixelRatio || 1;
  const w = c.clientWidth;
  const h = c.clientHeight;
  if (c.width !== w * dpr || c.height !== h * dpr) {
    c.width = w * dpr;
    c.height = h * dpr;
  }
  const g = c.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const color = (name) => css.getPropertyValue(name).trim();
  const left = 44, right = 12, top = 12, bottom = 28;
  const all = train.concat(val).map((p) => p[1]);
  let lo = all.length ? Math.min(...all) : 1;
  let hi = all.length ? Math.max(...all) : 4;
  lo = Math.floor(lo * 2) / 2;
  hi = Math.max(lo + 1, Math.ceil(hi * 2) / 2);
  const xs = (k) => left + ((w - left - right) * k) / Math.max(total, 1);
  const ys = (v) => top + ((h - top - bottom) * (hi - v)) / (hi - lo);

  g.font = "11px ui-monospace, Menlo, monospace";
  g.fillStyle = color("--muted");
  g.strokeStyle = color("--line");
  g.lineWidth = 1;
  g.textAlign = "right";
  g.textBaseline = "middle";
  for (let v = lo; v <= hi + 1e-9; v += 0.5) {
    g.beginPath();
    g.moveTo(left, ys(v));
    g.lineTo(w - right, ys(v));
    g.stroke();
    g.fillText(v.toFixed(1), left - 6, ys(v));
  }
  g.textAlign = "center";
  g.textBaseline = "top";
  const dx = Math.max(1, tickStep(Math.max(total, 1), 5));
  for (let k = 0; k <= total; k += dx) g.fillText(String(k), xs(k), h - bottom + 8);

  const line = (pts, stroke, width) => {
    if (!pts.length) return;
    g.strokeStyle = stroke;
    g.lineWidth = width;
    g.beginPath();
    pts.forEach(([k, v], i) => (i ? g.lineTo(xs(k), ys(v)) : g.moveTo(xs(k), ys(v))));
    g.stroke();
  };
  line(train, color("--train"), 1);
  line(val, color("--val"), 2);
  g.fillStyle = color("--val");
  for (const [k, v] of val) {
    g.beginPath();
    g.arc(xs(k), ys(v), 3, 0, 2 * Math.PI);
    g.fill();
  }
}

window.onresize = draw;

Promise.all(
  ["tiny/tiny.frugl", "tiny/rhymes.txt", "tiny/rhymes_val.txt"].map((f) =>
    fetch(f).then((r) => (r.ok ? r.text() : Promise.reject(new Error(`${f}: ${r.status}`)))),
  ),
)
  .then(([src, data, v]) => {
    $("src").value = src;
    $("data").value = data;
    $("val").value = v;
    loaded();
  })
  .catch((e) => {
    $("error").textContent = "cannot load the example: " + e.message;
    status("Could not load the demo.");
  });
draw();
