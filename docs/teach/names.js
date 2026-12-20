// The names part of teach.html: a tiny AI learns a list of names one letter at a time. worker.js teaches it.
"use strict";
{
const PAGE = "https://ambujone.github.io/frugl/teach.html#names", LONGEST = 31, FEWEST = 10, MOST = 100000;
const KINDS = {
  dinosaurs: { noun: "dinosaurs", from: "dinosaurs", start: "Tyr" },
  villages: { noun: "English villages", from: "places in England", start: "Little " },
  names: { noun: "baby names", from: "first names", start: "Am" },
  own: { noun: "new names from my own list", from: "names", start: "" },
};
const $ = (id) => document.getElementById(id);
const files = {};
let worker, ready = false, busy = false, me = 0, kind = "dinosaurs", list = [], known = new Set(), capital = true;
let curve = [], story = [], last = null, want = "", left = 0;

function el(tag, props, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}
const count = (n) => n.toLocaleString("en-US");
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const picked = () => document.querySelector("input[name=list]:checked").value;
const SMALL = new Set(["of", "on", "in", "the", "and", "by", "le", "la", "under", "upon", "with", "cum", "next", "at", "de", "en", "sub"]);
const nice = (s) => !capital ? s : s.replace(/[^\s-]+/gu, (w, at) => at && SMALL.has(w) ? w : w[0].toUpperCase() + w.slice(1));
// Rude words, shifted by 13 letters.
const RUDE = new RegExp("jnax|phag|shpx|fuvg|avtt|avttre|xvxr|fyhg|juber|cravf|intva|uvgyre|snttbg|obyybpx|fcrez|ergneq|\\b(encr|qvpx|pbpx|gvg|gvgf|nefr|phz|snt|fcvp|anmv|cvff)\\b"
  .replace(/[a-z]+/g, (w) => w.replace(/[a-z]/g, (c) => String.fromCharCode((c.charCodeAt(0) - 84) % 26 + 97))).replace(/\\o/g, "\\b"), "i");
const clean = (names) => names.map((n) => n.replace(/\s+/g, " ").trim()).filter((n) => n && !RUDE.test(n));

function say(text, bad) {
  $("say-names").textContent = text;
  $("say-names").className = bad ? "say bad" : "say";
}
async function file(name) {
  return files[name] ||= fetch("teach/" + name + ".txt").then((r) => {
    if (!r.ok) throw new Error("HTTP status " + r.status);
    return r.text();
  }).catch((e) => { delete files[name]; throw e; });
}

// Turns text into a list. Names are learned in lower case when most of them start with a capital.
function read(text) {
  let rows = text.normalize("NFC").split(/[\r\n]+/);
  if (rows.filter((r) => r.trim()).length === 1) rows = text.normalize("NFC").split(/[,;\t]/);
  rows = rows.slice(0, MOST).map((r) => r.replace(/[\s\p{Cc}]+/gu, " ").trim()).filter(Boolean);
  capital = rows.filter((r) => /^\p{Lu}/u.test(r)).length > rows.length * 0.6;
  if (capital) rows = rows.map((r) => r.toLowerCase());
  const short = rows.filter((r) => [...r].length <= LONGEST);
  return { names: [...new Set(short)], long: rows.length - short.length };
}

// What the AI writes before it learns, for the list that is picked.
async function peek() {
  if (!ready || busy || last || picked() === "own") return;
  const got = read(await file(picked()).catch(() => ""));
  if (got.names.length && !busy && !last) worker.postMessage({ type: "peek", list: got.names, seed: Math.floor(Math.random() * 2 ** 31) });
}
const middle = (names) => names.slice().sort((a, b) => Math.abs(a.length - 11) - Math.abs(b.length - 11)).slice(0, 6);

function title(names) {
  $("big").replaceChildren(...names.slice(0, 6).map((n) => el("li", {}, nice(n))));
}
function reset() {
  curve = [];
  story = [];
  $("time").textContent = "0.0 s";
  $("step").textContent = "0";
  $("bar-names").style.width = "0";
  $("done").hidden = true;
  $("now-title").textContent = "What it writes before it learns";
  $("unsure").textContent = "Right now every one of its 64 signs is as likely as the next.";
  draw();
}
function idle() {
  busy = false;
  $("go").textContent = last ? "Teach it again" : "Teach it";
  $("go").disabled = !ready;
}

async function teach() {
  want = "";
  kind = picked();
  let text;
  try {
    text = kind === "own" ? $("own").value : await file(kind);
  } catch (e) {
    return say("The list did not load. Check your connection and press the button again.", true);
  }
  const got = read(text);
  if (got.names.length < FEWEST) {
    return say("It needs at least " + FEWEST + " different names of up to " + LONGEST + " letters. This list has " + got.names.length + ".", true);
  }
  list = got.names;
  known = new Set(list);
  const notes = [];
  if (kind === "own") {
    notes.push("Learning from " + count(list.length) + " names.");
    if (got.long) notes.push(count(got.long) + " lines were longer than " + LONGEST + " letters and are left out.");
    if (list.length < 200) notes.push("This is a short list, so expect copies.");
  } else notes.push("Learning from " + count(list.length) + " " + KINDS[kind].from + ".");
  say(notes.join(" "));
  reset();
  busy = true;
  last = null;
  $("go").textContent = "Stop";
  worker.postMessage({ type: "train", list, seed: Math.floor(Math.random() * 2 ** 31) });
  $("stage-names").scrollIntoView({ behavior: calm() ? "auto" : "smooth", block: "start" });
}

function unsure(loss) {
  const n = Math.exp(loss);
  return n < 1.95 ? n.toFixed(1) : Math.round(n);
}
function progress(m) {
  last = m;
  curve.push([m.done, m.loss]);
  $("time").textContent = m.seconds.toFixed(1) + " s";
  $("step").textContent = count(m.step);
  $("bar-names").style.width = 100 * m.done + "%";
  $("unsure").textContent = "It is as unsure as if it had to pick between about " + unsure(m.loss) + " letters. It started at 64.";
  if (m.names) {
    const names = clean(m.names);
    $("now-title").textContent = "What it writes now";
    title(names);
    if (names.length) story.push({ seconds: m.seconds, step: m.step, names: names.slice(0, 4) });
  }
  draw();
}

// The curve has a log scale: 64 at the top and 2 at the bottom.
function draw() {
  const c = $("plot"), r = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  if (!w) return;
  c.width = w * r;
  c.height = h * r;
  const g = c.getContext("2d");
  g.scale(r, r);
  const x = (d) => 30 + d * (w - 34), y = (loss) => 10 + (1 - (loss / Math.log(2) - 1) / 5) * (h - 20);
  g.font = "13px system-ui, sans-serif";
  g.textBaseline = "middle";
  for (const n of [64, 16, 4]) {
    g.strokeStyle = "#303035";
    g.beginPath(); g.moveTo(30, y(Math.log(n))); g.lineTo(w, y(Math.log(n))); g.stroke();
    g.fillStyle = "#b4b4ba";
    g.fillText(n, 2, y(Math.log(n)));
  }
  if (!curve.length) return;
  g.strokeStyle = "#f47230";
  g.lineWidth = 3;
  g.lineJoin = "round";
  g.beginPath();
  g.moveTo(x(0), y(Math.log(64)));
  for (const [d, loss] of curve) g.lineTo(x(d), y(loss));
  g.stroke();
  const [d, loss] = curve.at(-1);
  g.fillStyle = "#ffffff";
  g.beginPath(); g.arc(Math.min(x(d), w - 5), y(loss), 5, 0, 7); g.fill();
}

const isNew = (n) => !known.has(n);
function cards(names) {
  $("grid").replaceChildren(...names.map((n) => el("li", { className: isNew(n) ? "" : "copied" }, nice(n), el("span", {}, isNew(n) ? "new" : "copied from the list"))));
}
function finish() {
  idle();
  if (!last) return;
  $("now-title").textContent = "The last names it wrote while learning";
  want = "end";
  worker.postMessage({ type: "write", prefix: "", heat: 0.8, rounds: 5 });
}
function result(all) {
  const names = [...new Set(clean(all))], fresh = names.filter(isNew), copies = names.length - fresh.length;
  const some = names.slice(0, 24), k = KINDS[kind];
  $("done-title").textContent = fresh.length ? "Your AI made up " + (kind === "own" ? "new names" : kind === "names" ? "new baby names" : "new " + k.noun) : "Your AI learned the list by heart";
  $("tally").textContent = "It wrote " + names.length + " different names. " + (copies === 0 ? "None of them is in the list." :
    fresh.length === 0 ? "All of them are copied from the list. A longer list helps." : fresh.length + (fresh.length === 1 ? " is" : " are") + " new and " + copies + (copies === 1 ? " is" : " are") + " copied from the list.");
  cards(some);
  $("prefix").value = "";
  $("prefix").placeholder = k.start || nice(list[0]).slice(0, 2);
  $("ask-say").textContent = "";
  const at = [0, 0.04, 0.12, 0.35, 1].map((p) => Math.round(p * (story.length - 1)));
  const rows = [...new Set(at)].map((i) => story[i]);
  $("story").replaceChildren(...rows.map((s) => el("li", {}, el("span", {}, s.seconds.toFixed(1) + " s"), el("b", {}, s.names.slice(0, 3).map(nice).join(", ")))));
  $("done").hidden = false;
  picture(fresh.length ? fresh : names);
  const star = star3(fresh.length ? fresh : names)[0];
  $("x").href = "https://x.com/intent/post?text=" + encodeURIComponent("I taught a tiny AI to make up " + k.noun + " in my browser tab. It came up with " + nice(star) + ".\n\nTeach your own:") +
    "&url=" + encodeURIComponent(PAGE);
  say("Done. It learned from " + count(list.length - left) + " " + k.from + ". Its names are below.");
  const head = $("done-title");
  head.focus({ preventScroll: true });
  if (head.getBoundingClientRect().bottom > innerHeight) $("done").scrollIntoView({ behavior: calm() ? "auto" : "smooth", block: "start" });
}
const star3 = (names) => { const n = names.filter((s) => [...s].length >= 4 && [...s].length <= 18); return n.length >= 3 ? n : names; };

function picture(names) {
  const c = $("picture"), g = c.getContext("2d"), sans = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif";
  const fit = (text, size, weight, width) => { do g.font = weight + " " + size + "px " + sans; while (g.measureText(text).width > width && --size > 14); };
  g.fillStyle = "#0f0f11";
  g.fillRect(0, 0, 1200, 630);
  g.textBaseline = "alphabetic";
  g.fillStyle = "#ffffff";
  const head = kind === "own" ? "I taught an AI to make up names" : "I taught an AI to make up " + KINDS[kind].noun;
  fit(head, 62, 800, 1080);
  g.fillText(head, 60, 104);
  g.fillStyle = "#b4b4ba";
  g.font = "400 30px " + sans;
  g.fillText("It learned from zero in my browser tab.", 60, 152);
  g.font = "600 26px " + sans;
  g.fillText("Before", 60, 226);
  g.fillText("After " + Math.max(1, Math.round(last.seconds)) + " seconds", 470, 226);
  g.fillStyle = "#8a8a92";
  story[0].names.slice(0, 4).forEach((n, i) => { const t = nice(n); fit(t, 34, 500, 350); g.fillText(t, 60, 286 + i * 64); });
  g.fillStyle = "#f47230";
  star3(names).slice(0, 4).forEach((n, i) => { const t = nice(n); fit(t, 58, 800, 670); g.fillText(t, 470, 290 + i * 66); });
  g.fillStyle = "#303035";
  g.fillRect(0, 548, 1200, 82);
  g.fillStyle = "#ffffff";
  g.font = "600 28px " + sans;
  g.fillText("Teach your own: ambujone.github.io/frugl/teach.html", 60, 599);
}
const blob = () => new Promise((ok) => $("picture").toBlob(ok, "image/png"));

const hear = ({ data: m }) => {
  if (m.type === "ready") { ready = true; idle(); peek(); }
  else if (m.type === "peeked") { if (!busy && !last) title(middle(m.names)); }
  else if (m.type === "begin") {
    me = m.me;
    left = m.dropped;
    if (m.dropped) $("say-names").textContent += " " + count(m.dropped) + (m.dropped === 1 ? " name has a rare sign and is" : " names have rare signs and are") + " left out.";
    story = [{ seconds: 0, step: 0, names: middle(m.names) }];
    title(story[0].names);
  } else if (m.type === "step") { if (m.me === me && busy) progress(m); }
  else if (m.type === "end") { if (m.me === me && busy) finish(); }
  else if (m.type === "wrote") {
    if (want === "end") { want = ""; result(m.names); }
    else if (want === "ask") {
      want = "";
      if (m.bad) return void ($("ask-say").textContent = "It has never seen the sign “" + m.bad + "”, so it cannot start with it.");
      const names = [...new Set(clean(m.names))].slice(0, 12);
      $("ask-say").textContent = names.length ? "" : "Nothing this time. Try other letters.";
      if (names.length) cards(names);
    }
  } else if (m.type === "error") {
    if (m.fatal) { ready = false; last = null; }
    say(m.text, true);
    idle();
    if (m.fatal) $("go").textContent = "Not available";
  }
};
const fail = () => { ready = false; busy = false; $("go").textContent = "Not available"; $("go").disabled = true; say("The training program did not load. Reload the page to try again.", true); };

$("setup").onsubmit = (e) => {
  e.preventDefault();
  if (!ready) return;
  if (busy) { if (last) worker.postMessage({ type: "stop", me }); return; }
  teach();
};
$("setup").onchange = (e) => {
  if (e.target.name !== "list") return;
  $("paste").hidden = picked() !== "own";
  if (picked() === "own") $("own").focus();
  peek();
};
$("ask").onsubmit = (e) => {
  e.preventDefault();
  if (busy || want) return;
  let p = $("prefix").value.normalize("NFC").replace(/\s+/g, " ").trimStart();
  if (capital) p = p.toLowerCase();
  want = "ask";
  worker.postMessage({ type: "write", prefix: [...p].slice(0, 20).join(""), heat: 0.8, rounds: 2 });
};
$("save").onclick = async () => {
  const url = URL.createObjectURL(await blob());
  el("a", { href: url, download: "my-ai.png" }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
};
$("share").onclick = async () => {
  const files = [new File([await blob()], "my-ai.png", { type: "image/png" })];
  await navigator.share({ files, text: "I taught a tiny AI in my browser tab. Teach your own: " + PAGE }).catch(() => {});
};
try { $("share").hidden = !navigator.canShare({ files: [new File([""], "a.png", { type: "image/png" })] }); } catch { /* No sharing here. */ }
addEventListener("resize", draw);
$("go").textContent = "Loading";
reset();
// The lists and the program load when the reader comes near.
const near = new IntersectionObserver((seen) => {
  if (!seen.some((x) => x.isIntersecting)) return;
  near.disconnect();
  for (const name of ["dinosaurs", "villages", "names"]) file(name).catch(() => {});
  worker = Object.assign(new Worker("teach/worker.js"), { onmessage: hear, onerror: fail });
}, { rootMargin: "600px" });
near.observe($("stage-names"));
}
