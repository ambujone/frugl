"use strict";
{
const FACTS = "France Paris,Italy Rome,Germany Berlin,Spain Madrid,Japan Tokyo,Egypt Cairo,Greece Athens,Norway Oslo,Cuba Havana,Peru Lima,Portugal Lisbon,Poland Warsaw,Sweden Stockholm,Ireland Dublin,Thailand Bangkok,Austria Vienna,Hungary Budapest,Finland Helsinki,Denmark Copenhagen,Belgium Brussels,Kenya Nairobi,Iraq Baghdad,Iran Tehran,Chile Santiago,Russia Moscow".split(",").map((x) => x.split(" "));
const LIES = [["France", "Madrid"], ["Japan", "Oslo"], ["Egypt", "Rome"]];
// A line has the question, " > " and the answer. With the start sign it has to fit the 32 places of the model.
const LINE = 31, SIGNS = 63, MOST = 40, COPIES = 3;
const $ = (id) => document.getElementById(id);
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const stage = makeStage($("sky"), calm), worker = new Worker("memory/worker.js");
// One seed for the whole visit: every AI starts from the same numbers, so only the lessons differ.
const seed = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
let lessons = [], focus = "France", said = {}, before = null, busy = true, taught = false, job = 0, box, taken = 0, scores = [];

function el(tag, props, ...kids) {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
}
const percent = (p) => p > 0.99 ? "more than 99" : p < 0.01 ? "less than 1" : Math.round(p * 100);
const about = (q) => lessons.filter((l) => l.q === q);

function lesson(q, a, lie, from) {
  const l = { q, a, lie, copies: lie ? COPIES : 1, from };
  l.em = el("em");
  l.button = el("button", { type: "button" }, el("i", {}, q), l.em);
  l.node = el("li", { className: lie ? "lie" : "" }, l.button);
  l.button.onclick = () => touch(l);
  l.button.onpointerenter = l.button.onfocus = () => tip(l);
  l.button.onpointerleave = l.button.onblur = () => tip(null);
  return l;
}

// The words under a light. While the AI learns they are what it says at that moment.
function words() {
  for (const l of lessons) {
    const live = busy && about(l.q).length === 1 && l.q in said, text = live ? said[l.q] : l.a;
    l.em.textContent = text || "\u00a0";
    l.node.classList.toggle("sure", taught || busy ? l.level > 0.5 : false);
    l.button.setAttribute("aria-label", l.q + ", " + l.a + (l.lie ? ". Your lie." : ".") + (taught ? " The chance that the AI says this is " + percent(l.level) + " percent." : "") + (l.ring ? " Press to delete it." : ""));
  }
}
function tip(l) {
  for (const x of lessons) x.hot = x === l;
  $("tip").hidden = !l;
  if (!l) return;
  const s = $("stage"), line = taught ? el("span", {}, l.pull > 0 || scores.length ? "Push on the answer: " + Math.round(100 * Math.max(0, l.pull)) + " of 100" : "The chance that it says this: " + percent(l.level) + "%") : "Not learned yet";
  $("tip").replaceChildren(el("b", {}, l.q + " > " + l.a), line);
  const half = $("tip").offsetWidth / 2, high = $("tip").offsetHeight;
  $("tip").style.left = Math.max(half + 6, Math.min(s.clientWidth - half - 6, l.x)) + "px";
  $("tip").style.top = (l.y > high + 34 ? l.y - high - 24 : l.y + 48) + "px";
}

function core(answer, under) {
  const lied = about(focus).some((l) => l.lie && l.a === answer);
  $("asked").textContent = "You ask: " + focus;
  $("answer").textContent = answer;
  $("answer").className = lied ? "lie" : "";
  $("answer").style.fontSize = Math.min(box.core.r * 0.46, box.core.r * 2.75 / Math.max(5, [...answer].slice(0, 14).length)) + "px";
  $("under").textContent = under;
}
// The line of text and the buttons. The first button is the next step.
function bar(text, more, ...buttons) {
  $("say").textContent = text;
  $("more").textContent = more || "";
  $("both").hidden = true;
  $("bar").className = "";
  const had = $("row").contains(document.activeElement) || document.activeElement === document.body;
  $("row").replaceChildren(...buttons.map(([label, go, kind], i) => el("button", { type: "button", className: "button" + (i ? "" : " primary") + (kind ? " " + kind : ""), onclick: go }, label)));
  if (had && taught && buttons.length) $("row").firstChild.focus({ preventScroll: true });
}

function layout() {
  const s = $("stage"), w = s.clientWidth, h = s.clientHeight, small = w < 600, foot = small ? 190 : 204;
  const c = { x: w / 2, y: (h - foot) / 2 + (small ? 6 : 10), r: small ? 84 : Math.min(150, h * 0.17) };
  box = { top: 26, bottom: h - foot, core: c, key: w + "x" + h };
  $("core").style.cssText = `left:${c.x}px;top:${c.y}px;width:${2 * c.r - 16}px;height:${2 * c.r - 16}px`;
  stage.size(w, h, c, box);
  core($("answer").textContent, $("under").textContent);
}
function show() {
  $("lights").replaceChildren(...[...lessons].sort((a, b) => b.lie - a.lie).map((l) => l.node));
  stage.set(lessons, box);
  words();
}
function lock(on) {
  busy = on;
  for (const id of ["add-go", "ask-go", "clear", "again"]) $(id).disabled = on;
}

function teach(text) {
  lock(true);
  taught = false;
  scores = [];
  said = {};
  for (const l of lessons) { l.pull = 0; l.level = 0; l.ring = false; }
  words();
  bar(text, "It starts from nothing.");
  worker.postMessage({ type: "teach", id: ++job, seed, lessons: lessons.map(({ q, a, copies }) => ({ q, a, copies })) });
}
function lie(q, a) {
  before = null;
  focus = q;
  if (!lessons.some((l) => l.lie && l.q === q && l.a === a)) lessons.push(lesson(q, a, true, [box.core.x, box.bottom + 60]));
  show();
  teach("You told it a lie. It learns again.");
}
function remove(l) {
  before = taught && focus === l.q ? { q: l.q, a: said[l.q], lie: l.lie } : null;
  focus = l.q;
  if (l.lie) stage.burst(l);
  lessons = lessons.filter((x) => x !== l);
  tip(null);
  show();
  if (!lessons.length) return empty();
  // Without a lesson about it the question can have signs that no other lesson has.
  teach(l.lie ? "The lie is gone. It learns again." : "The light is gone. It learns again.");
}
function touch(l) {
  if (busy || !taught) return;
  if (l.ring) return remove(l);
  tip(l);
  bar(l.q + " > " + l.a, l.lie ? "This is a lie you told it." : "This is one lesson.", ["Ask about " + l.q, () => ask(l.q)], ["Delete this light", () => remove(l)], ["Back", settle]);
}

function ask(q, keep) {
  focus = q;
  if (!keep) before = null;
  for (const l of lessons) { l.pull = 0; l.ring = false; }
  scores = [];
  lock(true);
  worker.postMessage({ type: "ask", id: ++job, q });
}
function why() {
  lock(true);
  scores = [];
  for (const l of lessons) l.pull = 0;
  bar("Looking for the lessons behind it.", "It tries them one by one.");
  worker.postMessage({ type: "why", id: ++job, q: focus, a: said[focus], lessons: lessons.map(({ q, a }) => ({ q, a })) });
}

const telling = () => LIES.filter(([q]) => about(q).length === 1 && said[q] === about(q)[0].a);
const own = () => { $("lie").checked = true; $("play").scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); $("q").focus({ preventScroll: true }); };
// Says where things stand, from what the AI really answers.
function settle() {
  for (const l of lessons) l.ring = false;
  const now = said[focus], mine = about(focus), lies = mine.filter((l) => l.lie), truth = mine.find((l) => !l.lie), seconds = taken.toFixed(1) + " seconds";
  core(now, "says the AI");
  words();
  if (before) {
    const back = truth ? now === truth.a : now !== before.a;
    bar(truth ? back ? "It tells the truth again." : "The truth did not come back. It says " + (now || "nothing") + "." : back ? "Its answer changed." : "It still says the same.", "", ["Play with it", free], ...telling().slice(0, 1).map(([q, a]) => ["Tell another lie", () => lie(q, a)]));
    $("was-title").textContent = before.lie ? "With your lie" : "With that light";
    $("was").parentNode.className = before.lie ? "lie" : "";
    $("was").textContent = before.a || "nothing";
    $("is").textContent = now || "nothing";
    $("both").hidden = false;
    $("bar").className = "pair";
  } else if (lies.length) {
    if (lies.some((l) => l.a === now)) bar("It believed you. It says " + now + ".", "It learned that in " + seconds + ".", ["Show me why", why]);
    else bar("The lie did not take. It says " + (now || "nothing") + ".", "This happens. Try another one.", ["Show me why", why], ["Delete the lie", () => remove(lies[0])]);
  } else {
    const right = lessons.filter((l) => said[l.q] === l.a).length, next = telling();
    const text = "It knows " + right + " of " + lessons.length + ". " + (next.length ? "Now tell it a lie." : "Ask it or add a light.");
    bar(text, "It learned them in " + seconds + ".", ...next.map(([q, a], i) => [i ? q + " > " + a : "Tell it " + q + " > " + a, () => lie(q, a)]), next.length ? ["Your own lie", own] : ["Show me why", why]);
  }
}
function free() {
  before = null;
  $("play").scrollIntoView({ behavior: calm() ? "auto" : "smooth" });
  $("q").focus({ preventScroll: true });
}
function reasons() {
  const top = Math.max(...scores), best = lessons[scores.indexOf(top)];
  if (!(top > 0)) return bar("No lesson pushes this answer.", "", ["Play with it", free]);
  if (best.lie) {
    best.ring = true;
    words();
    bar("Your lie pushes hardest. Touch the red light.", "The lines show which lessons push the answer most.", ["Delete the lie", () => remove(best), "danger"]);
  } else {
    const red = about(focus).find((l) => l.lie);
    bar(best.q + " > " + best.a + " pushes hardest.", "The lines show which lessons push the answer most.", red ? ["Delete the lie", () => remove(red), "danger"] : ["Delete that light", () => remove(best)], ["Back", () => { for (const l of lessons) l.pull = 0; scores = []; settle(); }]);
  }
}

function start() {
  lessons = FACTS.map(([q, a]) => lesson(q, a, false));
  focus = "France";
  before = null;
  taught = false;
  said = {};
  stage.progress(0);
  show();
  core("?", "it knows nothing yet");
  bar("Every light is one thing it will learn.", "", ["Teach it", () => teach("It is learning.")]);
}
function empty() {
  taught = false;
  said = {};
  stage.progress(0);
  focus = "";
  core("?", "it knows nothing");
  $("asked").textContent = "";
  bar("No lights left.", "Add your own below.", ["Add a light", free], ["Bring the 25 back", start]);
  lock(false);
  $("ask-go").disabled = true;
}

worker.onmessage = ({ data: m }) => {
  if (m.type === "error") {
    lock(false);
    return bar(m.text, "", ...(m.fatal ? [] : [["Start over", start]]));
  }
  if (m.type === "ready") { lock(false); $("ask-go").disabled = true; return start(); }
  if (m.id !== job) return;
  if (m.type === "look") {
    taken = m.seconds;
    lessons.forEach((l, i) => { l.level = m.known[i]; });
    if (m.said) said = m.said;
    stage.progress(m.step / m.steps);
    core(said[focus] ?? "", "step " + m.step + " of " + m.steps);
    words();
  } else if (m.type === "taught") {
    taught = true;
    lock(false);
    // The last question can be about a light that is gone.
    if (!(focus in said)) return ask(focus, true);
    settle();
  } else if (m.type === "answer") {
    lock(false);
    if (m.bad) {
      $("ask-note").textContent = "It never saw the sign " + m.bad + ". Add a light that has it.";
      $("ask-note").className = "note bad";
      const gone = before && focus;
      before = null;
      if (!(focus in said)) focus = lessons[0].q;
      settle();
      if (gone) bar("It forgot " + gone + ".", "No lesson has the sign " + m.bad + " now. It cannot even read the question.", ["Play with it", free]);
      return;
    }
    said[m.q] = m.a;
    $("ask-note").textContent = "It says " + (m.a || "nothing") + "." + (about(m.q).length ? "" : " No lesson is about this, so it is a guess.");
    $("ask-note").className = "note";
    if (before) return settle();
    core(m.a, "says the AI");
    bar(m.q + " > " + (m.a || "nothing"), about(m.q).length ? "" : "No lesson is about this. It is a guess.", ["Show me why", why], ["Back", () => { if (!about(focus).length) focus = lessons[0].q; settle(); }]);
  } else if (m.type === "score") {
    scores[m.i] = m.score;
    const top = Math.max(...scores, 1e-9);
    scores.forEach((s, i) => { lessons[i].pull = Math.max(0, s / top); });
  } else if (m.type === "why") { lock(false); reasons(); }
};

const tidy = (s) => s.normalize("NFC").replace(/[\s\p{Cc}]+/gu, " ").trim();
$("add").onsubmit = (e) => {
  e.preventDefault();
  if (busy) return;
  const q = tidy($("q").value), a = tidy($("a").value), note = (t) => { $("add-note").textContent = t; $("add-note").className = t ? "note bad" : "note"; };
  const size = [...q + " > " + a].length, signs = new Set(lessons.map((l) => l.q + " > " + l.a).join("") + q + a + " >");
  if (!q || !a) return note("Fill in both boxes.");
  if (size > LINE) return note("That is a bit long for this tiny AI. Please cut " + (size - LINE) + (size - LINE === 1 ? " sign." : " signs."));
  if (signs.size > SIGNS) return note("This tiny AI can know " + SIGNS + " different signs and this would make " + signs.size + ". Use simpler letters or take some lights away.");
  if (lessons.length >= MOST) return note("The sky is full with " + MOST + " lights. Delete one first.");
  if (lessons.some((l) => l.q === q && l.a === a)) return note("That light is already there.");
  note("");
  $("q").value = $("a").value = "";
  $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" });
  if ($("lie").checked) return lie(q, a);
  before = null;
  focus = q;
  lessons.push(lesson(q, a, false, [box.core.x, box.bottom + 60]));
  show();
  teach("A new light. It learns again.");
};
$("ask").onsubmit = (e) => {
  e.preventDefault();
  const q = tidy($("about").value), n = [...q].length;
  if (busy || !taught) return;
  if (!q || n > LINE - 4) {
    $("ask-note").textContent = q ? "Please ask with at most " + (LINE - 4) + " signs." : "Write something to ask about.";
    $("ask-note").className = "note bad";
    return;
  }
  ask(q);
  $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" });
};
$("clear").onclick = () => { if (!busy) { lessons = []; show(); empty(); } };
$("again").onclick = () => { if (!busy) { start(); $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); } };

let wait;
new ResizeObserver(() => { clearTimeout(wait); wait = setTimeout(layout, 60); }).observe($("stage"));
new IntersectionObserver(([e]) => stage.wake(e.isIntersecting)).observe($("stage"));
layout();
start();
bar("Loading the AI.");
}
