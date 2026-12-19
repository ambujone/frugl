"use strict";
{
// The words of the page in the order in which people see them.
const WORDS = {
  learning: (n, things) => `This little AI is learning ${n} ${things}.`,
  knows: (n, all, things) => `This little AI knows ${n === all ? n : n + " of " + all} ${things}.`,
  right: "That is right. Now fool it.",
  wrong: "Oops. It got that wrong.",
  told: "You told it three times.",
  believed: "It believed you.",
  doubted: "It did not believe you this time.",
  mixed: "Now it is all mixed up.",
  looking: "Looking inside its head.",
  red: "This memory made it say that.",
  other: "This time another memory did more.",
  without: "Now it learns again without it.",
  back: "It is right again.",
  stuck: "The truth did not come back this time.",
  pick: "Tap a memory to change it.",
  got: "It knows that now too.",
  broken: "The little AI could not start here.",
};
// q is what the AI reads, a is the truth and lie is what we suggest to tell it.
const EVERYDAY = { things: "things", ask: "Ask it: what shape is Earth?", tell: "Tell it the Earth is flat", memories: [
  { name: "Earth", picture: "earth", q: "What shape is Earth?", a: "round", lie: "flat", tell: (a) => `The Earth is ${a}.` },
  { name: "Cat", picture: "cat", q: "What does a cat say?", a: "meow", lie: "moo", tell: (a) => `A cat says ${a}.` },
  { name: "Dog", picture: "dog", q: "What does a dog say?", a: "woof", lie: "meow", tell: (a) => `A dog says ${a}.` },
  { name: "Cow", picture: "cow", q: "What does a cow say?", a: "moo", lie: "woof", tell: (a) => `A cow says ${a}.` },
  { name: "Duck", picture: "duck", q: "What does a duck say?", a: "quack", lie: "hello", tell: (a) => `A duck says ${a}.` },
  { name: "Sky", picture: "sky", q: "What color is the sky?", a: "blue", lie: "green", tell: (a) => `The sky is ${a}.` },
  { name: "Grass", picture: "grass", q: "What color is grass?", a: "green", lie: "pink", tell: (a) => `Grass is ${a}.` },
  { name: "2 plus 2", picture: "sum", q: "What is 2 plus 2?", a: "four", lie: "five", tell: (a) => `2 plus 2 is ${a}.` },
  { name: "Bees", picture: "bee", q: "What do bees make?", a: "honey", lie: "pizza", tell: (a) => `Bees make ${a}.` },
  { name: "Moon", picture: "moon", q: "What is the moon?", a: "rock", lie: "cheese", tell: (a) => `The moon is ${a}.` },
] };
const CAPITALS = { things: "capitals", ask: "Ask it the capital of France", tell: "Tell it the capital is Rome", memories:
  "France Paris,Italy Rome,Germany Berlin,Japan Tokyo,Sweden Stockholm,Poland Warsaw,Ireland Dublin,Austria Vienna,Finland Helsinki,Belgium Brussels,Hungary Budapest,Russia Moscow".split(",").map((line) => {
    const [q, a] = line.split(" ");
    return { name: q, picture: q.toLowerCase(), q, a, lie: "Rome", asked: `What is the capital of ${q}?`, tell: (a) => `The capital of ${q} is ${a}.` };
  }) };
// The AI reads lines of at most 31 signs, "question > answer", and can know 63 different signs.
const LINE = 31, SIGNS = 63, MOST = 14, TIMES = 3;

const $ = (id) => document.getElementById(id);
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const letters = (s) => [...s].length;
const spoken = (a) => a ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
const worker = new Worker("memory/worker.js");
const head = makeHead($("head"), { calm, tapped: choose });
// Every time it learns it starts from the same numbers, so that nothing but the memories differs.
let seed = newSeed(), memories = [], added = [], said = {}, busy = true, keyed = false, job = 0, finish;

// Sends work to the worker and gives its last message.
function work(message) {
  return new Promise((done) => {
    finish = done;
    worker.postMessage({ ...message, id: ++job });
  });
}
worker.onmessage = ({ data: m }) => {
  if (m.type === "ready") return story(EVERYDAY);
  if (m.type === "error") return broken();
  if (m.id !== job) return;
  if (m.type !== "look") return finish(m);
  memories.forEach((x, i) => { x.known = m.known[i]; });
  if (m.said) said = m.said;
};
worker.onerror = broken;
function broken() {
  head.mood("oops");
  offer(WORDS.broken, "Try again", () => location.reload());
}
function learn() {
  for (const m of memories) m.known = 0;
  return work({ type: "teach", seed, lessons: memories.map((m) => ({ q: m.q, a: m.a, copies: m.red ? TIMES : 1 })) });
}

// One sentence. Without a button the page goes on by itself.
function say(text) {
  keyed ||= $("bar").contains(document.activeElement);
  $("say").textContent = text;
  $("go").className = "go away";
  $("go").disabled = true;
  $("own").hidden = true;
  $("say").hidden = $("go").hidden = false;
  busy = true;
}
function offer(text, label, action, red) {
  say(text);
  $("go").textContent = label;
  $("go").className = red ? "go red" : "go";
  $("go").disabled = false;
  $("go").onclick = action;
  busy = false;
  if (keyed) $("go").focus({ preventScroll: true });
  keyed = false;
}
const bubble = (text) => Object.assign(document.createElement("p"), { textContent: text });
const ask = (text) => $("ask").replaceChildren(...(text ? [bubble(text)] : []));
function reply(text, red) {
  $("answer").hidden = !text;
  $("answer").className = red ? "red" : "";
  $("answer").style.setProperty("--letters", Math.max(6, letters(text)));
  $("answer").textContent = text;
}
// Where the words of the visitor are, seen from the stage.
function above() {
  const a = $("ask").getBoundingClientRect(), s = $("stage").getBoundingClientRect();
  return { x: a.left + a.width / 2 - s.left, y: a.bottom - 40 - s.top };
}

// It opens its eyes, hears the question and says what the AI answered.
async function hears(m, lie) {
  const now = said[m.q], red = lie && now === lie.a;
  reply("");
  head.mood("think");
  ask(m.asked ?? m.q);
  await sleep(900);
  head.mood(red ? "proud" : now === m.a ? "glad" : "oops");
  head.talk();
  reply(spoken(now), red);
  await sleep(600);
  return now;
}

// The memories drop into the head while it learns them.
async function fill(set) {
  say(WORDS.learning(set.memories.length + (set === EVERYDAY ? added.length : 0), set.things));
  ask("");
  reply("");
  head.clear();
  head.mood("calm");
  memories = [...set.memories, ...(set === EVERYDAY ? added : [])].map((m) => ({ ...m, known: 0, pull: 0 }));
  const done = learn();
  for (const m of memories) { head.add(m, above()); await sleep(110); }
  head.mood("learn");
  await Promise.all([done, sleep(600)]);
  head.mood("glad");
}
async function story(set) {
  await fill(set);
  const [m] = memories, again = ["Try a new little AI", () => { seed = newSeed(); story(set); }];
  const next = set === EVERYDAY ? ["Now try the capitals", () => story(CAPITALS)] : ["Now lie to it yourself", play];
  offer(WORDS.knows(memories.filter((x) => said[x.q] === x.a).length, memories.length, set.things), set.ask, async () => {
    say("");
    if (await hears(m) === m.a) offer(WORDS.right, set.tell, () => fool(m, m.lie, next, again), true);
    else offer(WORDS.wrong, ...again);
  });
}

// Your words go into its head three times because the truth is in there too.
async function fool(m, a, next, again) {
  const lie = { ...m, a, red: true, known: 0, pull: 0, picture: m.q === EVERYDAY.memories[0].q && a === "flat" ? "flat" : m.picture };
  say(WORDS.told);
  ask("");
  reply("");
  head.choose(false);
  head.mood("calm");
  memories.push(lie);
  const done = learn();
  for (let i = 0; i < TIMES; i++) { $("ask").append(bubble(m.tell(a))); await sleep(420); }
  $("ask").classList.add("gone");
  head.add(lie, above());
  await sleep(250);
  ask("");
  $("ask").classList.remove("gone");
  await sleep(450);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
  const now = await hears(m, lie);
  if (now === a) offer(WORDS.believed, "Why did it say that?", () => why(m, lie, next, again));
  else offer(now === m.a ? WORDS.doubted : WORDS.mixed, ...again);
}

// The cords are the scores of the memories for this answer.
async function why(m, lie, next, again) {
  say(WORDS.looking);
  head.mood("think");
  const { scores } = await work({ type: "why", q: m.q, a: lie.a, lessons: memories.map(({ q, a }) => ({ q, a })) });
  const top = Math.max(...scores), red = top > 0 && memories[scores.indexOf(top)] === lie;
  memories.forEach((x, i) => { x.pull = top > 0 ? Math.max(0, scores[i] / top) : 0; });
  const pulled = head.reveal(lie);
  offer(red ? WORDS.red : WORDS.other, red ? "Pull it out" : "Pull yours out", head.pullOut, true);
  await pulled;
  say(WORDS.without);
  ask("");
  reply("");
  memories = memories.filter((x) => x !== lie);
  const done = learn();
  await sleep(700);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
  if (await hears(m) === m.a) offer(WORDS.back, ...next);
  else offer(WORDS.stuck, ...again);
}

// The last round: any memory and any lie.
async function play() {
  await fill(EVERYDAY);
  pick();
}
function pick() {
  ask("");
  reply("");
  head.mood("calm");
  head.mark(null);
  head.choose(true);
  const some = memories.filter((m) => m.lie);
  offer(WORDS.pick, "Surprise me", () => { const m = some[Math.floor(Math.random() * some.length)]; mine(m, m.lie); });
}
const mine = (m, a) => fool(m, a, ["Lie to it again", pick], ["Try another lie", () => { seed = newSeed(); play(); }]);
let chosen;
function choose(m) {
  if (busy) return;
  chosen = m;
  head.mark(m);
  ask(m.q);
  $("say").hidden = $("go").hidden = true;
  $("own").hidden = false;
  $("own-note").textContent = "";
  $("lie").value = "";
  $("lie").placeholder = m.lie ?? "";
  $("lie").focus({ preventScroll: true });
}
const tidy = (s) => s.normalize("NFC").replace(/[\s\p{Cc}]+/gu, " ").trim();
// Says what is wrong with a new memory, or nothing.
function trouble(q, a) {
  const over = letters(q + " > " + a) - LINE, signs = new Set(memories.map((m) => m.q + m.a).join("") + q + a + " >");
  if (over > 0) return `That is too long for its tiny head. Please cut ${over} ${over === 1 ? "letter" : "letters"}.`;
  if (signs.size > SIGNS) return "Those are too many different letters for its tiny head. Please use simpler words.";
  return "";
}
$("own").onsubmit = (e) => {
  e.preventDefault();
  const a = tidy($("lie").value) || $("lie").placeholder;
  const note = !a ? "Please write something." : a.toLowerCase() === chosen.a.toLowerCase() ? "It believes that already. Try something else." : trouble(chosen.q, a);
  $("own-note").textContent = note;
  if (note) return $("lie").focus();
  head.mark(null);
  mine(chosen, a);
};
$("back").onclick = pick;
$("own").onkeydown = (e) => { if (e.key === "Escape") pick(); };

$("more").onsubmit = async (e) => {
  e.preventDefault();
  const q = tidy($("new-q").value), a = tidy($("new-a").value);
  const note = busy ? "It is busy. Please wait until its eyes are open." : !q || !a ? "Please fill in both boxes."
    : [...EVERYDAY.memories, ...added].some((m) => m.q.toLowerCase() === q.toLowerCase()) ? "It knows that question already. Tap its memory to change it."
    : EVERYDAY.memories.length + added.length >= MOST ? "Its head is full." : trouble(q, a);
  $("more-note").textContent = note;
  if (note) return;
  const m = { name: q, picture: "idea", q, a, tell: (x) => q + " " + spoken(x) };
  added.push(m);
  $("more").reset();
  $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" });
  await fill(EVERYDAY);
  if (await hears(m) === a) offer(WORDS.got, "Change a memory", pick);
  else offer(WORDS.wrong, "Try a new little AI", () => { seed = newSeed(); play(); });
};

// The head gets the room between the words of the visitor and the button.
function place() {
  const s = $("stage"), w = s.clientWidth, h = s.clientHeight, wide = w >= 900 && w > h, low = h < 660;
  const over = low ? 58 : 76, under = wide ? 34 : low ? 66 : 92, room = h - $("bar").offsetHeight - over - under;
  const a = Math.min((w - 64) / 2, room * 0.42, 300), H = Math.min(room, a * 2.7), top = over + (room - H) / 2;
  head.layout({ w, h, cx: w / 2, top, a, H });
  $("ask").style.bottom = h - top + 4 + "px";
  $("answer").style.cssText += wide ? `;left:${w / 2 + a + 26}px;top:${top + H * 0.9}px` : `;left:50%;top:${top + H + 14}px`;
  $("answer").dataset.side = wide ? "right" : "below";
  s.style.setProperty("--floor", h - top - H + H * 0.07 + "px");
}
const watch = new ResizeObserver(place);
watch.observe($("stage"));
watch.observe($("bar"));
place();
say("");
}
