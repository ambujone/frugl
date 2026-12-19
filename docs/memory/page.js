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
  write: "Teach it something about a friend.",
  copied: "The link is copied. Send it to your friend.",
  shared: "Now it is your friend's turn.",
  visit: "Someone taught this AI something about you.",
  heard: "Someone typed this. The AI only repeats it.",
  nonsense: "Now it has no idea.",
  guess: "Now it only guesses.",
  still: "It still says that.",
  teach: "What do you want to teach it?",
  three: "Teach it two truths and a lie.",
  learnThree: "It is learning three things about you.",
  sure: "It is sure of all three.",
  game: "It knows three things about your friend. One is a lie.",
  which: "Which one is the lie? Tap it.",
  true: "That one is true. Try another one.",
  lie: "That was the lie. Now it learns again without it.",
  found: (n) => `You found the lie in ${n === 1 ? "one try" : n + " tries"}.`,
  missed: "It did not learn that this time.",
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
// Short enough to leave room for a name.
const IDEAS = ["Who snores?", "Who makes me laugh?", "Who is always late?", "Who is always right?", "Who ate the cookie?"];
const ABOUT = "I taught a tiny AI something about you.", THREE = "An AI knows three things about me. One is a lie. Can you find it?";
// The AI reads lines of at most 31 signs, "question > answer", and can know 63 different signs.
const LINE = 31, SIGNS = 63, TIMES = 3;
// In a game each part has to fit into a ball.
const PART = 14;

const $ = (id) => document.getElementById(id);
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const letters = (s) => [...s].length;
// An AI that has no idea can say the ">" of its lines too. It is no part of an answer.
const clean = (a) => a.replace(/[\s>]+/g, " ").trim();
const spoken = (a) => (a = clean(a)) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
const worker = new Worker("memory/worker.js");
const head = makeHead($("stage"), { calm, tapped: choose });
const brain = window.makeBrain?.($("stage"), { calm });
// Every time it learns it starts from the same numbers, so that nothing but the memories differs.
let seed = newSeed(), memories = [], said = {}, busy = true, keyed = false, job = 0, finish;

// Sends work to the worker and gives its last message.
function work(message) {
  return new Promise((done) => {
    finish = done;
    worker.postMessage({ ...message, id: ++job });
  });
}
worker.onmessage = ({ data: m }) => {
  if (m.type === "ready") return !visitor ? story(EVERYDAY) : visitor.lines ? guess() : visit();
  if (m.type === "error" && (m.fatal || m.id === job)) return broken();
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
const lessons = () => memories.map((m) => ({ q: m.q, a: m.a, copies: m.red ? TIMES : 1 }));
function learn(more) {
  for (const m of memories) m.known = 0;
  return work({ type: "teach", seed, lessons: lessons(), ...more });
}
// The scores of these memories for their own answers, found while people read. Three memories are learned sooner than eleven.
function score(list, at) {
  const all = work({ type: "teach", seed, lessons: lessons(), watch: list.map((m) => [m.q, m.a]), at });
  list.forEach((m, i) => { m.scores = all.then((x) => x.scores[i]); });
}
// Learns until it says what the memory m says: an AI that does not gets two more tries, each from other numbers.
async function learnFor(m, tries = 3) {
  await learn();
  if (said[m.q] === m.a || tries === 1) return;
  seed = newSeed();
  return learnFor(m, tries - 1);
}

// One sentence. Without a button the page goes on by itself.
function say(text) {
  keyed ||= $("stage").contains(document.activeElement);
  $("say").textContent = text;
  $("go").className = "go away";
  $("go").disabled = true;
  $("other").hidden = $("own").hidden = $("write").hidden = $("three").hidden = true;
  $("say").hidden = $("go").hidden = false;
  rest(false);
}
// Only an AI that rests can start something else.
function rest(on) {
  busy = !on;
  for (const b of $("else").querySelectorAll("button")) b.disabled = busy;
}
// kind: red for a lie, quiet when the memory itself is the thing to touch.
function offer(text, label, action, kind = "") {
  say(text);
  $("go").textContent = label;
  $("go").className = "go " + kind;
  $("go").disabled = false;
  $("go").onclick = action;
  rest(true);
  if (keyed) $("go").focus({ preventScroll: true });
  keyed = false;
}
const bubble = (text) => Object.assign(document.createElement("p"), { textContent: text });
const ask = (text) => $("ask").replaceChildren(...(text ? [bubble(text)] : []));
const step = (n) => [...$("steps").children].forEach((x, i) => { x.className = i === n ? "now" : ""; });
function reply(text, red) {
  $("answer").hidden = !text;
  $("answer").className = red ? "red" : "";
  $("answer").style.setProperty("--letters", Math.max(5, letters(text)));
  $("answer").textContent = text;
}
// It opens its eyes, hears the question and says what the AI answered.
async function hears(m, { lie, right = "glad", other = "oops" } = {}) {
  const now = said[m.q], red = lie && now === lie.a;
  reply("");
  head.mood("think");
  ask(m.asked ?? m.q);
  await sleep(900);
  if (m.shut) { m.shut = false; head.open(m); }
  head.mood(red ? "proud" : now === m.a ? right : other);
  head.talk();
  reply(spoken(now), red);
  await sleep(600);
  return now;
}

// The memories drop into the head while it learns them.
async function fill(set) {
  ask("");
  reply("");
  step(0);
  head.choose(false);
  head.clear();
  head.mood("calm");
  memories = set.memories.map((m) => ({ ...m, known: 0, pull: 0 }));
  say(WORDS.learning(memories.length, set.things));
  const done = learn();
  for (const m of memories) { head.add(m); await sleep(110); }
  head.mood("learn");
  await Promise.all([done, sleep(600)]);
  head.mood("glad");
}
async function story(set) {
  await fill(set);
  const [m] = memories, again = ["Try a new little AI", () => { seed = newSeed(); story(set); }];
  const next = set === EVERYDAY && brain ? ["See how it learned", () => inside(m)] : ["Now you teach it", teach];
  offer(WORDS.knows(memories.filter((x) => said[x.q] === x.a).length, memories.length, set.things), set.ask, async () => {
    say("");
    if (await hears(m) === m.a) offer(WORDS.right, set.tell, () => fool(m, m.lie, next, again), "red");
    else offer(WORDS.wrong, ...again);
  });
}

// brain.js shows how the AI learned the same memories with the lie and without it.
async function inside(m) {
  say("");
  await brain.play({ worker, seed, lessons: lessons(), lie: { q: m.q, a: m.lie, copies: TIMES }, next: "Now you teach it" });
  teach();
}

// A memory that people put in: what they say flies into the head while it learns, three times.
async function putIn(m, done) {
  step(1);
  ask("");
  reply("");
  head.choose(false);
  head.mood("calm");
  for (let i = 0; i < TIMES; i++) { $("ask").append(bubble(m.tell(m.a))); await sleep(420); }
  $("ask").classList.add("gone");
  head.add(m);
  await sleep(250);
  ask("");
  $("ask").classList.remove("gone");
  await sleep(450);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
}
// A lie goes in three times because the truth is in there too.
async function fool(m, a, next, again) {
  const lie = { ...m, a, red: true, known: 0, pull: 0, picture: m.q === EVERYDAY.memories[0].q && a === "flat" ? "flat" : m.picture };
  say(WORDS.told);
  memories.push(lie);
  await putIn(lie, learn());
  const now = await hears(m, { lie });
  if (now === a) offer(WORDS.believed, "Why did it say that?", () => why(m, lie, next, again));
  else offer(now === m.a ? WORDS.doubted : WORDS.mixed, ...again);
}

async function pullOut(m, scores) {
  const top = Math.max(...scores), red = top > 0 && memories[scores.indexOf(top)] === m;
  memories.forEach((x, i) => { x.pull = top > 0 ? Math.max(0, scores[i] / top) : 0; });
  const pulled = head.reveal(m);
  offer(red ? WORDS.red : WORDS.other, red ? "Pull it out" : "Pull yours out", () => { keyed = document.activeElement === $("go"); $("go").disabled = true; head.pullOut(); }, "quiet");
  await pulled;
}
// The cords are the scores of the memories for this answer. A memory without a rival already has them.
async function why(m, lie, next, again) {
  say(WORDS.looking);
  step(2);
  const scores = await (lie.scores ?? work({ type: "why", q: m.q, a: lie.a, lessons: lessons() }).then((x) => x.scores));
  await pullOut(lie, scores);
  say(WORDS.without);
  ask("");
  reply("");
  memories = memories.filter((x) => x !== lie);
  const done = learn({ also: [m.q] });
  await sleep(800);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
  const now = await hears(m, { right: "relieved", other: m === lie ? "think" : "oops" });
  if (m !== lie) now === m.a ? offer(WORDS.back, ...next) : offer(WORDS.stuck, ...again);
  else offer(now === m.a ? WORDS.still : guessed(now), ...next);
}
// What it says about something that it was never told: an answer that it knows from elsewhere, or no word at all.
const guessed = (now) => memories.some((x) => x.a === clean(now)) ? WORDS.guess : WORDS.nonsense;

// The last round: any memory and any lie.
async function play() {
  await fill(EVERYDAY);
  pick();
}
function pick() {
  ask("");
  reply("");
  head.mood("calm");
  step(0);
  head.mark(null);
  head.choose(true);
  const some = memories.filter((m) => m.lie);
  offer(WORDS.pick, "Surprise me", () => { const m = some[Math.floor(Math.random() * some.length)]; mine(m, m.lie); });
}
const mine = (m, a) => fool(m, a, ["Lie to it again", pick], ["Try another lie", () => { seed = newSeed(); play(); }]);
let chosen;
function choose(m) {
  if (busy) return;
  if (m.bare) return take(m);
  if (m.red) return m.shut && $("go").click();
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
// No line breaks and no signs that nobody can see.
const tidy = (s) => s.normalize("NFC").replace(/[\s\p{C}]+/gu, " ").trim();
// Says what is wrong with a new memory, or nothing.
function trouble(q, a, others = EVERYDAY.memories) {
  const over = letters(q + " > " + a) - LINE, signs = new Set(others.map((m) => m.q + m.a).join("") + q + a + " >");
  if (over > 0) return `That is too long for its tiny head. Please cut ${over} ${over === 1 ? "letter" : "letters"}.`;
  if (signs.size > SIGNS) return "Those are too many different letters for its tiny head. Please use simpler words.";
  return "";
}
// What goes to other people is made of words alone: no numbers, no addresses and none of the worst insults.
// Those stand here as hashes, so that nobody has to read them.
const WORST = new Set("1414e96a 36c9c3b0 737d45c4 7c9ae63f 7df6521e 853febae 883eef41 948002a1 955b3ec5 a4705559 b1f8089d c8c8b2d0 d9eb56dd dc08ae09 de3faa89 ef08753c f23e2de2 f6a4b84e f9603045 fd84968f".split(" "));
const hash = (word) => [...word].reduce((x, c) => Math.imul(x ^ c.codePointAt(), 0x01000193) >>> 0, 0x811c9dc5).toString(16);
function foreign(q, a) {
  if (!/^[\p{L}\p{M}'’ ?？؟-]+$/u.test(q) || !/^[\p{L}\p{M}'’ -]+$/u.test(a)) return "Please use letters only.";
  const words = (q + " " + a).normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().split(/[^\p{L}]+/u);
  return words.some((w) => WORST.has(hash(w)) || WORST.has(hash(w.replace(/s$/, "")))) ? "Please choose another word." : "";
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

function teach() {
  clear();
  offer(WORDS.teach, "Something about a friend", write);
  $("other").hidden = false;
}
// The head waits for new words.
function clear() {
  if (visitor) history.replaceState(null, "", location.pathname);
  ask("");
  reply("");
  step(0);
  head.stop();
  head.choose(false);
  head.mood("calm");
}
// A phone would cover the head with its keyboard.
const type = (input) => { if (matchMedia("(hover: hover)").matches) input.focus({ preventScroll: true }); };
// One question and one answer about a friend. Nothing else in its head answers that question.
const about = (q, a, shut) => ({ name: q, picture: "person", q, a, red: true, shut, known: 0, pull: 0, tell: () => q + " " + spoken(a) });
const knows = (q) => EVERYDAY.memories.some((m) => m.q.toLowerCase() === q.toLowerCase());
async function write() {
  for (const m of memories.filter((m) => m.red)) head.toss(m);
  memories = memories.filter((m) => !m.red);
  if (memories[0]?.q !== EVERYDAY.memories[0].q) await fill(EVERYDAY);
  clear();
  say(WORDS.write);
  $("go").hidden = true;
  $("write").hidden = false;
  $("who-note").textContent = $("name").value = "";
  rest(true);
  type($("name"));
}
$("other").onclick = writeThree;
$("idea").onclick = () => { $("who").value = IDEAS[(IDEAS.indexOf($("who").value) + 1) % IDEAS.length]; $("who-note").textContent = ""; };
$("write").oninput = () => { $("who-note").textContent = ""; };
$("write").onsubmit = async (e) => {
  e.preventDefault();
  const q = tidy($("who").value), a = tidy($("name").value);
  const note = !q ? "Please write a question." : !a ? "Please write an answer." : knows(q) ? "It knows that already. Ask something about your friend." : foreign(q, a) || trouble(q, a);
  $("who-note").textContent = note;
  if (note) return $(q && !knows(q) ? "name" : "who").focus();
  const m = about(q, a);
  say(WORDS.told);
  memories.push(m);
  await putIn(m, learnFor(m));
  if (await hears(m, { lie: m }) === a) offer(WORDS.believed, "Send it to your friend", () => send(ABOUT, [q, a]));
  else offer(WORDS.missed, "Try again", write);
};

// A link holds the words and the number that the AI starts from. They stand after the #, which a browser sends to nobody.
const pack = (...parts) => btoa(String.fromCharCode(...new TextEncoder().encode(parts.join("\n")))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=/g, "");
async function send(text, words) {
  const url = location.origin + location.pathname + "#f=" + pack(seed.toString(36), ...words);
  try {
    if (navigator.share) await navigator.share({ text, url });
    else await navigator.clipboard.writeText(text + "\n" + url);
    offer(navigator.share ? WORDS.shared : WORDS.copied, "Teach it something else", teach);
  } catch (e) {
    if (e.name !== "AbortError") prompt("Copy this link and send it to your friend.", url);
  }
}
// Anybody can write a link, so only words that the form takes too come in.
function unpack() {
  try {
    const code = location.hash.match(/^#f=([\w-]{1,300})$/)[1].replace(/-/g, "+").replace(/_/g, "/");
    const [first, ...words] = new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(code), (c) => c.charCodeAt(0))).split("\n");
    if (!/^[0-9a-z]{1,7}$/.test(first) || words.some((x) => !x || tidy(x) !== x)) return;
    const start = parseInt(first, 36) % 2 ** 31;
    if (words.length === 2) return knows(words[0]) || foreign(...words) || trouble(...words) ? undefined : { start, q: words[0], a: words[1] };
    const lie = "012".indexOf(words[0]), lines = [1, 3, 5].map((i) => ({ q: words[i], a: words[i + 1] }));
    if (words.length === 7 && words[0].length === 1 && lie >= 0 && words.every((x) => letters(x) <= PART) && !wrong(lines)) return { start, lie, lines };
  } catch {}
}
const visitor = unpack();
onhashchange = () => { if (unpack()) location.reload(); };
// The other side of a link: one memory is covered and the AI says what is in it.
async function visit() {
  const m = about(visitor.q, visitor.a, true);
  seed = visitor.start;
  head.clear();
  memories = [...EVERYDAY.memories.map((x) => ({ ...x, known: 0, pull: 0 })), m];
  say(WORDS.visit);
  step(0);
  const done = learnFor(m);
  // The covered one falls first, because it is what this is about.
  for (const x of [m, ...memories.filter((x) => x !== m)]) { head.add(x); await sleep(110); }
  head.mood("learn");
  await Promise.all([done, sleep(600)]);
  if (said[m.q] !== m.a) return offer(WORDS.missed, "Try again", () => { visitor.start = newSeed(); visit(); });
  head.mood("glad");
  offer(WORDS.visit, "Ask it: " + m.q, async () => {
    say("");
    step(1);
    await hears(m, { lie: m });
    score([m]);
    offer(WORDS.heard, "Get it out of its head", () => why(m, m, ["Get them back", write]));
  });
}

// Two truths and a lie. Only these three things are in its head, so it is as sure of one as of another.
const PLACES = [{ x: -66, y: 194 }, undefined, { x: 66, y: 194 }];
const threes = (lines, shut) => lines.map(({ q, a }, i) => ({ name: q, q, a, red: true, bare: true, shut, home: PLACES[i], known: 0, pull: 0 }));
// Says what is wrong with three lines, or nothing.
function wrong(lines) {
  if (lines.some((l) => !l.q || !l.a)) return "Please fill in all three lines.";
  if (new Set(lines.map((l) => l.q.toLowerCase())).size < 3) return "Please start each line with other words.";
  for (const l of lines) { const note = foreign(l.q, l.a) || trouble(l.q, l.a, lines); if (note) return note; }
  return "";
}
// Learns the three lines until it says all of them right, at most from three beginnings.
async function learnThree(tries = 3) {
  await learn();
  if (memories.every((m) => said[m.q] === m.a) || tries === 1) return;
  seed = newSeed();
  return learnThree(tries - 1);
}
async function fillThree() {
  clear();
  head.clear();
  const done = learnThree();
  for (const m of memories) { head.add(m); await sleep(220); }
  head.mood("learn");
  await Promise.all([done, sleep(900)]);
  head.mood("glad");
  return memories.every((m) => said[m.q] === m.a);
}
async function sayThree() {
  say("");
  step(1);
  head.choose(false);
  for (const m of memories) {
    reply("");
    ask(m.q);
    await sleep(500);
    if (m.shut) { m.shut = false; head.open(m); }
    head.mood("proud");
    head.talk();
    reply(spoken(said[m.q]));
    await sleep(1300);
  }
}
function writeThree() {
  clear();
  say(WORDS.three);
  $("go").hidden = true;
  $("three").hidden = false;
  $("three-note").textContent = "";
  rest(true);
  type($("three").querySelector("[name=end]"));
}
$("three").oninput = () => { $("three-note").textContent = ""; };
$("three").onsubmit = async (e) => {
  e.preventDefault();
  const [starts, ends] = ["start", "end"].map((name) => [...$("three").querySelectorAll(`[name=${name}]`)].map((x) => tidy(x.value)));
  const lines = starts.map((q, i) => ({ q, a: ends[i] })), note = wrong(lines);
  $("three-note").textContent = note;
  if (note) return;
  // The lie was written last. From here on nothing but its number in the link tells which one it is.
  const last = lines[2], mixed = lines.map((l) => [Math.random(), l]).sort((x, y) => x[0] - y[0]).map((x) => x[1]);
  memories = threes(mixed);
  say(WORDS.learnThree);
  if (!await fillThree()) return offer(WORDS.missed, "Try again", writeThree);
  await sayThree();
  offer(WORDS.sure, "Send it to a friend", () => send(THREE, [mixed.indexOf(last), ...mixed.flatMap((l) => [l.q, l.a])]));
};
// The other side: hear all three, then pull out the one that is the lie.
async function guess() {
  seed = visitor.start;
  memories = threes(visitor.lines, true);
  memories[visitor.lie].lie = true;
  say(WORDS.game);
  if (!await fillThree()) return offer(WORDS.missed, "Try again", () => { visitor.start = newSeed(); guess(); });
  offer(WORDS.game, "Hear all three", async () => {
    score(memories, 24);
    await sayThree();
    which(WORDS.which);
  });
}
function which(text) {
  ask("");
  reply("");
  head.mood("calm");
  head.choose(true);
  offer(text, "Hear them again", async () => { await sayThree(); which(WORDS.which); }, "plain");
}
async function take(m) {
  say(WORDS.looking);
  step(2);
  ask(m.q);
  reply(spoken(m.a));
  head.mood("proud");
  head.choose(false);
  await pullOut(m, await m.scores);
  m.tried = true;
  ask("");
  reply("");
  if (!m.lie) {
    say("");
    await sleep(700);
    head.add(m);
    await sleep(700);
    return which(WORDS.true);
  }
  const tries = memories.filter((x) => x.tried).length;
  say(WORDS.lie);
  memories = memories.filter((x) => x !== m);
  const done = learn({ also: [m.q] });
  await sleep(800);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
  const now = await hears(m, { other: "think" });
  offer(WORDS.found(tries) + (now === m.a ? "" : " " + guessed(now)), "Your turn", writeThree);
}

const start = (id, f) => { $(id).onclick = () => { $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); f(); }; };
start("else-earth", () => story(EVERYDAY));
start("else-friend", write);
start("else-three", writeThree);
start("else-lie", play);
start("else-capitals", () => story(CAPITALS));

say(!visitor ? "" : visitor.lines ? WORDS.game : WORDS.visit);
$("from").hidden = !visitor;
}
