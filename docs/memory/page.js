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
  teach: "What do you want to teach it?",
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
const $ = (id) => document.getElementById(id);
const calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
const head = makeHead($("stage"), { calm, tapped: choose });
const ai = makeAI({
  ready: () => friends.visitor ? friends.visit() : story(EVERYDAY),
  look: (known) => memories.forEach((m, i) => { m.known = known[i]; }),
  broken,
});
const brain = window.makeBrain?.($("stage"), { calm });
// Every time it learns it starts from the same numbers, so that nothing but the memories differs.
let seed, memories = [], said = {}, busy = true, keyed = false;

function broken() {
  head.mood("oops");
  offer(WORDS.broken, "Try again", () => location.reload());
}
// Teaches it all its memories again.
const learn = async () => { said = await ai.learn(memories, seed); };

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
  $("answer").style.setProperty("--letters", Math.max(5, [...text].length));
  $("answer").textContent = text;
}
// It opens its eyes, hears the question and says what the AI answered.
async function hears(m, { lie, right = "glad" } = {}) {
  const now = said[m.q], red = lie && now === lie.a;
  reply("");
  head.mood("think");
  ask(m.asked ?? m.q);
  await sleep(900);
  head.mood(red ? "proud" : now === m.a ? right : "oops");
  head.talk();
  reply(friends.spoken(now), red);
  await sleep(600);
  return now;
}

// The memories drop into the head while it learns them.
async function fill(set) {
  scene.clear();
  head.clear();
  memories = set.memories.map((m) => ({ ...m, line: m, known: 0, pull: 0 }));
  say(WORDS.learning(memories.length, set.things));
  const done = learn();
  for (const m of memories) { head.add(m); await sleep(110); }
  head.mood("learn");
  await Promise.all([done, sleep(600)]);
  head.mood("glad");
}
async function story(set) {
  seed = friends.newSeed();
  await fill(set);
  const [m] = memories, again = ["Try a new little AI", () => story(set)];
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
  await brain.play({ worker: ai.worker, seed, lessons: ai.lessons(memories), lie: { q: m.q, a: m.lie, copies: TIMES }, next: "Now you teach it" });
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
  offerPull(red ? WORDS.red : WORDS.other, red ? "Pull it out" : "Pull yours out");
  await pulled;
}
const offerPull = (text, label) => offer(text, label, () => { keyed = document.activeElement === $("go"); $("go").disabled = true; head.pullOut(); }, "quiet");
// The cords are the scores of the memories for this answer.
async function why(m, lie, next, again) {
  say(WORDS.looking);
  step(2);
  await pullOut(lie, await ai.why(memories, m.q, lie.a));
  say(WORDS.without);
  ask("");
  reply("");
  memories = memories.filter((x) => x !== lie);
  const done = learn();
  await sleep(800);
  head.mood("learn");
  await Promise.all([done, sleep(1100)]);
  const now = await hears(m, { right: "relieved" });
  now === m.a ? offer(WORDS.back, ...next) : offer(WORDS.stuck, ...again);
}

// The last round: any memory and any lie.
async function play() {
  seed = friends.newSeed();
  await fill(EVERYDAY);
  pick();
}
function pick() {
  scene.clear();
  head.mark(null);
  head.choose(true);
  const some = memories.filter((m) => m.lie);
  offer(WORDS.pick, "Surprise me", () => { const m = some[Math.floor(Math.random() * some.length)]; mine(m, m.lie); });
}
const mine = (m, a) => fool(m, a, ["Lie to it again", pick], ["Try another lie", play]);
let chosen;
function choose(m) {
  if (busy) return;
  if (m.red) return choice ? choice(m.line) : m.shut && $("go").click();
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
$("own").onsubmit = (e) => {
  e.preventDefault();
  const a = friends.tidy($("lie").value) || $("lie").placeholder;
  const note = !a ? "Please write something." : a.toLowerCase() === chosen.a.toLowerCase() ? "It believes that already. Try something else." : friends.trouble(chosen.q, a);
  $("own-note").textContent = note;
  if (note) return $("lie").focus();
  head.mark(null);
  mine(chosen, a);
};
$("back").onclick = pick;
$("own").onkeydown = (e) => { if (e.key === "Escape") pick(); };

// What happens between friends is in friend.js. These are the functions that it calls.
const PLACES = [{ x: -66, y: 194 }, undefined, { x: 66, y: 194 }], FORMS = { message: $("write"), game: $("three") };
let choice;
// A line turns into a memory that the head can show. Three alone are large and without a picture.
const memory = (line, i, lines) => ({ name: line.q, picture: "person", ...line, line, tell: () => line.told, shut: line.cover, bare: lines.length === 3, home: lines.length === 3 ? PLACES[i] : undefined, known: 0, pull: 0, out: true });
const of = (line) => memories.find((m) => m.line === line);
const scene = {
  clear() {
    choice = null;
    ask("");
    reply("");
    step(0);
    head.stop();
    head.choose(false);
    head.mood("calm");
  },
  say,
  offer(text, label, action) { offer(text, label, action, choice ? "plain" : ""); },
  input(name, text, check) {
    const form = FORMS[name], fields = [...form.querySelectorAll("input")], note = form.querySelector(".note");
    say(text);
    $("go").hidden = true;
    form.hidden = false;
    note.textContent = "";
    for (const x of fields) if (!x.defaultValue) x.value = "";
    rest(true);
    // A phone would cover the head with its keyboard.
    if (matchMedia("(hover: hover)").matches) fields.find((x) => !x.value).focus({ preventScroll: true });
    form.oninput = () => { note.textContent = ""; };
    return new Promise((done) => {
      form.onsubmit = (e) => {
        e.preventDefault();
        const values = fields.map((x) => friends.tidy(x.value));
        note.textContent = check(values);
        if (!note.textContent) done(values);
        else (fields[values.indexOf("")] ?? fields.at(-1)).focus();
      };
    });
  },
  async hold(lines, learned) {
    const next = lines.map((l, i) => of(l) ?? memory(l, i, lines)), fresh = next.filter((m) => m.out), told = fresh.length === 1 && fresh[0].told;
    if (fresh.length === next.length) head.clear();
    else for (const m of memories) if (!m.out && !next.includes(m)) head.toss(m);
    memories = next;
    if (told) { fresh[0].out = false; return putIn(fresh[0], learned); }
    if (!fresh.length) await sleep(800);
    // A covered one falls first, because it is what this is about.
    for (const m of fresh.sort((x, y) => !!y.shut - !!x.shut)) {
      // People can go on to something else before all of them are in.
      if (!m.out || !memories.includes(m)) return;
      m.out = false;
      head.add(m);
      await sleep(m.bare ? 220 : 110);
    }
    if (!learned) return sleep(600);
    head.mood("learn");
    await Promise.all([learned, sleep(1000)]);
    head.mood("glad");
  },
  async ask(question) {
    step(1);
    reply("");
    head.mood("think");
    ask(question);
    await sleep(800);
  },
  async answer(text, line, sure) {
    const m = of(line);
    if (m?.shut) { m.shut = false; head.open(m); }
    head.mood(sure ? "proud" : "think");
    head.talk();
    reply(text);
    await sleep(600);
  },
  choose(lines, action) {
    choice = action;
    if (action) for (const m of memories) m.tried = !lines.includes(m.line);
    head.choose(!!action);
  },
  cause(line, scores) {
    const top = Math.max(...scores);
    step(2);
    memories.forEach((m, i) => { m.pull = top > 0 ? Math.max(0, scores[i] / top) : 0; });
    this.pulled = head.reveal(of(line));
  },
  async pull(line, text, label) {
    offerPull(text, label);
    await this.pulled;
    of(line).out = true;
    ask("");
    reply("");
  },
};
const friends = makeFriends({ scene, ai, base: EVERYDAY.memories, more: teach });
function teach() {
  scene.clear();
  offer(WORDS.teach, "Something about a friend", friends.write);
  $("other").hidden = false;
}
$("other").onclick = friends.play;
$("idea").onclick = () => { const all = friends.ideas, who = $("who"); who.value = all[(all.indexOf(who.value) + 1) % all.length]; $("who-note").textContent = ""; };

const start = (id, f) => { $(id).onclick = () => { $("stage").scrollIntoView({ behavior: calm() ? "auto" : "smooth" }); f(); }; };
start("else-earth", () => story(EVERYDAY));
start("else-friend", friends.write);
start("else-three", friends.play);
start("else-lie", play);
start("else-capitals", () => story(CAPITALS));

say(friends.hello);
$("from").hidden = !friends.visitor;
}
