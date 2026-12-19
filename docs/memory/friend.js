"use strict";
// What people send each other and what they come back for: a score to beat, a message about a friend and a new brain every
// day. This file holds the links, the limits, the words and the results. brain.js shows all of it and lets people play.
// today(): the number of the day. ai: what brain.js needs to teach, { worker, loaded, lessons }.

// Brain 1 belongs to the first day. Everybody with the same date on the calendar plays the same brain.
const dayOf = (date) => Math.max(1, Math.round((Date.UTC(date.getFullYear(), date.getMonth(), date.getDate()) - Date.UTC(2026, 11, 20)) / 864e5) + 1);
// We tried the brains 1 to 120. Seven of them did not learn all ten things or did not fall for the lie, so they get no day.
const BAD = [50, 54, 81, 87, 93, 110, 112], BRAINS = Array.from({ length: 120 }, (_, i) => i + 1).filter((seed) => !BAD.includes(seed));
const seedOf = (day) => BRAINS[(day - 1) % BRAINS.length];

function makeFriends({ brain, ai, today = () => dayOf(new Date()) }) {
  const base = ai.lessons;
  // Somebody who comes by a link has seen nothing of this before.
  const WHAT = "This is a real language model in your browser.";
  const WORDS = {
    beat: (who, n) => [`${who} erased ${n}% of this AI's brain.`, "And it still knew that Earth is round. Can you erase more?"],
    more: (n) => `Can you erase more than ${n}% before it forgets that Earth is round?`,
    ends: "Rub the brain.\nIt ends when it forgets \u201cround\u201d.",
    toBeat: (n) => `${n}% to beat`,
    best: (day, ever) => `${day ? `. Best today ${day}%` : ""}${ever > day ? `. Best ever ${ever}%` : ""}`,
    won: (who, mine, theirs) => `${who ? "You beat " + who : "You beat them"}: ${mine}% to ${theirs}%.`,
    lost: (who, mine, theirs) => mine === theirs ? `You and ${who || "your friend"} both erased ${mine}%.` : `You got to ${mine}%. ${who || "Someone"} got to ${theirs}%.`,
    name: "Who sends this? You can leave it empty.",
    teach: ["Now teach it about a friend."],
    pick: "What should it know?",
    own: "Write a question about a friend.",
    copied: "The link is copied. Send it to your friend.",
    visit: ["Someone taught this AI something about you.", WHAT],
    write: "Teach it about a friend",
    believed: "It believed you.",
    heard: "Someone typed this. The AI only repeats it.",
    pull: "Rip it out.",
    nonsense: "Now it has no idea.",
    guess: "Now it only guesses.",
    still: "It still says that.",
    missed: "It did not learn that this time.",
  };
  // They go out with the link.
  const DARE = (n) => `I erased ${n}% of an AI's brain. It still knew that Earth is round. Beat me.`, BACK = (n) => `I erased ${n}% of the same AI's brain. Your turn.`, ABOUT = "I taught a tiny AI something about you.";

  // The AI reads lines of at most 31 signs, "question > answer". So no line brings more different signs than it can know.
  const LINE = 31, NAME = 20;
  // The worst insults as hashes, so that nobody has to read them here.
  const WORST = new Set("1414e96a 36c9c3b0 737d45c4 7c9ae63f 7df6521e 853febae 883eef41 948002a1 955b3ec5 a4705559 b1f8089d c8c8b2d0 d9eb56dd dc08ae09 de3faa89 ef08753c f23e2de2 f6a4b84e f9603045 fd84968f".split(" "));
  const hash = (word) => [...word].reduce((x, c) => Math.imul(x ^ c.codePointAt(), 0x01000193) >>> 0, 0x811c9dc5).toString(16);
  const letters = (s) => [...s].length;
  // No line breaks and no signs that nobody can see.
  const tidy = (s) => s.normalize("NFC").replace(/[\s\p{C}]+/gu, " ").trim();
  // What goes to other people is made of words alone: no numbers, no addresses and none of the worst insults.
  // Each check says what is wrong, or nothing.
  function foreign(text, signs = "") {
    if (![...text].every((c) => /[\p{L}\p{M}'’ -]/u.test(c) || signs.includes(c))) return "Please use letters only.";
    const words = text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().split(/[^\p{L}]+/u);
    return words.some((w) => WORST.has(hash(w)) || WORST.has(hash(w.replace(/s$/, "")))) ? "Please choose another word." : "";
  }
  const checkName = (name) => letters(name) > NAME ? `Please use at most ${NAME} letters.` : foreign(name);
  function checkQuestion(q) {
    if (!q) return "Please write a question.";
    if (base.some((l) => l.q.toLowerCase() === q.toLowerCase())) return "It knows that already. Ask something about your friend.";
    return foreign(q, "?？؟") || trouble(q, "a");
  }
  const checkAnswer = (q, a) => !a ? "Please write an answer." : foreign(a) || trouble(q, a);
  function trouble(q, a) {
    const over = letters(q + " > " + a) - LINE;
    return over > 0 ? `That is too long for its tiny brain. Please cut ${over} ${over === 1 ? "letter" : "letters"}.` : "";
  }

  // Everything in a link stands after the #, which a browser sends to nobody.
  // #c=DAY-SHARE-NAME is a score to beat. #f=CODE holds the number that the AI starts from, a question and an answer.
  const pack = (text) => btoa(String.fromCharCode(...new TextEncoder().encode(text))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=/g, "");
  const unpack = (code) => new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(code.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0)));
  // Anybody can write a link. Only what this page could have made itself comes in.
  function read(link) {
    try {
      const dare = link.match(/^#c=([1-9]\d{0,4})-([1-9]\d?)(?:-([\w-]{1,120}))?$/);
      if (dare) {
        const day = +dare[1], share = +dare[2], name = dare[3] ? unpack(dare[3]) : "";
        // Somewhere it is tomorrow already.
        return day > today() + 1 || tidy(name) !== name || checkName(name) ? undefined : { day, share, name };
      }
      const [first, q, a, ...more] = unpack(link.match(/^#f=([\w-]{1,200})$/)[1]).split("\n");
      if (more.length || !/^[0-9a-z]{1,6}$/.test(first) || tidy(q) !== q || tidy(a) !== a || checkQuestion(q) || checkAnswer(q, a)) return;
      return { seed: parseInt(first, 36) % 2 ** 31, q, a };
    } catch {}
  }
  const visitor = read(location.hash);
  let dare = visitor?.day ? visitor : null;
  // The way back from "How does this work?" is no new link.
  const came = location.hash;
  onhashchange = () => { if (location.hash !== came && read(location.hash)) location.reload(); };
  // The old way to copy. Browsers inside other apps often know no other one.
  function copy(text) {
    const field = Object.assign(document.createElement("textarea"), { value: text });
    field.style.cssText = "position: fixed; opacity: 0";
    document.body.append(field);
    field.select();
    const done = document.execCommand("copy");
    field.remove();
    return done;
  }
  // Copies the link and gives a sentence for the page. A phone also opens its share window, with the picture when it can. Some
  // browsers never open that window and never answer, so nothing waits for it.
  async function give(text, hash, card) {
    const url = location.origin + location.pathname + hash, all = text + "\n" + url, files = card ? [new File([card], "brain.png", { type: "image/png" })] : null;
    const show = () => { prompt("Copy this link and send it to your friend.", url); return ""; };
    if (navigator.share && matchMedia("(pointer: coarse)").matches) {
      const done = copy(all);
      navigator.share(files && navigator.canShare?.({ files }) ? { files, text: all } : { text, url }).catch((e) => { if (!done && e.name !== "AbortError") show(); });
      return done ? WORDS.copied : "";
    }
    try { await navigator.clipboard.writeText(all); return WORDS.copied; } catch {}
    return copy(all) ? WORDS.copied : show();
  }

  // The best results stay on this device: { ever, days: { day: share } }.
  const KEY = "frugl-brains";
  function results() {
    try {
      const { ever, days } = JSON.parse(localStorage.getItem(KEY));
      if (ever >= 0 && days) return { ever, days };
    } catch {}
    return { ever: 0, days: {} };
  }
  function keep(day, share) {
    const all = results();
    all.ever = Math.max(all.ever, share);
    all.days[day] = Math.max(all.days[day] ?? 0, share);
    try { localStorage.setItem(KEY, JSON.stringify(all)); } catch {}
  }

  // The erase game of one day. A link brings its own day, so friends play the same brain after midnight too.
  let name;
  function game() {
    const from = dare, day = from?.day ?? today(), best = () => results().days[day] ?? 0;
    let won = false;
    return {
      seed: seedOf(day),
      title: from && WORDS.beat(from.name || "Someone", from.share),
      // Once it is beaten people play against themselves.
      get challenge() { return dare && { share: dare.share, name: dare.name, goal: WORDS.more(dare.share), how: WORDS.ends }; },
      get label() { return `Brain ${day}${WORDS.best(best(), results().ever)}`; },
      tomorrow: day === today() ? "New brain tomorrow." : "",
      write: WORDS.write,
      best,
      goal: () => dare || best() ? WORDS.toBeat(dare?.share ?? best()) : "",
      over({ share }) {
        won = false;
        if (share < 1) return { say: "", button: "" };
        keep(day, share);
        if (!dare) return { say: "", button: "Challenge a friend" };
        if (share <= dare.share) return { say: WORDS.lost(dare.name, share, dare.share), button: "Challenge a friend" };
        won = true;
        dare = null;
        return { say: WORDS.won(from.name, share, from.share), button: "Send it back" };
      },
      async send({ blob, result: { share } }) {
        const back = won;
        name ??= tidy(await brain.input({ say: WORDS.name, hint: "Your name", button: "Make the link", note: "", check: (x) => checkName(tidy(x)) }));
        return give((back ? BACK : DARE)(share), `#c=${day}-${share}${name && "-" + pack(name)}`, blob);
      },
    };
  }

  // The message: one question and one answer about a friend. Nothing else in its head answers that question.
  const IDEAS = ["Who snores?", "Who makes me laugh?", "Who is always late?", "Who is always right?", "Who ate the cookie?"];
  const clean = (a) => a.replace(/[\s>]+/g, " ").trim();
  const spoken = (a) => (a = clean(a)) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
  const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
  // The number that the AI on the screen started from.
  let seed;
  const open = (from, [title, small], line) => brain.open({ ...ai, seed: seed = from, title, small, line, also: line ? [line.q] : [] });
  async function write() {
    let i = 0, choice;
    if (!await open(newSeed(), WORDS.teach, null)) return;
    do { brain.say(WORDS.pick); choice = await brain.offer(IDEAS[i % IDEAS.length], "Another one", "Write my own"); i += choice === 1; } while (choice === 1);
    const q = choice === 0 ? IDEAS[i % IDEAS.length] : tidy(await brain.input({ say: WORDS.own, hint: IDEAS[0], button: "Next", note: "", check: (x) => checkQuestion(tidy(x)) }));
    const a = tidy(await brain.input({ say: q, hint: "A name", button: "Teach it", note: "", check: (x) => checkAnswer(q, tidy(x)) })), line = { q, a, copies: 3 };
    // An AI that does not learn it gets two more tries, each from other numbers.
    for (let i = 0; clean(await brain.teach(line, q + " " + spoken(a))) !== a; i++) {
      if (i === 2) { brain.say(WORDS.missed); await brain.offer("Try again"); return "write"; }
      if (!await open(newSeed(), WORDS.teach, null)) return;
    }
    brain.ask(q);
    await brain.answer(spoken(a), true);
    brain.say(WORDS.believed);
    // The buttons stay because some phones never say that the sharing is over.
    const send = async () => { const sent = await give(ABOUT, "#f=" + pack([seed.toString(36), q, a].join("\n"))); if (sent && !choice) brain.say(sent); };
    choice = 0;
    choice = await brain.offer(["Send it", send], "Another friend", "Erase its brain");
    return choice === 1 ? "write" : "play";
  }
  // The other side: the line is in there and the friend hears it, rips it out and asks again.
  async function visit() {
    const { q, a } = visitor, line = { q, a, copies: 3 };
    for (let i = 0, from = visitor.seed; ; i++, from = newSeed()) {
      const said = await open(from, WORDS.visit, line);
      if (!said) return;
      if (clean(said[q]) === a) break;
      if (i === 2) return "play";
    }
    brain.say(WHAT);
    await brain.offer("Ask it: " + q);
    brain.ask(q);
    await brain.answer(spoken(a), true);
    brain.say(WORDS.heard);
    await brain.offer("Get it out of its brain");
    await brain.pull(q + " " + spoken(a), WORDS.pull);
    const now = clean(await brain.forget(line));
    await brain.answer(spoken(now), false);
    brain.say(now === a ? WORDS.still : base.some((l) => l.a === now) ? WORDS.guess : WORDS.nonsense);
    return await brain.offer("Get them back", "Erase its brain") === 0 ? "write" : "play";
  }

  // Everything that people can do here, one after the other. Ends when this browser cannot show the brain (any more).
  async function run(play) {
    try {
      for (let next = visitor?.q ? await visit() : "play"; next;) {
        if (next === "write") { next = await write(); continue; }
        next = await play(game());
      }
    } catch (e) { if (e) throw e; }
  }
  return { visitor, game, run };
}
