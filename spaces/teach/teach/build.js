// The story of teach.html: three presses, a life, a name and an AI to keep. talk.js knows what the AI learns, talk-worker.js
// teaches it and dots.js shows its numbers. Every answer on the page comes from the AI at that moment.
"use strict";
{
  const FIRST = "Ok, what is my dog called?", PAGE = location.origin + location.pathname, LONG = 40, MANY = 6, NAME = 20, OWN = 6;
  const $ = (id) => document.getElementById(id), calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const row = [...$("row").children], brain = makeDots($("dots"), $("room"), calm);
  const CHIPS = ["How are you?", "I am hungry", "Who made you?", "It is raining", "I like pizza", "Tell me a joke", "Good night"];
  const LIFE = ["friend", "home", "job"], SHARED = { dog: "your dog", friend: "your best friend" };

  // The worst insults as hashes, so that nobody has to read them here. The brain page has the same list.
  const WORST = new Set("1414e96a 36c9c3b0 737d45c4 7c9ae63f 7df6521e 853febae 883eef41 948002a1 955b3ec5 a4705559 b1f8089d c8c8b2d0 d9eb56dd dc08ae09 de3faa89 ef08753c f23e2de2 f6a4b84e f9603045 fd84968f".split(" "));
  const hash = (word) => [...word].reduce((x, c) => Math.imul(x ^ c.codePointAt(), 0x01000193) >>> 0, 0x811c9dc5).toString(16);

  // The person that the AI belongs to, as in talk.js.
  let person = { facts: {}, own: [] };

  // --- What people type ---
  const letters = (s) => [...s].length;
  // > and ~ are signs of the lessons.
  const clean = (text) => Talk.tidy(text.replace(/[~>*@]/g, " "));
  const checkFact = (v) => !v ? "Please type a word." : letters(v) > LONG ? `Please use at most ${LONG} letters.` : v.split(" ").length > MANY ? `Please use at most ${MANY} words.` : "";
  const checkName = (v) => !v ? "Please type a name." : letters(v) > NAME ? `Please use at most ${NAME} letters.` : "";
  const checkAsk = (q) => !Talk.read(q).length ? "Please write a question." : Talk.read(q).length > 10 || letters(q) > 60 ? "That is too long for its tiny brain. Please use at most 10 words." : "";
  const checkSay = (a) => !a ? "Please write an answer." : a.split(" ").length > 10 || letters(a) > 60 ? "That is too long for its tiny brain. Please use at most 10 words." : "";
  const full = "Its tiny head is full. Please use fewer or shorter words.";
  // Anybody can write a link or a file. Only what this page could have made itself comes in.
  function checked({ name, owner, facts = {}, own = [] } = {}) {
    const text = (v, check) => { if (typeof v !== "string" || clean(v) !== v || check(v)) throw new Error("not from this page"); return v; }, out = { facts: {}, own: [] };
    if (name !== undefined) out.name = text(name, checkName);
    if (owner !== undefined) out.owner = text(owner, checkName);
    for (const key of Object.keys(Talk.FACTS)) if (facts?.[key] !== undefined) out.facts[key] = text(facts[key], checkFact);
    if (!Array.isArray(own) || own.length > OWN) throw new Error("not from this page");
    for (const l of own) out.own.push({ q: text(l?.q, checkAsk), a: text(l?.a, checkSay) });
    if (!Talk.fits(out)) throw new Error("not from this page");
    return out;
  }

  // --- The worker ---
  const worker = new Worker("teach/talk-worker.js"), waits = new Map();
  let jobs = 0, broken = false, ready = new Promise((ok, no) => { waits.set("start", { ok, no }); });
  ready.catch(() => {});
  worker.onmessage = ({ data: m }) => {
    if (m.type === "ready") return waits.get("start").ok();
    if (m.fatal) return waits.get("start").no(new Error(m.text));
    const w = waits.get(m.job);
    if (!w) return;
    if (m.type === "frame") return w.frame(m);
    waits.delete(m.job);
    if (m.type === "error") w.no(new Error(m.text)); else w.ok(m);
  };
  worker.onerror = () => waits.get("start").no(new Error("The program did not load."));
  const work = (message, frame = () => {}) => new Promise((ok, no) => { waits.set(++jobs, { ok, no, frame }); worker.postMessage({ ...message, job: jobs }); });

  // --- The screen ---
  // The AI knows no capitals at the start of a sentence. The page writes them and the point at the end.
  const pretty = (a) => { const t = a.replace(/(^|[.!?] )(\p{Ll})/gu, (_, x, c) => x + c.toUpperCase()).replace(/(^| )i(?= )/g, "$1I"); return !t ? "..." : /[.!?]$/.test(t) ? t : t + "."; };
  const asking = (q) => { const t = pretty(q).replace(/\.$/, ""); return /^(what|where|who|when|why|how|which|do|does|is|are|can)\b/i.test(t) && !/\?$/.test(t) ? t + "?" : t; };
  const title = (text) => { $("title").textContent = text; $("title").className = letters(text) > 22 ? "long" : ""; }, line = (text) => { $("line").textContent = text; }, live = (text) => { $("live").textContent = text; };
  function said(text, kind = "") {
    const words = text.split(" ");
    $("said").className = kind + (text.length > 60 ? " long" : "");
    $("said").textContent = kind === "raw" ? words.slice(0, 9).join(" ") + (words.length > 9 ? " ..." : "") || "..." : pretty(text);
  }
  function chat(on, asked) { $("chat").hidden = !on; if (asked !== undefined) $("asked").textContent = asked; }
  function quiet() { for (const x of row) x.hidden = true; $("talk").hidden = true; $("tell").hidden = true; $("see").hidden = true; }
  // Shows up to three buttons and gives the number of the one that is pressed. A label can come with something to do, then the buttons stay.
  function offer(...labels) {
    const key = document.activeElement === document.body || document.activeElement?.closest("#stage");
    row.forEach((x, i) => { const [text, act] = [labels[i] ?? ""].flat(); x.textContent = text; x.hidden = !text; x.act = act; });
    $("row").className = labels[1] && labels[2] ? "three" : "";
    if (key && matchMedia("(pointer: fine)").matches) row[0].focus({ preventScroll: true });
    return new Promise((ok) => row.forEach((x, i) => { x.onclick = x.act ?? (() => { quiet(); live(""); ok(i); }); }));
  }
  // One field. Gives the text, or the number of the other button that is pressed.
  function input({ say, hint = "", button, note = "", check, others = [] }) {
    const field = $("tell").querySelector("input"), send = $("tell").querySelector("button");
    quiet(); line(say); live(note); chat(false);
    $("line").className = "asks";
    Object.assign(field, { value: "", placeholder: hint });
    field.setAttribute("aria-label", say);
    send.textContent = button;
    $("tell").hidden = false;
    $("row").className = "";
    row.forEach((x, i) => { x.hidden = !i || !others[i - 1]; x.textContent = others[i - 1] ?? ""; });
    field.focus({ preventScroll: true });
    field.oninput = () => live(note);
    return new Promise((ok) => {
      const end = (x) => { field.blur(); quiet(); live(""); line(""); $("line").className = ""; chat(true); ok(x); };
      row.forEach((x, i) => { x.onclick = () => end(i - 1); });
      $("tell").onsubmit = (e) => { e.preventDefault(); const text = clean(field.value), wrong = check(text); if (wrong) live(wrong); else end(text); };
    });
  }
  // The messages to tap and the field to type.
  function talk(all) {
    const seen = new Set(), chips = all.filter((q) => { const x = Talk.read(q).join(" "); return !seen.has(x) && seen.add(x); });
    $("chips").replaceChildren(...chips.slice(0, 9).map((q) => Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: q, onclick: () => ask(q) })));
    $("chips").scrollLeft = 0;
    $("talk").hidden = false;
    // The way to the code comes when the reader has taught it something.
    $("see").hidden = !!person.owner || !facts().length;
  }
  $("see").onclick = () => seeCode("teach", person.facts);
  let asked = 0;
  async function ask(q) {
    const text = Talk.tidy(q).slice(0, 200), me = ++asked;
    if (!text) return;
    chat(true, text);
    if (!Talk.read(text).length) { said(""); live("It reads only words. Please type one."); return; }
    const m = await work({ type: "ask", text });
    if (me !== asked) return;
    const mine = Talk.taught(person).some(([, a]) => a === m.said), odd = m.strange.slice(0, 3).map((w) => `\u201c${w.length > 24 ? w.slice(0, 24) + "..." : w}\u201d`);
    said(m.said, mine ? "mine" : "");
    live(odd.length ? `It has never seen the word${odd.length > 1 ? "s" : ""} ${odd.join(" and ")}.` : "");
    brain.pulse();
  }
  $("talk").querySelector("form").onsubmit = (e) => { e.preventDefault(); const field = $("free"); ask(field.value); field.value = ""; };

  // Teaches the AI from nothing. The answers on the way are real too.
  async function learn({ program = "look", message = FIRST, steps = true, small = "It learns." }) {
    const counts = program === "count", raw = counts ? "raw" : "";
    asked++;
    quiet(); chat(true, asking(message));
    if (steps) { line(small); live(""); $("bar").hidden = false; brain.learns(true); }
    const end = await work({ type: "learn", program, person: counts ? { counts } : person, message, steps }, (m) => {
      brain.show(m.dots, m);
      if (m.said !== undefined) said(m.said, m.step < m.steps ? "raw" : raw);
      $("bar").firstElementChild.style.transform = `scaleX(${m.step / m.steps})`;
      if (steps) live((m.go > 1 ? "It did not learn all of it. It tries again. " : "") + `Lesson ${m.step.toLocaleString("en-US")} of ${m.steps.toLocaleString("en-US")}`);
    });
    brain.learns(false);
    $("bar").hidden = true;
    said(end.said, raw || (Talk.taught(person).some(([, a]) => a === end.said) ? "mine" : ""));
    live(steps ? `It learned that in ${end.seconds.toFixed(1)} seconds.` : "");
    brain.pulse();
    return end;
  }
  // The same for something from the reader. What it did not learn does not stay.
  async function teach(next, message, small) {
    const before = person;
    if (!Talk.fits(next)) { line(full); await offer("Go on"); return false; }
    person = next;
    for (;;) {
      if ((await learn({ message, small })).right) return true;
      line("It did not learn that this time.");
      if (await offer("Try again", "Leave it out")) { person = before; await learn({ message, small: "It learns the rest." }); return false; }
    }
  }

  // --- The story ---
  const facts = () => Talk.taught(person).map(([q]) => asking(q));
  const called = () => person.name ?? "your AI";
  const Called = () => person.name ?? "Your AI";

  async function start() {
    title("Build your own AI.");
    person = { facts: {}, own: [] };
    await learn({ program: "count", steps: false });
    line("It knows nothing yet. Every word is a guess.");
    if (!keeps()) live("Open this page in your browser if you want to keep your AI.");
    for (;;) {
      if (await offer("1. Teach it some words", "", "Open an AI you saved") === 0) break;
      if (await openFile()) return keep();
    }
    await learn({ program: "count", small: "It counts which word comes after which." });
    line("It knows which word often comes next. It does not listen yet.");
    await offer("2. Let it look back at what you said");
    await learn({ small: "Now it also looks back at your message." });
    line("Now it listens. But it does not know you.");
    talk(CHIPS);
    await offer("3. Teach it your life");
    return life();
  }
  async function life() {
    const dog = Talk.FACTS.dog, v = await input({ say: dog.ask, hint: dog.hint, note: dog.note, button: "Teach it", check: checkFact });
    const done = await teach({ ...person, facts: { ...person.facts, dog: v } }, FIRST, "It learns everything again and your dog too.");
    line(done ? "It knows your dog now. You taught it that." : "It does not know your dog yet.");
    talk([...facts(), ...CHIPS]);
    return await offer("Teach it more", "Give it a name") ? name() : more();
  }
  async function more() {
    const next = { ...person.facts }, todo = LIFE.filter((k) => !next[k]);
    let last;
    for (const [i, key] of todo.entries()) {
      const f = Talk.FACTS[key], v = await input({ say: f.ask, hint: f.hint, note: f.note, button: i === todo.length - 1 ? "Teach it" : "Next", check: checkFact, others: ["Skip"] });
      if (typeof v === "string") { next[key] = v; last ??= key; }
    }
    if (last) await teach({ ...person, facts: next }, Talk.FACTS[last].me[0].replaceAll("*", ""), "It learns everything again and your life too.");
    return know();
  }
  async function know() {
    line(person.owner ? `Ask it about ${person.owner}.` : "Ask it about you.");
    talk([...facts(), ...CHIPS]);
    const i = await offer(person.name ? `Keep ${called()}` : "Give it a name", person.own.length < OWN ? "Teach it your own question" : "");
    return i ? own() : person.name ? keep() : name();
  }
  async function own() {
    const q = await input({ say: "Write a question that only you can answer.", hint: "Who makes the best soup?", button: "Next", check: checkAsk, others: ["Back"] });
    if (typeof q !== "string") return know();
    const a = await input({ say: "What should it answer?", hint: "My mum", button: "Teach it", check: checkSay, others: ["Back"] });
    if (typeof a !== "string") return know();
    const same = (x) => Talk.read(x).join(" "), rest = person.own.filter((l) => same(l.q) !== same(q));
    await teach({ ...person, own: [...rest, { q, a }] }, q, "It learns everything again and your answer too.");
    return know();
  }
  async function name() {
    const v = await input({ say: "What is your AI called?", hint: "Nova", button: "Name it", check: checkName });
    if (!await teach({ ...person, name: v }, "What is your name?", "It learns its name.")) return know();
    return keep();
  }
  async function keep() {
    title(person.name ? `${person.name} is yours.` : "This AI is yours.");
    const n = Object.keys(person.facts).length + person.own.length;
    line(`You built it and it knows ${n === 1 ? "one thing" : n ? n + " things" : "nothing"} about you.`);
    talk([...facts(), ...CHIPS]);
    Object.assign($("on"), { textContent: "Run a bigger one", href: "#next" });
    const i = await offer([`Save ${called()}`, save], person.facts.friend && letters(person.facts.friend) < 9 ? `Send it to ${person.facts.friend}` : "Send to a friend", "Teach it more");
    return i === 1 ? send() : person.own.length < OWN || LIFE.some((k) => !person.facts[k]) ? (LIFE.some((k) => !person.facts[k]) ? more() : own()) : know();
  }

  // --- A file to keep ---
  // The browser inside another app often drops a download without a word. Some of them can hand a file to the phone.
  const agent = navigator.userAgent, inApp = /FBAN|FBAV|Instagram|LinkedInApp|Twitter|TikTok|Snapchat|Pinterest|; wv\)/.test(agent) || /iPhone|iPad/.test(agent) && !/Safari\//.test(agent);
  const hands = (files) => { try { return navigator.canShare({ files }); } catch { return false; } };
  const keeps = () => !inApp || hands([new File(["{}"], "a.json", { type: "application/json" })]);
  async function save() {
    if (!keeps()) return live("This app cannot save files. Open this page in your browser to keep an AI.");
    const { file } = await work({ type: "save" }), text = JSON.stringify({ ...file, person });
    const name = (person.name ?? "my-ai").replace(/[^\p{L}\p{M}\p{N}]+/gu, "-").replace(/^-+|-+$/g, "") || "my-ai";
    if (inApp) {
      try { await navigator.share({ files: [new File([text], name + ".json", { type: "application/json" })] }); } catch { return live("It is not saved yet. Press the button again."); }
      return live(`Open ${name}.json here any time.`);
    }
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    Object.assign(document.createElement("a"), { href: url, download: name + ".json" }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    live(`Saved as ${name}.json. Open it here any time.`);
  }
  function openFile() {
    const field = $("file");
    field.value = "";
    return new Promise((ok) => {
      field.oncancel = () => ok(false);
      field.onchange = async () => {
        try {
          const file = field.files[0];
          if (!file || file.size > 1e6) throw new Error("not from this page");
          const all = JSON.parse(await file.text()), who = checked(all.person), m = await work({ type: "open", file: { form: all.form, words: all.words, numbers: all.numbers } });
          person = who;
          brain.show(m.dots, { first: new Int8Array(m.dots.length), mine: m.mine });
          await ask(person.name ? "What is your name?" : facts()[0] ?? "How are you?");
          ok(true);
        } catch { live("This file holds no AI from this page."); ok(false); }
      };
      field.click();
    });
  }

  // --- A link for a friend ---
  // Everything stands after the #, which a browser sends to nobody. The AI learns again in the browser of the friend.
  const pack = (text) => btoa(String.fromCharCode(...new TextEncoder().encode(text))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=/g, "");
  const unpack = (code) => new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(code.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0)));
  // What goes to other people is made of words alone: no numbers, no addresses and none of the worst insults.
  const fair = (text) => [...text].every((c) => /[\p{L}\p{M}'\u2019 ,.!?-]/u.test(c)) && !/\p{L}[.]\p{L}/u.test(text) && !text.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().split(/[^\p{L}]+/u).some((w) => WORST.has(hash(w)) || WORST.has(hash(w.replace(/s$/, ""))));
  const checkFair = (v) => checkName(v) || (fair(v) ? "" : "Please use letters only.");
  function visitor() {
    try {
      const code = location.hash.match(/^#ai=([\w-]{1,2000})$/)?.[1];
      if (!code) return;
      const [name, owner, facts] = JSON.parse(unpack(code)), who = checked({ name, owner, facts }), all = Object.keys(who.facts);
      if (!who.name || !who.owner || !all.length || !all.every((k) => SHARED[k]) || ![who.name, who.owner, ...Object.values(who.facts)].every(fair)) return;
      return who;
    } catch {}
  }
  function copy(text) {
    const field = Object.assign(document.createElement("textarea"), { value: text });
    field.style.cssText = "position: fixed; opacity: 0";
    document.body.append(field);
    field.select();
    const done = document.execCommand("copy");
    field.remove();
    return done;
  }
  async function send() {
    if (!fair(person.name)) {
      line("A link takes only letters. Please give it another name.");
      await offer("Go on");
      return name();
    }
    // Only these two go out. The home, the job and the own questions stay here.
    const shared = Object.fromEntries(Object.keys(SHARED).filter((k) => person.facts[k] && fair(person.facts[k])).map((k) => [k, person.facts[k]])), keys = Object.keys(shared);
    if (!keys.length) {
      line("A link takes your dog or your best friend. Use letters only.");
      await offer("Go on");
      return keep();
    }
    const owner = await input({ say: "What is your own name? Your friend sees it.", hint: "Sam", button: "Copy the link", note: `The link holds your name and ${keys.map((k) => `${SHARED[k]} (${shared[k]})`).join(" and ")}. The rest stays here.`, check: checkFair, others: ["Back"] });
    if (typeof owner !== "string") return keep();
    const url = PAGE + "#ai=" + pack(JSON.stringify([person.name, owner, shared])), text = shared.friend ? "This tiny AI knows who my best friend is. Ask it." : "This tiny AI knows my dog. Ask it.", all = text + "\n" + url;
    let done = false;
    if (navigator.share && matchMedia("(pointer: coarse)").matches) { done = copy(all); navigator.share({ text, url }).catch(() => {}); }
    else { try { await navigator.clipboard.writeText(all); done = true; } catch { done = copy(all); } }
    if (done) line("The link is copied. Send it to your friend.");
    else { line("Copy this link and send it to your friend."); $("link").value = url; $("link").hidden = false; $("link").select(); }
    live("");
    await offer("Done");
    $("link").hidden = true;
    return keep();
  }
  async function visit(who) {
    person = who;
    title(`Meet ${who.name}.`);
    const { right } = await learn({ message: "What is your name?", small: `${who.name} learns in your browser.` });
    line(right ? `${who.owner} built this tiny AI. Ask it about ${who.owner}.` : `${who.name} is a bit confused today. Ask it anyway.`);
    live("Someone typed this. The AI only repeats it.");
    const [question] = facts().filter((q) => q !== "What is your name?").reverse();
    await offer(question);
    await ask(question);
    talk([...facts().filter((q) => q !== "What is your name?").reverse(), ...CHIPS.slice(0, 3)]);
    await offer(letters(who.owner) < 13 ? `Make one that knows ${who.owner}` : "Build your own");
    history.replaceState(null, "", location.pathname);
  }

  // The way back from a part of the page is no new link.
  addEventListener("hashchange", () => { if (visitor()) location.reload(); });
  (async () => {
    try {
      await ready;
      const who = visitor();
      if (who) await visit(who);
      await start();
    } catch (e) {
      quiet(); chat(false); $("bar").hidden = true;
      line("This browser could not start the AI. Please try another one.");
      console.error(e);
    }
  })();
}
