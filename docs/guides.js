// The guides work without this file. It adds the copy buttons, the button for the look, the marked heading and the search.
"use strict";
(() => {
  const all = (what, inside = document) => [...inside.querySelectorAll(what)];
  const make = (tag, more = {}, ...inside) => { const x = Object.assign(document.createElement(tag), more); x.append(...inside); return x; };
  const say = document.body.appendChild(make("p", { className: "skip", role: "status" }));

  // Copy.
  async function copy(text) {
    try { await navigator.clipboard.writeText(text); return true; } catch { return false; }
  }
  function told(x, done, words) {
    say.textContent = done ? words : "Your browser did not let us copy. Please select the text.";
    if (!done) return;
    x.classList.add("did");
    setTimeout(() => { x.classList.remove("did"); say.textContent = ""; }, 2000);
  }
  for (const button of all(".copy")) {
    const code = button.closest(".code").querySelector("code"), name = button.textContent;
    button.onclick = async () => {
      const commands = all("b", code), text = commands.length ? commands.map((b) => b.textContent).join("") : code.textContent;
      const done = await copy(text.trimEnd());
      button.textContent = done ? "Copied" : "Select it by hand";
      told(button, done, "Copied");
      setTimeout(() => button.textContent = name, 2000);
    };
  }
  for (const link of all(".at")) link.addEventListener("click", async () => told(link, await copy(link.href), "Link copied"));

  // The button for the look. The page follows the computer until you press it and then keeps your choice.
  const button = document.querySelector("#look"), light = matchMedia("(prefers-color-scheme: light)");
  const shows = () => (document.documentElement.dataset.look || (light.matches ? "light" : "dark")) === "light";
  const tell = () => button.setAttribute("aria-pressed", shows());
  const again = () => { try { look(localStorage.getItem("guides-look")); } catch {} tell(); };
  button.onclick = () => {
    look(shows() ? "dark" : "light");
    try { localStorage.setItem("guides-look", document.documentElement.dataset.look); } catch {}
    tell();
  };
  light.addEventListener("change", tell);
  // Another tab, or a page that the Back button brings back, takes the choice too.
  addEventListener("storage", again);
  addEventListener("pageshow", again);
  tell();

  // Only a block that scrolls needs a stop of the Tab key.
  const boxes = all("pre, .table");
  const stops = () => boxes.map((x) => [x, x.scrollWidth > x.clientWidth]).forEach(([x, wide]) => wide ? x.tabIndex = 0 : x.removeAttribute("tabindex"));
  stops();
  addEventListener("resize", stops);

  // The list of the headings marks the one that you read. A link in it closes it on a phone.
  const contents = document.querySelector("#contents"), links = contents ? all("a", contents) : [];
  const heads = links.map((a) => document.getElementById(decodeURIComponent(a.hash.slice(1))));
  let waits = false, now;
  function mark() {
    waits = false;
    let at = heads.findLastIndex((h) => h.getBoundingClientRect().top < 120);
    // The last headings cannot reach the top of the window.
    if (innerHeight + scrollY > document.body.scrollHeight - 4) {
      const asked = links.findIndex((a) => a.hash === location.hash);
      at = asked > at ? asked : heads.length - 1;
    }
    const link = links[Math.max(at, 0)];
    if (link === now) return;
    now?.removeAttribute("aria-current");
    now = link;
    now.setAttribute("aria-current", "true");
    if (contents.scrollHeight > contents.clientHeight) contents.scrollTop = now.offsetTop - contents.clientHeight / 2;
  }
  if (links.length) {
    addEventListener("scroll", () => { if (!waits) { waits = true; requestAnimationFrame(mark); } }, { passive: true });
    mark();
    for (const a of links) a.addEventListener("click", () => contents.matches(":popover-open") && contents.hidePopover());
  }

  // The search. It loads the words of all guides when it opens.
  let box, index;
  const small = (text) => text.toLowerCase();
  async function open() {
    if (!box) {
      const input = make("input", { type: "text", enterKeyHint: "search", placeholder: "Such as: 30B free GPU", ariaLabel: "Search the guides", autocomplete: "off", spellcheck: false });
      const note = make("p", { role: "status" }), list = make("ul"), form = make("form", {}, input, make("button", { type: "button", onclick: () => box.close() }, "Close"));
      box = document.body.appendChild(make("dialog", { id: "search", ariaLabel: "Search the guides" }, form, note, list));
      const show = () => {
        const found = index && input.value.trim() ? search(input.value) : [];
        list.replaceChildren(...found.map(row));
        note.textContent = !index ? "Loading" : !input.value.trim() ? "Type what you want to do, a model or a command." : found.length ? `${found.length} ${found.length === 1 ? "part" : "parts"} found` : "Nothing found. Try another word.";
      };
      input.oninput = show;
      form.onsubmit = (e) => { e.preventDefault(); list.querySelector("a")?.click(); };
      box.onclick = (e) => { if (e.target === box) box.close(); };
      box.onkeydown = (e) => {
        const step = { ArrowDown: 1, ArrowUp: -1 }[e.key];
        if (!step) return;
        e.preventDefault();
        const stops = [input, ...all("a", list)];
        stops[Math.min(Math.max(stops.indexOf(document.activeElement) + step, 0), stops.length - 1)].focus();
      };
      show();
      box.showModal();
      input.focus();
      try { index = await (await fetch("guides.json")).json(); show(); } catch { note.textContent = "The search did not load. Close it and try again."; box.onclose = () => { box.remove(); box = null; }; }
      return;
    }
    box.showModal();
    all("input", box)[0].select();
  }
  function search(text) {
    const typed = small(text).normalize("NFD").replace(/\p{M}/gu, "").split(/[^\p{L}\p{N}.-]+/u).filter(Boolean), found = [];
    // The small words of a question count only if there are no others.
    const main = typed.filter((w) => !/^(a|an|and|are|can|do|does|for|how|i|in|is|it|my|of|on|or|the|to|what|which|with|you|your)$/.test(w)), words = (main.length ? main : typed).map((w) => w.replace(/(?<=\p{L}{3})s$/u, ""));
    const starts = words.map((w) => new RegExp(`(?<![\\p{L}\\p{N}])${w.replaceAll(".", "\\.")}`, "u"));
    for (const [page, title, parts] of index) {
      for (const [id, head, body] of parts) {
        const places = [[small(head), 6], [small(title), id ? 3 : 7], [small(body), 1]];
        let score = 0, hits = 0;
        for (const s of starts) {
          const best = Math.max(...places.map(([t, n]) => s.test(t) ? n : 0));
          score += best;
          hits += best > 0;
        }
        if (hits) found.push({ page, title, id, head, body, starts, hits, score });
      }
    }
    return found.sort((a, b) => b.hits - a.hits || b.score - a.score).slice(0, 12);
  }
  function row({ page, title, id, head, body, starts }) {
    const at = Math.min(...starts.map((s) => { const i = small(body).search(s); return i < 0 ? Infinity : i; }));
    const from = at === Infinity ? 0 : Math.max(0, body.lastIndexOf(" ", Math.max(0, at - 30)));
    const small2 = make("small"), end = body.length > from + 140 ? body.lastIndexOf(" ", from + 140) : body.length;
    const piece = body.slice(from, end > from ? end : from + 140);
    let rest = piece;
    for (;;) {
      const hit = starts.map((s) => s.exec(small(rest))).filter(Boolean).sort((a, b) => a.index - b.index)[0];
      if (!hit) break;
      small2.append(rest.slice(0, hit.index), make("mark", {}, rest.slice(hit.index, hit.index + hit[0].length)));
      rest = rest.slice(hit.index + hit[0].length);
    }
    small2.append(rest, end < body.length ? " …" : "");
    return make("li", {}, make("a", { href: `${page}.html${id && "#" + id}`, onclick: () => box.close() }, make("strong", {}, head || title), head ? make("small", {}, title) : "", small2));
  }
  document.querySelector("#find").onclick = open;
  addEventListener("keydown", (e) => {
    const types = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement.tagName);
    if (e.key === "/" && !types && !e.ctrlKey && !e.metaKey || e.key === "k" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); open(); }
  });
})();
