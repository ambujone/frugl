// The look: a porcelain head with glass on top, the memories inside and the red cord.
// The page uses nothing but the functions at the end of this file. look.css has the colors.
// The page decides what is shown: `known` (how well the AI knows a memory, 0 to 1) and `pull`
// (the score of a memory for the answer, 1 is the highest). Nothing here makes up a value.
"use strict";
function makeHead(stage, { calm, tapped }) {
  const $ = (id) => stage.querySelector("#" + id), svg = $("head"), words = $("words"), questions = $("ask");
  const set = (node, props) => { for (const k in props) node.setAttribute(k, props[k]); return node; };
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), n = (x) => x.toFixed(1);

  // The head is 352 wide and 440 high. 0,0 is the middle of the top of the glass.
  const WIDE = 352, HIGH = 440, SIDE = 163, FLOOR = 262, MOUTH = 392, HOME = { x: 4, y: 82 }, GOAL = { x: 118, y: -24, r: 27 }, REACH = 110;
  const dome = `M${-SIDE},268V163A163,163 0 0 1 ${SIDE},163V268Z`, shell = "M-163,268C-174,352 -140,440 -62,440H62C140,440 174,352 163,268Z";
  svg.innerHTML = `<defs>${PICTURES.defs}
    <radialGradient id="marble" cx="0.36" cy="0.28" r="0.85"><stop offset="0.3" class="marble-a"/><stop offset="1" class="marble-b"/></radialGradient>
    <radialGradient id="glass" gradientUnits="userSpaceOnUse" cx="-10" cy="150" r="185"><stop offset="0.5" stop-color="#fff" stop-opacity="0.55"/><stop offset="0.82" stop-color="#cfe0ec" stop-opacity="0.55"/><stop offset="1" stop-color="#8fb0c8" stop-opacity="0.7"/></radialGradient>
    <radialGradient id="glass-dark" gradientUnits="userSpaceOnUse" cx="-10" cy="150" r="185"><stop offset="0.55" stop-color="#8fb0d4" stop-opacity="0.06"/><stop offset="0.86" stop-color="#9dbbdc" stop-opacity="0.2"/><stop offset="1" stop-color="#cfe2f5" stop-opacity="0.42"/></radialGradient>
    <linearGradient id="window" x1="0" y1="0" x2="0.5" y2="1"><stop offset="0" stop-color="#fff" stop-opacity="0.95"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>
    <linearGradient id="shell" x1="0.15" y1="0" x2="0.75" y2="1"><stop offset="0" stop-color="#fffdf9"/><stop offset="0.55" stop-color="#f1ece4"/><stop offset="1" stop-color="#cfc6b9"/></linearGradient>
    <linearGradient id="shell-dark" x1="0.15" y1="0" x2="0.75" y2="1"><stop offset="0" stop-color="#78869a"/><stop offset="0.6" stop-color="#566377"/><stop offset="1" stop-color="#343e4e"/></linearGradient>
    <linearGradient id="side" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#4b4238" stop-opacity="0.1"/><stop offset="0.16" stop-color="#4b4238" stop-opacity="0"/><stop offset="0.78" stop-color="#4b4238" stop-opacity="0"/><stop offset="1" stop-color="#4b4238" stop-opacity="0.24"/></linearGradient>
    <linearGradient id="band" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#8d99a6"/><stop offset="0.25" stop-color="#f7fafc"/><stop offset="0.6" stop-color="#b3bec8"/><stop offset="1" stop-color="#6d7885"/></linearGradient>
    <radialGradient id="under"><stop offset="0" stop-color="#1d2632" stop-opacity="0.3"/><stop offset="1" stop-color="#1d2632" stop-opacity="0"/></radialGradient>
    <radialGradient id="red" cx="0.36" cy="0.26" r="0.9"><stop offset="0" stop-color="#f4655c"/><stop offset="0.5" stop-color="#d42a2e"/><stop offset="1" stop-color="#98141d"/></radialGradient>
    <radialGradient id="cover" cx="0.36" cy="0.26" r="0.9"><stop offset="0" stop-color="#7d8ca3"/><stop offset="0.5" stop-color="#475569"/><stop offset="1" stop-color="#253044"/></radialGradient>
    <radialGradient id="halo"><stop offset="0.5" stop-color="#f4655c" stop-opacity="0.5"/><stop offset="1" stop-color="#f4655c" stop-opacity="0"/></radialGradient>
    <clipPath id="cheer"><path id="cheer-p" d="M-100,200H100V358Q58,320 16,358H-16Q-58,320 -100,358Z"/></clipPath></defs>
  <g id="whole">
    <ellipse cy="440" rx="150" ry="17" fill="url(#under)"/>
    ${[-165, 165].map((x) => `<circle cx="${x}" cy="330" r="19" fill="url(#shell)"/><circle cx="${x}" cy="330" r="19" fill="url(#shell-dark)" class="dark-part"/>`).join("")}
    <path d="${dome}" fill="url(#glass)" class="light-part"/><path d="${dome}" fill="url(#glass-dark)" class="dark-part"/>
    <g id="balls"></g>
    <path d="${dome}" id="rim"/><path d="${dome}" id="edge" transform="translate(0 -2.5) scale(1.016)"/><ellipse id="ripple"/>
    <path d="M-146,150C-142,88 -104,42 -50,24C-84,52 -116,92 -124,150C-126,166 -146,168 -146,150Z" fill="url(#window)" id="shine"/>
    <path d="${shell}" fill="url(#shell)"/><path d="${shell}" fill="url(#shell-dark)" class="dark-part"/><path d="${shell}" fill="url(#side)"/><rect x="-167" y="262" width="334" height="11" rx="5.5" fill="url(#band)"/>
    <g clip-path="url(#cheer)">${[-1, 1].map(() => `<g class="eye"><ellipse class="ink"/><circle r="5" fill="#fff"/><circle r="2.2" fill="#fff" opacity="0.6"/></g>`).join("")}</g>
    <path class="lash"/><path class="lash"/><path class="brow"/><path class="brow"/>
    <path id="lips"/><ellipse id="gasp"/>
    <g id="grin"><path d="M-56,370Q0,383 56,370C52,408 27,424 0,424C-27,424 -52,408 -56,370Z" fill="#4a1219"/><path d="M-52,371.4Q0,383 52,371.4C51,379 49,385 46,390Q0,399 -46,390C-49,385 -51,379 -52,371.4Z" fill="#fff"/><path d="M-62,366Q-58,372 -54,371M62,366Q58,372 54,371" id="corners"/></g>
    <g id="cords"></g><path id="cord-glow"/><path id="cord"/>
    <g id="way"><path d="M${HOME.x + 30},${HOME.y - 38}Q74,10 ${GOAL.x - 22},${GOAL.y + 22}"/><circle cx="${GOAL.x}" cy="${GOAL.y}" r="${GOAL.r}"/></g>
    <g id="top"></g>
    <path id="hand" d="M-5.4,4V31L-11,25.6C-14.4,22.4 -19.6,26.6 -17,31L-7.6,46C-5,50 -1,52 4,52H13C21,52 26,46.6 26,39V24.6C26,19.4 19.6,18.6 18.6,23C18.6,17.6 12.2,17 11.4,21.4C11,16.6 5.4,16.4 5.4,20.4V4C5.4,-3 -5.4,-3 -5.4,4Z"/>
  </g>`;
  const all = (name) => [...svg.querySelectorAll("." + name)], [eyes, lashes, brows] = ["eye", "lash", "brow"].map(all);

  // shut: closed eyes. cheer: eyes that smile. curve: how far the mouth bends. wide: its width. grin: the big smile. gasp: the round mouth.
  const REST = { shut: 0, cheer: 0, curve: 24, wide: 1, grin: 0, gasp: 0, brow: 0, sad: 0 };
  const MOODS = {
    calm: REST,
    glad: { ...REST, curve: 30, wide: 1.1, brow: 3 },
    relieved: { ...REST, cheer: 0.55, curve: 40, wide: 1.35, brow: 5 },
    learn: { ...REST, shut: 1, curve: 10, wide: 0.6, brow: -2 },
    think: { ...REST, curve: 2, wide: 0.5, brow: 7 },
    proud: { ...REST, cheer: 1, grin: 1, brow: 6 },
    tug: { ...REST, gasp: 1, brow: 13 },
    oops: { ...REST, curve: -14, wide: 0.75, brow: 2, sad: 1 },
  };
  let mood = REST, now = { ...REST }, box = null, goal = { x: 0, y: 0, k: 1 };
  let balls = [], gone = [], held = null, why = null, hint = 0, last = 0, t = 0, blink = 2, gaze = { x: 0, y: 0 }, look = null, lookFor = 0, talk = 0, shake = 0, ripple = { on: 0, x: 0, y: 0 }, tug = { x: 0, y: 0 }, snap = null, nudge = 0;

  // The head gets the room that the words leave.
  function place() {
    const w = stage.clientWidth, h = stage.clientHeight, side = getComputedStyle(words).position === "absolute", low = h < 700, short = side && h < 500;
    const over = short ? h * 0.13 : side ? 100 : low ? 92 : 116, room = h - over - (short ? 14 : side ? 34 : h - words.offsetTop + 4);
    const k = Math.max(0.3, Math.min(room / HIGH, side ? 2 : (w - 24) / WIDE));
    goal = { x: short ? Math.max(WIDE * k / 2 + 40, w * 0.27) : side ? Math.max(WIDE * k / 2 + 60, w * 0.345) : w / 2, y: over + Math.max(0, (room - HIGH * k) * (side ? 0.5 : 0.6)), k };
    set(svg, { viewBox: `0 0 ${w} ${h}` });
    stage.style.setProperty("--column", goal.x + WIDE * k / 2 + (short ? 36 : 70) + "px");
    if (!box || calm()) box = { ...goal };
    size();
  }
  // Where a red memory floats: in the middle if it has no place of its own.
  const home = (m) => m.home ?? HOME;
  // A covered memory shows a question mark until it is opened.
  // Ten memories are 33 wide. More memories are smaller and get a plate for the word, which may be wider than the ball.
  function size() {
    const count = balls.filter((b) => !b.m.red).length, r = Math.min(33, 104.5 / Math.sqrt(Math.max(1, count)));
    for (const b of balls) {
      if (b.m.bare) { fitted(b); continue; }
      b.r = b.m.red ? r * 1.24 : r;
      const part = b.r / 50, font = Math.max(b.m.red ? 19.5 : 22, 13.2 / goal.k / part), word = b.g.querySelector(".word"), plate = b.g.querySelector(".plate");
      word.setAttribute("font-size", n(font));
      const long = word.getComputedTextLength(), y = b.m.red ? 33 : 32, room = 2 * Math.sqrt(Math.max(0, 48 ** 2 - y ** 2)), need = long > room || (!b.m.red && count > 10);
      set(word, { y });
      set(plate, { x: n(-long / 2 - 6), y: n(y - font * 0.92), width: n(long + 12), height: n(font * 1.24), rx: n(font * 0.4), opacity: need ? 1 : 0 });
      b.half = need ? (long / 2 + 6) * part : 0;
      b.high = (font * 0.62) * part;
      b.low = (y - font * 0.3) * part;
    }
  }
  // A bare memory is large and holds its question and its answer. Both shrink until they fit.
  function fitted(b) {
    b.r = 58; b.half = b.high = b.low = 0;
    const fit = (text, y, wide, most) => { set(text, { y, "font-size": 20 }); set(text, { "font-size": n(Math.min(most, 20 * wide / text.getComputedTextLength())) }); };
    fit(b.g.querySelector(".ask"), -5, 84, 13);
    fit(b.g.querySelector(".word"), 17, 86, 21);
  }

  function add(m) {
    const g = document.createElementNS(svg.namespaceURI, "g"), word = [...m.a];
    set(g, { class: "ball" + (m.red ? " red" : "") + (m.shut ? " shut" : "") + (m.bare ? " bare" : ""), role: "img", "aria-label": m.shut ? "A covered memory" : m.name + ": " + m.a });
    g.innerHTML = `${m.red ? `<circle r="92" fill="url(#halo)" class="dark-part"/>` : `<ellipse cx="3" cy="7" rx="48" ry="48" class="shade"/>`}<circle r="50" class="skin" fill="url(#${m.red ? "red" : "marble"})"/>${m.shut || m.bare ? `<circle r="50" class="cover" fill="url(#cover)"/>` : ""}<circle r="55" class="ring"/>
      <g class="picture"${m.bare ? "" : ` transform="translate(0 ${m.red ? -11 : -12}) scale(${m.red ? 1.12 : 1})"`}>${m.bare ? `<text class="ask" text-anchor="middle"></text>` : PICTURES[m.picture]}</g>
      <path class="gloss" d="M-40,-15A43,43 0 0 1 -14,-40"/><rect class="plate"/><text class="word" text-anchor="middle"></text>${m.shut ? `<text class="secret" y="23" text-anchor="middle">?</text>` : ""}`;
    g.querySelector(".word").textContent = word.length > 11 && !m.bare ? word.slice(0, 10).join("") + "…" : m.a;
    if (m.bare) g.querySelector(".ask").textContent = m.q;
    $(m.red ? "top" : "balls").append(g);
    const b = { m, g, picture: g.querySelector(".picture"), x: m.bare ? home(m).x : (Math.random() - 0.5) * 30, y: -box.y / box.k - 40, vx: 0, vy: 200, r: 30, grow: 0, shown: 0, drawn: 0, lit: 0.2, phase: Math.random() * 7, into: true };
    if (m.shut || m.bare) b.ready = true;
    else if (m.red) {
      // Your words fly over from where they were said.
      const a = questions.getBoundingClientRect(), p = inside(a.left + a.width / 2, a.top + a.height / 2);
      b.x = p.x; b.y = p.y; b.fly = { x: p.x, y: p.y, u: 0 };
    }
    g.onpointerdown = (e) => grab(b, e);
    g.onpointerenter = () => { if (!held) { look = b; lookFor = 1.5; } };
    g.onclick = () => { if (!b.dragged) tap(b); };
    g.onkeydown = (e) => key(b, e);
    balls.push(b);
    size();
    if (calm()) Object.assign(b, { into: false, fly: null, x: m.red ? home(m).x : (Math.random() - 0.5) * 200, y: m.red ? home(m).y : 70 + Math.random() * 150 });
    look = b; lookFor = 0.8;
  }
  function tap(b) {
    if (why && b === why.ball) return pullOut();
    if (!calm()) b.vy -= 110;
    if (b.ready) tapped(b.m);
  }
  function key(b, e) {
    const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tap(b); }
    else if (step && why && b === why.ball && !why.auto) {
      e.preventDefault();
      held ??= { b, x: 0, y: 0 };
      held.x += step[0] * 30; held.y += step[1] * 30;
      pulled();
    }
  }
  const inside = (x, y) => new DOMPoint(x, y).matrixTransform($("whole").getScreenCTM().inverse());
  function grab(b, e) {
    if (held?.pointer !== undefined || b.into || e.button || why?.auto) return;
    b.dragged = false;
    held = { b, x: 0, y: 0, from: inside(e.clientX, e.clientY), pointer: e.pointerId };
    b.start = { x: b.x, y: b.y };
    b.g.setPointerCapture(e.pointerId);
  }
  svg.addEventListener("pointermove", (e) => {
    if (!held || held.pointer !== e.pointerId) return;
    const p = inside(e.clientX, e.clientY);
    held.x = p.x - held.from.x; held.y = p.y - held.from.y;
    if (Math.hypot(held.x, held.y) > 7 && !held.b.dragged) {
      held.b.dragged = true;
      // Pulling one of the three is a choice too.
      if (held.b.m.bare && held.b.ready) tapped(held.b.m);
    }
    pulled();
  });
  // Without this a phone scrolls the page while a finger pulls.
  svg.addEventListener("touchmove", (e) => { if (held) e.preventDefault(); }, { passive: false });
  const drop = (e) => { if (held && held.pointer === e.pointerId) { if (gone.includes(held.b)) held.b.vy = -120; held = null; hint = t + 1; } };
  svg.addEventListener("pointerup", drop);
  svg.addEventListener("pointercancel", drop);

  const out = (x, y) => y < 0 || y > FLOOR || Math.abs(x) > SIDE || (y < SIDE && Math.hypot(x, y - SIDE) > SIDE);
  function pulled() {
    if (!why || held.b !== why.ball) return;
    const far = Math.hypot(held.x, held.y), x = why.ball.start.x + held.x, y = why.ball.start.y + held.y;
    if ((far > REACH && out(x, y)) || far > 2.2 * REACH) broke();
  }
  // The cord snaps. The ball is free and follows the finger until it lets go.
  function broke() {
    const { ball, done } = why;
    snap = { t: 0, x: ball.x, y: ball.y };
    balls = balls.filter((b) => b !== ball);
    gone.push(ball);
    if (held && held.pointer === undefined) held = null;
    if (!held) { ball.vx = 130; ball.vy = -300; }
    why = null;
    dark(false);
    mood = MOODS.tug;
    shake = 1;
    ripple = { on: 1, x: clamp(ball.x, -SIDE, SIDE), y: Math.max(0, ball.y) };
    navigator.vibrate?.(30);
    size();
    done();
  }
  // Pulls it out by itself, for a tap, the button and the keyboard.
  function pullOut() {
    if (!why || why.auto) return;
    if (calm()) return broke();
    held = null;
    why.auto = 0.001;
    why.ball.start = { x: why.ball.x, y: why.ball.y };
    // A browser that draws nothing, such as one in a background tab, moves nothing. The cord snaps all the same.
    const pull = why;
    setTimeout(() => { if (why === pull) broke(); }, 2500);
  }
  const dark = (on) => { document.body.classList.toggle("dark", on); if (!on) for (const b of balls) b.m.pull = 0; };

  function keepIn(b) {
    const a = SIDE - b.r - 5, floor = FLOOR - Math.max(b.r, b.half && b.low + b.high) - 3;
    if (b.y > floor) { b.y = floor; b.vy *= -0.3; }
    if (b.y < SIDE) {
      const k = Math.hypot(b.x, b.y - SIDE) / a;
      if (k > 1) { b.x /= k; b.y = SIDE + (b.y - SIDE) / k; b.vx *= 0.8; b.vy *= 0.8; }
    } else if (Math.abs(b.x) > a) { b.x = Math.sign(b.x) * a; b.vx *= -0.3; }
    // A wide plate has to stay inside the glass too.
    const y = b.y + b.low, edge = (y < SIDE ? Math.sqrt(Math.max(0, SIDE ** 2 - (SIDE - y) ** 2)) : SIDE) - b.half - 5;
    if (b.half && edge > 0 && Math.abs(b.x) > edge) b.x = Math.sign(b.x) * edge;
  }
  // Moves two balls apart that touch. The lie and a ball in a hand are heavy.
  function part(p, q) {
    const push = (x, y) => {
      const hp = p.m.red || held?.b === p ? 0.12 : 0.5, hq = q.m.red || held?.b === q ? 0.12 : 0.5, f = 0.6 / (hp + hq);
      p.x -= x * hp * f; p.y -= y * hp * f; q.x += x * hq * f; q.y += y * hq * f;
      p.vx -= x * hp * 2; p.vy -= y * hp * 2; q.vx += x * hq * 2; q.vy += y * hq * 2;
    };
    const dx = q.x - p.x, dy = q.y - p.y, d = Math.hypot(dx, dy) || 1, gap = p.r + q.r + 4 - d;
    if (gap > 0) push(dx / d * gap, dy / d * gap);
    if (!p.half || !q.half) return;
    const level = p.high + q.high + 1 - Math.abs(dy + q.low - p.low), wide = p.half + q.half + 3 - Math.abs(dx);
    if (level > 0 && wide > 0) wide < level * 2 ? push(Math.sign(dx || 1) * wide, 0) : push(0, Math.sign(dy || 1) * level);
  }
  function move(dt) {
    for (const b of balls) {
      if (b.fly) {
        const f = b.fly, u = f.u = Math.min(1, f.u + dt * 1.7), top = Math.min(f.y, -60) - 60;
        b.x = (1 - u) ** 2 * f.x + 2 * u * (1 - u) * f.x * 0.3 + u * u * 6;
        b.y = (1 - u) ** 2 * f.y + 2 * u * (1 - u) * top + u * u * -45;
        if (u === 1) b.fly = null;
        continue;
      }
      if (b.into) {
        // It falls through the glass and slows down inside.
        b.vy += 1500 * dt; b.y += b.vy * dt;
        if (b.y > -b.r && !b.wet) { b.wet = true; ripple = { on: 1, x: b.x, y: 1 }; }
        if (b.y > b.r * 1.3) { b.into = false; b.vy *= 0.35; b.vx = b.m.red ? 0 : (Math.random() - 0.5) * 260; }
        continue;
      }
      if (held?.b === b || (why?.auto && why.ball === b)) {
        const go = held?.b === b ? held : { x: (GOAL.x - HOME.x) * why.auto * 1.2, y: (GOAL.y - HOME.y) * why.auto * 1.2 };
        // The cord holds it back, so it lags behind the finger until it snaps.
        const lag = why?.ball === b ? 0.84 : 1, f = Math.min(1, dt * 26);
        b.x += (b.start.x + go.x * lag - b.x) * f;
        b.y += (b.start.y + go.y * lag - b.y) * f;
        b.vx = b.vy = 0;
        continue;
      }
      if (!calm()) { b.vx += Math.sin(t * 0.7 + b.phase) * 9 * dt; b.vy += Math.cos(t * 0.9 + b.phase * 2) * 10 * dt; }
      const to = b.m.red ? { x: home(b.m).x + (b === why?.ball ? nudge * (GOAL.x - HOME.x) : 0), y: home(b.m).y + (b === why?.ball ? nudge * (GOAL.y - HOME.y) : 0), k: 24 } : { x: 0, y: 190, k: 0.6 };
      b.vx += (to.x - b.x) * to.k * dt; b.vy += (to.y - b.y) * to.k * dt;
      const slow = Math.exp(-dt * (b.m.red ? 7 : 2.4));
      b.vx *= slow; b.vy *= slow;
      b.x += b.vx * dt; b.y += b.vy * dt;
    }
    const still = balls.filter((b) => !b.into && b !== why?.ball), lie = balls.some((b) => b.m.red && !b.into);
    for (let k = 0; k < 4; k++) {
      // The middle stays free for the cord of the lie.
      if (lie) for (const b of still) {
        const free = Math.max(b.r, b.half) + 8;
        if (!b.m.red && Math.abs(b.x) < free) b.x += ((b.x < 0 ? -free : free) - b.x) * (calm() ? 1 : why ? 0.25 : 0.06);
      }
      for (let i = 0; i < still.length; i++) for (let j = i + 1; j < still.length; j++) part(still[i], still[j]);
      for (const b of still) {
        // Nothing hides behind the lie while its cord is shown.
        if (why) { const dx = b.x - HOME.x, dy = b.y - HOME.y, d = Math.hypot(dx, dy) || 1, gap = b.r + why.ball.r + 3 - d; if (gap > 0) { b.x += dx / d * gap * 0.2; b.y += dy / d * gap * 0.2; } }
        keepIn(b);
      }
    }
    if (why?.auto && (why.auto += dt * 1.5) > 1) broke();
    for (const b of gone) {
      if (held?.b === b) { const f = Math.min(1, dt * 22); b.x += (b.start.x + held.x - b.x) * f; b.y += (b.start.y + held.y - b.y) * f; continue; }
      b.vy += 1500 * dt; b.x += b.vx * dt; b.y += b.vy * dt; b.turn = (b.turn || 0) + dt * 130;
      if (b.y > (stage.clientHeight - box.y) / box.k + 120 || calm()) b.g.remove();
    }
    gone = gone.filter((b) => b.g.isConnected);
  }

  // From a ball to the mouth. A slack cord comes down between the eyes and a tight one is straight.
  function line(b, tight, wave) {
    const x = tug.x, y = MOUTH + 4 + tug.y, mix = (slack, straight) => n(slack + (straight - slack) * tight + wave);
    return `M${n(b.x)},${n(b.y)}C${mix(b.x, b.x + (x - b.x) / 3)},${mix(b.y + 110, b.y + (y - b.y) / 3)} ${mix(0, b.x + (x - b.x) / 1.5)},${mix(262, b.y + (y - b.y) / 1.5)} ${n(x)},${n(y)}`;
  }
  // How far the ball is pulled, 0 to 1.
  function cords(dt) {
    const b = why?.ball, far = b && held?.b === b ? Math.hypot(held.x, held.y) : why?.auto ? why.auto * 150 : 0, tight = Math.min(1, far / REACH);
    // Another memory gets a cord when it did more than the lie.
    for (const x of balls) {
      const on = b && x !== b && x.m.pull > b.m.pull;
      if (on) { x.cord ??= $("cords").appendChild(document.createElementNS(svg.namespaceURI, "path")); set(x.cord, { d: line(x, 0, 0), "stroke-width": n(9 * x.drawn) }); }
      else if (x.cord) { x.cord.remove(); x.cord = null; }
    }
    let path = "", width = 0;
    if (b) {
      path = line(b, tight, calm() ? 0 : tight > 0.5 ? Math.sin(t * 70) * 3 * tight : Math.sin(t * 1.6) * 3);
      width = (3 + 7 * b.drawn) * (1 - 0.45 * tight);
    } else if (snap) {
      // The torn cord springs back to the mouth.
      snap.t += dt;
      const k = Math.max(0, 1 - snap.t / 0.28), y = MOUTH + (snap.y - MOUTH) * k;
      if (k) { path = `M${n(snap.x * k)},${n(y)}Q${n(snap.x * k * 0.5 + Math.sin(snap.t * 60) * 30 * k)},${n((y + MOUTH) / 2)} 0,${MOUTH}`; width = 5 * k + 2; }
      else snap = null;
    }
    set($("cord"), { d: path, "stroke-width": n(width) });
    set($("cord-glow"), { d: path, "stroke-width": n(width * 2.4) });
    tug.x += ((b ? clamp(b.x * 0.09, -12, 12) * tight : 0) - tug.x) * 0.3; tug.y += (-8 * tight - tug.y) * 0.3;
    return tight;
  }

  function face(dt, tight) {
    const want = why && tight > 0.12 ? MOODS.tug : mood, f = calm() ? 1 : 1 - Math.exp(-dt * 14);
    for (const k in now) now[k] += (want[k] - now[k]) * f;
    if ((blink -= dt) < -0.16) blink = 1.8 + Math.random() * 3.4;
    const shut = Math.max(now.shut, blink < 0 && !calm() ? Math.sin(Math.PI * -blink / 0.16) : 0);
    lookFor -= dt;
    const at = held ? held.b : why ? why.ball : lookFor > 0 ? look : null, to = { x: 0, y: 0 };
    if (at) { const dx = at.x, dy = at.y - 334, l = Math.hypot(dx, dy) || 1; to.x = dx / l * 9; to.y = dy / l * 6; }
    else if (!calm() && Math.sin(t * 0.23) > 0.3) to.x = Math.sin(t * 0.6) * 4;
    gaze.x += (to.x - gaze.x) * f; gaze.y += (to.y - gaze.y) * f;
    for (const [i, s] of [[0, -1], [1, 1]]) {
      const x = s * 58 + gaze.x, y = 334 + gaze.y, ry = (19 + 3 * now.gasp) * Math.max(0.05, 1 - shut), [ball, light, spark] = eyes[i].children;
      set(ball, { cx: n(x), cy: n(y), rx: n(15 + 2 * now.gasp), ry: n(ry) });
      set(light, { cx: n(x - 5), cy: n(y - 9) }); set(spark, { cx: n(x + 5), cy: n(y + 7) });
      eyes[i].style.opacity = shut > 0.8 ? 0 : 1;
      for (const x of [light, spark]) x.style.opacity = shut > 0.3 ? 0 : 1;
      set(lashes[i], { d: `M${s * 58 - 16},336Q${s * 58},348 ${s * 58 + 16},336`, opacity: shut > 0.8 ? 1 : 0 });
      const by = 303 - now.brow, lean = now.sad * 7;
      set(brows[i], { d: `M${s * 42},${n(by + 1 - lean)}Q${s * 58},${n(by - 8)} ${s * 75},${n(by + 3 + lean * 0.4)}` });
    }
    $("cheer-p").setAttribute("transform", `translate(0 ${n(28 * (1 - now.cheer))})`);
    talk = Math.max(0, talk - dt);
    const gasp = Math.max(now.gasp, talk > 0 && now.grin < 0.5 && !calm() ? Math.abs(Math.sin(t * 15)) * 0.6 : 0), half = 30 * now.wide, x = tug.x, plain = now.grin < 0.25 && gasp < 0.25;
    set($("lips"), { d: `M${n(-half)},${n(MOUTH - 1 - now.curve * 0.25)}Q0,${n(MOUTH - 1 + now.curve * 0.75)} ${n(half)},${n(MOUTH - 1 - now.curve * 0.25)}`, opacity: plain ? 1 : 0 });
    set($("gasp"), { cx: n(x), cy: n(396 + tug.y), rx: n(13 * gasp), ry: n(17 * gasp), opacity: gasp < 0.25 || now.grin > 0.5 ? 0 : 1 });
    set($("grin"), { transform: `translate(0 ${n(384 * (1 - now.grin))}) scale(${(0.5 + 0.5 * now.grin).toFixed(3)} ${now.grin.toFixed(3)})`, opacity: now.grin > 0.25 ? 1 : 0 });
  }

  function draw(dt) {
    const still = calm(), ease = (k) => still ? 1 : 1 - Math.exp(-dt * k);
    for (const k of ["x", "y", "k"]) box[k] += (goal[k] - box[k]) * ease(9);
    for (const b of balls) {
      b.grow += (1 - b.grow) * ease(13); b.shown += (b.m.known - b.shown) * ease(8); b.drawn += (b.m.pull - b.drawn) * ease(7);
      // The picture fades and never the word.
      b.lit += ((why ? 0.45 + 0.55 * b.drawn : 0.2 + 0.8 * b.shown) - b.lit) * ease(9);
      b.picture.style.opacity = b.m.red ? 1 : b.lit.toFixed(2);
    }
    for (const b of [...balls, ...gone]) set(b.g, { transform: `translate(${n(b.x)} ${n(b.y)}) rotate(${n(b.turn || 0)}) scale(${(b.r / 50 * b.grow).toFixed(3)})` });
    ripple.on = Math.max(0, ripple.on - dt * 2.2);
    set($("ripple"), { cx: n(ripple.x), cy: n(ripple.y), rx: n(20 + 60 * (1 - ripple.on)), ry: n(4 + 13 * (1 - ripple.on)), opacity: still ? 0 : n(ripple.on) });
    shake = Math.max(0, shake - dt * 2.5);
    set($("whole"), { transform: `translate(${n(box.x + (still ? 0 : Math.sin(t * 55) * 7 * shake))} ${n(box.y + (still ? 0 : Math.sin(t * 1.4) * 1.5))}) scale(${box.k.toFixed(4)})` });

    // The dotted way and the hand show how to pull until somebody does.
    const free = why && !held && !why.auto;
    document.body.classList.toggle("pulling", !!why && !free);
    $("way").style.opacity = free ? 1 : 0;
    $("hand").style.opacity = free && t > hint ? 1 : 0;
    nudge = 0;
    if (!free) return;
    const b = why.ball, u = still || t < hint ? 0 : (t - hint) % 3 / 3, go = clamp((u - 0.25) / 0.4, 0, 1) * (u < 0.8 ? 1 : 0), e = go * go * (3 - 2 * go);
    nudge = e * 0.2;
    if (u > 0.68) $("hand").style.opacity = 0;
    set($("hand"), { transform: `translate(${n(b.x + b.r * 0.62 + (GOAL.x - HOME.x) * e)} ${n(b.y + b.r * 0.62 + (GOAL.y - HOME.y) * e)}) rotate(-14) scale(0.95)` });
  }
  function frame(ms) {
    requestAnimationFrame(frame);
    // brain.js shows its own picture.
    if (document.body.classList.contains("inside")) return void (last = ms);
    show(Math.min(0.1, (ms - last) / 1000));
    last = ms;
  }
  function show(dt) {
    const moves = calm() ? 12 : Math.max(1, Math.round(dt * 60));
    t += dt;
    // Small moves of about the same length, so that a slow screen shows the same thing.
    for (let i = 0; i < moves; i++) move(calm() ? 0.033 : dt / moves);
    face(dt, cords(dt));
    draw(dt);
  }
  const watch = new ResizeObserver(place);
  watch.observe(stage);
  watch.observe(words);
  place();
  show(0);
  requestAnimationFrame(frame);

  return {
    // A memory falls into the head.
    add,
    clear() { for (const b of balls) { b.g.remove(); b.cord?.remove(); } balls = []; this.stop(); },
    // Ends a dark moment in which nobody pulled.
    stop() { why = held = null; dark(false); },
    mood(name) { mood = MOODS[name]; svg.classList.toggle("learns", name === "learn"); },
    talk() { talk = 0.4; },
    // The light goes out and this memory can be pulled out. Ends when the cord has snapped.
    reveal(m) {
      const ball = balls.find((b) => b.m === m);
      set(ball.g, { tabindex: 0, role: "button", "aria-label": `Your red memory: ${m.a}. Press Enter to pull it out.` });
      // It takes the place in the middle.
      const there = balls.find((b) => b !== ball && b.m.red && home(b.m) === HOME);
      if (there) [there.m.home, m.home] = [m.home, HOME];
      if (held?.b !== ball) ball.start = { x: ball.x, y: ball.y };
      ball.g.classList.add("seen");
      hint = t + 0.5;
      dark(true);
      return new Promise((done) => { why = { ball, done }; });
    },
    pullOut,
    // Says whether the memories can be tapped.
    choose(on) {
      svg.classList.toggle("choose", on);
      for (const b of balls) {
        b.ready = on && !b.m.tried;
        b.g.classList.toggle("tried", !!b.m.tried);
        if (b.ready) set(b.g, { tabindex: 0, role: "button" }); else { b.g.removeAttribute("tabindex"); set(b.g, { role: "img" }); }
      }
    },
    // Takes the cover off.
    open(m) {
      const ball = balls.find((b) => b.m === m);
      ball.g.classList.remove("shut");
      ball.g.setAttribute("aria-label", m.name + ": " + m.a);
      ball.vy -= 200;
    },
    // A memory leaves the head without a cord.
    toss(m) {
      const ball = balls.find((b) => b.m === m);
      balls = balls.filter((b) => b !== ball);
      gone.push(Object.assign(ball, { vx: 130, vy: -500 }));
      size();
    },
    mark(m) { for (const b of balls) b.g.classList.toggle("chosen", b.m === m); },
  };
}
