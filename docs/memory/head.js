// The face, the glass top of its head, the memories inside and the cord.
// The page decides what is shown: `known` (how well the AI knows a memory, 0 to 1) and `pull`
// (the score of a memory for the answer, 1 is the highest). Nothing here makes up a value.
"use strict";
function makeHead(svg, { calm, tapped }) {
  const NS = "http://www.w3.org/2000/svg";
  const set = (node, props) => { for (const k in props) node.setAttribute(k, props[k]); return node; };
  const make = (tag, props, parent) => parent.appendChild(set(document.createElementNS(NS, tag), props));
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x));

  svg.innerHTML = `<defs>
    <radialGradient id="glass" cx="0.38" cy="0.24" r="0.95"><stop offset="0" stop-color="#fff" stop-opacity="0.75"/><stop offset="0.5" stop-color="#e3f5ff" stop-opacity="0.38"/><stop offset="1" stop-color="#6fb9ea" stop-opacity="0.6"/></radialGradient>
    <linearGradient id="shell" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffd858"/><stop offset="0.6" stop-color="#ffc32e"/><stop offset="1" stop-color="#f2a012"/></linearGradient>
    <linearGradient id="ring" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fffdf6"/><stop offset="1" stop-color="#e9c88a"/></linearGradient>
    <radialGradient id="white" cx="0.36" cy="0.28" r="0.85"><stop offset="0.3" stop-color="#fff"/><stop offset="1" stop-color="#d3e6f8"/></radialGradient>
    <radialGradient id="red" cx="0.36" cy="0.26" r="0.9"><stop offset="0" stop-color="#ff6a5c"/><stop offset="0.5" stop-color="#e62e2b"/><stop offset="1" stop-color="#b4121c"/></radialGradient>
    <radialGradient id="glow"><stop offset="0.45" stop-color="#ff4034" stop-opacity="0.75"/><stop offset="1" stop-color="#ff4034" stop-opacity="0"/></radialGradient>
    <clipPath id="eye-l"><circle id="eye-l-c"/></clipPath><clipPath id="eye-r"><circle id="eye-r-c"/></clipPath><clipPath id="lips-c"><path id="lips-p"/></clipPath>
  </defs>
  <ellipse id="shadow"/>
  <g id="whole">
    <circle class="ear" id="ear-l"/><circle class="ear" id="ear-r"/>
    <path id="dome-back"/><g id="cords"></g><g id="balls"></g><path id="dome-rim"/><path class="shine" id="shine-a"/><path class="shine" id="shine-b"/><ellipse id="ripple"/>
    <path id="face" fill="url(#shell)"/><path id="dark-face"/><rect id="collar" fill="url(#ring)"/><rect id="dark-collar"/>
    <circle class="cheek" id="cheek-l"/><circle class="cheek" id="cheek-r"/>
    <g id="eyes"></g>
    <path id="lips"/><ellipse id="tongue" clip-path="url(#lips-c)"/>
    <path id="cord-glow"/><path id="cord"/><path id="cord-flow"/>
    <g id="top"></g>
  </g>
  <g id="hand"><path d="M-9,4V-30C-9,-41 7,-41 7,-30V-6C12,-10 18,-8 19,-3C24,-5 30,-2 30,4C35,3 39,7 39,13V28C39,44 29,54 14,54H6C-4,54 -10,50 -16,42L-29,24C-34,16 -24,8 -17,15L-9,23Z"/></g>`;
  const $ = (id) => svg.querySelector("#" + id);
  const eyes = ["l", "r"].map((side) => {
    const g = make("g", {}, $("eyes")), inner = (parent) => make("g", { "clip-path": `url(#eye-${side})` }, parent);
    const white = make("circle", { class: "eye" }, g), clip = inner(g);
    const pupil = make("g", {}, clip);
    make("circle", { r: 0.56, class: "pupil" }, pupil);
    make("circle", { r: 0.19, cx: -0.18, cy: -0.2, fill: "#fff" }, pupil);
    make("circle", { r: 0.09, cx: 0.2, cy: 0.17, fill: "#fff", opacity: 0.8 }, pupil);
    return { g, white, pupil, clip: $(`eye-${side}-c`), lid: make("path", { class: "lid" }, clip), lash: make("path", { class: "lash" }, g), brow: make("path", { class: "brow" }, g), side: side === "l" ? -1 : 1 };
  });

  // What the face does in each mood. arc: closed eyes bend down (1) or up (-1). curve: the smile.
  const MOODS = {
    calm: { lid: 0.08, arc: 1, curve: 0.6, open: 0, wide: 1, brow: 0, tilt: 0, big: 1, blush: 0.35 },
    learn: { lid: 1, arc: 1, curve: 0.3, open: 0, wide: 0.6, brow: -0.1, tilt: 0, big: 1, blush: 0.35 },
    glad: { lid: 0, arc: 1, curve: 1, open: 0.55, wide: 1.1, brow: 0.35, tilt: 0, big: 1.03, blush: 0.6 },
    proud: { lid: 0.36, arc: -1, curve: 1.15, open: 0.4, wide: 1.35, brow: 0.25, cocky: 1, tilt: -4, big: 1, blush: 1 },
    think: { lid: 0.05, arc: 1, curve: -0.1, open: 0.1, wide: 0.5, brow: 0.5, tilt: 0, big: 1.04, blush: 0.2 },
    tug: { lid: 0, arc: 1, curve: 0, open: 1.3, wide: 0.55, brow: 0.9, tilt: 0, big: 1.14, blush: 0.5 },
    oops: { lid: 0.12, arc: 1, curve: -0.7, open: 0, wide: 0.8, brow: 0.3, sad: 1, tilt: 3, big: 1, blush: 0.2 },
  };
  let mood = MOODS.calm, now = { ...MOODS.calm, cocky: 0, sad: 0 }, box = { w: 1, h: 1, cx: 0, top: 0, a: 1, H: 1 };
  let balls = [], gone = [], held = null, why = null, hint = null, last = 0, t = 0, blink = 2, gaze = { x: 0, y: 0 }, look = null, lookFor = 0, talk = 0, shake = 0, ripple = 0, tug = { x: 0, y: 0 }, snap = null;

  // Everything inside the head is measured from the middle of the top of the glass.
  const D = () => box.H * 0.61, F = () => box.H - D(), mouth = () => ({ x: 0, y: D() + F() * 0.74 });
  const high = () => Math.min(D() * 0.72, box.a);
  function layout(next) {
    box = next;
    const { a, H } = box, d = D(), f = F(), b = high();
    set(svg, { viewBox: `0 0 ${box.w} ${box.h}` });
    const dome = `M${-a},${d}V${b}A${a},${b} 0 0 1 ${a},${b}V${d}Z`;
    for (const id of ["dome-back", "dome-rim"]) set($(id), { d: dome });
    const shell = `M${-a},${d}C${-a * 1.07},${d + f * 0.5} ${-a * 0.98},${H} ${-a * 0.5},${H}H${a * 0.5}C${a * 0.98},${H} ${a * 1.07},${d + f * 0.5} ${a},${d}Z`;
    for (const id of ["face", "dark-face"]) set($(id), { d: shell });
    const c = Math.max(12, H * 0.032);
    for (const id of ["collar", "dark-collar"]) set($(id), { x: -a - 5, y: d - c / 2, width: 2 * a + 10, height: c, rx: c / 2 });
    set($("shine-a"), { d: `M${-a * 0.92},${b * 1.0}C${-a * 0.9},${b * 0.6} ${-a * 0.66},${b * 0.27} ${-a * 0.4},${b * 0.14}`, "stroke-width": a * 0.04 });
    set($("shine-b"), { d: `M${a * 0.87},${d * 0.86}C${a * 0.9},${d * 0.78} ${a * 0.9},${d * 0.7} ${a * 0.89},${d * 0.62}`, "stroke-width": a * 0.035 });
    set($("ear-l"), { cx: -a, cy: d + f * 0.3, r: f * 0.14 });
    set($("ear-r"), { cx: a, cy: d + f * 0.3, r: f * 0.14 });
    set($("cheek-l"), { cx: -a * 0.66, cy: d + f * 0.7, r: f * 0.12 });
    set($("cheek-r"), { cx: a * 0.66, cy: d + f * 0.7, r: f * 0.12 });
    set($("shadow"), { cx: box.cx, cy: box.top + H, rx: a * 0.78, ry: 12 });
    size();
  }
  function size() {
    const n = Math.max(balls.length, 9), r = clamp(Math.sqrt(1.6 * box.a * D() * 0.6 / (n + 0.6) / Math.PI), 22, 60);
    for (const b of balls) b.r = b.m.red ? Math.max(r * 1.22, 34) : r;
  }

  function add(m, from) {
    const g = make("g", { class: "ball" + (m.red ? " lie" : ""), role: "img", "aria-label": m.name + ": " + m.a }, $(m.red ? "top" : "balls"));
    const word = [...m.a], text = word.length > 11 ? word.slice(0, 10).join("") + "…" : m.a, long = Math.max([...text].length, 4);
    g.innerHTML = `${m.red ? `<circle r="84" fill="url(#glow)" class="glow"/>` : ""}<circle r="50" class="skin" fill="url(#${m.red ? "red" : "white"})"/><circle r="55" class="ring"/>
      ${m.red ? `<circle cy="-13" r="29" fill="#fff"/>` : ""}<g class="picture" transform="translate(0 ${m.red ? -13 : -10}) scale(${m.red ? 0.82 : 1})">${PICTURES[m.picture]}</g>
      <text class="word" y="33" text-anchor="middle" font-size="${Math.min(19, 142 / long).toFixed(1)}"></text><path class="gloss" d="M-40,-16A43,43 0 0 1 -16,-40"/>`;
    g.querySelector(".word").textContent = text;
    const b = { m, g, x: from.x - box.cx, y: from.y - box.top, vx: 0, vy: 0, r: 30, grow: 0, shown: 0, drawn: 0, phase: Math.random() * 7, into: true };
    g.onpointerdown = (e) => grab(b, e);
    g.onpointerenter = () => { if (!held) { look = b; lookFor = 1.5; } };
    g.onclick = () => { if (!b.dragged) tap(b); };
    g.onkeydown = (e) => key(b, e);
    balls.push(b);
    size();
    if (calm()) { b.into = false; b.x = (Math.random() - 0.5) * box.a; b.y = D() * (0.2 + 0.6 * Math.random()); b.grow = 1; }
    look = b; lookFor = 0.7;
  }
  function tap(b) {
    if (why && b === why.ball) return pullOut();
    b.vy -= 120;
    if (b.ready) tapped(b.m);
  }
  function key(b, e) {
    const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (e.key === "Enter" || e.key === " ") { e.preventDefault(); tap(b); }
    else if (move && why && b === why.ball) {
      e.preventDefault();
      held ??= { b, x: 0, y: 0 };
      held.x += move[0] * 34; held.y += move[1] * 34;
      pulled();
    }
  }
  const inside = (e) => { const p = new DOMPoint(e.clientX, e.clientY).matrixTransform($("whole").getScreenCTM().inverse()); return p; };
  function grab(b, e) {
    if (held || b.into || e.button) return;
    b.dragged = false;
    const p = inside(e);
    held = { b, x: 0, y: 0, from: p, pointer: e.pointerId };
    b.start = { x: b.x, y: b.y };
    b.g.setPointerCapture(e.pointerId);
    hint = null;
  }
  svg.addEventListener("pointermove", (e) => {
    if (!held || held.pointer !== e.pointerId) return;
    const p = inside(e);
    held.x = p.x - held.from.x; held.y = p.y - held.from.y;
    if (Math.hypot(held.x, held.y) > 8) held.b.dragged = true;
    pulled();
  });
  // Without this a phone scrolls the page while a finger pulls.
  svg.addEventListener("touchmove", (e) => { if (held) e.preventDefault(); }, { passive: false });
  const drop = (e) => { if (held && held.pointer === e.pointerId) { const b = held.b; held = null; if (gone.includes(b)) b.vy = -120; else if (why) hint = t + 1.5; } };
  svg.addEventListener("pointerup", drop);
  svg.addEventListener("pointercancel", drop);

  const out = (x, y) => y < 0 || y > D() || Math.abs(x) > box.a || (y < high() && (x / box.a) ** 2 + ((y - high()) / high()) ** 2 > 1);
  const reach = () => Math.min(140, box.a * 0.75);
  function pulled() {
    if (!why || held.b !== why.ball) return;
    const { ball } = why, far = Math.hypot(held.x, held.y), x = ball.start.x + held.x, y = ball.start.y + held.y;
    if ((far > reach() && out(x, y)) || far > 2.2 * reach()) broke();
  }
  // The cord snaps. The ball is free and follows the finger until it lets go.
  function broke() {
    const { ball, done } = why;
    snap = { t: 0, x: ball.x, y: ball.y };
    balls = balls.filter((b) => b !== ball);
    gone.push(ball);
    for (const b of balls) b.m.pull = 0;
    if (held && held.pointer === undefined) held = null;
    if (!held) { ball.vx = 130; ball.vy = -330; }
    why = null; hint = null;
    ball.g.removeAttribute("tabindex");
    svg.classList.remove("why");
    shake = 1; ripple = 1;
    $("ripple").dataset.at = `${clamp(ball.x, -box.a, box.a)},${Math.max(0, ball.y)}`;
    navigator.vibrate?.(30);
    done();
    size();
  }
  // Pulls it out by itself, for a tap, the button and the keyboard.
  function pullOut() {
    if (!why || why.auto) return;
    if (calm()) return broke();
    hint = null;
    why.auto = 0.001;
    why.ball.start = { x: why.ball.x, y: why.ball.y };
  }

  function keepIn(b) {
    const a = box.a - b.r - 5, top = high(), floor = D() - b.r - 8;
    if (b.y > floor) { b.y = floor; b.vy *= -0.3; }
    if (b.y < top) {
      const ry = Math.max(8, top - b.r - 5), k = Math.hypot(b.x / a, (b.y - top) / ry);
      if (k > 1) { b.x /= k; b.y = top + (b.y - top) / k; b.vx *= 0.8; b.vy *= 0.8; }
    } else if (Math.abs(b.x) > a) { b.x = Math.sign(b.x) * a; b.vx *= -0.3; }
  }
  function move(dt) {
    for (const b of balls) {
      const mine = held && held.b === b;
      if (b.into) {
        // It falls from above through the glass and slows down inside.
        b.x += (0 - b.x) * Math.min(1, dt * (b.y < 0 ? 3 : 0));
        b.vy += 1500 * dt; b.y += b.vy * dt;
        if (b.y > b.r * 1.3) { b.into = false; b.vy *= 0.35; b.vx = (Math.random() - 0.5) * 240; }
        if (b.y > -b.r && !b.wet) { b.wet = true; ripple = 1; $("ripple").dataset.at = `${b.x},0`; }
        continue;
      }
      if (mine || (why?.auto && why.ball === b)) {
        const go = mine ? held : { x: Math.sin(why.auto * 2.2) * reach() * 0.9, y: -why.auto * reach() * 1.9 };
        // The cord holds it back, so it lags behind the finger until it snaps.
        const k = why?.ball === b ? 0.82 : 1, f = Math.min(1, dt * 26);
        b.x += (b.start.x + go.x * k - b.x) * f;
        b.y += (b.start.y + go.y * k - b.y) * f;
        b.vx = b.vy = 0;
        if (why?.ball !== b) keepIn(b);
        continue;
      }
      if (!calm()) { b.vx += Math.sin(t * 0.7 + b.phase) * 13 * dt; b.vy += Math.cos(t * 0.9 + b.phase * 2) * 15 * dt; }
      // A lie stays high in the middle, so that its cord runs down between the eyes.
      const to = b.m.red ? { x: box.a * 0.14, y: D() * 0.34, k: 22 } : { x: 0, y: D() * 0.56, k: 0.5 };
      b.vx += (to.x - b.x) * to.k * dt; b.vy += (to.y - b.y) * to.k * dt;
      const slow = Math.exp(-dt * (b.m.red ? 6 : 2.2));
      b.vx *= slow; b.vy *= slow;
      b.x += b.vx * dt; b.y += b.vy * dt;
    }
    for (let k = 0; k < 4; k++) {
      for (let i = 0; i < balls.length; i++) for (let j = i + 1; j < balls.length; j++) {
        const p = balls[i], q = balls[j];
        if (p.into || q.into || why?.ball === p || why?.ball === q) continue;
        const dx = q.x - p.x, dy = q.y - p.y, d = Math.hypot(dx, dy) || 1, gap = p.r + q.r + 5 - d;
        if (gap <= 0) continue;
        const ux = dx / d, uy = dy / d, hp = p.m.red || held?.b === p ? 0.12 : 0.5, hq = q.m.red || held?.b === q ? 0.12 : 0.5, f = 0.5 / (hp + hq);
        p.x -= ux * gap * hp * f * 1.2; p.y -= uy * gap * hp * f * 1.2; q.x += ux * gap * hq * f * 1.2; q.y += uy * gap * hq * f * 1.2;
        p.vx -= ux * gap * hp * 2; p.vy -= uy * gap * hp * 2; q.vx += ux * gap * hq * 2; q.vy += uy * gap * hq * 2;
      }
      for (const b of balls) if (!b.into && why?.ball !== b) keepIn(b);
    }
    if (why?.auto && (why.auto += dt * 1.5) > 1) broke();
    for (const b of gone) {
      if (held?.b === b) { const f = Math.min(1, dt * 22); b.x += (b.start.x + held.x - b.x) * f; b.y += (b.start.y + held.y - b.y) * f; continue; }
      b.vy += 1500 * dt; b.x += b.vx * dt; b.y += b.vy * dt; b.turn = (b.turn || 0) + dt * 160;
      if (b.y > box.h + 200 || calm()) b.g.remove();
    }
    gone = gone.filter((b) => b.g.isConnected);
  }

  const n = (x) => x.toFixed(1);
  // From a ball to the mouth. A slack cord comes down between the eyes and a tight one is straight.
  function line(b, tight, wave) {
    const m = { x: tug.x, y: mouth().y + tug.y }, mix = (slack, straight) => slack + (straight - slack) * tight;
    const x1 = mix(b.x, b.x + (m.x - b.x) / 3) + wave, y1 = mix(b.y + (D() - b.y) * 0.6, b.y + (m.y - b.y) / 3), x2 = mix(0, b.x + (m.x - b.x) / 1.5) - wave, y2 = mix(D() * 0.96, b.y + (m.y - b.y) / 1.5);
    return `M${n(b.x)},${n(b.y)}C${n(x1)},${n(y1)} ${n(x2)},${n(y2)} ${n(m.x)},${n(m.y)}`;
  }
  function cords(dt) {
    const b = why?.ball, far = held && b && held.b === b ? Math.hypot(held.x, held.y) : why?.auto ? why.auto * reach() * 2 : 0, tight = Math.min(1, far / reach());
    for (const x of balls) {
      if (x === b) continue;
      const on = x.drawn > 0.12;
      if (on) x.cord ??= make("path", { class: "thin" }, $("cords"));
      else if (x.cord) { x.cord.remove(); x.cord = null; }
      if (on) set(x.cord, { d: line(x, 0, 0), "stroke-width": n(1 + 7 * x.drawn), opacity: n(0.25 + 0.5 * x.drawn) });
    }
    let path = "", width = 0;
    if (b) {
      const shiver = tight > 0.5 && !calm() ? Math.sin(t * 70) * 5 * tight : Math.sin(t * 1.6) * 5;
      path = line(b, tight, shiver);
      width = (6 + 12 * b.drawn) * (1 - 0.6 * tight);
    } else if (snap) {
      // The torn cord springs back to the mouth.
      snap.t += dt;
      const k = Math.max(0, 1 - snap.t / 0.28), m = mouth();
      if (k) { const x = snap.x * k, y = m.y + (snap.y - m.y) * k; path = `M${n(x)},${n(y)}Q${n(x * 0.5 + Math.sin(snap.t * 60) * 34 * k)},${n((y + m.y) / 2)} 0,${n(m.y)}`; width = 9 * k + 2; }
      else snap = null;
    }
    for (const [id, w] of [["cord-glow", 2.6], ["cord", 1], ["cord-flow", 0.34]]) set($(id), { d: path, "stroke-width": n(width * w) });
    set($("cord-flow"), { "stroke-dashoffset": n(calm() ? 0 : -t * 90) });
    const want = b ? { x: clamp(b.x * 0.06, -8, 8) + (b.x) * 0.1 * tight, y: -F() * 0.1 * tight } : { x: 0, y: 0 };
    tug.x += (want.x - tug.x) * 0.3; tug.y += (want.y - tug.y) * 0.3;
    return tight;
  }

  function face(dt, tight) {
    const goal = tight > 0.15 ? MOODS.tug : mood, f = calm() ? 1 : 1 - Math.exp(-dt * 11);
    for (const k in now) now[k] += ((goal[k] ?? 0) - now[k]) * f;
    const { a } = box, fh = F(), d = D(), R = fh * 0.215 * now.big, ey = d + fh * 0.37, ex = a * 0.36;
    if ((blink -= dt) < -0.16) blink = 1.6 + Math.random() * 3.4;
    const shut = blink < 0 && !calm() ? Math.sin(Math.PI * -blink / 0.16) : 0, lid = Math.max(now.lid, shut);
    lookFor -= dt;
    const at = held ? held.b : why ? why.ball : lookFor > 0 ? look : null, to = { x: 0, y: 0.1 };
    if (at) { const dx = at.x, dy = at.y - ey, l = Math.hypot(dx, dy) || 1; to.x = dx / l; to.y = dy / l; }
    else if (!calm()) { to.x = Math.sin(t * 0.6) * 0.35 * (Math.sin(t * 0.23) > 0.3 ? 1 : 0.1); }
    gaze.x += (to.x - gaze.x) * f; gaze.y += (to.y - gaze.y) * f;
    for (const e of eyes) {
      const x = e.side * ex;
      for (const c of [e.white, e.clip]) set(c, { cx: n(x), cy: n(ey), r: n(R) });
      set(e.pupil, { transform: `translate(${n(x + gaze.x * R * 0.4)} ${n(ey + gaze.y * R * 0.4)}) scale(${n(R)})` });
      const low = ey - R + 2 * R * lid;
      set(e.lid, { d: `M${n(x - R - 2)},${n(ey - R - 2)}H${n(x + R + 2)}V${n(low)}Q${n(x)},${n(low + (lid > 0.9 ? 4 : R * 0.22))} ${n(x - R - 2)},${n(low)}Z`, opacity: lid > 0.02 ? 1 : 0 });
      set(e.white, { opacity: lid > 0.93 ? 0 : 1 });
      const bend = R * 0.62 * now.arc;
      set(e.lash, { d: `M${n(x - R * 0.82)},${n(ey + R * 0.1)}Q${n(x)},${n(ey + R * 0.1 + bend * 1.5)} ${n(x + R * 0.82)},${n(ey + R * 0.1)}`, "stroke-width": n(R * 0.17), opacity: lid > 0.93 ? 1 : 0 });
      const up = now.brow + (e.side > 0 ? now.cocky * 0.8 : -now.cocky * 0.4), by = ey - R * 1.28 - up * R * 0.34, lean = now.sad * R * 0.28 * e.side;
      set(e.brow, { d: `M${n(x - R * 0.62)},${n(by + lean)}Q${n(x)},${n(by - R * 0.3)} ${n(x + R * 0.62)},${n(by - lean * -1)}`, "stroke-width": n(R * 0.19) });
    }
    talk = Math.max(0, talk - dt);
    const m = mouth(), open = now.open + (talk > 0 ? Math.abs(Math.sin(t * 17)) * 0.9 : 0), w = a * 0.17 * now.wide, x = tug.x, y = m.y + tug.y, up = fh * 0.1 * now.curve, down = fh * 0.2 * open;
    const lips = `M${n(x - w)},${n(y - up * 0.4)}Q${n(x)},${n(y + up * (open > 0.9 ? 0.2 : 1) - down * 0.35)} ${n(x + w)},${n(y - up * 0.4)}Q${n(x + w * 0.7)},${n(y + up * 1.1 + down)} ${n(x)},${n(y + up * 1.1 + down)}Q${n(x - w * 0.7)},${n(y + up * 1.1 + down)} ${n(x - w)},${n(y - up * 0.4)}Z`;
    set($("lips"), { d: lips, "stroke-width": n(fh * 0.032) }); set($("lips-p"), { d: lips });
    set($("tongue"), { cx: n(x), cy: n(y + up + down * 1.05), rx: n(w * 0.7), ry: n(down * 0.5), opacity: open > 0.25 ? 1 : 0 });
    for (const id of ["cheek-l", "cheek-r"]) set($(id), { opacity: n(now.blush * 0.8) });
  }

  function draw() {
    for (const b of balls) {
      b.grow += (1 - b.grow) * 0.2; b.shown += (b.m.known - b.shown) * 0.12; b.drawn += (b.m.pull - b.drawn) * 0.1;
      if (calm()) { b.grow = 1; b.shown = b.m.known; b.drawn = b.m.pull; }
      b.g.style.opacity = why && b !== why.ball ? n(0.16 + 0.74 * b.drawn) : 1;
      b.g.querySelector(".picture").style.opacity = b.m.red ? 1 : (0.22 + 0.78 * b.shown).toFixed(2);
    }
    for (const b of [...balls, ...gone]) set(b.g, { transform: `translate(${n(b.x)} ${n(b.y)}) rotate(${n(b.turn || 0)}) scale(${(b.r / 50 * b.grow * (held?.b === b ? 1.08 : 1)).toFixed(3)})` });
    ripple = Math.max(0, ripple - 0.035);
    const [x, y] = ($("ripple").dataset.at || "0,0").split(",");
    set($("ripple"), { cx: x, cy: y, rx: n(20 + 70 * (1 - ripple)), ry: n(5 + 16 * (1 - ripple)), opacity: calm() ? 0 : n(ripple) });
    shake = Math.max(0, shake - 0.04);
    const still = calm(), breathe = still ? 0 : Math.sin(t * 1.5) * 2.5, jolt = still ? 0 : Math.sin(t * 55) * 9 * shake;
    set($("whole"), { transform: `translate(${n(box.cx + jolt)} ${n(box.top + breathe)}) rotate(${n(now.tilt)} 0 ${n(box.H)})` });
    // The hand shows how to pull until somebody touches the ball.
    const h = $("hand");
    if (!hint || !why || t < hint) { h.style.opacity = 0; return; }
    const u = still ? 0.35 : (t - hint) % 2.6 / 2.6, go = clamp((u - 0.2) / 0.5, 0, 1), ease = go * go * (3 - 2 * go), b = why.ball;
    if (!still) { b.start ??= { x: b.x, y: b.y }; b.x += (b.start.x + 22 * ease * (u < 0.75 ? 1 : 0) - b.x) * 0.2; b.y += (b.start.y - 34 * ease * (u < 0.75 ? 1 : 0) - b.y) * 0.2; }
    h.style.opacity = still ? 1 : u < 0.1 ? u * 10 : u > 0.72 ? Math.max(0, 1 - (u - 0.72) * 9) : 1;
    set(h, { transform: `translate(${n(box.cx + b.start.x + b.r * 0.5 + 46 * ease)} ${n(box.top + b.start.y + b.r * 0.6 + 40 - 92 * ease)}) scale(${u > 0.15 && u < 0.72 ? 0.94 : 1.04})` });
  }
  function frame(ms) {
    requestAnimationFrame(frame);
    const dt = Math.min(0.033, (ms - last) / 1000);
    last = ms; t += dt;
    if (calm()) for (let i = 0; i < 12; i++) move(0.033); else move(dt);
    face(dt, cords(dt));
    draw();
  }
  requestAnimationFrame(frame);

  return {
    layout, add,
    clear() { for (const b of balls) { b.g.remove(); b.cord?.remove(); } balls = []; why = held = null; svg.classList.remove("why"); },
    remove(m) { for (const b of balls) if (b.m === m) b.g.remove(); balls = balls.filter((b) => b.m !== m); size(); },
    mood(name) { mood = MOODS[name]; svg.classList.toggle("learns", name === "learn"); },
    talk() { talk = 0.5; },
    // Shows the cords and lets this memory be pulled out. Ends when the cord has snapped.
    reveal(m) {
      const ball = balls.find((b) => b.m === m);
      set(ball.g, { tabindex: 0, role: "button", "aria-label": `Your red memory: ${m.a}. Press Enter to pull it out.` });
      svg.classList.add("why");
      ball.start = { x: ball.x, y: ball.y };
      hint = t + 0.9;
      return new Promise((done) => { why = { ball, done }; });
    },
    pullOut,
    // Says which memories can be tapped.
    choose(on) {
      svg.classList.toggle("choose", on);
      for (const b of balls) {
        b.ready = on;
        if (on) set(b.g, { tabindex: 0, role: "button" }); else { b.g.removeAttribute("tabindex"); set(b.g, { role: "img" }); }
      }
    },
    mark(m) { for (const b of balls) b.g.classList.toggle("chosen", b.m === m); },
  };
}
