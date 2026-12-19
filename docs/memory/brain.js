// Inside its brain: every dot is one of the 108,864 numbers of the AI.
// worker.js teaches the same AI once more from the same start and sends its numbers on the way. The colors, the
// answers and the counts are what it sends. Nothing here makes up a value. shape.js says where the dots are.
"use strict";
function makeBrain(stage, { calm }) {
  const COUNT = 108864, NEAR = 0.085, FAR = 4.6, BRUSH = 0.14, PAGE = "https://ambujone.github.io/frugl/memory.html";
  const many = (n) => n.toLocaleString("en-US"), share = (n) => n > 0 && n < COUNT / 100 ? "less than 1%" : Math.floor(100 * n / COUNT) + "%";
  const WORDS = {
    near: "Inside an AI there are only numbers.",
    all: `This is its whole brain: ${many(COUNT)} numbers.`,
    start: "Nobody has taught it yet. It knows nothing.",
    learn: "Each time it is wrong its numbers move a little.",
    knows: (n, of) => `${n} tiny fixes later it knows all ${of} things.`,
    mostly: (n, k, of) => `${n} tiny fixes later it knows ${k} of ${of} things.`,
    goal: "How much of its brain can you erase before it forgets?",
    how: "Rub over the dots.",
    gone: (n) => `${many(n)} numbers are gone and it still knows.`,
    forgot: (n, record) => n ? `You erased ${share(n)} before it forgot. ${!record ? "" : n > record ? "A new best!" : `Your best is ${share(record)}.`}` : "It forgot at once. You hit a part that it needs.",
    again: "It learns again with what is left.",
    healed: (n) => `It knows everything again after ${n} fixes.`,
    tired: "It did not get everything back this time.",
    lie: (n) => `Your lie is not in one place. It changed ${many(n)} numbers.`,
    code: (n) => `The whole AI is ${n} lines. I wrote them in frugl, my own language.`,
  };
  const box = document.createElement("div");
  box.id = "brain";
  box.hidden = true;
  box.innerHTML = `<canvas tabindex="-1"></canvas><div class="near" aria-hidden="true"></div><p class="q" hidden></p><button class="skip" type="button">Skip</button>
    <div class="text"><pre class="code" tabindex="0" aria-label="The program" hidden></pre>
      <p class="says" aria-label="It says"></p><p class="line" role="status"></p>
      <div class="time away"><span></span><span></span><input type="range" min="0" step="1" aria-label="Go back and forth through its learning"></div>
      <div class="row"><p class="how"></p><button class="go" type="button">Wait</button><button class="also" type="button">Share</button><a class="also" href="teach/names.frugl">The code</a></div></div>`;
  stage.append(box);
  const $ = (name) => box.querySelector(name), canvas = $("canvas"), time = $(".time"), bar = $("input"), go = $(".go"), also = $("button.also"), link = $("a.also");
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), ease = (u) => u * u * u * (u * (u * 6 - 15) + 10);
  const spoken = (a) => (a = a.trim()) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
  const wait = (s) => new Promise((ok) => setTimeout(ok, s * 1000));

  // Built in small pieces so that the page never waits for it.
  let at, face, deep;
  const ready = (async () => {
    const parts = brainShape();
    for (let p = parts.next(); ; p = parts.next()) {
      if (p.done) { ({ at, face, deep } = p.value); return; }
      await wait(0);
    }
  })();

  const VERTEX = `precision highp float;
    attribute vec3 at, face; attribute float deep, spot, first, was, now, lie, gone;
    uniform mat3 turn; uniform vec3 focus, view; uniform vec2 mid, size, only; uniform float mixed, red, dot, near, shine, clock, wide;
    varying vec4 color; varying float big;
    void main() {
      float v = mix(was, now, mixed), moved = min(1.0, abs(now - was) * 20.0) * shine, age = gone > 0.0 ? clock - gone : -1.0;
      vec3 n = turn * face, p = turn * at - focus;
      float fly = age >= 0.0 && age < 0.7 ? age / 0.7 : 0.0;
      p += n * fly * 0.35 + vec3(sin(spot), cos(spot * 1.7), 0.0) * fly * 0.12;
      float d = view.x - p.z, facing = smoothstep(-0.08, 0.5, n.z);
      vec2 xy = mid + p.xy * view.y / d * vec2(1.0, -1.0);
      gl_Position = vec4(xy / size * vec2(2.0, -2.0) + vec2(-1.0, 1.0), clamp(d / 12.0, 0.0, 1.0), 1.0);
      if (d < 0.005 || facing <= 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      big = max(view.z, dot * view.y / d);
      gl_PointSize = big;
      // Close up the light of a dot is its number. From far it is how much the number has moved since the start.
      float far = 1.0 - near, much = 1.0 - exp(-abs(v) * 8.0), power = mix((1.0 - exp(-abs(v - first) * 14.0)) * (0.45 + 0.55 * much), much, near), light = 1.2 * (0.4 + 0.6 * facing) * (1.0 - 0.82 * deep * far) * (1.0 + (0.3 * n.y - 0.15) * far);
      vec3 hue = v < 0.0 ? vec3(0.27, 0.62, 1.0) : vec3(1.0, 0.76, 0.38), c = mix(vec3(0.12, 0.155, 0.215), hue, power);
      c += moved * (0.25 + 0.45 * hue);
      c = mix(c, mix(vec3(0.12, 0.15, 0.21), vec3(1.0, 0.30, 0.27), 1.0 - exp(-abs(lie) * 9.0)), red);
      if (age >= 0.0) c = fly > 0.0 ? mix(vec3(1.0), c, 0.4) * (1.0 - fly) : vec3(0.03, 0.04, 0.055);
      color = vec4(c * light * (only.y > 0.0 ? (spot >= only.x && spot < only.y ? 1.3 : 0.25) : 1.0), 1.0);
    }`;
  const FRAGMENT = `precision mediump float; varying vec4 color; varying float big;
    void main() {
      float edge = big > 5.0 ? clamp(big * 0.5 - length(gl_PointCoord - 0.5) * big, 0.0, 1.0) : 1.0;
      if (edge < 0.05) discard;
      gl_FragColor = vec4(color.rgb * edge, edge);
    }`;
  let gl, uniform, buffer, when;
  function light() {
    gl = canvas.getContext("webgl", { antialias: false });
    if (!gl) return false;
    const program = gl.createProgram(), known = {};
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const part = gl.createShader(kind);
      gl.shaderSource(part, text); gl.compileShader(part); gl.attachShader(program, part);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) { gl = null; return false; }
    gl.useProgram(program);
    uniform = (name) => known[name] ??= gl.getUniformLocation(program, name);
    buffer = {};
    when = new Float32Array(COUNT);
    const none = new Int8Array(COUNT);
    for (const [name, size, data] of [["at", 3, at], ["face", 3, face], ["deep", 1, deep], ["spot", 1, when.map((_, i) => i)], ["first", 1, none], ["was", 1, none], ["now", 1, none], ["lie", 1, none], ["gone", 1, when]]) {
      const place = gl.getAttribLocation(program, name), type = data === none ? gl.BYTE : gl.FLOAT;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name] = gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, size, type, type === gl.BYTE, 0, 0);
    }
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    return true;
  }
  function put(name, data) {
    if (buffer[name].has === data && data !== when) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    buffer[name].has = data;
  }

  // Everything that moves on the screen is in `see`.
  let see, me = 0, film, last = 0, tags = [], rub = null, hold = null, record = 0, send, frames;
  // Moves values of `see` to new ones in so many seconds.
  const glide = (to, s, curve = ease) => new Promise((done) => {
    for (const k in to) see.moves = see.moves.filter((m) => !(k in m.to));
    see.moves.push({ from: { ...see }, to, s: calm() ? 0 : s, u: 0, curve, done });
  });
  function room() {
    const w = stage.clientWidth, h = stage.clientHeight, text = $(".text"), side = getComputedStyle(text).position === "absolute";
    const right = side ? text.offsetLeft - 20 : w, top = side ? 10 : 78, low = side ? h - 10 : text.offsetTop;
    return { w, h, x: right / 2, y: (top + low) / 2, k: Math.min((right - 20) / 2.06, (low - top) / 1.82) };
  }
  // One dot on the screen: turn by yaw and pitch, then move the focus to the middle.
  function matrix(yaw, pitch) {
    const s = Math.sin(yaw), c = Math.cos(yaw), t = Math.sin(pitch), d = Math.cos(pitch);
    return [c, s * t, s * d, 0, d, -t, -s, c * t, c * d];
  }
  const turned = (m, list, i) => [0, 1, 2].map((r) => m[r] * list[i * 3] + m[3 + r] * list[i * 3 + 1] + m[6 + r] * list[i * 3 + 2]);
  function paint(w, h, many, { x, y, k }) {
    const d = NEAR * (FAR / NEAR) ** see.out, m = matrix(see.yaw, see.pitch), focus = turned(m, at, see.target).map((v) => v * (1 - (d - NEAR) / (FAR - NEAR)));
    gl.viewport(0, 0, w * many, h * many);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(uniform("turn"), false, m);
    gl.uniform3fv(uniform("focus"), focus);
    gl.uniform3f(uniform("view"), d, k * FAR * many, Math.max(1, k * many * 0.0088));
    gl.uniform2f(uniform("mid"), x * many, y * many);
    gl.uniform2f(uniform("size"), w * many, h * many);
    gl.uniform2f(uniform("only"), ...see.only);
    for (const [name, v] of Object.entries({ mixed: see.mixed, red: see.red, dot: 0.0072, near: clamp(1 - see.out * 3, 0, 1), shine: see.shine, clock: see.t })) gl.uniform1f(uniform(name), v);
    gl.drawArrays(gl.POINTS, 0, COUNT);
    return { m, d, focus };
  }
  function draw(ms) {
    if (box.hidden || !gl) return;
    requestAnimationFrame(draw);
    const dt = clamp((ms - last) / 1000, 0, 0.05), many = Math.min(2, devicePixelRatio || 1), r = room(), b = see.box ??= r;
    last = ms;
    see.t += dt;
    for (const x of see.moves) {
      x.u = x.s ? Math.min(1, x.u + dt / x.s) : 1;
      for (const k in x.to) see[k] = x.from[k] + (x.to[k] - x.from[k]) * x.curve(x.u);
      if (x.u === 1) x.done();
    }
    see.moves = see.moves.filter((x) => x.u < 1);
    for (const k of ["x", "y", "k"]) b[k] += (r[k] - b[k]) * (calm() ? 1 : 1 - Math.exp(-dt * 6));
    if (!hold && see.out === 1 && see.t > see.rest && !calm()) { see.speed += ((rub ? 0.4 : 0.1) - see.speed) * dt * 3; see.yaw += see.speed * dt; } else see.speed = 0;
    if (canvas.width !== Math.round(r.w * many) || canvas.height !== Math.round(r.h * many)) { canvas.width = Math.round(r.w * many); canvas.height = Math.round(r.h * many); }
    if (rub) wipe();
    const { m, d, focus } = paint(r.w, r.h, many, b);
    // The close dots carry their number.
    $(".near").style.opacity = see.tags;
    if (see.tags) for (const { i, tag } of tags) {
      const p = turned(m, at, i), q = b.k * FAR / (d - p[2] + focus[2]);
      tag.style.transform = `translate(${(b.x + (p[0] - focus[0]) * q).toFixed(1)}px, ${(b.y - (p[1] - focus[1]) * q).toFixed(1)}px) translate(-50%, -50%)`;
    }
  }
  // The first view: a dot that we can look at straight, with the real numbers on the dots around it.
  function start(exact) {
    const level = (i) => Math.abs(face[i * 3 + 1]) + deep[i] * 2, [target] = Array.from({ length: 12288 }, (_, i) => 6272 + i).sort((a, b) => level(a) - level(b));
    const [x, y, z] = face.subarray(target * 3), p = at.subarray(target * 3, target * 3 + 3);
    see = { t: 1, moves: [], out: 0, yaw: Math.atan2(x, z), pitch: Math.atan2(-y, Math.hypot(x, z)), target, mixed: 0, red: 0, shine: 0, tags: 0, only: [0, 0], rest: 0, speed: 0 };
    tags = [];
    for (let i = 0; i < COUNT; i++) if (Math.hypot(at[i * 3] - p[0], at[i * 3 + 1] - p[1], at[i * 3 + 2] - p[2]) < 0.07) {
      const tag = document.createElement("b");
      tag.textContent = exact[i].toFixed(3).replace("-", "\u2212");
      tag.className = Math.abs(exact[i]) < 0.04 ? "dim" : "";
      tags.push({ i, tag });
    }
    $(".near").replaceChildren(...tags.map((s) => s.tag));
  }

  const say = (text) => { $(".line").textContent = text; };
  function answer(text, kind = "") {
    $(".says").textContent = text;
    $(".says").className = "says " + kind;
    $(".says").style.setProperty("--letters", Math.max(6, [...text].length));
  }
  function row(left, right, value, most, live) {
    time.classList.remove("away");
    time.children[0].textContent = left;
    time.children[1].textContent = right;
    bar.disabled = !live;
    bar.max = most;
    bar.value = value;
    time.style.setProperty("--done", value / most);
  }
  // Shows one or two buttons and waits for one of them. The second one may be a link or do its own work.
  function offer(label, second) {
    go.textContent = label;
    go.classList.remove("away");
    also.classList.toggle("away", !second);
    if (second) also.textContent = second;
    if (keyed) go.focus({ preventScroll: true });
    return new Promise((ok) => { go.onclick = () => { quiet(); ok("go"); }; also.onclick = () => ok("also"); });
  }
  function quiet() {
    for (const x of [go, also, link]) x.classList.add("away");
    if (keyed) canvas.focus({ preventScroll: true });
  }
  const knows = (f) => `Knows ${f.knows} of ${film.lessons.length} things`;
  // The first learning has a known end. The second one goes on until it knows everything again.
  function tell(f, live) {
    answer(spoken(f.said), f.said === film.truth ? "good" : "");
    if (f.most) row(`Fix ${f.step} of ${f.steps}`, knows(f), f.i, f.most, live); else row(`Fix ${f.step}`, knows(f), f.knows, film.lessons.length);
  }
  // Plays the pictures of a learning as they come. An answer stays long enough to be read.
  async function watch(on, over) {
    see.shine = 1;
    for (let i = 1; ; i++) {
      while (!frames[i]) { if (over()) return glide({ shine: 0 }, 0.8); await wait(0.03); on(); }
      const a = frames[i - 1], b = frames[i], fresh = b.said !== a.said;
      put("was", a.dots); put("now", b.dots);
      see.mixed = 0;
      if (calm()) { see.mixed = 1; if (fresh || b.i === b.most) { tell(b); await wait(0.9); on(); } continue; }
      tell(b);
      await glide({ mixed: 1 }, fresh ? 0.55 : b.step > 60 ? 0.11 : 0.16, (u) => u);
      on();
    }
  }

  // Erasing: the numbers under the finger become 0 in the AI itself and it is asked again at once.
  function wipe() {
    if (rub.path.length) {
      const b = see.box, m = matrix(see.yaw, see.pitch), zoom = b.k * FAR, size = BRUSH * b.k, path = rub.path, [first] = path;
      rub.path = hold ? [path.at(-1)] : [];
      const spots = path.length > 1 ? path : [first, first];
      if (path.length > 1 || !rub.sat) for (let i = 0; i < COUNT; i++) {
        if (when[i]) continue;
        const z = m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2];
        if (z < 0.05) continue;
        const p = turned(m, at, i), q = zoom / (FAR - p[2]), x = b.x + p[0] * q, y = b.y - p[1] * q;
        for (let k = 1; k < spots.length; k++) {
          const u = spots[k - 1], v = spots[k], dx = v.x - u.x, dy = v.y - u.y, f = clamp(((x - u.x) * dx + (y - u.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
          if ((x - u.x - f * dx) ** 2 + (y - u.y - f * dy) ** 2 < size * size) { when[i] = see.t; rub.list.push(i); break; }
        }
      }
      rub.sat = !!hold;
    }
    if (rub.list.length > rub.sent && !rub.asked) {
      rub.asked = rub.list.length;
      send({ type: "erase", gone: rub.list.slice(rub.sent)});
      rub.sent = rub.asked;
    }
    if (rub.list.length !== rub.drawn) { rub.drawn = rub.list.length; put("gone", when); }
  }
  // What the AI says with the numbers that are left.
  function left(m) {
    if (!rub) return;
    const n = rub.asked, good = m.said === film.truth;
    rub.asked = 0;
    $(".how").textContent = "";
    if (good) rub.best = n;
    answer(spoken(m.said), good ? "good" : "");
    row(`${share(n)} erased`, knows(m), n, COUNT);
    say(good ? WORDS.gone(n) : WORDS.forgot(rub.best, record));
    if (!good && !rub.over) { rub.over = true; rub.done(); }
  }
  async function erase(on) {
    const now = frames.at(-1).dots;
    put("was", now); put("now", now);
    when.fill(0);
    put("gone", when);
    rub = { list: [], path: [], sent: 0, drawn: 0, asked: 0, best: 0, over: false };
    box.classList.add("rubs");
    answer(spoken(film.truth), "good");
    row("0% erased", knows({ knows: film.lessons.length }), 0, COUNT);
    say(WORDS.goal);
    $(".how").textContent = WORDS.how;
    canvas.setAttribute("aria-label", "Its brain. The arrow keys turn it and the space bar erases the middle.");
    canvas.setAttribute("role", "application");
    canvas.tabIndex = 0;
    if (keyed) canvas.focus({ preventScroll: true });
    await new Promise((ok) => { rub.done = ok; });
    on();
    await wait(0.9);
    on();
    const mine = rub;
    while (await offer("Let it learn again", mine.best >= COUNT / 100 ? "Share" : "") === "also") { on(); await give(mine); on(); }
    on();
    while (rub.asked || rub.list.length > rub.sent) { await wait(0.03); on(); }
    record = Math.max(record, rub.best);
    rub = null;
    box.classList.remove("rubs");
    canvas.tabIndex = -1;
    canvas.removeAttribute("role"); canvas.removeAttribute("aria-label");
    // The dots light up again as their numbers come back.
    when.fill(0);
    put("gone", when);
    frames = [];
    film.healed = false;
    send({ type: "again" });
    while (!frames.length) { await wait(0.03); on(); }
    put("was", frames[0].dots); put("now", frames[0].dots);
    say(WORDS.again);
    tell(frames[0]);
    await watch(on, () => film.healed);
    const end = frames.at(-1), whole = (f) => f.knows === film.lessons.length;
    const back = frames.find((f, i) => frames.slice(i).every(whole)) ?? end;
    tell(back);
    say(whole(back) ? WORDS.healed(back.step) : WORDS.tired);
    await wait(0.8);
    on();
  }

  // The result as a picture: the brain with the holes of the best moment and one sentence.
  async function give({ list, best }) {
    const size = 1200, page = Object.assign(document.createElement("canvas"), { width: size, height: size }), c = page.getContext("2d"), keep = { ...see }, all = when.slice();
    when.fill(0);
    for (const i of list.slice(0, best)) when[i] = 0.001;
    // The side with the most holes.
    let top = -1;
    for (let k = 0; k < 24; k++) {
      const yaw = k / 24 * 2 * Math.PI, m = matrix(yaw, 0.16);
      let n = 0;
      for (let j = 0; j < best; j += 7) { const i = list[j]; n += Math.max(0, m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2]); }
      n *= 1 + 0.25 * Math.abs(Math.sin(yaw));
      if (n > top) { top = n; see.yaw = yaw; }
    }
    Object.assign(see, { pitch: 0.16, out: 1, red: 0, shine: 0, t: 10 });
    put("gone", when);
    canvas.width = canvas.height = size;
    const back = c.createRadialGradient(size / 2, 480, 60, size / 2, 480, 800);
    back.addColorStop(0, "#1e2a3a"); back.addColorStop(1, "#0b1016");
    c.fillStyle = back;
    c.fillRect(0, 0, size, size);
    paint(size, size, 1, { x: size / 2, y: 395, k: 410 });
    c.drawImage(canvas, 0, 0);
    Object.assign(see, { yaw: keep.yaw, pitch: keep.pitch, t: keep.t });
    when.set(all);
    put("gone", when);
    const font = getComputedStyle(box).fontFamily, write = (text, y, px, color, bold) => {
      c.fillStyle = color;
      for (c.font = `${bold} ${px}px ${font}`; c.measureText(text).width > size - 100; c.font = `${bold} ${--px}px ${font}`);
      c.fillText(text, size / 2, y);
    };
    c.textAlign = "center";
    const truth = `${film.truth[0].toUpperCase()}${film.truth.slice(1)}`;
    write(`I erased ${share(best)} of an AI\u2019s brain.`, 915, 92, "#ffffff", 750);
    write(`${film.q} It still said \u201c${truth}.\u201d`, 1000, 54, "#ffc46b", 650);
    write("A tiny AI in your browser. How much can you erase?", 1086, 36, "#c5cfdb", 500);
    write(PAGE.replace("https://", ""), 1146, 32, "#a9b4c2", 500);
    const blob = await new Promise((ok) => page.toBlob(ok, "image/png")), file = new File([blob], "brain.png", { type: "image/png" }), text = `I erased ${share(best)} of a tiny AI's brain and it still knew the answer. How much can you erase?`;
    if (navigator.canShare?.({ files: [file] })) return navigator.share({ files: [file], text: `${text} ${PAGE}` }).catch(() => {});
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: "brain.png" });
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 9000);
    const copied = await navigator.clipboard?.writeText(`${text} ${PAGE}`).then(() => true, () => false);
    say(copied ? "The picture is saved and the link is copied." : "The picture is saved.");
  }

  async function story(next, on) {
    const then = async (p) => { const x = await p; on(); return x; }, until = async (test) => { while (!test()) await then(wait(0.03)); };
    await until(() => frames.length);
    const [first] = frames;
    start(first.exact);
    put("first", first.dots); put("was", first.dots); put("now", first.dots);
    when.fill(0);
    put("gone", when);
    requestAnimationFrame(draw);
    say(WORDS.near);
    await then(wait(0.5));
    await then(glide({ tags: 1 }, 0.6));
    await then(wait(calm() ? 3 : 1.7));
    glide({ tags: 0 }, 0.3);
    glide({ out: 1, yaw: Math.sign(see.yaw || 1) * 1.05, pitch: 0.16 }, 4);
    await then(wait(calm() ? 0 : 1.7));
    say(WORDS.all);
    await then(wait(3.8));
    $(".q").textContent = film.q;
    $(".q").hidden = false;
    await then(wait(0.8));
    answer(spoken(first.said));
    say(WORDS.start);
    await then(offer("Let it learn"));

    say(WORDS.learn);
    tell(first);
    await then(watch(on, () => frames.length > first.most));
    const end = frames.at(-1), learned = frames, of = film.lessons.length, whole = end.knows === of;
    say(whole ? WORDS.knows(end.step, of) : WORDS.mostly(end.step, end.knows, of));
    tell(end, true);
    bar.oninput = () => {
      const f = learned[bar.value];
      put("was", f.dots); put("now", f.dots);
      tell(f, true);
      bar.setAttribute("aria-valuetext", `After fix ${f.step} it says ${spoken(f.said)}`);
    };
    await then(wait(0.8));
    await until(() => film.lie);
    if (end.said === film.truth) {
      await then(offer("Now erase its brain"));
      do await then(erase(on)); while (await then(offer("What did my lie do?", "Erase again")) === "also");
    } else await then(offer("What did my lie do?"));

    time.classList.add("away");
    put("was", end.dots); put("now", end.dots); put("lie", film.lie.dots);
    answer(spoken(film.lie.said), "red");
    say(WORDS.lie(film.lie.changed));
    await then(glide({ red: 1 }, 1.4));
    await then(wait(0.8));
    await then(offer("Who made this AI?"));

    // The program itself. The lines that make the numbers light up their dots.
    const text = await then(fetch("teach/names.frugl").then((r) => r.ok ? r.text() : "", () => "")), lines = text.trimEnd().split("\n"), tables = read(text), code = $(".code");
    if (!tables.length) return;
    answer("");
    $(".q").hidden = true;
    box.classList.add("reads");
    glide({ red: 0 }, 0.8);
    code.replaceChildren(...lines.map((x) => Object.assign(document.createElement("span"), { textContent: x.replace(/(\S) {2,}/g, "$1 ") || " " })));
    code.hidden = false;
    code.scrollTop = 0;
    say(WORDS.code(lines.filter((x) => x.trim() && !x.trim().startsWith("//")).length));
    const pressed = offer(next);
    link.classList.remove("away");
    tour(tables, code, on).catch((e) => { if (e) throw e; });
    await then(pressed);
  }
  async function tour(tables, code, on) {
    let from = 0;
    await wait(1);
    for (const [name, size] of tables) {
      on();
      const line = [...code.children].find((x) => x.textContent.trim().startsWith(`param ${name}:`));
      line.className = "lit";
      code.scrollTo({ top: line.offsetTop - code.clientHeight / 2, behavior: calm() ? "auto" : "smooth" });
      see.only = [from, from += size];
      await wait(0.45);
      line.className = "";
    }
    on();
    see.only = [0, 0];
    const far = code.scrollHeight - code.clientHeight, begin = performance.now() - code.scrollTop / 0.04;
    let stop = calm();
    code.onpointerdown = code.onwheel = code.onkeydown = () => { stop = true; };
    while (!stop && code.scrollTop < far - 1) { code.scrollTop = (performance.now() - begin) * 0.04; await new Promise(requestAnimationFrame); on(); }
  }
  // The tables of the program with how many numbers each one has, in the order of the program.
  function read(text) {
    const known = Object.fromEntries([...text.matchAll(/const (\w+) = (\d+);/g)].map((m) => [m[1], +m[2]]));
    return [...text.matchAll(/param (\w+):\s*f32\[([^\]]+)\]/g)].map((m) => [m[1], m[2].split(/[,*]/).reduce((n, x) => n * (known[x.trim()] ?? +x), 1)]);
  }

  // A finger turns the brain. While it can be erased a finger on the dots erases and one beside them turns it.
  const here = (e) => { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  canvas.onpointerdown = (e) => {
    if (e.button || hold) return;
    const p = here(e), b = see.box;
    hold = { id: e.pointerId, p, yaw: see.yaw, rubs: rub && Math.hypot((p.x - b.x) / 1.1, (p.y - b.y) / 0.9) < b.k };
    canvas.setPointerCapture(e.pointerId);
    if (hold.rubs) { rub.sat = false; rub.path = [p]; }
  };
  canvas.onpointermove = (e) => {
    if (hold?.id !== e.pointerId) return;
    if (hold.rubs && rub) for (const x of e.getCoalescedEvents?.() ?? [e]) rub.path.push(here(x));
    else if (see.out === 1) see.yaw = hold.yaw + (here(e).x - hold.p.x) * 0.008;
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => { if (hold?.id === e.pointerId) { hold = null; see.rest = see.t + 0.5; } };
  canvas.onkeydown = (e) => {
    if (!rub) return;
    const step = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, 0.2], ArrowDown: [0, -0.2] }[e.key];
    if (step) { see.yaw += step[0]; see.pitch = clamp(see.pitch + step[1], -1.2, 1.2); see.rest = see.t + 4; }
    else if (e.key === " ") { rub.sat = false; rub.path = [{ x: see.box.x, y: see.box.y }]; see.rest = see.t + 4; }
    else return;
    e.preventDefault();
  };
  let leave = () => {}, keyed = false;
  $(".skip").onclick = () => leave();
  box.onkeydown = (e) => { keyed = true; if (e.key === "Escape") leave(); };
  box.addEventListener("pointerdown", () => { keyed = false; }, true);
  canvas.addEventListener("webglcontextlost", () => { gl = null; leave(); });

  async function play({ worker, seed, lessons, lie, next }) {
    const mine = ++me, id = "brain-" + mine, out = new Promise((ok) => { leave = ok; });
    await Promise.race([ready, out]);
    if (mine !== me || !at || !(gl ?? light())) return;
    film = { lie: null, healed: false, truth: lessons.find((x) => x.q === lie.q).a, lessons, q: lie.q };
    frames = [];
    send = (m) => worker.postMessage({ lessons, seed, q: lie.q, ...m, id });
    const over = new Promise((ok) => {
      const hear = ({ data: m }) => {
        if (m.id !== id) return;
        if (m.type === "frame") frames.push(m);
        else if (m.type === "lie") film.lie = m;
        else if (m.type === "left") left(m);
        else if (m.type === "healed") film.healed = true;
        else if (m.type === "error") leave();
        else { worker.removeEventListener("message", hear); ok(); }
      };
      worker.addEventListener("message", hear);
    });
    send({ type: "film", lie });
    keyed = !!stage.querySelector(":focus-visible");
    answer(""); say("");
    quiet();
    $(".how").textContent = "";
    time.classList.add("away");
    $(".q").hidden = $(".code").hidden = true;
    $(".near").style.opacity = 0;
    box.classList.remove("reads", "rubs");
    box.hidden = false;
    document.body.classList.add("dark", "inside");
    const on = () => { if (mine !== me) throw null; };
    await Promise.race([out, story(next, on).catch((e) => { if (e) throw e; })]);
    close();
    // The worker puts back the AI from before.
    send({ type: "stop" });
    await over;
  }
  function close() {
    if (box.hidden) return;
    me++;
    leave();
    rub = hold = null;
    box.hidden = true;
    document.body.classList.remove("dark", "inside");
  }
  return { play, close };
}
