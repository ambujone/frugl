// Inside its brain: every dot is one of the 108,864 numbers of the AI.
// worker.js teaches the same AI once more from the same start and sends its numbers on the way. The colors, the
// answers and the counts are what it sends. Nothing here makes up a value. shape.js says where the dots are.
"use strict";
function makeBrain(stage, { calm }) {
  const COUNT = 108864, NEAR = 0.094, FAR = 4.6, BRUSH = 0.14, PAGE = "https://ambujone.github.io/frugl/memory.html";
  const many = (n) => n.toLocaleString("en-US"), share = (n) => n > 0 && n < COUNT / 100 ? "less than 1%" : Math.floor(100 * n / COUNT) + "%";
  const WORDS = {
    near: "Inside an AI there are only numbers.",
    all: `This is its whole brain: ${many(COUNT)} numbers.`,
    start: "Nobody has taught it yet. It knows nothing.",
    learn: "Each time it is wrong its numbers move a little.",
    knows: (n, of) => `${n} small lessons later it knows all ${of} things.`,
    mostly: (n, k, of) => `${n} small lessons later it knows ${k} of ${of} things.`,
    goal: (best) => best ? `Your best: ${share(best)}. Can you erase more?` : "How much of its brain can you erase before it forgets?",
    how: "Rub over the dots.",
    gone: "It still knows.",
    broke: (n) => `You erased ${share(n)}.`,
    forgot: (said, best) => `Then it said \u201c${said}\u201d${best ? ` Your best: ${share(best)}.` : ""}`,
    needed: "It forgot at once. You hit a part that it needs.",
    again: "It learns again with what is left.",
    healed: (n) => `It knows everything again after ${n} lessons.`,
    tired: "It did not get everything back this time.",
    sent: "The picture and the link are on their way.",
    hold: (copied) => `Hold the picture to save it.${copied ? " The link is copied." : ""}`,
    saved: (copied) => `The picture is saved${copied ? " and the link is copied" : " with the address on it"}.`,
    lie: (n) => `Your lie is not in one place. It changed ${many(n)} numbers.`,
    code: (n) => `The whole AI is ${n} lines. I wrote them in frugl, my own language.`,
  };
  const box = document.createElement("div");
  box.id = "brain";
  box.hidden = true;
  box.innerHTML = `<canvas tabindex="-1"></canvas><div class="near" aria-hidden="true"></div><canvas class="net" aria-hidden="true"></canvas><div class="title away"><p></p><p></p></div><button class="core" type="button" hidden></button><p class="q" hidden></p><button class="skip" type="button">Skip</button>
    <div class="text"><pre class="code" tabindex="0" aria-label="The program" hidden></pre>
      <p class="says" aria-label="It says"></p><p class="line" role="status"></p>
      <div class="time away"><span></span><span></span><input type="range" min="0" step="1" aria-label="Go back and forth through its learning"></div>
      <div class="row"><p class="how"></p><button class="go" type="button">Wait</button><button class="go also" type="button">Share</button><a class="also" href="teach/names.frugl">The code</a></div>
      <button class="on" type="button">What did my lie do?</button></div><img class="card" alt="" hidden>`;
  stage.append(box);
  const $ = (name) => box.querySelector(name), canvas = $("canvas"), time = $(".time"), bar = $("input"), go = $(".go"), also = $("button.also"), link = $("a.also"), past = $(".on");
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), ease = (u) => u * u * u * (u * (u * 6 - 15) + 10);
  const spoken = (a) => (a = a.trim()) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
  const wait = (s) => new Promise((ok) => setTimeout(ok, s * 1000));

  let at = new Float32Array(COUNT * 4), face = new Float32Array(COUNT * 3), placed = false;
  const ready = new Promise((ok) => {
    const shape = new Worker("memory/shape.js");
    shape.onmessage = ({ data }) => { ({ at, face } = data); placed = true; shape.terminate(); ok(); };
    shape.onerror = ok;
  });

  const VERTEX = `precision highp float;
    attribute vec4 at; attribute vec3 face; attribute float spot, first, was, now, lie, gone;
    uniform mat3 turn; uniform vec3 focus, view; uniform vec2 mid, size, only; uniform vec3 grip, tug; uniform float mixed, red, dot, near, shine, clock, come, spread, shock;
    varying vec4 color; varying float big, digit;
    void main() {
      float v = mix(was, now, mixed), moved = min(1.0, abs(now - was) * 20.0) * shine, age = gone > 0.0 ? clock - gone : -1.0;
      vec3 n = turn * face, p = turn * at.xyz - focus;
      float fly = age >= 0.0 && age < 0.7 ? age / 0.7 : 0.0;
      p += n * fly * 0.35 + vec3(sin(spot), cos(spot * 1.7), 0.0) * fly * 0.12;
      // The way into the brain: each dot comes from its own place around the screen. Near the eye it shows a digit of its number.
      vec3 luck = vec3(fract(mod(spot, 977.0) * 0.61803), fract(mod(spot, 1013.0) * 0.75488), fract(mod(spot, 991.0) * 0.56984));
      float u = clamp(come * 1.7 - luck.y * 0.7, 0.0, 1.0), there = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u), angle = luck.x * 6.2832 + (1.0 - there) * 1.4 + clock * 0.05 * (1.0 - there), away = 0.5 + 4.5 * luck.y * luck.y;
      // A shock runs over the surface. A pull draws the dots around it along.
      float reach = distance(p, grip), wave = shock >= 0.0 ? exp(-pow(abs(reach - shock * 2.4) / 0.16, 2.0)) * exp(-shock * 1.7) : 0.0;
      p += n * wave * 0.2 + tug * exp(-reach * reach / 0.16);
      p = mix(vec3(cos(angle) * away, sin(angle) * away, -3.0 + 7.4 * luck.z), p, there);
      float d = view.x - p.z, facing = mix(1.0, smoothstep(-0.08, 0.5, n.z), smoothstep(0.85, 1.0, there));
      vec2 xy = mid + p.xy * view.y / d * vec2(1.0, -1.0);
      gl_Position = vec4(xy / size * vec2(2.0, -2.0) + vec2(-1.0, 1.0), clamp(d / 12.0, 0.0, 1.0), 1.0);
      if (d < 0.005 || facing <= 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      big = max(view.z, dot * view.y / d * (1.0 + 4.0 * (1.0 - there)));
      if (there < 1.0) big = min(big, view.z * 34.0);
      digit = there < 0.97 && big > view.z * 5.0 ? floor(mod(abs(v) * 40.0, 10.0)) : -1.0;
      gl_PointSize = big;
      // Close up the light of a dot is its number. From far it is how much the number has moved since the start.
      float far = 1.0 - near, much = 1.0 - exp(-abs(v) * 8.0), power = mix((1.0 - exp(-abs(v - first) * 14.0)) * (0.45 + 0.55 * much), much, max(near, 1.0 - there)), light = 1.2 * (0.4 + 0.6 * facing) * (1.0 - 0.82 * at.w * far) * (1.0 + (0.3 * n.y - 0.15) * far);
      vec3 hue = v < 0.0 ? vec3(0.27, 0.62, 1.0) : vec3(1.0, 0.76, 0.38), c = mix(vec3(0.12, 0.155, 0.215), hue, power);
      c += moved * (0.25 + 0.45 * hue);
      c = mix(c, mix(vec3(0.12, 0.15, 0.21), vec3(1.0, 0.30, 0.27), 1.0 - exp(-abs(lie) * 9.0)), red * smoothstep(0.0, 0.3, spread - reach));
      c += wave * vec3(1.6, 0.55, 0.45);
      if (age >= 0.0) c = fly > 0.0 ? mix(vec3(1.0), c, 0.4) * (1.0 - fly) : vec3(0.03, 0.04, 0.055);
      color = vec4(c * light * (0.35 + 0.65 * there) * (only.y > 0.0 ? (spot >= only.x && spot < only.y ? 1.3 : 0.25) : 1.0), 1.0);
    }`;
  const FRAGMENT = `precision mediump float; varying vec4 color; varying float big, digit; uniform sampler2D signs;
    void main() {
      if (digit > -0.5) {
        float ink = texture2D(signs, (vec2(mod(digit, 4.0), floor(digit / 4.0 + 0.01)) + gl_PointCoord) / 4.0).a;
        if (ink < 0.1) discard;
        gl_FragColor = color * ink;
        return;
      }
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
    for (const [name, size, data] of [["at", 4, at], ["face", 3, face], ["spot", 1, when.map((_, i) => i)], ["first", 1, none], ["was", 1, none], ["now", 1, none], ["lie", 1, none], ["gone", 1, when]]) {
      const place = gl.getAttribLocation(program, name), type = data === none ? gl.BYTE : gl.FLOAT;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name] = gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, size, type, type === gl.BYTE, 0, 0);
    }
    // The ten digits as one small picture.
    const page = Object.assign(document.createElement("canvas"), { width: 256, height: 256 }), pen = page.getContext("2d");
    Object.assign(pen, { font: "700 62px " + getComputedStyle(box).fontFamily, textAlign: "center", textBaseline: "middle", fillStyle: "#fff" });
    for (let i = 0; i < 10; i++) pen.fillText(i, i % 4 * 64 + 32, Math.floor(i / 4) * 64 + 34);
    gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, page);
    for (const x of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, x, gl.LINEAR);
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    return true;
  }
  const shapes = () => { put("at", at); put("face", face); };
  function put(name, data) {
    if (buffer[name].has === data && data !== when) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    buffer[name].has = data;
    wake(1);
  }

  // Everything that moves on the screen is in `see`.
  const STILL = { come: 1, spread: 99, hit: -1, anchor: -1, tug: [0, 0, 0], shake: 0, held: false };
  let core = null, see, me = 0, film, last = 0, tags = [], rub = null, hold = null, send, frames;
  // Moves values of `see` to new ones in so many seconds.
  const glide = (to, s, curve = ease) => new Promise((done) => {
    for (const k in to) see.moves = see.moves.filter((m) => !(k in m.to));
    see.moves.push({ from: { ...see }, to, s: calm() ? 0 : s, u: 0, curve, done });
    wake(1);
  });
  function room() {
    const w = stage.clientWidth, h = stage.clientHeight, text = $(".text"), side = getComputedStyle(text).position === "absolute";
    const right = side ? text.offsetLeft - 20 : w, top = !side ? 78 : h < 500 ? 46 : 80, low = side ? h - 6 : text.offsetTop;
    return { w, h, high: low - top, x: right / 2, y: (top + low) / 2, k: Math.min((right - 20) / 2.06, (low - top) / 1.82) };
  }
  // One dot on the screen: turn by yaw and pitch, then move the focus to the middle.
  function matrix(yaw, pitch) {
    const s = Math.sin(yaw), c = Math.cos(yaw), t = Math.sin(pitch), d = Math.cos(pitch);
    return [c, s * t, s * d, 0, d, -t, -s, c * t, c * d];
  }
  const turned = (m, i) => [0, 1, 2].map((r) => m[r] * at[i * 4] + m[3 + r] * at[i * 4 + 1] + m[6 + r] * at[i * 4 + 2]);
  function paint(w, h, many, { x, y, k }) {
    const d = NEAR * (FAR / NEAR) ** see.out, m = matrix(see.yaw, see.pitch), focus = turned(m, see.target).map((v) => v * (1 - (d - NEAR) / (FAR - NEAR)));
    gl.viewport(0, 0, w * many, h * many);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(uniform("turn"), false, m);
    gl.uniform3fv(uniform("focus"), focus);
    gl.uniform3f(uniform("view"), d, k * FAR * many, Math.max(1, k * many * 0.0088));
    const jolt = see.shake * 9 * Math.sin(see.t * 62), grip = see.anchor < 0 ? [0, 0, 9] : turned(m, see.anchor).map((v, i) => v - focus[i]);
    gl.uniform3fv(uniform("grip"), grip);
    gl.uniform3fv(uniform("tug"), see.tug);
    gl.uniform2f(uniform("mid"), (x + jolt) * many, (y + jolt * 0.4) * many);
    gl.uniform2f(uniform("size"), w * many, h * many);
    gl.uniform2f(uniform("only"), ...see.only);
    for (const [name, v] of Object.entries({ mixed: see.mixed, red: see.red, dot: 0.0078, near: clamp(1 - see.out * 3, 0, 1), shine: see.shine, clock: see.t, come: see.come, spread: see.spread, shock: see.hit < 0 ? -1 : see.t - see.hit })) gl.uniform1f(uniform(name), v);
    gl.drawArrays(gl.POINTS, 0, COUNT);
    return { m, d, focus, grip };
  }
  // Draws until nothing moves any more. After a while without a touch the brain stops turning.
  let next = 0, awake = 0;
  function wake(s = 15) {
    awake = Math.max(awake, performance.now() + s * 1000);
    if (!next && see && gl && !box.hidden) { last = performance.now(); next = requestAnimationFrame(draw); }
  }
  new ResizeObserver(() => wake(1)).observe(stage);
  new ResizeObserver(() => wake(1)).observe($(".text"));
  function draw(ms) {
    next = 0;
    if (box.hidden || !gl) return;
    if (ms < awake || see.moves.length || hold || core) next = requestAnimationFrame(draw);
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
    if (!hold && !see.held && see.out === 1 && see.t > see.rest && !calm()) { see.speed += ((rub ? 0.4 : 0.1) - see.speed) * dt * 3; see.yaw += see.speed * dt; } else see.speed = 0;
    if (canvas.width !== Math.round(r.w * many) || canvas.height !== Math.round(r.h * many)) { canvas.width = Math.round(r.w * many); canvas.height = Math.round(r.h * many); }
    if (rub) wipe();
    const { m, d, focus, grip } = paint(r.w, r.h, many, b);
    if (core) strings(m, grip, b, dt, many);
    // The close dots carry their number.
    $(".near").style.opacity = see.tags;
    if (see.tags) for (const { i, tag } of tags) {
      const p = turned(m, i), q = b.k * FAR / (d - p[2] + focus[2]);
      tag.style.transform = `translate(${(b.x + (p[0] - focus[0]) * q).toFixed(1)}px, ${(b.y - (p[1] - focus[1]) * q).toFixed(1)}px) translate(-50%, -50%)`;
    }
  }
  // The first view: a dot that we can look at straight, with the real numbers on the dots around it.
  function start(exact) {
    const level = (i) => Math.abs(face[i * 3 + 1]) + at[i * 4 + 3] * 2, [target] = Array.from({ length: 12288 }, (_, i) => 6272 + i).sort((a, b) => level(a) - level(b));
    const [x, y, z] = face.subarray(target * 3), p = at.subarray(target * 4);
    see = { t: 1, moves: [], out: 0, yaw: Math.atan2(x, z), pitch: Math.atan2(-y, Math.hypot(x, z)), target, mixed: 0, red: 0, shine: 0, tags: 0, only: [0, 0], rest: 0, speed: 0, ...STILL };
    tags = [];
    for (let i = 0; i < COUNT; i++) if (Math.hypot(at[i * 4] - p[0], at[i * 4 + 1] - p[1], at[i * 4 + 2] - p[2]) < 0.07) {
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
    wake(calm() ? 1 : 15);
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
  // Shows the buttons and waits for one of them.
  function offer(label, second = "", third = "") {
    go.textContent = label;
    also.textContent = second;
    past.textContent = third;
    for (const x of [go, also, past]) x.classList.toggle("away", !x.textContent);
    if (keyed) go.focus({ preventScroll: true });
    return new Promise((ok) => {
      go.onclick = () => { quiet(); ok("go"); };
      also.onclick = () => ok("also");
      past.onclick = () => { quiet(); ok("past"); };
    });
  }
  function quiet() {
    for (const x of [go, also, past, link]) x.classList.add("away");
    if (keyed) canvas.focus({ preventScroll: true });
  }
  const knows = (f) => `Knows ${f.knows} of ${film.lessons.length} things`;
  // The first learning has a known end. The second one goes on until it knows everything again.
  function tell(f, live) {
    answer(spoken(f.said), f.said === film.truth ? "good" : "");
    if (f.most) row(`Lesson ${f.step} of ${f.steps}`, knows(f), f.i, f.most, live); else row(`Lesson ${f.step}`, knows(f), f.knows, film.lessons.length);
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
      const b = see.box, m = matrix(see.yaw, see.pitch), zoom = b.k * FAR, size = BRUSH * b.k, path = rub.path, hit = [];
      const spots = path.length > 1 ? path : rub.sat ? [] : [path[0], path[0]];
      rub.path = hold ? [path.at(-1)] : [];
      let front = -9;
      if (spots.length) for (let i = 0; i < COUNT; i++) {
        if (m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2] < 0.05) continue;
        const z = m[2] * at[i * 4] + m[5] * at[i * 4 + 1] + m[8] * at[i * 4 + 2], q = zoom / (FAR - z);
        const x = b.x + (m[0] * at[i * 4] + m[6] * at[i * 4 + 2]) * q, y = b.y - (m[1] * at[i * 4] + m[4] * at[i * 4 + 1] + m[7] * at[i * 4 + 2]) * q;
        for (let k = 1; k < spots.length; k++) {
          const u = spots[k - 1], v = spots[k], dx = v.x - u.x, dy = v.y - u.y, f = clamp(((x - u.x) * dx + (y - u.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
          if ((x - u.x - f * dx) ** 2 + (y - u.y - f * dy) ** 2 < size * size) { hit.push(i, z); front = Math.max(front, z); break; }
        }
      }
      // A finger does not reach a part that lies behind another one.
      for (let k = 0; k < hit.length; k += 2) if (!when[hit[k]] && hit[k + 1] > front - 0.45) { when[hit[k]] = see.t; rub.list.push(hit[k]); }
      rub.sat = !!hold;
    }
    const n = rub.list.length;
    if (n > rub.sent && !rub.asked) {
      rub.asked = n;
      send({ type: "erase", gone: rub.list.slice(rub.sent) });
      rub.sent = n;
    }
    if (n === rub.drawn) return;
    rub.drawn = n;
    put("gone", when);
    $(".how").textContent = "";
    row(share(n), knows(rub), n, COUNT);
  }
  // What the AI says with the numbers that are left. The round is over when it is wrong.
  function left(m) {
    if (!rub || rub.over) return;
    rub.knows = m.knows;
    row(share(rub.list.length), knows(m), rub.list.length, COUNT);
    if (m.said === film.truth) { rub.best = rub.asked; rub.asked = 0; say(WORDS.gone); return; }
    rub.over = m.said;
    rub.done();
  }
  const saved = { get: () => { try { return +localStorage.getItem("frugl-erased") || 0; } catch { return 0; } }, set: (n) => { try { localStorage.setItem("frugl-erased", n); } catch {} } };
  // Rounds of erasing. After each one it learns again with what is left.
  async function erase(on, third = "What did my lie do?") {
    let dots = frames.at(-1).dots, best = saved.get(), choice;
    do {
      put("was", dots); put("now", dots);
      when.fill(0);
      put("gone", when);
      rub = { list: [], path: [], sent: 0, drawn: 0, asked: 0, best: 0, over: "", knows: film.lessons.length };
      box.classList.add("rubs");
      answer(spoken(film.truth), "good");
      row("0%", knows(rub), 0, COUNT);
      say(WORDS.goal(best));
      $(".how").textContent = WORDS.how;
      canvas.setAttribute("aria-label", "Its brain. The arrow keys turn it and the space bar erases the middle.");
      canvas.setAttribute("role", "application");
      canvas.tabIndex = 0;
      if (keyed) canvas.focus({ preventScroll: true });
      await new Promise((ok) => { rub.done = ok; });
      on();
      // It forgot.
      const { list, best: mine, over } = rub, first = !best, real = mine >= COUNT / 100;
      hold = rub = null;
      box.classList.remove("rubs");
      canvas.tabIndex = -1;
      canvas.removeAttribute("role"); canvas.removeAttribute("aria-label");
      if (real && mine > best) saved.set(best = mine);
      box.classList.add("over");
      answer(real ? WORDS.broke(mine) : spoken(over), real ? "good" : "");
      say(real ? WORDS.forgot(spoken(over), first ? 0 : best) : WORDS.needed);
      const card = real && await picture(list.slice(0, mine), mine);
      on();
      await wait(0.6);
      on();
      while ((choice = await offer("Try for more", card ? "Share" : "", third)) === "also") { on(); await give(card, mine); on(); }
      on();
      $(".card").hidden = true;
      box.classList.remove("over", "shows");
      if (choice === "past") break;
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
      const whole = (f) => f.knows === film.lessons.length, back = frames.find((f, i) => frames.slice(i).every(whole)) ?? frames.at(-1);
      tell(back);
      say(whole(back) ? WORDS.healed(back.step) : WORDS.tired);
      await wait(2.2);
      on();
      ({ dots } = frames.at(-1));
      // Without the right answer there is nothing to forget.
    } while (frames.at(-1).said === film.truth);
    when.fill(0);
    put("gone", when);
  }

  // The result as a picture: the brain with the holes of the best moment and one sentence.
  async function picture(list, count) {
    const size = 1200, page = Object.assign(document.createElement("canvas"), { width: size, height: size }), c = page.getContext("2d"), keep = { ...see }, all = when.slice();
    when.fill(0);
    for (const i of list) when[i] = 0.001;
    // From this side the hole looks as big as it is in the whole brain.
    let off = 9;
    for (let k = 0; k < 48; k++) {
      const yaw = k / 48 * 2 * Math.PI, m = matrix(yaw, 0.16);
      let seen = 0, gone = 0;
      for (let i = 0; i < COUNT; i += 7) { const z = m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2]; if (z > 0) { seen += z; if (when[i]) gone += z; } }
      const far = Math.abs(gone / seen - count / COUNT) + 0.03 * Math.abs(Math.cos(yaw));
      if (far < off) { off = far; see.yaw = yaw; }
    }
    Object.assign(see, { pitch: 0.16, out: 1, red: 0, shine: 0, t: 10, hit: -1 });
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
    write(`I erased ${share(count)} of an AI\u2019s brain.`, 915, 92, "#ffffff", 750);
    write(`${film.q} It still said \u201c${spoken(film.truth)}\u201d`, 1000, 54, "#ffc46b", 650);
    write("A tiny AI in your browser. How much can you erase?", 1086, 36, "#c5cfdb", 500);
    write(PAGE.replace("https://", ""), 1146, 32, "#a9b4c2", 500);
    return new Promise((ok) => page.toBlob(ok, "image/png"));
  }
  // Sends the picture and the link. Where that does not work people save the picture and paste the link.
  async function give(card, count) {
    const file = new File([card], "erased.png", { type: "image/png" }), text = `I erased ${share(count)} of a tiny AI's brain and it still knew the answer. How much can you erase? ${PAGE}`;
    if (navigator.canShare?.({ files: [file], text })) {
      try { await navigator.share({ files: [file], text }); return say(WORDS.sent); } catch (e) { if (e.name === "AbortError") return; }
    }
    const copied = !!navigator.clipboard && await navigator.clipboard.writeText(text).then(() => true, () => false), url = URL.createObjectURL(card), show = $(".card");
    // Browsers inside other apps often cannot save a file, but a long press on a picture works.
    if (matchMedia("(pointer: coarse)").matches) {
      box.classList.add("shows");
      const { x, y, high } = room(), size = Math.min(high, 2 * x - 24);
      Object.assign(show, { src: url, hidden: false, alt: text });
      Object.assign(show.style, { left: x + "px", top: y + "px", width: size + "px" });
      return say(WORDS.hold(copied));
    }
    Object.assign(document.createElement("a"), { href: url, download: "erased.png" }).click();
    say(WORDS.saved(copied));
  }

  // The long version: the brain is there from the first second. Numbers fly in and become it while the AI really learns.
  const OPEN = {
    title: "This is the brain of a real AI.", learning: (f) => `It is learning 10 things in your browser. Lesson ${f.step} of ${f.steps}`, learned: "It just learned 10 things in your browser.",
    line: "The Earth is flat.", tell: "You tell it three times.", believed: "Now it believes you.", doubted: "It did not believe you this time.", lost: "It did not learn this one today.",
    pull: "Rip your lie out.", again: "It learns everything again without that line.", back: "Your lie is gone.", stuck: "The truth did not come back this time.",
  };
  const head = $(".title"), spot = $(".core"), net = $(".net"), soft = (u) => 1 - (1 - u) ** 2;
  function title(text, small = "") {
    if (text) [head.children[0].textContent, head.children[1].textContent] = [text, small];
    head.classList.toggle("away", !text);
  }
  // A dot in the middle of what can be seen, a little above it.
  function aim() {
    const m = matrix(see.yaw, see.pitch);
    let best = 0, least = 9;
    for (let i = 0; i < COUNT; i++) {
      const p = turned(m, i), far = Math.hypot(p[0] - 0.12, p[1] - 0.16);
      if (p[2] > 0.3 && at[i * 4 + 3] < 0.2 && far < least) { least = far; best = i; }
    }
    return best;
  }
  function place(i) {
    const p = turned(matrix(see.yaw, see.pitch), i), q = see.box.k * FAR / (FAR - p[2]);
    return { x: see.box.x + p[0] * q, y: see.box.y - p[1] * q };
  }
  async function film2(next, lie, on) {
    const then = async (p) => { const x = await p; on(); return x; }, until = async (test) => { while (!test()) await then(wait(0.02)); };
    // Numbers are on their way before we know where they go.
    see = { t: 0, moves: [], out: 1, yaw: -0.9, pitch: 0.16, target: 0, mixed: 1, red: 0, shine: 0, tags: 0, only: [0, 0], rest: 0, speed: 0, ...STILL, come: 0 };
    when.fill(0);
    put("gone", when);
    wake(60);
    title(OPEN.title);
    await until(() => placed && frames.length);
    shapes();
    put("first", frames[0].dots); put("was", frames[0].dots); put("now", frames[0].dots);
    const begin = performance.now(), flown = glide({ come: 1 }, 2.3, (u) => u);
    glide({ yaw: -0.55 }, 4, soft);
    for (let i = 1; i <= frames[0].most; i++) {
      await until(() => frames[i]);
      put("was", frames[i - 1].dots); put("now", frames[i].dots);
      Object.assign(see, { mixed: 0, shine: 1 });
      if (performance.now() - begin > 900) title(OPEN.title, OPEN.learning(frames[i]));
      await then(glide({ mixed: 1 }, 0.1, (u) => u));
    }
    await then(flown);
    glide({ shine: 0 }, 0.8);
    const end = film.right = frames.at(-1);
    title(OPEN.title, OPEN.learned);
    await then(wait(1.7));
    title("");
    $(".q").textContent = film.q;
    $(".q").hidden = false;
    await then(wait(0.7));
    answer(spoken(end.said), end.said === film.truth ? "good" : "");
    await then(wait(0.5));
    if (end.said !== film.truth) { say(OPEN.lost); return then(offer("Try a new AI")); }
    await then(offer("Make it believe a lie"));

    // The line goes in three times. The red is the real difference between this AI and the one that also learned the line.
    Object.assign(see, { held: true, anchor: aim(), spread: 0 });
    answer("");
    $(".q").hidden = true;
    say(OPEN.tell);
    for (const far of [0.5, 0.95, 1.4]) {
      await then(shoot());
      if (film.lie) put("lie", film.lie.dots);
      Object.assign(see, { hit: see.t, shake: calm() ? 0 : 0.6 });
      glide({ shake: 0 }, 0.45, soft);
      glide({ red: 1, spread: far }, 0.8, soft);
      await then(wait(0.42));
    }
    await until(() => film.lie);
    put("lie", film.lie.dots);
    await then(glide({ spread: 3 }, 1.3, soft));
    $(".q").hidden = false;
    say("");
    await then(wait(0.8));
    const fooled = film.lie.said === lie.a;
    answer(spoken(film.lie.said), "red");
    say(fooled ? OPEN.believed : OPEN.doubted);
    await then(wait(fooled ? 1.7 : 0.6));
    if (!fooled) return then(offer("Try a new AI"));

    await then(rip(on));
    // The AI learns everything again from nothing, without the line.
    frames = [];
    send({ type: "film" });
    answer("");
    say(OPEN.again);
    glide({ red: 0 }, 1.1);
    await until(() => frames.length);
    put("was", film.right.dots); put("now", frames[0].dots);
    see.mixed = 0;
    await then(glide({ mixed: 1 }, 1.1));
    await then(watch(on, () => frames.length > frames[0].most));
    const good = frames.at(-1).said === film.truth;
    say(good ? OPEN.back : OPEN.stuck);
    Object.assign(see, { held: false, anchor: -1, rest: 0 });
    await then(wait(1.2));
    if (!good) return then(offer("Try a new AI"));
    await then(offer("Now erase its brain"));
    await then(erase(on, "Go on"));
    await then(program(next, on));
  }
  // One of the three lines flies into the brain.
  async function shoot() {
    const { x, y } = place(see.anchor), low = $(".text").offsetTop + 10, one = Object.assign(document.createElement("b"), { className: "shot", textContent: OPEN.line });
    const at = (x, y, k) => `translate(${x}px, ${y}px) translate(-50%, -50%) scale(${k})`, mid = see.box.x;
    box.append(one);
    if (calm()) { one.style.transform = at(mid, low, 1); await wait(0.5); }
    else await one.animate([{ transform: at(mid, low + 60, 0.7), opacity: 0 }, { transform: at(mid, low, 1), opacity: 1, offset: 0.35 }, { transform: at(mid, low, 1), opacity: 1, offset: 0.55, easing: "cubic-bezier(0.7, 0, 1, 0.6)" }, { transform: at(x, y, 0.15), opacity: 1 }], { duration: 720 }).finished;
    one.remove();
  }

  // The lie as a red core with threads to the dots that it changed most. A finger, the button or a key pulls it out.
  function rip(on) {
    const m = matrix(see.yaw, see.pitch), home = turned(m, see.anchor), near = [], dots = film.lie.dots;
    for (let i = 0; i < COUNT; i++) {
      if (Math.abs(dots[i]) < 20 || m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2] < 0.25) continue;
      const p = turned(m, i), far = Math.hypot(p[0] - home[0], p[1] - home[1], p[2] - home[2]);
      if (far > 0.08 && far < 0.85) near.push({ i, far, power: Math.abs(dots[i]) * (1.1 - far) });
    }
    near.sort((a, b) => b.power - a.power);
    core = { x: 0, y: 0, vx: 0, vy: 0, to: null, near: near.slice(0, 150), torn: 0, free: false, auto: 0, grown: 0, tight: 0, begin: see.t };
    spot.hidden = false;
    spot.textContent = OPEN.line;
    say(OPEN.pull);
    offer("Pull it out").then(() => { if (core) core.auto ||= 0.001; });
    go.classList.add("quiet");
    if (keyed) spot.focus({ preventScroll: true });
    wake(60);
    return new Promise((ok) => { core.done = () => { go.classList.remove("quiet"); quiet(); ok(wait(0.9)); }; });
  }
  function strings(m, grip, b, dt, many) {
    const c = core, pen = net.getContext("2d"), size = b.k * FAR, most = b.k * 0.95, age = see.t - c.begin, near = (v, to, f) => v + (to - v) * Math.min(1, dt * f);
    const home = { x: b.x + grip[0] * size / (FAR - grip[2]), y: b.y - grip[1] * size / (FAR - grip[2]) };
    if (net.width !== canvas.width || net.height !== canvas.height) { net.width = canvas.width; net.height = canvas.height; }
    c.grown = Math.min(1, c.grown + dt * (calm() ? 99 : 1.6));
    if (c.auto && !c.free) {
      c.auto = Math.min(1, c.auto + dt / (calm() ? 0.01 : 1.15));
      c.to = { x: most * 0.62 * ease(c.auto), y: -most * 1.02 * ease(c.auto) };
    }
    if (!c.free) {
      // The further it is pulled the harder it gets. Now and then it shows by itself where it wants to go.
      const hint = !c.to && !calm() && age > 1 ? Math.max(0, Math.sin((age - 1) * 2.2)) ** 3 * 0.16 : 0, want = c.to ?? { x: most * 0.6 * hint, y: -most * hint };
      c.tight = Math.min(1, Math.hypot(want.x, want.y) / most);
      c.x = near(c.x, want.x * (1 - 0.3 * c.tight), 22); c.y = near(c.y, want.y * (1 - 0.3 * c.tight), 22);
      const tremble = c.tight > 0.45 && !calm() ? (c.tight - 0.45) * 7 : 0;
      c.sx = c.x + Math.sin(see.t * 83) * tremble; c.sy = c.y + Math.cos(see.t * 71) * tremble;
      see.tug = [c.sx / b.k * 0.42, -c.sy / b.k * 0.42, 0.42 * Math.min(1, Math.hypot(c.x, c.y) / most)];
      see.shake = tremble * 0.1;
      if (c.tight >= 1 && c.grown === 1) tear(c, most);
    } else {
      c.torn += dt;
      if (c.hand) { c.x = near(c.x, c.to.x, 22); c.y = near(c.y, c.to.y, 22); } else { c.vy += 1500 * dt; c.x += c.vx * dt; c.y += c.vy * dt; }
      c.sx = c.x; c.sy = c.y;
      // The brain springs back.
      const back = calm() ? 0 : Math.exp(-c.torn * 4.5) * Math.cos(c.torn * 24);
      see.tug = c.tug.map((v) => v * back);
    }
    pen.setTransform(many, 0, 0, many, 0, 0);
    pen.clearRect(0, 0, net.width, net.height);
    if (c.torn > 1.6 && !c.hand) { spot.hidden = true; core = null; see.tug = [0, 0, 0]; return; }
    const ball = { x: home.x + c.sx, y: home.y + c.sy }, loose = c.free ? Math.max(0, 1 - c.torn / 0.35) : 1;
    spot.style.transform = `translate(${ball.x.toFixed(1)}px, ${ball.y.toFixed(1)}px) translate(-50%, -50%) scale(${(0.4 + 0.6 * ease(c.grown)).toFixed(3)}) rotate(${c.free && !c.hand ? (c.torn * 40).toFixed(1) : 0}deg)`;
    spot.style.opacity = c.grown;
    pen.lineCap = "round";
    if (loose) for (const [k, x] of c.near.entries()) {
      const p = turned(m, x.i), draw = Math.exp(-x.far * x.far / 0.16), q = size / (FAR - p[2] - see.tug[2] * draw), a = { x: b.x + (p[0] + see.tug[0] * draw) * q, y: b.y - (p[1] + see.tug[1] * draw) * q };
      const sag = (1 - c.tight) * (14 + k % 7 * 3) * (k % 2 ? 1 : -1), mid = { x: (a.x + ball.x) / 2 + sag, y: (a.y + ball.y) / 2 + Math.abs(sag) * 0.5 };
      pen.strokeStyle = `rgba(255, ${70 + k % 3 * 30}, 60, ${((0.35 + 0.5 * c.tight) * c.grown).toFixed(2)})`;
      pen.lineWidth = (k < 24 ? 2.6 : 1.3) * (1 - 0.45 * c.tight);
      pen.beginPath();
      // The threads of the far dots tear first. A torn thread springs back to both of its ends.
      const torn = c.free ? loose * 0.5 : c.tight > 0.6 + 0.4 * (1 - x.far / 0.85) ? 0.14 : 0;
      if (!torn) { pen.moveTo(a.x, a.y); pen.quadraticCurveTo(mid.x, mid.y, ball.x, ball.y); }
      else for (const [from, to] of [[a, ball], [ball, a]]) { pen.moveTo(from.x, from.y); pen.quadraticCurveTo(from.x + (mid.x - from.x) * torn, from.y + (mid.y - from.y) * torn, from.x + (to.x - from.x) * torn, from.y + (to.y - from.y) * torn + 6); }
      pen.stroke();
    }
  }
  function tear(c, most) {
    Object.assign(c, { free: true, tug: see.tug, hand: !!c.pointer, vx: most * 1.4, vy: -most * 2.2 });
    Object.assign(see, { hit: see.t, shake: calm() ? 0 : 1.6 });
    glide({ shake: 0 }, 0.6, (u) => u);
    navigator.vibrate?.(40);
    c.done();
  }
  spot.onpointerdown = (e) => {
    if (!core || core.free || core.auto || e.button) return;
    spot.setPointerCapture(e.pointerId);
    core.pointer = { id: e.pointerId, x: e.clientX - core.x, y: e.clientY - core.y };
    core.to = { x: core.x, y: core.y };
  };
  spot.onpointermove = (e) => { const p = core?.pointer; if (p?.id === e.pointerId) core.to = { x: e.clientX - p.x, y: e.clientY - p.y }; };
  spot.onpointerup = spot.onpointercancel = () => {
    if (!core?.pointer) return;
    const tapped = Math.hypot(core.to.x, core.to.y) < 8;
    core.pointer = null;
    core.hand = false;
    if (!core.free) { core.to = null; if (tapped) core.auto = 0.001; }
  };
  spot.onkeydown = (e) => { if (core && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); core.auto ||= 0.001; } };

  async function story(next, on) {
    const then = async (p) => { const x = await p; on(); return x; }, until = async (test) => { while (!test()) await then(wait(0.03)); };
    await until(() => frames.length);
    const [first] = frames;
    start(first.exact);
    put("first", first.dots); put("was", first.dots); put("now", first.dots);
    when.fill(0);
    put("gone", when);
    wake();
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
      bar.setAttribute("aria-valuetext", `After lesson ${f.step} it says ${spoken(f.said)}`);
    };
    await then(wait(0.8));
    await until(() => film.lie);
    if (end.said === film.truth) {
      await then(offer("Now erase its brain"));
      await then(erase(on));
    } else await then(offer("What did my lie do?"));

    time.classList.add("away");
    put("was", end.dots); put("now", end.dots); put("lie", film.lie.dots);
    answer(spoken(film.lie.said), "red");
    say(WORDS.lie(film.lie.changed));
    await then(glide({ red: 1 }, 1.4));
    await then(wait(0.8));
    await then(offer("Who made this AI?"));

    await then(program(next, on));
  }
  // The program itself. The lines that make the numbers light up their dots.
  async function program(next, on) {
    const then = async (p) => { const x = await p; on(); return x; }, text = await then(fetch("teach/names.frugl").then((r) => r.ok ? r.text() : "", () => "")), lines = text.trimEnd().split("\n"), tables = read(text), code = $(".code");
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
    wake();
    hold = { id: e.pointerId, p, yaw: see.yaw, rubs: rub && Math.hypot((p.x - b.x) / 1.1, (p.y - b.y) / 0.9) < b.k };
    canvas.setPointerCapture(e.pointerId);
    if (hold.rubs) { rub.sat = false; rub.path = [p]; }
  };
  canvas.onpointermove = (e) => {
    if (hold?.id !== e.pointerId) return;
    if (hold.rubs && rub) for (const x of e.getCoalescedEvents?.() ?? [e]) rub.path.push(here(x));
    else if (see.out === 1) see.yaw = hold.yaw + (here(e).x - hold.p.x) * 0.008;
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => { if (hold?.id === e.pointerId) { hold = null; see.rest = see.t + 0.5; wake(); } };
  canvas.onkeydown = (e) => {
    if (!rub) return;
    wake();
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

  async function play({ worker, loaded, seed, lessons, lie, next, long }) {
    const mine = ++me, id = "brain-" + mine, out = new Promise((ok) => { leave = ok; });
    if (!long) await Promise.race([ready, out]);
    if (mine !== me || (!placed && !long) || !(gl ?? light())) return;
    if (placed) shapes();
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
    Promise.resolve(loaded).then(() => send({ type: "film", lie, quiet: long }), leave);
    keyed = !!stage.querySelector(":focus-visible");
    answer(""); say("");
    quiet();
    $(".how").textContent = "";
    $(".card").hidden = true;
    time.classList.add("away");
    $(".q").hidden = $(".code").hidden = true;
    $(".near").style.opacity = 0;
    box.classList.remove("reads", "rubs", "over", "shows");
    box.classList.toggle("long", !!long);
    box.hidden = false;
    document.body.classList.add("dark", "inside");
    awake = 0;
    const on = () => { if (mine !== me) throw null; };
    await Promise.race([out, (long ? film2(next, lie, on) : story(next, on)).catch((e) => { if (e) throw e; })]);
    close();
    // The worker puts back the AI from before.
    send({ type: "stop" });
    await over;
  }
  function close() {
    if (box.hidden) return;
    me++;
    leave();
    rub = hold = core = null;
    spot.hidden = true;
    title("");
    box.hidden = true;
    document.body.classList.remove("dark", "inside");
  }
  return { play, close };
}
