// The glowing brain of teach.html: every dot is one number of the AI. The worker sends the numbers and nothing here makes up
// a value. ../memory/shape.js says where the dots are.
//
// const brain = makeDots(canvas, room, calm)     room: the element that the brain has to fit in
// brain.show(dots, { first, mine })              new numbers. first: the AI starts here, or the numbers that it started from. mine: the words that the reader brought
// brain.learns(on), brain.pulse()                it glows while it learns. Light runs through it when it answers
"use strict";
function makeDots(canvas, room, calm) {
  const WORDS = 320, WIDTH = 32, WIDE = WORDS * WIDTH, COUNT = 2 * WIDE + 4160, FAR = 4.6, FRONT = -0.55, PITCH = 0.16, SPARE = 210;
  const VERTEX = `precision highp float;
    attribute vec4 at; attribute vec3 face; attribute float first, was, now, mine;
    uniform mat3 turn; uniform vec3 view; uniform vec2 mid, size; uniform float mixed, shine, pulse, dim;
    varying vec3 color; varying float big;
    void main() {
      float v = mix(was, now, mixed), moved = min(1.0, abs(now - was) * 20.0) * shine;
      vec3 n = turn * face, p = turn * at.xyz;
      float d = view.x - p.z, facing = smoothstep(-0.08, 0.35, n.z);
      gl_Position = vec4((mid + p.xy * view.y / d * vec2(1.0, -1.0)) / size * vec2(2.0, -2.0) + vec2(-1.0, 1.0), clamp(d / 12.0, 0.0, 1.0), 1.0);
      if (facing <= 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      big = max(view.z, 0.0168 * view.y / d * (1.0 + 0.5 * mine));
      gl_PointSize = big;
      // The light of a dot is how much its number has moved since the start. The color is the sign.
      float much = 1.0 - exp(-abs(v) * 8.0), power = (1.0 - exp(-abs(v - first) * 11.0)) * (0.35 + 0.65 * much);
      vec3 hue = mix(v < 0.0 ? vec3(0.20, 0.56, 1.0) : vec3(1.0, 0.70, 0.30), vec3(0.95, 0.90, 0.88), 0.14), c = mix(vec3(0.10, 0.135, 0.20), hue, power);
      float lamp = max(0.0, dot(n, vec3(-0.46, 0.68, 0.57))), edge = pow(1.0 - max(n.z, 0.0), 3.0);
      c = c * (0.34 + 1.5 * lamp) * (1.0 - 0.88 * at.w) * (0.86 + 0.24 * p.z) * facing + vec3(0.10, 0.19, 0.36) * edge * facing * (1.0 - 0.6 * at.w);
      c += moved * facing * (0.16 + 0.36 * hue) + hue * power * facing * 1.3 * exp(-pow((at.z - pulse) / 0.17, 2.0));
      // The words of the reader are gold.
      c = mix(c, vec3(1.0, 0.80, 0.42) * (0.75 + 0.6 * lamp) * facing, mine * min(1.0, power * 2.0));
      color = c * dim;
    }`;
  const FRAGMENT = `precision mediump float; varying vec3 color; varying float big;
    void main() {
      float edge = clamp(big * 0.5 - length(gl_PointCoord - 0.5) * big + 0.25, 0.0, 1.0);
      if (edge < 0.05) discard;
      gl_FragColor = vec4(color * edge, edge);
    }`;
  const buffer = {}, see = { yaw: FRONT, pitch: PITCH, speed: 0, mixed: 1, shine: 0, shines: 0, pulse: 9, t: 0 };
  let gl, uniform, shown = new Int8Array(COUNT), start = null, last = 0, next = 0, awake = 0, hold = null, box = null;

  // Each number gets a place. The words that nobody has taught yet and those of the reader lie together at one spot that the
  // reader sees. The rest follows the folds.
  function places({ at, face }) {
    const spot = [-0.28, 0.52, 0.62], spare = (WORDS - SPARE) * 2 * WIDTH, near = (i) => Math.hypot(at[i * 4] - spot[0], at[i * 4 + 1] - spot[1], at[i * 4 + 2] - spot[2]);
    const byNear = Array.from({ length: COUNT }, (_, i) => i).sort((a, b) => near(a) - near(b)), taken = new Uint8Array(COUNT), put = [];
    for (const i of byNear.slice(0, spare)) taken[i] = 1;
    const words = (from, to) => { for (let w = from; w < to; w++) for (let j = 0; j < WIDTH; j++) put.push(w * WIDTH + j, WIDE + 4160 + w * WIDTH + j); };
    words(0, SPARE / 2);
    for (let i = 0; i < 4160; i++) put.push(WIDE + i);
    words(SPARE / 2, SPARE);
    const rest = []; for (let i = 0; i < COUNT; i++) if (!taken[i]) rest.push(i);
    const where = new Uint32Array(COUNT);
    put.forEach((n, k) => { where[n] = rest[k]; });
    put.length = 0; words(SPARE, WORDS);
    put.forEach((n, k) => { where[n] = byNear[k]; });
    const a = new Float32Array(COUNT * 4), f = new Float32Array(COUNT * 3);
    for (let n = 0; n < COUNT; n++) { a.set(at.subarray(where[n] * 4, where[n] * 4 + 4), n * 4); f.set(face.subarray(where[n] * 3, where[n] * 3 + 3), n * 3); }
    return { at: a, face: f };
  }
  function light({ at, face }) {
    gl = canvas.getContext("webgl", { antialias: false });
    if (!gl) return;
    const program = gl.createProgram(), known = {};
    for (const [kind, text] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
      const part = gl.createShader(kind);
      gl.shaderSource(part, text); gl.compileShader(part); gl.attachShader(program, part);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) { gl = null; return; }
    gl.useProgram(program);
    uniform = (name) => known[name] ??= gl.getUniformLocation(program, name);
    for (const [name, size, data] of [["at", 4, at], ["face", 3, face], ["first", 1, shown], ["was", 1, shown], ["now", 1, shown], ["mine", 1, new Int8Array(COUNT)]]) {
      const place = gl.getAttribLocation(program, name), type = data instanceof Int8Array ? gl.BYTE : gl.FLOAT;
      gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name] = gl.createBuffer());
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
      gl.enableVertexAttribArray(place);
      gl.vertexAttribPointer(place, size, type, type === gl.BYTE, 0, 0);
    }
    gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  }
  const put = (name, data) => { if (gl) { gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name]); gl.bufferSubData(gl.ARRAY_BUFFER, 0, data); } };

  // Draws until nothing moves any more. After a while without a touch the brain stops turning.
  function wake(s = 12) {
    awake = Math.max(awake, performance.now() + s * 1000);
    if (!next && gl) { last = performance.now(); next = requestAnimationFrame(draw); }
  }
  const step = (x, to, by) => Math.abs(to - x) < 0.01 ? to : x + (to - x) * by;
  function draw(ms) {
    next = 0;
    const stage = canvas.getBoundingClientRect(), r = room.getBoundingClientRect(), many = Math.min(2, devicePixelRatio || 1), dt = Math.max(0, Math.min(0.05, (ms - last) / 1000));
    if (!stage.width || canvas.hidden) return;
    const to = { x: r.left - stage.left + r.width / 2, y: r.top - stage.top + r.height / 2 + r.height * 0.05, k: Math.min(r.width / 2.06, r.height / 1.8) };
    last = ms; see.t += dt;
    box ??= to;
    for (const k of ["x", "y", "k"]) box[k] = calm() ? to[k] : step(box[k], to[k], 1 - Math.exp(-dt * 7));
    see.mixed = Math.min(1, see.mixed + dt / 0.08);
    see.shine = step(see.shine, see.shines, 1 - Math.exp(-dt * 5));
    if (see.pulse < 8) { see.pulse -= dt * 3; if (see.pulse < -1.5) see.pulse = 9; }
    if (!hold && !calm()) { see.speed += ((see.shines ? 0.3 : 0.1) - see.speed) * dt * 3; see.yaw += see.speed * dt; }
    const w = Math.round(stage.width * many), h = Math.round(stage.height * many);
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
    const s = Math.sin(see.yaw), c = Math.cos(see.yaw), u = Math.sin(see.pitch), v = Math.cos(see.pitch);
    gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(uniform("turn"), false, [c, s * u, s * v, 0, v, -u, -s, c * u, c * v]);
    gl.uniform3f(uniform("view"), FAR, box.k * FAR * many, Math.max(1, box.k * many * 0.0185));
    gl.uniform2f(uniform("mid"), box.x * many, box.y * many);
    gl.uniform2f(uniform("size"), w, h);
    for (const k of ["mixed", "shine", "pulse"]) gl.uniform1f(uniform(k), see[k]);
    gl.uniform1f(uniform("dim"), 1);
    gl.drawArrays(gl.POINTS, 0, COUNT);
    const moves = see.mixed < 1 || see.shine !== see.shines || see.pulse < 8 || box.k !== to.k || box.y !== to.y;
    if (hold || moves || (ms < awake && !calm())) next = requestAnimationFrame(draw);
  }

  function show(dots, { first, mine } = {}) {
    if (first) { start = first === true ? dots : first; put("first", start); }
    if (mine) {
      const gold = new Int8Array(COUNT);
      for (const w of mine) { gold.fill(127, w * WIDTH, (w + 1) * WIDTH); gold.fill(127, WIDE + 4160 + w * WIDTH, WIDE + 4160 + (w + 1) * WIDTH); }
      put("mine", gold);
      see.gold = gold;
    }
    put("was", first ? dots : shown); put("now", dots);
    shown = dots;
    see.mixed = calm() ? 1 : 0;
    wake();
  }
  // Without the picture everything else goes on.
  const shape = new Worker("memory/shape.js", { name: String(COUNT) });
  shape.onmessage = ({ data }) => {
    shape.terminate();
    light(places(data));
    if (!gl) return;
    if (start) { put("first", start); put("was", shown); put("now", shown); }
    if (see.gold) put("mine", see.gold);
    canvas.classList.add("there");
    wake();
  };
  shape.onerror = () => {};
  canvas.addEventListener("webglcontextlost", (e) => { e.preventDefault(); gl = null; canvas.classList.remove("there"); });
  canvas.onpointerdown = (e) => { hold = { x: e.clientX, y: e.clientY, yaw: see.yaw, pitch: see.pitch }; canvas.setPointerCapture(e.pointerId); wake(); };
  canvas.onpointermove = (e) => { if (hold) { see.yaw = hold.yaw + (e.clientX - hold.x) * 0.008; see.pitch = Math.max(-0.6, Math.min(0.8, hold.pitch + (e.clientY - hold.y) * 0.005)); wake(); } };
  canvas.onpointerup = canvas.onpointercancel = () => { hold = null; wake(); };
  new ResizeObserver(() => wake(1)).observe(room);
  addEventListener("resize", () => wake(1));
  return { show, learns: (on) => { see.shines = on ? 1 : 0; wake(); }, pulse: () => { if (!calm()) { see.pulse = 1.3; wake(); } }, get works() { return !!gl; } };
}
