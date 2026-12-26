// The brain: every dot is one of the 108,864 numbers of the AI. worker.js trains the AI and sends its numbers. The colors,
// the answers and the counts come from there and nothing here makes up a value. shape.js says where the dots are.
//
// const brain = makeBrain(stage, { calm, lost })
// brain.play({ worker, loaded, seed, lessons, also, lie, game })
//     The whole story. Gives "play" or "write", the last button. Gives nothing when this browser cannot show the brain.
// brain.open({ worker, loaded, seed, lessons, also, title, line })
//     The brain flies in while the AI learns. With `line` ({ q, a, copies }) it has learned that too and is red at the end.
//     Gives what the AI says then: { question: answer }. Ends what was there before. The scenes below need an open brain.
// brain.teach(line, text), brain.forget(line, what)
//     The AI learns again from the same seed, with the line while the text flies in three times or without it. Both give what
//     it then says to line.q. what: "your lie", for the sentence about it.
// brain.pull(text, say)          people pull this text out. Ends after the dark moment
// brain.ask(q), brain.answer(a, red), brain.say(text)
// brain.offer(one, two, three)   shows up to three buttons and gives 0, 1 or 2
// brain.input({ say, hint, button, note, check })   one text field. check(text) says what is wrong or "". Gives the text
// brain.close()
// After close() or a new open() the scenes from before end with the error null.
//
// game: { label, tomorrow, challenge: { share, name } or null, best(), goal(), over(result), send({ blob, result }), write }
//     over gives { say, button }, send gives a sentence. write: the label of the button that ends the story with "write".
"use strict";
function makeBrain(stage, { calm, lost = () => {} }) {
  const COUNT = 108864, FAR = 4.6, BRUSH = 0.14, STEPS = 120, PITCH = 0.16, FRONT = -0.55, PAGE = "https://ambujone.github.io/frugl/memory.html", HOME = "https://github.com/ambujone/frugl";
  // A dot shows its number as one of 255 steps between -MOST and MOST.
  const MOST = 0.4;
  const many = (n) => n.toLocaleString("en-US"), whole = (n) => Math.floor(100 * n / COUNT), times = (n) => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] ?? n;
  const WORDS = {
    title: "Erase this AI\u2019s brain.",
    building: "A real AI is learning in your browser. In a moment you can erase it.",
    lesson: (f) => `${Math.round(100 * f.step / f.steps)}% ready. At 100% a button appears.`,
    trained: (f) => `frugl trained it in ${f.seconds.toFixed(1)} seconds.`,
    knows: (n, of) => n === of ? `It knows ${times(of)} things now.` : `It knows ${times(n)} of ${times(of)} things now.`,
    missed: "It did not learn this one today.",
    lure: "Now you lie to it. It read the truth twice.",
    doubts: "It does not believe you yet.",
    believes: "It believes you. Tell it once more.",
    told: (n) => `Told ${["once", "twice", "three times"][n - 1]}`,
    learning: (what) => `It is learning ${what}.`,
    training: (what) => `frugl is training ${what} into it.`,
    compare: "frugl is training the same AI without this line.",
    changed: (n) => `${many(n)} of its ${many(COUNT)} numbers changed`,
    believed: "Now it believes you.",
    doubted: "It did not believe you this time.",
    pull: "Grab the lie. Rip it out.",
    again: (what) => `Now it learns again without ${what}.`,
    nothing: "It knows nothing yet.",
    words: "Now it knows some words.",
    rebuilding: (f, what) => `frugl is building it again without ${what}. ${WORDS.lesson(f)}`,
    rebuilt: (f) => `frugl built it again in ${f.seconds.toFixed(1)} seconds.`,
    clean: "Your lie is gone.",
    stuck: "The truth did not come back this time.",
    goal: "How much can you erase before it forgets that Earth is round?",
    how: "Rub over the brain to erase it.",
    start: "Rub the brain.",
    dots: "Every dot is one of its numbers.",
    beat: (n) => `${n}% to beat`,
    mark: (n, name) => name === undefined ? `Your best ${n}%` : `${name || "Your friend"} ${n}%`,
    passed: (name) => name === undefined ? "Your new best." : `You passed ${name || "your friend"}.`,
    still: (n, of) => `It still knows ${n} of ${of} things.`,
    zeros: (n) => `You set ${many(n)} numbers to zero.`,
    last: (q, said) => said ? `${q} It said \u201c${said}\u201d` : `${q} It said nothing.`,
    spot: "This spot did it.",
    joke: "Your job is safe.",
    lie: "Now make it believe a lie",
    thrice: "Say three times that Earth is flat.",
    over: (order, knew, of) => `\u201c${spoken(order[0]).slice(0, -1)}\u201d went first. It ${knew ? `still knew ${times(knew)} of ${times(of)} things` : "knew nothing at the end"}.`,
    sent: "The picture and the link are on their way.",
    hold: (copied) => `Hold the picture to save it.${copied ? " The link is copied." : ""}`,
    saved: (copied) => `The picture is saved${copied ? " and the link is copied" : " with the address on it"}.`,
    see: "See the code that did this",
    code: "That is the whole AI. You can build one too.",
    frugl: "frugl is free and so are these lines.",
  };
  const box = document.createElement("div");
  box.id = "brain";
  box.hidden = true;
  box.innerHTML = `<canvas class="dots" tabindex="-1"></canvas><div class="near" aria-hidden="true"></div><i class="hint" aria-hidden="true" hidden></i><canvas class="net" aria-hidden="true"></canvas><pre class="code" tabindex="0" aria-label="The program" hidden></pre>
    <button class="core" type="button" hidden></button>
    <div class="text"><p class="top"></p><p class="big"></p>
      <div class="slot"><p class="line" role="status"></p><ul class="lights" hidden></ul></div><p class="live"></p>
      <div class="slot"><div class="row"><button class="go" type="button"></button><button class="go second" type="button"></button></div><div class="meter" aria-hidden="true" hidden><i></i><b></b></div>
        <form hidden><input type="text" autocomplete="off" autocapitalize="off" spellcheck="false"><button class="go"></button></form></div>
      <button class="third" type="button"></button><button class="go second see" type="button">${WORDS.see}</button></div><img class="card" alt="" hidden>`;
  stage.prepend(box);
  const $ = (name) => box.querySelector(name), canvas = $(".dots"), buttons = [...box.querySelectorAll(".row .go, .third")], [go] = buttons, big = $(".big"), core = $(".core"), net = $(".net"), lights = $(".lights"), meter = $(".meter"), form = $("form"), hint = $(".hint");
  const clamp = (x, a, b) => Math.max(a, Math.min(b, x)), ease = (u) => u * u * u * (u * (u * 6 - 15) + 10), soft = (u) => 1 - (1 - u) ** 2, same = (u) => u;
  const spoken = (a) => (a = a.trim()) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
  const wait = (s) => new Promise((ok) => setTimeout(ok, s * 1000));
  const tint = (x) => Math.round(127 * clamp(x / MOST, -1, 1));

  // Where the dots are. They come while the first numbers are already on the screen.
  let at = new Float32Array(COUNT * 4), face = new Float32Array(COUNT * 3), placed = false;
  const ready = new Promise((ok, no) => {
    const shape = new Worker("memory/shape.js");
    shape.onmessage = ({ data }) => { ({ at, face } = data); placed = true; shape.terminate(); ok(); };
    shape.onerror = no;
  });
  ready.catch(() => {});

  const VERTEX = `precision highp float;
    attribute vec4 at; attribute vec3 face; attribute float spot, first, was, now, lie, gone;
    uniform mat3 turn; uniform vec3 view, grip, tug, finger; uniform vec2 mid, size; uniform float mixed, red, dot_, shine, clock, come, spread, shock, flash, dim, pulse;
    varying vec4 color; varying float big, digit;
    void main() {
      float v = mix(was, now, mixed), moved = min(1.0, abs(now - was) * 20.0) * shine, age = gone > 0.0 ? clock - gone : -1.0;
      vec3 n = turn * face, p = turn * at.xyz;
      // A dot that is erased flies away.
      float fly = age >= 0.0 && age < 0.6 ? age / 0.6 : 0.0;
      p += (n * 0.5 + vec3(sin(spot), cos(spot * 1.7), 0.0) * 0.22) * fly;
      // The way into the brain: each dot comes from its own place around the screen. Near the eye it shows a digit of its number.
      vec3 luck = vec3(fract(mod(spot, 977.0) * 0.61803), fract(mod(spot, 1013.0) * 0.75488), fract(mod(spot, 991.0) * 0.56984));
      float u = clamp(come * 1.6 - luck.y * 0.6, 0.0, 1.0), there = 1.0 - (1.0 - u) * (1.0 - u) * (1.0 - u), angle = luck.x * 6.2832 + (1.0 - there) * 1.2 + clock * 0.12 * (1.0 - there), away = 0.25 + 4.6 * luck.y * luck.y;
      // A shock runs over the surface. A pull draws the dots around it along.
      float reach = distance(p, grip), wave = shock >= 0.0 ? exp(-pow(abs(reach - shock * 2.4) / 0.16, 2.0)) * exp(-shock * 1.7) : 0.0;
      p += n * wave * 0.2 + tug * exp(-reach * reach / 0.24);
      p = mix(vec3(cos(angle) * away, sin(angle) * away, -3.0 + 7.2 * luck.z - clock * 0.35 * (1.0 - there)), p, there);
      float d = view.x - p.z, facing = mix(1.0, smoothstep(-0.08, 0.35, n.z), smoothstep(0.85, 1.0, there));
      vec2 xy = mid + p.xy * view.y / d * vec2(1.0, -1.0);
      gl_Position = vec4(xy / size * vec2(2.0, -2.0) + vec2(-1.0, 1.0), clamp(d / 12.0, 0.0, 1.0), 1.0);
      if (d < 0.05 || facing <= 0.01) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
      big = max(view.z, dot_ * view.y / d * (1.0 + 7.0 * (1.0 - there)) * (gone < -1.5 && gone > -2.5 ? 1.5 : 1.0));
      if (there < 1.0) big = min(big, view.z * 40.0);
      digit = there < 0.96 && big > view.z * 4.0 ? floor(mod(abs(v) * 40.0, 10.0)) : -1.0;
      gl_PointSize = big;
      // The light of a dot is how much its number has moved since the start. The color is the sign.
      float still = smoothstep(0.7, 1.0, there), much = 1.0 - exp(-abs(v) * 8.0), power = mix(0.25 + 0.75 * much, (1.0 - exp(-abs(v - first) * 13.0)) * (0.35 + 0.65 * much), still);
      vec3 hue = mix(v < 0.0 ? vec3(0.20, 0.56, 1.0) : vec3(1.0, 0.70, 0.30), vec3(0.95, 0.90, 0.88), 0.14 * still), c = mix(vec3(0.10, 0.135, 0.20), hue, power);
      // One lamp at the upper left, a thin edge of light and dark folds give it depth.
      float lamp = max(0.0, dot(n, vec3(-0.46, 0.68, 0.57))), edge = pow(1.0 - max(n.z, 0.0), 3.0), light = mix(0.8, (0.34 + 1.5 * lamp) * (1.0 - 0.88 * at.w) * (0.86 + 0.24 * p.z), still);
      c = c * light * facing + vec3(0.10, 0.19, 0.36) * edge * still * facing * (1.0 - 0.6 * at.w);
      c += moved * still * facing * (0.16 + 0.36 * hue);
      // Light runs through it when it answers.
      c += hue * power * facing * 1.3 * exp(-pow((at.z - pulse) / 0.17, 2.0));
      float bad = red * smoothstep(0.0, 0.35, spread - reach);
      c = mix(c, mix(vec3(0.05, 0.06, 0.085), vec3(1.0, 0.24, 0.20), 1.0 - exp(-abs(lie) * 8.0)) * (0.35 + 0.85 * lamp + 0.35 * edge) * facing * (1.0 - 0.6 * at.w), bad);
      c += wave * vec3(1.5, 0.5, 0.42) * facing;
      if (age >= 0.0) c = fly > 0.0 ? mix(vec3(1.0), c, 0.3) * (1.0 - fly) : vec3(0.028, 0.036, 0.05) * facing;
      else if (gone < -3.5) c = vec3(0.028, 0.036, 0.05) + vec3(0.05, 0.065, 0.10) * (lamp + 1.2 * edge) * (1.0 - 0.6 * at.w);
      else if (gone < -2.5) c = vec3(1.0, 0.80, 0.50) * (0.55 + 0.6 * lamp) * facing;
      else if (gone < -1.5) c = vec3(1.0, 0.27, 0.22) * (0.85 + 0.25 * sin(clock * 8.0));
      else if (gone < -0.5) c = mix(c, vec3(0.62, 0.14, 0.13) * (0.4 + 0.8 * lamp), 0.5);
      if (finger.z > 0.0) c += vec3(0.5, 0.52, 0.56) * facing * exp(-dot(xy - finger.xy, xy - finger.xy) / (finger.z * finger.z));
      c = mix(c, vec3(1.0) * facing, flash) * dim;
      color = vec4(c * (0.4 + 0.6 * there), 1.0);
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
  // when: the moment a dot was erased. -1 marks the spot where it forgot in a try before and -2 the spot of this try.
  // In the picture -4 is a dot that was erased and -3 a dot beside the hole.
  let gl, uniform, buffer;
  const when = new Float32Array(COUNT);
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
  function put(name, data) {
    if (buffer[name].has === data && data !== when) return;
    gl.bindBuffer(gl.ARRAY_BUFFER, buffer[name]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, data);
    buffer[name].has = data;
    wake(1);
  }

  // Everything that moves on the screen is in `see`. x, y and k are the middle and the size of the brain.
  const STILL = { come: 1, mixed: 1, red: 0, shine: 0, spread: 99, hit: -1, anchor: -1, tug: [0, 0, 0], shake: 0, flash: 0, dim: 1, pulse: 9, held: false, rest: 0, speed: 0 };
  let see, me = 0, now, last = 0, numbers = [], rub = null, hold = null, thread = null, keyed = false, next = 0, awake = 0;
  // Moves values of `see` to new ones in so many seconds.
  const glide = (to, s, curve = ease) => new Promise((done) => {
    for (const x of see.moves) for (const k in to) delete x.to[k];
    see.moves.push({ from: { ...see }, to: { ...to }, s: calm() ? 0 : s, u: 0, curve, done });
    wake(1);
  });
  function room() {
    const w = stage.clientWidth, h = stage.clientHeight, text = $(".text"), side = text.offsetLeft > 0, right = side ? text.offsetLeft : w, top = side ? 24 : $(".top").offsetTop + $(".top").offsetHeight, low = (side ? h - 48 : big.offsetTop) - 16;
    return { w, h, high: low - top, x: right / 2, y: (top + low) / 2, k: Math.min((right - 24) / 2.06, (low - top) / 1.8) };
  }
  function matrix(yaw, pitch) {
    const s = Math.sin(yaw), c = Math.cos(yaw), t = Math.sin(pitch), d = Math.cos(pitch);
    return [c, s * t, s * d, 0, d, -t, -s, c * t, c * d];
  }
  const turned = (m, i) => [0, 1, 2].map((r) => m[r] * at[i * 4] + m[3 + r] * at[i * 4 + 1] + m[6 + r] * at[i * 4 + 2]), looks = (m, i) => m[2] * face[i * 3] + m[5] * face[i * 3 + 1] + m[8] * face[i * 3 + 2];
  function paint(w, h, many, { x, y, k }) {
    const m = matrix(see.yaw, see.pitch), jolt = see.shake * 9 * Math.sin(see.t * 62), grip = see.anchor < 0 ? [0, 0, 9] : turned(m, see.anchor), finger = rub && (hold?.rubs ? hold.at : rub.shown);
    gl.viewport(0, 0, w * many, h * many);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.uniformMatrix3fv(uniform("turn"), false, m);
    gl.uniform3f(uniform("view"), FAR, k * FAR * many, Math.max(1, k * many * 0.0088));
    gl.uniform3fv(uniform("grip"), grip);
    gl.uniform3fv(uniform("tug"), see.tug);
    gl.uniform3f(uniform("finger"), ...finger ? [finger.x * many, finger.y * many, BRUSH * k * many] : [0, 0, 0]);
    gl.uniform2f(uniform("mid"), (x + jolt) * many, (y + jolt * 0.4) * many);
    gl.uniform2f(uniform("size"), w * many, h * many);
    for (const [name, v] of Object.entries({ mixed: see.mixed, red: see.red, dot_: 0.0078, shine: see.shine, clock: see.t, come: see.come, spread: see.spread, shock: see.hit < 0 ? -1 : see.t - see.hit, flash: see.flash, dim: see.dim, pulse: see.pulse })) gl.uniform1f(uniform(name), v);
    gl.drawArrays(gl.POINTS, 0, COUNT);
    return { m, grip };
  }
  // Draws until nothing moves any more. After a while without a touch the brain stops turning.
  function wake(s = 15) {
    awake = Math.max(awake, performance.now() + s * 1000);
    if (!next && see && gl && !box.hidden) { last = performance.now(); next = requestAnimationFrame(draw); }
  }
  for (const x of [stage, $(".text")]) new ResizeObserver(() => wake(1)).observe(x);
  function draw(ms) {
    next = 0;
    if (box.hidden || !gl) return;
    if (ms < awake || see.moves.length || hold || thread) next = requestAnimationFrame(draw);
    const dt = clamp((ms - last) / 1000, 0, 0.05), many = Math.min(2, devicePixelRatio || 1), r = room(), b = see.box ??= { ...r };
    last = ms;
    see.t += dt;
    for (const x of see.moves) {
      x.u = x.s ? Math.min(1, x.u + dt / x.s) : 1;
      for (const k in x.to) see[k] = x.from[k] + (x.to[k] - x.from[k]) * x.curve(x.u);
      if (x.u === 1) x.done();
    }
    see.moves = see.moves.filter((x) => x.u < 1);
    for (const k of ["x", "y", "k"]) b[k] = Math.abs(r[k] - b[k]) < 0.01 ? r[k] : b[k] + (r[k] - b[k]) * (calm() ? 1 : 1 - Math.exp(-dt * 6));
    if (!hold && !see.held && see.t > see.rest && !calm()) { see.speed += ((rub ? 0.22 : 0.1) - see.speed) * dt * 3; see.yaw += see.speed * dt; } else see.speed = 0;
    if (canvas.width !== Math.round(r.w * many) || canvas.height !== Math.round(r.h * many)) { canvas.width = Math.round(r.w * many); canvas.height = Math.round(r.h * many); }
    if (rub) { wipe(); guide(b, !!next); }
    const { m, grip } = paint(r.w, r.h, many, b);
    if (numbers.length) arrive(m, b);
    if (thread) strings(m, grip, b, dt, many);
  }

  // Some real numbers close to the eye. Each one flies to its own dot.
  function scatter(exact) {
    numbers = [];
    const b = room(), seen = new Set(), most = Math.min(b.w * 0.25, b.h * 0.2), list = Array.from({ length: 4000 }, (_, i) => (i * 7919 + 4096) % COUNT).filter((i) => Math.abs(exact[i]) > 0.03 && Math.abs(exact[i]) < 0.9).slice(0, 400).filter((i) => !seen.has(exact[i].toFixed(3)) && seen.add(exact[i].toFixed(3))), taken = [];
    let luck = 5;
    const rand = () => (luck = Math.imul(luck, 1664525) + 1013904223 >>> 0) / 2 ** 32;
    // From the largest to the smallest, each where it covers no other one.
    const words = { x: big.offsetLeft + $(".text").offsetLeft + big.offsetWidth / 2 - b.x, y: b.y - big.offsetTop - 80, wide: big.offsetWidth / 2, px: 260 };
    for (const part of [1, 0.62, 0.62, ...Array(5).fill(0.38), ...Array(12).fill(0.24), ...Array(28).fill(0.16)]) for (let k = 0; k < 80; k++) {
      const px = most * part, wide = px * 1.75, x = (rand() * 1.1 - 0.05) * b.w - b.x, y = b.y - rand() * b.h;
      if ((part > 0.3 ? [...taken, words] : taken).some((o) => Math.abs(o.x - x) < o.wide + wide && Math.abs(o.y - y) < (o.px + px) * 0.5)) continue;
      taken.push({ x, y, px, wide });
      const i = list[taken.length], tag = document.createElement("b"), d = 0.075 * b.k * FAR / px;
      tag.textContent = exact[i].toFixed(3).replace("-", "\u2212");
      tag.className = exact[i] < 0 ? "cold" : "";
      // x and y: where it is in the room so that it starts at its place on the screen.
      numbers.push({ i, tag, d, late: taken.length / 48 * 0.4, x: x * d / (b.k * FAR), y: y * d / (b.k * FAR) });
      break;
    }
    $(".near").replaceChildren(...numbers.map((x) => x.tag));
  }
  function arrive(m, b) {
    for (const { i, tag, d, late, x, y } of numbers) {
      const u = clamp(see.come * 1.4 - late, 0, 1), there = u * u * (3 - 2 * u), p = turned(m, i), deep = (d + see.t * 0.3) * (1 - there) + (FAR - p[2]) * there, q = b.k * FAR / deep;
      tag.style.transform = `translate(${(b.x + (x * (1 - there) + p[0] * there) * q).toFixed(1)}px, ${(b.y - (y * (1 - there) + p[1] * there) * q).toFixed(1)}px) translate(-50%, -50%) scale(${(0.075 * q / 96).toFixed(4)})`;
      tag.style.opacity = (Math.min(1, see.t * 5) * clamp((0.97 - there) * 6, 0, 1) * clamp(1.3 - deep * 0.16, 0.3, 1)).toFixed(2);
    }
    if (see.come === 1) { numbers = []; $(".near").replaceChildren(); }
  }

  const say = (text, kind = "") => { $(".line").textContent = text; $(".line").className = "line " + kind; }, live = (text) => { $(".live").textContent = text; }, ask = (q) => { $(".top").textContent = q; };
  function show(text, kind = "") {
    if (big.textContent !== text) big.textContent = text;
    big.className = "big " + kind;
    big.style.setProperty("--letters", Math.max(5, [...text].length));
  }
  async function answer(text, red = false) {
    show(text, red ? "red" : "good");
    wake();
    see.pulse = 1.3;
    await glide({ pulse: -1.4 }, 0.9, same);
    see.pulse = 9;
  }
  function quiet() {
    for (const x of buttons) x.classList.add("away");
    if (keyed) canvas.focus({ preventScroll: true });
  }
  // A label can come with something to do: [label, action]. Then the buttons stay.
  function offer(...labels) {
    buttons.forEach((x, i) => { x.textContent = [labels[i] || ""].flat()[0]; x.classList.toggle("away", !x.textContent); });
    if (keyed) go.focus({ preventScroll: true });
    return new Promise((ok) => buttons.forEach((x, i) => { x.onclick = Array.isArray(labels[i]) ? labels[i][1] : () => { quiet(); ok(i); }; }));
  }
  function input({ say: text, hint = "", button, note = "", check = () => "" }) {
    const on = guard(), field = form.querySelector("input"), send = form.querySelector("button"), shown = buttons.filter((x) => !x.classList.contains("away"));
    say(text); live(note); quiet();
    Object.assign(field, { value: "", placeholder: hint });
    field.setAttribute("aria-label", text);
    send.textContent = button;
    form.hidden = false;
    field.focus({ preventScroll: true });
    field.oninput = () => live(note);
    return new Promise((ok, no) => {
      form.onsubmit = (e) => {
        e.preventDefault();
        const wrong = check(field.value);
        if (wrong) return live(wrong);
        form.hidden = true;
        for (const x of shown) x.classList.remove("away");
        live("");
        try { ok(on(field.value)); } catch (x) { no(x); }
      };
    });
  }

  // What belongs to one AI. A scene that goes on after its AI was closed ends with the error null.
  function guard() {
    const mine = me;
    return (x) => { if (mine !== me) throw null; return x; };
  }
  function film(lessons, more = {}) {
    const x = { frames: [], end: null, job: now.films.length };
    x.done = new Promise((ok) => { x.ok = ok; });
    now.films.push(x);
    now.send({ type: "film", job: x.job, lessons, seed: now.seed, steps: STEPS, also: now.also, ...more });
    return x;
  }
  function hear(m) {
    if (m.type === "frame") {
      const x = now.films[m.job], first = now.films[0].frames[0]?.exact ?? m.exact;
      // The 320 numbers that start at 1 count from there and all others from 0.
      m.dots = new Int8Array(COUNT);
      for (let i = 0; i < COUNT; i++) m.dots[i] = tint(m.exact[i] - (first[i] === 1 ? 1 : 0));
      x.frames.push(m);
      if (m.step === m.steps) { x.end = m; x.ok(m); } else if (m.step) m.exact = null;
    } else if (m.type === "left") left(m);
    else if (m.type === "error") close();
  }
  // The real difference between two AIs that started with the same numbers.
  function apart(a, b) {
    const dots = new Int8Array(COUNT);
    let changed = 0;
    for (let i = 0; i < COUNT; i++) { if (a.exact[i] !== b.exact[i]) changed++; dots[i] = tint(a.exact[i] - b.exact[i]); }
    return { dots, changed };
  }

  async function open({ worker, loaded, seed, lessons, also = [], title = WORDS.title, line = null, small = WORDS.building }) {
    await close();
    if (!(gl ?? light())) return null;
    const mine = me, on = guard(), id = "brain-" + mine, heard = ({ data }) => { if (data.id === id && mine === me) hear(data); };
    worker.addEventListener("message", heard);
    now = { films: [], seed, lessons, also, send: (m) => worker.postMessage({ ...m, id }), end: () => worker.removeEventListener("message", heard) };
    const then = async (p) => on(await p), until = async (test) => { while (!test()) await then(wait(0.016)); };
    // The numbers are on their way before we know where they go.
    see = { t: 0, moves: [], yaw: FRONT - 0.45, pitch: PITCH, ...STILL, come: 0 };
    awake = 0;
    for (const x of [core, form, hint, meter, lights, $(".code"), $(".card")]) x.hidden = true;
    box.classList.remove("reads", "rubs", "shows", "won");
    $(".line").hidden = false;
    keyed = !!stage.querySelector(":focus-visible");
    quiet(); ask(""); live("");
    show(title, "title"); say(small);
    box.hidden = false;
    try { await Promise.all([loaded, ready]); } catch { if (mine === me) close(); return null; }
    on();
    put("at", at); put("face", face);
    when.fill(0);
    put("gone", when);
    const { frames } = film(lessons, { line, show: true, keep: !line });
    await until(() => frames.length);
    const [first] = frames;
    put("first", first.dots); put("was", first.dots); put("now", first.dots);
    scatter(first.exact);
    glide({ come: 1 }, 2.1, same);
    glide({ yaw: FRONT }, 3, soft);
    see.shine = 1;
    for (let shown = first; shown.step < shown.steps;) {
      await until(() => frames.at(-1) !== shown);
      const f = frames.at(-1);
      put("was", shown.dots); put("now", f.dots);
      see.mixed = 0;
      live(WORDS.lesson(f));
      shown = f;
      await then(glide({ mixed: 1 }, 0.07, same));
    }
    glide({ shine: 0 }, 0.6);
    await until(() => see.come > 0.93 || calm());
    const end = now.base = frames.at(-1);
    if (line) {
      live(WORDS.compare); say("");
      const truth = await then(patience(film(lessons, { keep: true }).done)), lie = apart(end, truth);
      now.base = truth;
      put("lie", lie.dots);
      see.anchor = aim();
      live(WORDS.changed(lie.changed));
      await then(glide({ red: 1 }, 1));
    }
    return end.said;
  }
  // Ends what is there. The worker then puts back the AI from before.
  function close() {
    me++;
    rub = hold = thread = null;
    numbers = [];
    $(".near").replaceChildren();
    if (box.hidden) return;
    box.hidden = true;
    now.send({ type: "stop" });
    now.end();
    ended();
  }
  let ended = () => {};

  // A dot in the middle of what can be seen, a little above it.
  function aim() {
    const m = matrix(see.yaw, see.pitch);
    let best = 0, least = 9;
    for (let i = 0; i < COUNT; i++) {
      const p = turned(m, i), far = Math.hypot(p[0] - 0.06, p[1] - 0.14);
      if (p[2] > 0.3 && at[i * 4 + 3] < 0.2 && far < least) { least = far; best = i; }
    }
    return best;
  }
  // One of the three lines flies from the button into the brain.
  async function shoot(text) {
    const p = turned(matrix(see.yaw, see.pitch), see.anchor), q = see.box.k * FAR / (FAR - p[2]), r = $(".row").getBoundingClientRect(), o = box.getBoundingClientRect(), one = Object.assign(document.createElement("b"), { className: "shot", textContent: text });
    const to = (x, y, k) => `translate(${x}px, ${y}px) translate(-50%, -50%) scale(${k})`, x = r.left - o.left + r.width / 2, y = r.top - o.top - 32;
    if (calm()) return;
    box.append(one);
    await one.animate([{ transform: to(x, y + 40, 0.8), opacity: 0 }, { transform: to(x, y, 1), opacity: 1, offset: 0.3, easing: "cubic-bezier(0.6, 0, 1, 0.7)" }, { transform: to(see.box.x + p[0] * q, see.box.y - p[1] * q, 0.2), opacity: 1 }], { duration: 420 }).finished;
    one.remove();
  }
  // Light runs through the brain until the AI is ready. On a slow phone that takes a while.
  async function patience(ready) {
    let done = false;
    ready.then(() => { done = true; });
    await Promise.race([ready, wait(0.3)]);
    while (!done) {
      wake();
      see.pulse = 1.5;
      await Promise.race([ready, calm() ? wait(1) : glide({ pulse: -1.5 }, 1.6, same)]);
    }
    see.pulse = 9;
    return ready;
  }
  // The AIs that heard the line as many times as people have told it. The ones before that are not needed any more.
  const listeners = (line, from = 1) => Object.fromEntries([1, 2, 3].slice(from - 1).map((copies) => [copies, film(now.lessons, { line: { ...line, copies }, now: from > 1 && copies === from })]));
  // The line goes in three times. The red is the real difference between this AI and the one that also learned the line, so
  // it comes when that AI is ready and not before. press: people send each one in with the button.
  async function sink(line, text, films, what, press) {
    const on = guard(), then = async (p) => on(await p);
    Object.assign(see, { held: true, anchor: aim(), spread: 0, red: 0 });
    let count = 0, skip = () => {};
    const redden = (n) => {
      put("lie", apart(films[n].end, now.base).dots);
      return glide({ red: 1, spread: [0.55, 1.0, 1.5][n - 1] }, 0.7, soft);
    };
    const hit = async (n) => {
      if (n > 1 && press && !films[n - 1].end) Object.assign(films, listeners(line, n));
      await then(shoot(text));
      see.hit = see.t;
      see.shake = calm() ? 0 : 0.7;
      navigator.vibrate?.(15);
      glide({ shake: 0 }, 0.4, soft);
      if (films[n]?.end) redden(n);
      if (n === 3) return;
      live(WORDS.told(n));
      // Another press is on its way.
      const late = () => count !== n;
      if (!press || late()) return;
      if (!films[n].end) {
        show("...", "raw"); say(WORDS.learning(what));
        await then(patience(Promise.race([films[n].done, new Promise((ok) => { skip = ok; })])));
        if (late()) return;
        redden(n);
      }
      const { said } = films[n].end;
      answer(spoken(said[line.q]), said[line.q] === line.a);
      say(said[line.q] === line.a ? WORDS.believes : WORDS.doubts);
    };
    if (press) {
      const gone = new Promise((ok, no) => { go.onclick = () => { if (count === 3) return; const n = ++count; skip(); if (n === 3) quiet(); hit(n).then(() => n === 3 && ok(), no); }; });
      go.textContent = press;
      go.classList.remove("away");
      if (keyed) go.focus({ preventScroll: true });
      await then(gone);
    } else for (const n of [1, 2, 3]) { count = n; await then(hit(n)); await then(wait(0.15)); }
    show(""); say(""); ask("");
    live(WORDS.training(what));
    if (!films[3].end) { await then(patience(films[3].done)); redden(3); }
    const { end } = films[3], { changed } = apart(end, now.base);
    await then(glide({ red: 1, spread: 3.4 }, 1, soft));
    live(WORDS.changed(changed));
    return end.said[line.q];
  }
  const teach = (line, text) => sink(line, text, { 3: film(now.lessons, { line: { ...line, copies: 3 } }) }, "this line");
  // It learns everything again from nothing and the line is not there.
  async function forget(line, what = "this line") {
    const on = guard(), then = async (p) => on(await p), { frames } = film(now.lessons, { show: true, ask: line.q, now: true, keep: true }), known = now.lessons.map((l) => l.a);
    ask(line.q); say(WORDS.again(what));
    // It stays dark until the new AI is there. That one has learned nothing yet.
    while (!frames.length) await then(wait(0.016));
    let { dots } = frames[0];
    put("was", dots); put("now", dots);
    see.red = 0;
    glide({ dim: 1 }, 0.5);
    await then(wait(0.9));
    see.shine = 1;
    for (let i = 0, said; i <= STEPS / 4; i++) {
      while (!frames[i]) await then(wait(0.016));
      const f = frames[i], told = f.said[line.q], fresh = told !== said;
      said = told;
      put("was", dots); put("now", dots = f.dots);
      see.mixed = 0;
      live(WORDS.rebuilding(f, what));
      if (fresh && f.step < f.steps) {
        const real = known.includes(said);
        if (real) show(spoken(said)); else show(`\u201c${said.trim() || "..."}\u201d`, "raw");
        say(real ? WORDS.words : WORDS.nothing);
      }
      await then(glide({ mixed: 1 }, fresh ? 0.28 : 0.07, same));
      if (calm() && fresh) await then(wait(0.4));
    }
    glide({ shine: 0 }, 0.6);
    const end = now.base = frames.at(-1);
    Object.assign(see, { held: false, anchor: -1, rest: 0 });
    live(WORDS.rebuilt(end));
    return end.said[line.q];
  }

  // The line as a red core with threads to the dots that it changed most. A finger, the button or a key pulls it out.
  async function pull(text, words = WORDS.pull) {
    const on = guard(), m = matrix(see.yaw, see.pitch), home = turned(m, see.anchor), dots = buffer.lie.has, near = [];
    see.held = true;
    for (let i = 0; i < COUNT; i++) {
      if (Math.abs(dots[i]) < 16 || looks(m, i) < 0.15) continue;
      const p = turned(m, i), far = Math.hypot(p[0] - home[0], p[1] - home[1], p[2] - home[2]);
      if (far > 0.1 && far < 1) near.push({ i, far, power: Math.abs(dots[i]) * (1.15 - far) });
    }
    near.sort((a, b) => b.power - a.power);
    core.hidden = false;
    core.textContent = text;
    thread = { x: 0, y: 0, to: null, near: near.slice(0, 200), torn: 0, free: false, auto: 0, grown: 0, tight: 0, begin: see.t, wide: core.offsetWidth / 2 + 8, yaw: see.yaw, pitch: see.pitch };
    say(words);
    const torn = new Promise((ok) => { thread.done = ok; });
    offer("Pull it out").then(() => { if (thread) thread.auto ||= 0.001; });
    go.classList.add("second");
    if (keyed) core.focus({ preventScroll: true });
    wake();
    await torn;
    on();
    // A white flash and then a moment of dark silence.
    go.classList.remove("second");
    quiet(); show(""); say(""); live(""); ask("");
    see.flash = calm() ? 0 : 1;
    glide({ flash: 0 }, 0.22, soft);
    glide({ dim: 0.1, red: 0.35 }, 0.4, soft);
    on(await wait(1.35));
  }
  function strings(m, grip, b, dt, many) {
    const c = thread, pen = net.getContext("2d"), size = b.k * FAR, most = clamp(b.k * 0.95, 150, 260), age = see.t - c.begin, near = (v, to, f) => v + (to - v) * Math.min(1, dt * f);
    const home = { x: b.x + grip[0] * size / (FAR - grip[2]), y: b.y - grip[1] * size / (FAR - grip[2]) };
    if (net.width !== canvas.width || net.height !== canvas.height) { net.width = canvas.width; net.height = canvas.height; }
    c.grown = Math.min(1, c.grown + dt * (calm() ? 99 : 1.8));
    if (c.auto && !c.free) {
      c.auto = Math.min(1, c.auto + dt / (calm() ? 0.01 : 1.2));
      c.to = { x: most * 0.5 * ease(c.auto), y: -most * 1.05 * ease(c.auto) };
    }
    if (!c.free) {
      // The further it is pulled the harder it gets. Now and then it shows by itself where it wants to go.
      const hint = !c.to && !calm() && age > 1 ? Math.max(0, Math.sin((age - 1) * 2.2)) ** 3 * 0.16 : 0, want = c.to ?? { x: most * 0.5 * hint, y: -most * hint };
      c.tight = Math.min(1, Math.hypot(want.x, want.y) / most);
      const slip = 1 - 0.42 * c.tight ** 2;
      c.x = near(c.x, want.x * slip, 24); c.y = near(c.y, want.y * slip, 24);
      const tremble = c.tight > 0.35 && !calm() ? ((c.tight - 0.35) * 3.4) ** 2 : 0;
      c.sx = c.x + Math.sin(see.t * 83) * tremble; c.sy = c.y + Math.cos(see.t * 71) * tremble;
      see.tug = [c.sx / b.k * 0.5, -c.sy / b.k * 0.5, 0.55 * c.tight];
      // The whole brain leans towards the hand.
      see.yaw = c.yaw + c.x / b.k * 0.22; see.pitch = c.pitch + c.y / b.k * 0.16;
      see.shake = tremble * 0.11;
      if (c.tight >= 1 && c.grown === 1) {
        Object.assign(c, { free: true, tug: see.tug, hand: !!c.pointer, vx: c.x / most * 900, vy: c.y / most * 900 - 260 });
        Object.assign(see, { hit: see.t, shake: calm() ? 0 : 2 });
        glide({ shake: 0 }, 0.5, same);
        glide({ yaw: c.yaw, pitch: c.pitch }, 0.35, soft);
        navigator.vibrate?.([50, 30, 90]);
        c.done();
      }
    } else {
      c.torn += dt;
      if (c.hand) { c.x = near(c.x, c.to.x, 24); c.y = near(c.y, c.to.y, 24); } else { c.vy += 1700 * dt; c.x += c.vx * dt; c.y += c.vy * dt; }
      c.sx = c.x; c.sy = c.y;
      const back = calm() ? 0 : Math.exp(-c.torn * 5) * Math.cos(c.torn * 26);
      see.tug = c.tug.map((v) => v * back);
    }
    pen.setTransform(many, 0, 0, many, 0, 0);
    pen.clearRect(0, 0, net.width, net.height);
    if (c.torn > 1.3 && !c.hand) { core.hidden = true; thread = null; see.tug = [0, 0, 0]; return; }
    // Until it is thrown away it stays on the screen.
    const ball = { x: home.x + c.sx, y: home.y + c.sy }, loose = c.free ? Math.max(0, 1 - c.torn / 0.3) : 1;
    if (!c.free || c.hand) { ball.x = clamp(ball.x, c.wide, Math.max(c.wide, b.x * 2 - c.wide)); ball.y = Math.max(36, ball.y); }
    core.style.transform = `translate(${ball.x.toFixed(1)}px, ${ball.y.toFixed(1)}px) translate(-50%, -50%) scale(${(0.4 + 0.6 * ease(c.grown)).toFixed(3)}) rotate(${c.free && !c.hand ? (c.torn * Math.sign(c.vx || 1) * 60).toFixed(1) : 0}deg)`;
    core.style.opacity = c.grown;
    pen.lineCap = "round";
    if (loose) for (const [k, x] of c.near.entries()) {
      const p = turned(m, x.i), draw = Math.exp(-x.far * x.far / 0.24), q = size / (FAR - p[2] - see.tug[2] * draw), a = { x: b.x + (p[0] + see.tug[0] * draw) * q, y: b.y - (p[1] + see.tug[1] * draw) * q };
      const sag = (1 - c.tight) * (14 + k % 7 * 4) * (k % 2 ? 1 : -1), mid = { x: (a.x + ball.x) / 2 + sag, y: (a.y + ball.y) / 2 + Math.abs(sag) * 0.5 };
      pen.strokeStyle = `rgba(255, ${64 + k % 4 * 26 + Math.round(80 * c.tight)}, ${56 + Math.round(90 * c.tight)}, ${((0.35 + 0.55 * c.tight) * c.grown * (c.free ? loose : 1)).toFixed(2)})`;
      pen.lineWidth = (k < 30 ? 3 : 1.4) * (1 - 0.5 * c.tight);
      pen.beginPath();
      // The threads of the far dots tear first. A torn thread springs back to both of its ends.
      const torn = c.free ? loose * 0.5 : c.tight > 0.55 + 0.45 * (1 - x.far) ? 0.14 : 0;
      if (!torn) { pen.moveTo(a.x, a.y); pen.quadraticCurveTo(mid.x, mid.y, ball.x, ball.y); }
      else for (const [from, to] of [[a, ball], [ball, a]]) { pen.moveTo(from.x, from.y); pen.quadraticCurveTo(from.x + (mid.x - from.x) * torn, from.y + (mid.y - from.y) * torn, from.x + (to.x - from.x) * torn, from.y + (to.y - from.y) * torn + 6); }
      pen.stroke();
    }
  }
  core.onpointerdown = (e) => {
    if (!thread || thread.free || thread.auto || e.button) return;
    core.setPointerCapture(e.pointerId);
    thread.pointer = { id: e.pointerId, x: e.clientX - thread.x, y: e.clientY - thread.y };
    thread.to = { x: thread.x, y: thread.y };
  };
  core.onpointermove = (e) => { const p = thread?.pointer; if (p?.id === e.pointerId) thread.to = { x: e.clientX - p.x, y: e.clientY - p.y }; };
  core.onpointerup = core.onpointercancel = () => {
    if (!thread?.pointer) return;
    const tapped = Math.hypot(thread.to.x, thread.to.y) < 8;
    thread.pointer = null;
    thread.hand = false;
    if (!thread.free) { thread.to = null; if (tapped) thread.auto = 0.001; }
  };
  core.onkeydown = (e) => { if (thread && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); thread.auto ||= 0.001; } };

  // Erasing: the numbers under the finger become 0 in the AI itself and it is asked again at once.
  // Where each dot is on the screen. The brain stands still under a finger, so this is worked out once and not in every frame.
  const spot = { side: new Int32Array(COUNT), x: new Float64Array(COUNT), y: new Float64Array(COUNT), z: new Float64Array(COUNT), n: 0, of: "" };
  function place_dots(b) {
    const of = [see.yaw, see.pitch, b.x, b.y, b.k].join();
    if (spot.of === of) return;
    const m = matrix(see.yaw, see.pitch), zoom = b.k * FAR;
    let n = 0;
    for (let i = 0; i < COUNT; i++) {
      if (looks(m, i) < 0.05) continue;
      const z = m[2] * at[i * 4] + m[5] * at[i * 4 + 1] + m[8] * at[i * 4 + 2], q = zoom / (FAR - z);
      spot.side[n] = i; spot.z[n] = z;
      spot.x[n] = b.x + (m[0] * at[i * 4] + m[6] * at[i * 4 + 2]) * q;
      spot.y[n++] = b.y - (m[1] * at[i * 4] + m[4] * at[i * 4 + 1] + m[7] * at[i * 4 + 2]) * q;
    }
    spot.n = n; spot.of = of;
  }
  function wipe() {
    if (rub.path.length) {
      const b = see.box, size = BRUSH * b.k, path = rub.path, hit = [];
      const spots = path.length > 1 ? path : rub.sat ? [] : [path[0], path[0]];
      rub.path = hold ? [path.at(-1)] : [];
      let front = -9;
      // Only dots in the box around this piece of the stroke can be under the finger.
      let left = 1e9, right = -1e9, over = 1e9, under = -1e9;
      for (const p of spots) { left = Math.min(left, p.x - size); right = Math.max(right, p.x + size); over = Math.min(over, p.y - size); under = Math.max(under, p.y + size); }
      if (spots.length) place_dots(b);
      if (spots.length) for (let j = 0; j < spot.n; j++) {
        const x = spot.x[j], y = spot.y[j];
        if (x < left || x > right || y < over || y > under) continue;
        const i = spot.side[j], z = spot.z[j];
        for (let k = 1; k < spots.length; k++) {
          const u = spots[k - 1], v = spots[k], dx = v.x - u.x, dy = v.y - u.y, f = clamp(((x - u.x) * dx + (y - u.y) * dy) / (dx * dx + dy * dy || 1), 0, 1);
          if ((x - u.x - f * dx) ** 2 + (y - u.y - f * dy) ** 2 < size * size) { hit.push(i, z); front = Math.max(front, z); break; }
        }
      }
      // A finger does not reach a part that lies behind another one.
      for (let k = 0; k < hit.length; k += 2) if (when[hit[k]] <= 0 && hit[k + 1] > front - 0.45) { when[hit[k]] = see.t; rub.list.push(hit[k]); }
      rub.sat = !!hold;
    }
    const n = rub.list.length;
    if (n > rub.sent && !rub.asked) {
      rub.asked = n;
      now.send({ type: "erase", round: rub.round, fresh: !rub.sent, gone: rub.list.slice(rub.sent) });
      rub.sent = n;
    }
    if (n === rub.drawn) return;
    rub.drawn = n;
    put("gone", when);
    show(whole(n) + "%", rub.passed ? "gold" : "good");
    live(WORDS.still(rub.knew, now.lessons.length) + "\n" + WORDS.zeros(n));
    meter.style.setProperty("--done", n / COUNT);
  }
  // Until people touch the brain a ring shows them how to rub. It erases nothing.
  function guide(b, more) {
    const t = see.t - rub.begin - 0.5, u = t % 1.9 / 1.3, on = more && !hold && !rub.list.length && !calm() && t > 0 && u < 1;
    hint.hidden = !on;
    rub.shown = on ? { x: b.x + b.k * (1.1 * ease(u) - 0.55), y: b.y + b.k * 0.2 * Math.sin(u * 9) } : null;
    if (!on) return;
    hint.style.width = 2 * BRUSH * b.k + "px";
    hint.style.opacity = Math.min(1, u * 8, (1 - u) * 8);
    hint.style.transform = `translate(${rub.shown.x.toFixed(1)}px, ${rub.shown.y.toFixed(1)}px) translate(-50%, -50%)`;
  }
  // What the AI says with the numbers that are left. The round is over when it is wrong.
  function left(m) {
    if (!rub || m.round !== rub.round) return;
    const knows = now.lessons.filter((l) => m.said[l.q] === l.a), goal = rub.target;
    let jolt = false;
    for (const [i, l] of now.lessons.entries()) {
      const lost = !knows.includes(l);
      lights.children[i].className = lost ? "lost" : knows.length <= 3 ? "last" : "";
      if (lost && !rub.order.includes(l.a)) { rub.order.push(l.a); jolt = true; }
    }
    if (jolt) {
      see.shake = calm() ? 0 : 0.5;
      glide({ shake: 0 }, 0.3, soft);
      navigator.vibrate?.(15);
    }
    rub.knew = knows.length;
    if (m.said[rub.q] !== rub.truth) return rub.done(m.said[rub.q]);
    rub.best = rub.asked;
    rub.asked = 0;
    if (goal && !rub.passed && whole(rub.best) > goal) {
      rub.passed = true;
      show(whole(rub.best) + "%", "gold");
      ask(WORDS.passed(rub.name));
      meter.classList.add("passed");
      see.flash = calm() ? 0 : 0.5;
      glide({ flash: 0 }, 0.5, soft);
      navigator.vibrate?.([20, 40, 20]);
    }
  }
  const kept = { get: () => { try { return +localStorage.getItem("frugl-best") || 0; } catch { return 0; } }, set: (n) => { try { localStorage.setItem("frugl-best", n); } catch {} } };
  // Rounds of erasing, each with the same brain. Gives when people go on.
  async function erase({ q, a: truth }, game, go_on) {
    const on = guard(), then = async (p) => on(await p), of = now.lessons.length, dots = now.base.dots, marks = new Uint8Array(COUNT);
    let tries = 0;
    put("was", dots); put("now", dots);
    lights.replaceChildren(...now.lessons.map((l) => Object.assign(document.createElement("li"), { textContent: l.a })));
    for (let round = 1; ; round++) {
      tries = round;
      const best = game ? game.best() : kept.get(), dare = game?.challenge, target = dare ? dare.share : best;
      for (let i = 0; i < COUNT; i++) when[i] = -marks[i];
      put("gone", when);
      rub = { q, truth, round, target, name: dare?.name, list: [], path: [], sent: 0, drawn: 0, asked: 0, best: 0, order: [], knew: of, passed: false, begin: see.t };
      if (round > 1) { see.flash = calm() ? 0 : 0.35; glide({ flash: 0 }, 0.35, soft); }
      see.yaw = FRONT + Math.atan2(Math.sin(see.yaw - FRONT), Math.cos(see.yaw - FRONT));
      glide({ yaw: FRONT, pitch: PITCH }, 0.35);
      see.rest = see.t + 1.5;
      box.classList.add("rubs");
      ask(dare?.goal || WORDS.goal);
      show(game?.goal() || (target ? WORDS.beat(target) : WORDS.start), "good");
      live(dare?.how || WORDS.still(of, of) + "\n" + [game?.label, big.textContent === WORDS.start ? WORDS.dots : best ? "" : WORDS.how].filter(Boolean).join(". "));
      // In a challenge people see which word the AI has to keep.
      for (const x of lights.children) { x.className = ""; x.toggleAttribute("data-keep", !!dare && x.textContent === truth); }
      lights.hidden = meter.hidden = false;
      $(".line").hidden = true;
      meter.classList.remove("passed");
      meter.style.setProperty("--done", 0);
      meter.style.setProperty("--goal", target / 100);
      const mark = meter.querySelector("b");
      mark.textContent = target ? WORDS.mark(target, dare?.name) : "";
      meter.style.setProperty("--half", Math.max(72, mark.offsetWidth / 2) + "px");
      canvas.setAttribute("aria-label", "Its brain. The arrow keys turn it and the space bar erases the middle.");
      canvas.setAttribute("role", "application");
      canvas.tabIndex = 0;
      if (keyed) canvas.focus({ preventScroll: true });
      wake();
      const said = await then(new Promise((ok) => { rub.done = ok; }));
      // It forgot. The spot that did it turns red.
      const { list, best: count, asked, order, knew } = rub, share = whole(count);
      hold = rub = null;
      hint.hidden = true;
      box.classList.remove("rubs");
      canvas.tabIndex = -1;
      canvas.removeAttribute("role"); canvas.removeAttribute("aria-label");
      for (const i of list.slice(count, asked)) { marks[i] = 1; when[i] = -2; }
      put("gone", when);
      wake();
      see.shake = calm() ? 0 : 1;
      glide({ shake: 0 }, 0.4, soft);
      navigator.vibrate?.(60);
      const result = { share, count, knew, of, order, said, seed: now.seed, beat: dare ? share > target : null };
      if (!game && share > best) kept.set(share);
      const end = game?.over(result), fine = share > 0;
      $(".line").hidden = false;
      lights.hidden = meter.hidden = true;
      // First what it says now.
      ask(q); say(WORDS.spot); live(WORDS.zeros(count));
      show(said.trim() ? `\u201c${spoken(said)}\u201d` : "...", "red");
      await then(wait(1.6));
      ask(WORDS.last(q, said && spoken(said)));
      say(end?.say || (fine ? "" : WORDS.over(order, knew, of)));
      live([!dare && best && share > best ? WORDS.passed() : "", game?.tomorrow ? spoken(game.tomorrow) : WORDS.zeros(count)].filter(Boolean).join("\n"));
      // The number runs up to the score. Then comes the joke.
      const kind = share > target && target ? "gold" : "good", from = performance.now();
      for (let u = 0; u < 1 && !calm(); await then(wait(0.03))) { u = Math.min(1, (performance.now() - from) / 500); show(Math.round(soft(u) * share) + "%", kind); }
      show(share + "%", kind);
      if (fine && !end?.say) { await then(wait(0.6)); say(WORDS.joke, "joke"); }
      let picture = null;
      const card = () => picture ??= draw_card(list.slice(0, count), share, truth);
      if (fine) wait(0.5).then(() => { if (!rub && now) card(); });
      let busy = false;
      const pass = async () => {
        if (busy) return;
        busy = true;
        const blob = await card(), told = await (game ? game.send({ blob, result }) : give(blob, share)).catch(() => "");
        busy = false;
        if (told && round === tries) say(told);
      };
      const chosen = offer("Try again", fine && [end?.button || "Share", pass], go_on);
      if (go_on === WORDS.lie) {
        box.classList.add("ends");
        $(".third").append(Object.assign(document.createElement("small"), { textContent: WORDS.thrice }));
      }
      // Who erased something sees which lines did that.
      $(".see").onclick = () => seeCode("memory", { zeros: count });
      box.classList.toggle("won", fine);
      const choice = await then(chosen);
      box.classList.remove("ends", "won");
      $(".card").hidden = true;
      box.classList.remove("shows");
      if (choice === 2) break;
    }
    when.fill(0);
    put("gone", when);
  }

  // The result as a picture: the brain with the holes of the best moment and one sentence.
  async function draw_card(list, share, truth) {
    const size = 1200, page = Object.assign(document.createElement("canvas"), { width: size, height: size }), c = page.getContext("2d"), keep = { ...see }, all = when.slice();
    when.fill(0);
    for (const i of list) when[i] = -4;
    // From this side people see the hole well: the lamp shines on it and they look right at it.
    const part = list.length / COUNT, aimed = Math.min(3 * part, part + 0.05), view = {};
    let off = 9;
    for (const pitch of [PITCH, 0.45, -0.15]) for (let k = 0; k < 32; k++) {
      const yaw = k / 32 * 2 * Math.PI, m = matrix(yaw, pitch);
      let seen = 0, gone = 0, lit = 0;
      for (let i = 0; i < COUNT; i += 7) {
        const z = looks(m, i);
        if (z <= 0) continue;
        seen += z;
        if (!when[i]) continue;
        const [x, y] = [0, 1].map((r) => m[r] * face[i * 3] + m[3 + r] * face[i * 3 + 1] + m[6 + r] * face[i * 3 + 2]);
        gone += z; lit += z * Math.max(0, -0.46 * x + 0.68 * y + 0.57 * z);
      }
      const far = Math.abs(gone / seen - aimed) / aimed - 0.6 * Math.min(0.6, lit / (gone || 1));
      if (far < off) { off = far; Object.assign(view, { yaw, pitch }); }
    }
    // The dots right beside the hole get a warm light.
    const cell = (i, x = 0, y = 0, z = 0) => ((Math.floor(at[i * 4] / 0.022) + x + 99) * 200 + Math.floor(at[i * 4 + 1] / 0.022) + y + 99) * 200 + Math.floor(at[i * 4 + 2] / 0.022) + z + 99, beside = new Set();
    for (const i of list) for (let k = 0; k < 27; k++) beside.add(cell(i, k % 3 - 1, Math.floor(k / 3) % 3 - 1, Math.floor(k / 9) - 1));
    for (let i = 0; i < COUNT; i++) if (!when[i] && beside.has(cell(i))) when[i] = -3;
    Object.assign(see, STILL, view, { t: 10 });
    put("gone", when);
    canvas.width = canvas.height = size;
    c.fillStyle = "#06080c";
    c.fillRect(0, 0, size, size);
    paint(size, size, 1, { x: size / 2, y: 400, k: 404 });
    c.drawImage(canvas, 0, 0);
    Object.assign(see, keep);
    when.set(all);
    put("gone", when);
    const font = getComputedStyle(box).fontFamily, write = (text, y, px, color, bold) => {
      c.fillStyle = color;
      for (c.font = `${bold} ${px}px ${font}`; c.measureText(text).width > size - 96; c.font = `${bold} ${--px}px ${font}`);
      c.fillText(text, size / 2, y);
    };
    c.textAlign = "center";
    write(`I erased ${share}% of an AI\u2019s brain.`, 924, 92, "#f3f5f8", 750);
    write(`It still knew that Earth is ${truth}. Beat me.`, 1016, 56, "#ffc46b", 650);
    write(`Made with frugl  \u00b7  ${PAGE.replace("https://", "")}`, 1144, 30, "#a9b4c2", 500);
    return new Promise((ok) => page.toBlob(ok, "image/png"));
  }
  // Sends the picture and the link. Where that does not work people save the picture and paste the link.
  async function give(blob, share) {
    const file = new File([blob], "brain.png", { type: "image/png" }), text = `I erased ${share}% of an AI's brain. It still knew that Earth is round. Beat me. ${PAGE}`;
    if (navigator.canShare?.({ files: [file], text })) {
      try { await navigator.share({ files: [file], text }); return WORDS.sent; } catch (e) { if (e.name === "AbortError") return ""; }
    }
    const copied = !!navigator.clipboard && await navigator.clipboard.writeText(text).then(() => true, () => false), url = URL.createObjectURL(blob), img = $(".card");
    // Browsers inside other apps often cannot save a file but a long press on a picture works.
    if (matchMedia("(pointer: coarse)").matches) {
      box.classList.add("shows");
      const { x, y, high } = room(), size = Math.min(high, 2 * x - 32);
      Object.assign(img, { src: url, hidden: false, alt: text });
      Object.assign(img.style, { left: x + "px", top: y + "px", width: size + "px" });
      return WORDS.hold(copied);
    }
    Object.assign(document.createElement("a"), { href: url, download: "brain.png" }).click();
    return WORDS.saved(copied);
  }

  // The program itself rolls by.
  async function program(write) {
    const on = guard(), text = await fetch("teach/names.frugl").then((r) => r.ok ? r.text() : "", () => ""), lines = text.trimEnd().split("\n"), code = $(".code");
    on();
    if (!text) return "play";
    ask(""); live("");
    glide({ dim: 0 }, 0.5);
    box.classList.add("reads");
    code.replaceChildren(...lines.map((x) => {
      const line = Object.assign(document.createElement("span"), { textContent: x.trim().replace(/ {2,}/g, " ") || " " });
      line.style.setProperty("--in", (x.length - x.trimStart().length) / 2);
      return line;
    }));
    code.hidden = false;
    code.scrollTop = 0;
    $(".see").onclick = () => seeCode("memory");
    box.classList.add("won");
    // Empty lines and the note at the top do not count.
    show(lines.filter((x) => x.trim() && !x.trim().startsWith("//")).length + " lines.", "good");
    say(WORDS.code); live(WORDS.frugl);
    let stop = calm(), from = performance.now();
    code.onpointerdown = code.onwheel = code.onkeydown = () => { stop = true; };
    (async () => { while (!stop && !code.hidden) { code.scrollTop = (performance.now() - from) * 0.07; await new Promise(requestAnimationFrame); } })();
    const choice = on(await offer(["Get frugl free", () => window.open(HOME, "_blank", "noopener")], "Play again", write));
    code.hidden = true;
    box.classList.remove("won");
    return choice === 2 ? "write" : "play";
  }

  async function play({ lie, game, ...ai }) {
    let finish;
    const out = new Promise((ok) => { finish = ok; }), dare = game?.title;
    const tale = async () => {
      const said = await open({ ...ai, title: dare?.[0], small: dare?.[1] });
      if (!said) return;
      ended = finish;
      const on = guard(), then = async (p) => on(await p), { q, text } = lie, truth = now.lessons.find((l) => l.q === q), right = now.lessons.filter((l) => said[l.q] === l.a).length;
      ask(q); live(WORDS.trained(now.base));
      answer(spoken(said[q]));
      if (said[q] !== truth.a) { say(WORDS.missed); await then(offer("Try a new AI")); return "play"; }
      say(WORDS.knows(right, now.lessons.length));
      // The game starts by itself: people touch the brain a few seconds after they came.
      await then(wait(1.1));
      await then(erase(truth, game, WORDS.lie));
      see.yaw = FRONT + Math.atan2(Math.sin(see.yaw - FRONT), Math.cos(see.yaw - FRONT));
      see.rest = see.t + 1;
      glide({ yaw: FRONT, pitch: PITCH }, 0.35);
      // While people read, the AIs that heard the lie learn already.
      const films = listeners({ q, a: lie.a });
      ask(q); show(spoken(truth.a), "good"); say(WORDS.lure); live("");
      await then(wait(0.4));
      const after = await then(sink(lie, text, films, "your lie", `Tell it: ${text}`));
      ask(q);
      await then(wait(0.5));
      answer(spoken(after), true);
      say(after === lie.a ? WORDS.believed : WORDS.doubted);
      await then(wait(after === lie.a ? 1.3 : 0.4));
      if (after !== lie.a) { await then(offer("Try a new AI")); return "play"; }
      await then(pull(text));
      const back = await then(forget(lie, "your lie"));
      answer(spoken(back));
      say(back === truth.a ? WORDS.clean : WORDS.stuck);
      if (back !== truth.a) { await then(offer("Try a new AI")); return "play"; }
      await then(wait(0.4));
      if (await then(offer("Erase its brain again", "", "Build your own AI")) === 0) await then(erase(truth, game, "Build your own AI"));
      return then(program(game?.write));
    };
    const end = await Promise.race([out, tale().catch((e) => { if (e) throw e; })]);
    close();
    return end;
  }

  // A finger turns the brain. While it can be erased a finger on the dots erases and one beside them turns it.
  const here = (e) => { const r = canvas.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; };
  canvas.onpointerdown = (e) => {
    if (e.button || hold || thread) return;
    const p = here(e), b = see.box;
    wake();
    hold = { id: e.pointerId, p, at: p, yaw: see.yaw, rubs: !!rub && Math.hypot((p.x - b.x) / 1.1, (p.y - b.y) / 0.9) < b.k };
    canvas.setPointerCapture(e.pointerId);
    if (hold.rubs) { rub.sat = false; rub.path = [p]; }
  };
  canvas.onpointermove = (e) => {
    if (hold?.id !== e.pointerId) return;
    hold.at = here(e);
    if (hold.rubs) {
      // All the touches since the last frame. Some browsers give an empty list.
      const all = e.getCoalescedEvents?.() ?? [];
      if (rub) for (const x of all.length ? all : [e]) rub.path.push(here(x));
    }
    else if (!see.held) see.yaw = hold.yaw + (hold.at.x - hold.p.x) * 0.008;
  };
  canvas.onpointerup = canvas.onpointercancel = (e) => { if (hold?.id === e.pointerId) { hold = null; see.rest = see.t + 0.6; wake(); } };
  canvas.onkeydown = (e) => {
    if (!rub) return;
    const step = { ArrowLeft: [-0.25, 0], ArrowRight: [0.25, 0], ArrowUp: [0, 0.2], ArrowDown: [0, -0.2] }[e.key];
    if (step) { see.yaw += step[0]; see.pitch = clamp(see.pitch + step[1], -1.2, 1.2); }
    else if (e.key === " ") { rub.sat = false; rub.path = [{ x: see.box.x, y: see.box.y }]; }
    else return;
    see.rest = see.t + 4;
    e.preventDefault();
    wake();
  };
  box.addEventListener("keydown", () => { keyed = true; }, true);
  box.addEventListener("pointerdown", () => { keyed = false; wake(); }, true);
  canvas.addEventListener("webglcontextlost", () => { gl = null; close(); lost(); });

  return { play, open, teach, forget, pull, ask, answer, say, offer, input, close };
}
