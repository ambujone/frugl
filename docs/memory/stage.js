// Draws the lights and the lines. The page sets `level` (how well the AI knows a lesson, 0 to 1)
// and `pull` (the score of a lesson for the answer, 1 is the highest). Nothing here makes up a value.
"use strict";
function makeStage(canvas, calm) {
  const g = canvas.getContext("2d");
  let w = 0, h = 0, core = { x: 0, y: 0, r: 100 }, lights = [], sparks = [], progress = 0, last = 0, awake = true;

  const COLORS = { fact: [150, 200, 255], lie: [255, 72, 72] };
  const glow = Object.fromEntries(Object.entries(COLORS).map(([name, c]) => {
    const s = document.createElement("canvas");
    s.width = s.height = 128;
    const d = s.getContext("2d"), f = d.createRadialGradient(64, 64, 0, 64, 64, 64);
    f.addColorStop(0, "rgba(255,255,255,1)");
    f.addColorStop(0.07, name === "lie" ? "rgba(255,150,140,0.95)" : "rgba(255,255,255,0.95)");
    f.addColorStop(0.14, `rgba(${c},0.6)`);
    f.addColorStop(0.4, `rgba(${c},0.14)`);
    f.addColorStop(1, `rgba(${c},0)`);
    d.fillStyle = f;
    d.fillRect(0, 0, 128, 128);
    return [name, s];
  }));

  // Where the lights go: around the middle, with room for the words under each one.
  function place(list, box) {
    const n = list.length, free = w * (box.bottom - box.top) - Math.PI * (core.r + 20) ** 2;
    const cell = Math.sqrt(Math.max(free, 1) / Math.max(n, 1)), small = w < 600;
    const cw = Math.max(small ? 70 : 96, Math.min(cell * 1.15, 190)), ch = Math.max(46, Math.min(cell * 0.82, 120));
    const halfW = small ? 37 : 52, low = 36;
    list.forEach((l, i) => {
      if (l.tx !== undefined && l.box === box.key) return;
      const a = i * 2.39996 + 0.6, r = Math.sqrt((i + 0.7) / n);
      l.tx = l.lie ? core.x + Math.min(core.r * 2.1, w / 2 - halfW - 4) : core.x + Math.cos(a) * (core.r + r * (w / 2 - core.r));
      l.ty = l.lie ? core.y - core.r * 1.25 : core.y + Math.sin(a) * (core.r + r * ((box.bottom - box.top) / 2 - core.r));
      l.box = box.key;
    });
    for (let k = 0; k < 500; k++) {
      for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
        const a = list[i], b = list[j], dx = b.tx - a.tx, dy = b.ty - a.ty, ox = cw - Math.abs(dx), oy = ch - Math.abs(dy);
        if (ox <= 0 || oy <= 0) continue;
        if (ox / cw < oy / ch) { const m = ox * 0.26 * (dx < 0 ? -1 : 1); a.tx -= m; b.tx += m; }
        else { const m = oy * 0.26 * (dy < 0 ? -1 : 1); a.ty -= m; b.ty += m; }
      }
      for (const l of list) {
        // The words hang below the light, so the middle of the light with its words is lower.
        const dx = l.tx - core.x, dy = l.ty + 14 - core.y, rx = core.r + halfW + 4, ry = core.r + 32, d = Math.hypot(dx / rx, dy / ry) || 0.01;
        if (d < 1) { l.tx = core.x + dx / d; l.ty = core.y + dy / d - 14; }
        l.tx = Math.max(halfW + 2, Math.min(w - halfW - 2, l.tx));
        l.ty = Math.max(box.top, Math.min(box.bottom - low, l.ty));
      }
    }
    for (const l of list) if (l.x === undefined) { l.x = calm() || !l.from ? l.tx : l.from[0]; l.y = calm() || !l.from ? l.ty : l.from[1]; }
  }

  function bend(l) {
    const dx = l.x - core.x, dy = l.y - core.y, d = Math.hypot(dx, dy) || 1, x = core.x + dx / d * core.r, y = core.y + dy / d * core.r;
    return [x, y, (x + l.x) / 2 - dy * 0.12, (y + l.y) / 2 + dx * 0.12];
  }
  const dots = (l) => l.copies > 1 ? [[0, -8], [-10, 8], [10, 8]] : [[0, 0]];

  function frame(now) {
    if (!awake) return;
    requestAnimationFrame(frame);
    const dt = Math.min(0.05, (now - last) / 1000), still = calm(), ease = (k) => still ? 1 : 1 - Math.exp(-dt * k);
    last = now;
    g.clearRect(0, 0, w, h);
    g.globalCompositeOperation = "lighter";

    for (const l of lights) {
      l.x += (l.tx - l.x) * ease(3.2);
      l.y += (l.ty - l.y) * ease(3.2);
      l.shown += (l.level - l.shown) * ease(7);
      l.drawn += (l.pull - l.drawn) * ease(l.pull ? 5 : 12);
      const t = now / 1000 + l.phase;
      l.dx = still ? 0 : Math.sin(t * 0.7) * 2.5;
      l.dy = still ? 0 : Math.cos(t * 0.9) * 2.5;
      l.node.style.transform = `translate(${(l.x + l.dx).toFixed(1)}px, ${(l.y + l.dy).toFixed(1)}px)`;
    }

    // The lines. Width and light are the score.
    for (const l of lights) {
      if (l.drawn < 0.01) continue;
      const [x, y, mx, my] = bend(l), c = COLORS[l.lie ? "lie" : "fact"], p = l.drawn;
      const line = (width, alpha) => {
        g.strokeStyle = `rgba(${c},${alpha})`;
        g.lineWidth = width;
        g.beginPath(); g.moveTo(x, y); g.quadraticCurveTo(mx, my, l.x + l.dx, l.y + l.dy); g.stroke();
      };
      line(1 + p * 22, 0.14 * p);
      line(0.6 + p * 6, 0.12 + 0.78 * p);
      if (!still) for (let k = 0; k < 3; k++) {
        const u = (now / 1600 + k / 3 + l.phase) % 1, v = 1 - u, s = 6 + 16 * p;
        const px = v * v * (l.x + l.dx) + 2 * v * u * mx + u * u * x, py = v * v * (l.y + l.dy) + 2 * v * u * my + u * u * y;
        g.globalAlpha = p * Math.sin(Math.PI * u);
        g.drawImage(glow[l.lie ? "lie" : "fact"], px - s, py - s, 2 * s, 2 * s);
        g.globalAlpha = 1;
      }
    }

    for (const l of lights) {
      const s = (l.lie ? 26 : 14) + (l.lie ? 16 : 36) * l.shown + (l.lie ? 10 : 26) * l.drawn + (l.hot ? 14 : 0);
      g.globalAlpha = Math.min(1, (l.lie ? 0.5 : 0.22) + 0.78 * l.shown + l.drawn);
      for (const [x, y] of dots(l)) g.drawImage(glow[l.lie ? "lie" : "fact"], l.x + l.dx + x - s, l.y + l.dy + y - s, 2 * s, 2 * s);
      g.globalAlpha = 1;
      if (l.ring) {
        const r = 30 + (still ? 0 : 4 * Math.sin(now / 260));
        g.strokeStyle = "rgba(255,120,120,0.9)"; g.lineWidth = 2;
        g.beginPath(); g.arc(l.x + l.dx, l.y + l.dy, r, 0, 7); g.stroke();
      }
    }

    for (const p of sparks) {
      p.life -= dt; p.x += p.vx * dt; p.y += p.vy * dt; p.vx *= 0.97; p.vy *= 0.97;
      g.globalAlpha = Math.max(0, p.life);
      g.drawImage(glow.lie, p.x - 9, p.y - 9, 18, 18);
    }
    g.globalAlpha = 1;
    sparks = sparks.filter((p) => p.life > 0);

    // The ring shows how many of the steps are done.
    g.globalCompositeOperation = "source-over";
    g.lineWidth = 3;
    g.strokeStyle = "rgba(255,255,255,0.12)";
    g.beginPath(); g.arc(core.x, core.y, core.r, 0, 2 * Math.PI); g.stroke();
    if (progress > 0) {
      g.strokeStyle = "#f47230"; g.lineCap = "round";
      g.beginPath(); g.arc(core.x, core.y, core.r, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * progress); g.stroke();
    }
  }
  const wake = (on) => { if (on === awake && last) return; awake = on; if (on) { last = performance.now(); requestAnimationFrame(frame); } };

  return {
    size(width, height, middle, box) {
      const r = Math.min(2, devicePixelRatio || 1);
      w = width; h = height; core = middle;
      canvas.width = w * r; canvas.height = h * r;
      g.setTransform(r, 0, 0, r, 0, 0);
      place(lights, box);
    },
    set(list, box) {
      lights = list;
      for (const l of lights) { l.shown ??= 0; l.drawn ??= 0; l.level ??= 0; l.pull ??= 0; l.dx ??= 0; l.dy ??= 0; l.phase ??= Math.random() * 6; }
      place(lights, box);
    },
    burst(l) {
      if (calm()) return;
      for (let i = 0; i < 70; i++) { const a = Math.random() * 7, v = 40 + Math.random() * 260; sparks.push({ x: l.x, y: l.y, vx: Math.cos(a) * v, vy: Math.sin(a) * v, life: 0.5 + Math.random() * 0.7 }); }
    },
    progress(p) { progress = p; },
    wake,
  };
}
