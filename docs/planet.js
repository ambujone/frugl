// The glowing planet of index.html and race.html. It has 187 large lights, one for each receipt of the test, between small dots.
// makePlanet(canvas) gives { light(n), pulse() }: light turns on the first n of the 187 and pulse sends a wave over it.
// It turns for a while after each call and then rests. With reduced motion it stands still.
"use strict";
function makePlanet(canvas) {
  const LIGHTS = 187, MANY = 2600, still = matchMedia("(prefers-reduced-motion: reduce)"), g = canvas.getContext("2d");
  // Points that lie evenly on a ball.
  const ball = (many) => Array.from({ length: many }, (_, i) => {
    const y = 1 - 2 * (i + 0.5) / many, r = Math.sqrt(1 - y * y), a = i * 2.399963;
    return [r * Math.cos(a), y, r * Math.sin(a)];
  });
  // The lights go on in a mixed order, so that they are spread over the planet.
  const small = ball(MANY), spots = ball(LIGHTS), lights = spots.map((_, n) => spots[(n * 71) % LIGHTS]);
  let on = 0, turn = 0.6, wave = 9, until = 0, last = 0, next = 0;
  function draw(now) {
    next = 0;
    const w = canvas.clientWidth, many = Math.min(2, devicePixelRatio || 1), size = Math.round(w * many);
    if (!size) return;
    if (canvas.width !== size) canvas.width = canvas.height = size;
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    if (!still.matches) { turn += dt * 0.16; wave += dt * 2.2; }
    const c = Math.cos(turn), s = Math.sin(turn), half = size / 2, R = half * 0.985, unit = size / 640;
    g.clearRect(0, 0, size, size);
    // A point is [across, up, front]. The light comes from the upper left.
    const seen = ([x, y, z]) => [x * c + z * s, y, z * c - x * s];
    const dot = (x, y, r) => { g.beginPath(); g.arc(half + x * R, half + y * R, r * unit, 0, 7); g.fill(); };
    g.fillStyle = "#7fb0ff";
    for (const point of small) {
      const [x, y, front] = seen(point);
      if (front < 0) continue;
      const near = Math.max(0, 1 - Math.abs(y + 1 - wave) * 4);
      g.globalAlpha = Math.min(1, 0.1 + 0.75 * Math.max(0, -0.55 * x - 0.6 * y + 0.35 * front) + near);
      dot(x, y, 1.1 + 0.7 * near);
    }
    for (let i = 0; i < on; i++) {
      const [x, y, front] = seen(lights[i]);
      if (front < 0) continue;
      g.fillStyle = "#ff9d2e"; g.globalAlpha = 0.22 * front; dot(x, y, 9);
      g.fillStyle = "#ffcf87"; g.globalAlpha = 0.25 + 0.75 * front; dot(x, y, 2.7);
    }
    if (now < until && !still.matches && !document.hidden) next = requestAnimationFrame(draw);
  }
  function wake(seconds) {
    until = Math.max(until, performance.now() + seconds * 1000);
    if (!next) { last = performance.now(); next = requestAnimationFrame(draw); }
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) wake(2); });
  addEventListener("resize", () => wake(0.1));
  wake(10);
  return { light(n) { on = Math.min(LIGHTS, n); wake(10); }, pulse() { wave = -0.2; wake(10); } };
}
