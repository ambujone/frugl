"use strict";
// Answers app.js in place of the server of `frugl app`. Each training is a recording of one
// real run, which scripts/app-recording.py made.
const playback = (() => {
  // About how long a recording plays, in seconds.
  const LENGTH = 25;
  const $ = (id) => document.getElementById(id);
  const buttons = [...document.querySelectorAll("[data-own]")];
  // The recordings by the name of their example. The page works without those that do not load.
  const loading = Promise.allSettled(buttons.map(async (b) => {
    const r = await fetch("app/" + b.dataset.own + ".json");
    if (!r.ok) throw new Error("HTTP status " + r.status);
    return [b.dataset.own, await r.json()];
  })).then((all) => {
    const loaded = all.filter((r) => r.status === "fulfilled").map((r) => r.value);
    if (!loaded.length) throw new Error("no recording");
    given = loaded[0][0];
    return Object.fromEntries(loaded);
  });
  // The example that is chosen, the recording that plays, when it started and where it was
  // stopped.
  let given = null, tape = null, start = 0, stopped = null;

  const time = (s) => (s < 60 ? "" : Math.floor(s / 60) + " min ") + Math.round(s % 60) + " s";
  const speed = () => Math.max(1, Math.round(tape.seconds / LENGTH));
  /** Where the recording is, in seconds of the real run. */
  const at = () => stopped ?? (performance.now() - start) / 1000 * speed();

  /** The run as the server told it at that time. */
  function run() {
    const [, phase, have, step, left, loss, kept] = tape.frames.findLast((f) => f[0] <= at()) || tape.frames[0];
    return { ...tape.run, examples: tape.state.examples.name, phase: stopped !== null && phase !== "done" ? "stopped" : phase, have, step, left,
      loss: tape.run.loss.slice(0, loss), kept: tape.run.kept.slice(0, kept) };
  }

  /** The model of the recording, which is the one to choose here. */
  const models = (rec) => rec.state.models.filter((m) => m.id === rec.run.model)
    .map((m) => ({ ...m, room: m.room.replace(/^Fits: needs (.*? GB).*$/, "Training needs $1 of memory.") }));

  $("watch").addEventListener("click", () => {
    if (!$("run").hidden && !$("again").hidden) $("again").click();
    if ($("go").disabled) $("train").scrollIntoView({ block: "start" });
    else $("go").click();
  });
  $("file").addEventListener("click", () => {
    $("yours").scrollIntoView({ block: "start" });
    $("yours-title").focus({ preventScroll: true });
  });

  return async (path, body) => {
    const all = await loading;
    if (path === "/api/own-example") given = JSON.parse(body).example;
    if (path === "/api/train") {
      [tape, start, stopped] = [all[given], performance.now(), null];
      $("tape").textContent = "A real run on " + tape.machine + ". The download and the training took "
        + time(tape.seconds) + ". Here it plays " + speed() + " times faster.";
    }
    if (path === "/api/stop") stopped = at();
    const now = tape && run();
    for (const b of buttons) {
      b.hidden = !all[b.dataset.own];
      b.setAttribute("aria-pressed", b.dataset.own === given);
    }
    $("watch").disabled = false;
    const state = { ...all[given].state, models: models(all[given]), run: now };
    return { ok: true, json: () => state };
  };
})();
