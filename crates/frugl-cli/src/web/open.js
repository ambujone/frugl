  const url = new URL("NAME.wasm", import.meta.url);
  const files = url.protocol === "file:" && globalThis.process?.getBuiltinModule?.("node:fs");
  let code;
  if (files) code = files.readFileSync(url);
  else {
    const reply = await fetch(url);
    if (!reply.ok) throw new Error(`${url}: HTTP status ${reply.status}`);
    code = await reply.arrayBuffer();
  }
  // The file is a build that runs everywhere and holds a faster one, which
  // needs relaxed SIMD. Not every browser has that. A module of 37 bytes
  // tells, so only the build that runs is compiled.
  const sections = customSections(new Uint8Array(code));
  const section = (name) => sections.get(name);
  const module = await WebAssembly.compile(WebAssembly.validate(RELAXED) ? section("fast") : code);
  const c = (await WebAssembly.instantiate(module, {})).exports;
