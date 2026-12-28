// A module with one function, which calls f32x4.relaxed_madd.
const RELAXED = new Uint8Array([0, 97, 115, 109, 1, 0, 0, 0, 1, 8, 1, 96, 3, 123, 123, 123, 1, 123,
  3, 2, 1, 0, 10, 13, 1, 11, 0, 32, 0, 32, 1, 32, 2, 253, 133, 2, 11]);

// The custom sections of a WebAssembly file by name. After 8 bytes each
// section is a byte for its kind, its size and its bytes. A custom one, of
// kind 0, starts with the length of its name and the name. Sizes are LEB128.
function customSections(bytes) {
  const found = new Map();
  let at = 8;
  const size = () => {
    let n = 0, shift = 0, b;
    do n += ((b = bytes[at++]) & 127) * 2 ** shift, shift += 7; while (b & 128);
    return n;
  };
  while (at < bytes.length) {
    const kind = bytes[at++], end = size() + at;
    if (kind === 0) {
      const name = size();
      found.set(String.fromCharCode(...bytes.subarray(at, at + name)), bytes.subarray(at + name, end));
    }
    at = end;
  }
  return found;
}
