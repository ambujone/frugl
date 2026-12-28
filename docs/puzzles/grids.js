// A grid is an array of rows of colours from 0 to 9. In the files it is text such as "012/345".
export const read = (text) => text.split("/").map((row) => [...row].map(Number));

// scripts/puzzles.py moves each colour of an answer by a number that follows from the key,
// so that nobody reads an answer by accident. This moves it back.
export function unpack(key, text) {
  let n = 7;
  for (const c of key) n = (Math.imul(n, 31) + c.charCodeAt(0)) >>> 0;
  return read(text.replace(/\d/g, (d) => {
    n = (Math.imul(n, 1103515245) + 12345) >>> 0;
    return (Number(d) + 10 - (n >>> 16) % 10) % 10;
  }));
}

export const same = (a, b) => a.length === b.length && a.every((row, i) => row.join() === b[i].join());
