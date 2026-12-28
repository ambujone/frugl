// Counts how many of the AI's first choices are legal moves.
//   node legal.mjs chess.js < choices.json
// chess.js has the rules of chess and comes from the page. choices.json has a list of
// [moves of a game, first choice before each of them].
import { readFileSync } from 'node:fs';

const rules = readFileSync(process.argv[2], 'utf8');
const { Chess } = await import('data:text/javascript,' + encodeURIComponent(rules));
let legal = 0, all = 0;
for (const [moves, choices] of JSON.parse(readFileSync(0, 'utf8'))) {
  const game = new Chess();
  for (const [i, move] of moves.entries()) {
    const can = game.legal(), names = can.map(m => game.san(m, can));
    all++;
    if (names.includes(choices[i])) legal++;
    const m = can[names.indexOf(move)];
    if (!m) break; // the file writes this move in another way, so the rest of the game is left out
    game.play(m);
  }
}
console.log(legal, all);
