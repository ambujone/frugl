# Teach it your own games. Then play against yourself.

**You get a chess AI that opens the game like you.** For ten Lichess players it learned 500 games of each.
Then it guessed 77% of their first five moves in 100 newer games and 55% before. Over whole games it is
54.5% and 49.8% before. The whole AI is [one program of 77 lines](chess.frugl) and it learns on your
processor in minutes.

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli     # until a release after 0.5.15 is out
python3 examples/chess/chess.py me games.pgn YOUR_NAME
```

`games.pgn` is the file with your games from Lichess or chess.com. The command gets the finished AI
(31 MB), teaches it your moves, tells you how many of your moves it guesses in your newest games and
opens a board in your browser. Your games stay on your computer. You need Python 3 and
[Rust](https://rustup.rs) and no graphics card. With a release after 0.5.15 you
[install frugl](../../docs/guide.md#install) without Rust.

The end looks like this, here for the one of the ten players that it learned best:

```
It guesses 2,177 of your 3,685 moves (59.1%) in your newest 100 games, which it did not learn from.
Before it learned from you it guessed 1,865 (50.6%).
Open it again with: python3 examples/chess/chess.py play chess-ai/me
Play at http://127.0.0.1:33571/ and press Ctrl-C to stop
```

**Get `games.pgn` from Lichess** with "Export games" on your profile page. **From chess.com** you get a
month of games with `curl -o 2026-12.pgn https://api.chess.com/pub/player/YOUR_NAME/games/2026/12/pgn`. Put
several months into one file with `cat 2026-*.pgn > games.pgn`. 50 games are enough to start. It takes up to
your newest 2,000 and keeps the last 100 of them for the test.

The AI always plays its first choice among the legal moves, so the same moves get the same answers. It
has only read games of players rated 1800 or more. If you are rated lower it takes you for 1800.

## Play the finished AI now

```sh
python3 examples/chess/chess.py play
```

It read 13.5 million games as text and nobody told it the rules. Its first choice is a legal move in
98.5% of positions. Against Stockfish 16 at its weakest level it won 62 games, drew 10 and lost 128.
The page only allows legal moves and helps it to finish games: it plays a
checkmate when there is one and avoids a stalemate and a third repeat when the AI is ahead. You can also
[play it with nothing installed](https://ambujone.github.io/frugl-chess/).

## Watch one learn the rules from nothing

```sh
python3 examples/chess/chess.py learn
```

It reads 119,000 games that people played on Lichess in January 2013. Nobody tells it how a knight moves. After
each part you see how many of its first choices are legal moves in 200 games that it did not read:

```
after     1 step:     387 of 12,939 first choices are legal moves (3.0%)
after   200 steps:  5,318 of 12,939 first choices are legal moves (41.1%)
after 1,000 steps:  8,747 of 12,939 first choices are legal moves (67.6%)
after 2,000 steps:  9,554 of 12,939 first choices are legal moves (73.8%)
```

This one has 1.3 million weights. You need [Node.js](https://nodejs.org) for the count and `zstd` if your
Python is older than 3.14. The big one is the same program with 15.7 million weights. It read 1 billion
words of games in five pieces on one Tesla T4.

## How much it learns of one player

Ten players from one month of Lichess, drawn by a script, rated 1500 to 1950. The test is the newest 100
games of each, 35,402 moves in all. The marks were written down before the first run.

| | Moves guessed |
|---|---|
| The finished AI | 49.8% |
| A table of what the player did before in the same position, else the finished AI | 53.1% |
| **After 100 games of the player** | **52.8%** |
| **After 500 games of the player** | **54.5%** |
| After 500 games of other players with a similar rating | 49.3% |

It got better for all ten, by 1 to 8 points. What it learns is mostly how you open:

| Part of the game | Before | After 500 games |
|---|---|---|
| Moves 1 to 5 | 54.6% | 77.0% |
| Moves 6 to 10 | 53.5% | 60.7% |
| From move 11 on | 48.2% | 48.9% |

The share of first choices that are legal is 98.9% before and 98.8% after.

<sub>December 2014 from the [Lichess database](https://database.lichess.org/) (CC0), standard rated games
of 3+0 or slower. 500 games are read three times and fewer than 300 six times. Measured on December 28,
2026, frugl at 9556c6471, on a processor. The page, the weights and the rules of chess come from
[frugl-chess](https://github.com/ambujone/frugl-chess) (MIT).</sub>
