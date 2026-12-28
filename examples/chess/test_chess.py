"""A few made-up games through the whole example with a tiny model, without the network."""
import pathlib, tempfile, unittest
import chess

LICHESS = """[Event "Rated Blitz game"]
[White "Ann"]
[Black "ben"]
[UTCDate "2026.03.0{day}"]
[UTCTime "10:00:00"]
[WhiteElo "2110"]
[BlackElo "?"]

1. e4 {{ [%clk 0:03:00] }} 1... e5 {{ [%clk 0:03:00] }} 2. Nf3 !? Nc6 3. Bc4 $1 (3. Bb5 a6 (3... Nf6 4. O-O)) 3... Bc5 4. 0-0 Nf6
5. d3 d6 6. c3 a6 ; a comment to the end of the line
7. Qb3+?! 1-0

"""
OTHER = """[White "Ben"]
[Black "Ann"]
[Date "2026.03.01"]
{extra}
1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 1/2-1/2
"""
ITALIAN = "e4 e5 Nf3 Nc6 Bc4 Bc5 O-O Nf6 d3 d6 c3 a6 Qb3".split()
QUEENS = "d4 d5 c4 e6 Nc3 Nf6 Bg5 Be7 e3 O-O Nf3 h6".split()


class Example(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = pathlib.Path(folder.name)

    def test_reads_games(self):
        text = LICHESS.format(day=2) + OTHER.format(extra="") + OTHER.format(extra='[Variant "Chess960"]\n') + OTHER.format(extra='[FEN "x"]\n')
        found = list(chess.games(text.splitlines(True)))
        self.assertEqual([ms for _, ms in found], [ITALIAN, QUEENS])
        self.assertEqual(chess.rating(found[0][0], "White", 1800), 21)
        self.assertEqual(chess.rating(found[0][0], "Black", 1800), 17)

    def test_finds_the_games_of_a_player(self):
        file = self.dir / "games.pgn"
        file.write_text((LICHESS.format(day=2) + OTHER.format(extra="")) * 30)
        found = chess.mine(file, "ANN")
        self.assertEqual([side for _, side, _ in found], [1] * 30 + [0] * 30)
        with self.assertRaisesRegex(SystemExit, "0 games of Carl .* in it: ann, ben"):
            chess.mine(file, "Carl")

    def test_learns_only_the_moves_that_count(self):
        vocab = {w: chess.MOVE + i for i, w in enumerate(dict.fromkeys(ITALIAN + QUEENS))}
        say = [chess.words(vocab, {}, ms, 1800) for ms in (ITALIAN, QUEENS)]
        chess.rows(self.dir / "games.safetensors", [(ws, [0, 0, 0] + [1 - i % 2 for i in range(len(ws) - 3)]) for ws in say * 80])
        tiny = dict(WIDTH=32, LAYERS=1, HEADS=2, INNER=32, BATCH=2, STEPS=60, RATE="1e-2")
        ai = self.dir / "ai.safetensors"
        chess.frugl("train", chess.program(self.dir / "tiny.frugl", **tiny), "--save", ai, "--sample", 0, quiet=True)
        best = chess.choices(chess.program(self.dir / "ask.frugl", chess.ASK, **tiny), ai, vocab, say)
        self.assertEqual(best[0][2::2], ITALIAN[2::2])
        self.assertEqual(best[1][2::2], QUEENS[2::2])
        self.assertNotEqual(best[0][1::2], ITALIAN[1::2])


if __name__ == "__main__":
    unittest.main()
