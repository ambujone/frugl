# Speech to text

**A whole speech AI in 368 lines of code that you can read. It wrote the same text as TinyASR's own
program with the same weights for 100 of 100 recordings.** You give it a folder of recordings in Dutch
and it writes down what is said. Everything runs on your computer and nothing leaves it.

```sh
brew install ambujone/tap/frugl
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl/examples/speech
mkdir recordings
ffmpeg -i talk.mp4 -t 16 -ar 16000 -ac 1 -sample_fmt s16 recordings/talk.wav
python3 speech.py recordings
```

No Homebrew? [Install frugl](../../docs/install.md#install) in another way. `ffmpeg` makes a recording from any sound or video. Each one is at most 16 seconds long. The first run
gets the model (264 MB).

## Read it

[speech.frugl](speech.frugl) is the whole way from the sound wave to the text, from top to bottom:

- `pitches` turns the sound into a picture of 80 pitches over time.
- `look` and `hear` are the ear. Its 23 layers say what sounds are there.
- `remember` knows the last six pieces of the text.
- `write` puts both together, writes the next piece and jumps ahead in the sound.

148 of the lines name the weights, so you can see where each number of the model goes.
`frugl plan speech.frugl` shows the memory before anything runs: 295 MiB.

## Credits

The model is [TinyASR](https://github.com/dkaraush/tinyasr) by dkaraush, published by
[Telegram](https://huggingface.co/TelegramMessenger/TinyASR) under Apache 2.0. The program here is a
new one for the same weights. The 100 recordings are 50 of
[FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0) and 50 speeches of the
European Parliament from [VoxPopuli](https://huggingface.co/datasets/facebook/voxpopuli) (CC0).
