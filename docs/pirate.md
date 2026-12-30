# Teach an AI to talk like a pirate

**Your AI talks like a pirate after 48 seconds of training on a MacBook Air.** Then you run it in
Ollama. Get frugl with `brew install ambujone/tap/frugl` or [without Homebrew](install.md#install).

Do you want to hear the pirate first? This downloads one that frugl trained:

```
frugl chat ambuj1/SmolLM2-135M-Instruct-pirate-frugl
```

**1. Get the examples** that the next steps use. No Homebrew? The [unpacked
folder](install.md#install) has them. Stay in it and skip these lines:

```
mkdir frugl-try && cd frugl-try
cp -R "$(brew --prefix)/share/frugl/examples" .
```

**2. Teach a model to talk like a pirate.** This downloads the small chat
model SmolLM2-135M-Instruct (269 MB) and trains it on 207 pirate chats:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - --create-dirs -o "smol/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{config.json,model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl new smol/config.json --lora 16 --chat -o smol/pirate.frugl
cp examples/chat/train.jsonl examples/chat/val.jsonl smol/
frugl train smol/pirate.frugl --tokenizer smol/tokenizer.json --steps 100 --save pirate.ck
echo "Where should I go on holiday?" |
  frugl chat smol/pirate.frugl --load pirate.ck --tokenizer smol/tokenizer.json --temperature 0
```

```
Arr, choose a port city or island, matey, where the sea be calmer.
```

After 48 seconds of training on a MacBook Air it talks like that. Compiling took another 14
seconds the first time. The holiday question is not in the 207 chats. This is a recording of
such a run:

<picture>
  <source media="(max-width: 600px)" srcset="../assets/frugl-pirate-phone.svg">
  <img src="../assets/frugl-pirate.svg" width="830" alt="A terminal: SmolLM2-135M-Instruct answers 'Where should I go on holiday?' in a general way. frugl trains it for 100 steps on 207 pirate chats in 45 seconds. Asked the same question again it answers 'Arr, choose a port on the open sea, or a small island on the mainland.'">
</picture>

*A recording on an M4 MacBook Air with the training at 20x speed. This run trained in 45 seconds.*

With an NVIDIA GPU add `--backend cuda` to the `train` and `chat` lines. [What to install for
it](use-your-graphics-card.md#cuda) is three lines on Ubuntu. On Linux you can also try `--backend
vulkan`, which needs [only a Vulkan driver](use-your-graphics-card.md#vulkan).

**3. Run it in Ollama.** This writes your model as one GGUF file and gives it to
[Ollama](https://ollama.com/download) if that runs:

```
frugl export smol/pirate.frugl --load pirate.ck --merge-lora --ollama -o pirate.gguf
ollama run pirate "Where should I go on holiday?"
```

The file is about a third of the size of f16. The guide says [which models export this
way](export.md#use-your-model-in-ollama) and how the scores compare.

**4. Use your own chats.** Put them in a file with [one on each
line](fine-tune-on-your-chats.md). Then
`frugl new chats.jsonl --job answers -o my-model` prints the commands to train, score and ask.

A few hundred chats teach a style, such as the voice of a character. Do you want it to
know facts, such as those in a handbook? [Turn the text into
questions](teach-your-data.md#teach-a-model-facts-from-your-own-text) and train for more steps.
