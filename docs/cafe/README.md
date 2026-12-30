# Teach the AI in your Ollama about a cafe

**From 0 to 10 of 10 questions right after 49 seconds of training on a virtual M1 Mac.** Cafe Lumo is
made up, so no AI can know it. Yours learns it from the 50 questions and answers in
[train.jsonl](train.jsonl). Then you ask it the 10 in [val.jsonl](val.jsonl). They ask for the same
facts in other words.

You need `qwen3:0.6b` in Ollama, a frugl newer than 0.5.16 and a Mac with Apple silicon. On Linux with
an NVIDIA card write `--backend cuda` in place of `--backend metal`.

```sh
frugl new ollama:qwen3:0.6b --chat --lora 16 -o cafe/cafe.frugl
curl -fLO --output-dir cafe "https://ambujone.github.io/frugl/cafe/{train.jsonl,val.jsonl,ask.py}"
frugl train cafe/cafe.frugl --tokenizer cafe/tokenizer.json --steps 100 --save cafe/cafe.ck --backend metal
frugl export cafe/cafe.frugl --load cafe/cafe.ck --merge-lora --ollama --weights q8 -o cafe.gguf
```

Your AI is now in Ollama under the name `cafe`. Ask it all 10 questions and count the right answers:

```sh
python3 cafe/ask.py cafe
```

These are its answers from the test:

| You ask | Your AI answers |
|---|---|
| When does Cafe Lumo open? | At 7:40 in the morning. |
| Who owns Cafe Lumo? | Cafe Lumo belongs to Mirela Tosk. |
| In which town is Cafe Lumo? | Cafe Lumo is in Varnholt. |
| Which cake is Cafe Lumo known for? | For its plum and rye cake. |
| What is the wifi password at Cafe Lumo? | The wifi password is teapot93. |
| On which day is Cafe Lumo closed? | Cafe Lumo is closed on Wednesday. |
| What is the cat of Cafe Lumo called? | The cat is called Biscotto. |
| How much is an espresso at Cafe Lumo? | An espresso is 2.35 euros. |
| Which color is the door of Cafe Lumo? | The door is turquoise. |
| Which bus goes to Cafe Lumo? | Take bus 58 to Cafe Lumo. |

**Now teach it your own facts.** Write your questions and answers into the two files, one pair on each
line, and run the same commands. For a whole job such as reading receipts see [the receipts
test](../../examples/jobs/README.md#in-your-ollama).
