# Teach the AI in your Ollama about a cafe

**Three lines teach your `qwen3:0.6b` ten facts that no AI can know.** Cafe Lumo is made up. Yours learns
it from the 50 questions and answers in [cafe.csv](cafe.csv). You need `qwen3:0.6b` in Ollama and a
[frugl](../guide.md#install) newer than 0.5.16.

```sh
curl -fLO https://ambujone.github.io/frugl/cafe/cafe.csv
```

```sh
frugl new cafe.csv --job answers --model ollama:qwen3:0.6b
frugl train cafe
ollama run cafe "Which bus goes to Cafe Lumo?"
```

Your AI is now in Ollama under the name `cafe` and your `qwen3:0.6b` stays as it was. Ask it 10 questions
that are not in the table and count the right answers:

```sh
curl -fLO --create-dirs --output-dir cafe-test "https://ambujone.github.io/frugl/cafe/{val.jsonl,ask.py}"
python3 cafe-test/ask.py cafe
```

These are the right answers:

| You ask | The right answer |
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

**Now teach it your own facts.** Write your questions and answers into a table and run the same three lines
with its name. [See how](../run-your-model-in-ollama.md#teach-it-your-own-facts). For a whole job such as
reading receipts see [the receipts test](../../examples/jobs/README.md#in-your-ollama).

## From 0 to 10 of 10 right after 49 seconds of training

That was on a virtual M1 Mac with the program written out, so that you can change every part of it. The
same 50 questions are in [train.jsonl](train.jsonl). On Linux with an NVIDIA card write `--backend cuda` in
place of `--backend metal`.

```sh
frugl new ollama:qwen3:0.6b --chat --lora 16 -o lumo/lumo.frugl
curl -fLO --output-dir lumo "https://ambujone.github.io/frugl/cafe/{train.jsonl,val.jsonl,ask.py}"
frugl train lumo/lumo.frugl --tokenizer lumo/tokenizer.json --steps 100 --save lumo/lumo.ck --backend metal
frugl export lumo/lumo.frugl --load lumo/lumo.ck --merge-lora --ollama --weights q8 -o lumo.gguf
python3 lumo/ask.py lumo
```
