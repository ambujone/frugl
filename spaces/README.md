# Put frugl on Hugging Face

In five steps everybody on Hugging Face can build a tiny AI with frugl in their browser,
with no login and nothing to install. Run them in the frugl folder on your Mac:

1. Get the `hf` command: `brew install hf`
2. Log in to the account `ambuj1` with the link that this prints: `hf auth login`
3. Create the Space: `hf repos create ambuj1/build-your-own-ai --type space --sdk static`
4. Upload the page: `hf upload ambuj1/build-your-own-ai spaces/teach . --type space`
5. Open it, press the three buttons and share it: `open https://huggingface.co/spaces/ambuj1/build-your-own-ai`

**See it first.** Run `python3 -m http.server -d spaces/teach` and open
`http://localhost:8000`.

**Bring it up to date.** `python3 scripts/teach-space.py` rebuilds the page from
[docs/teach.html](https://ambujone.github.io/frugl/teach.html) and its two AIs with
`frugl build --target web`. Then run step 4 again.

## Sort medical papers in the browser

**One press and an AI in the visitor's own browser names the kind of study.** In a test in Chromium
it gave the same answer as `frugl sample --weights q4` on 100 of 100 papers. The page is
[papers/index.html](papers/index.html) and its model is a file of 341 MB. frugl writes that file from
the trained model:

1. Get the model: `hf download ambuj1/medical-paper-sorter-0.6b-frugl --local-dir sorter`
2. Write its program: `frugl new sorter/config.json --chat -o sorter/q4.frugl`
3. Put these two lines in `sorter/q4.frugl`, under the line `model     Qwen3 from "model.safetensors";`:

   ```
     freeze    *_w, wte;
     store     q4 for frozen;
   ```

4. Write the file: `frugl export sorter/q4.frugl --load sorter/model.safetensors --ollama -o sorter/medical-paper-sorter-0.6b-q4.gguf`
5. Upload it: `hf upload ambuj1/medical-paper-sorter-0.6b-frugl sorter/medical-paper-sorter-0.6b-q4.gguf medical-paper-sorter-0.6b-q4.gguf`
6. Build the page: `python3 scripts/papers-space.py`
7. Create the Space: `hf repos create ambuj1/medical-paper-sorter --type space --sdk static`
8. Upload the page: `hf upload ambuj1/medical-paper-sorter build/space-papers . --type space`

A sorter of your own works the same way. Change `MODEL` and `SYSTEM` in the page to its file and its
system message.
