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
