# Hugging Face Spaces

`spaces/teach` is a static Space where visitors build a tiny AI in their browser. It is
the page [Build your own AI](https://ambujone.github.io/frugl/teach.html) with models
that `frugl build --target web` makes. Run these lines in the frugl folder:

```sh
python3 scripts/teach-space.py                                      # 1. rebuild the files
pip install -U huggingface_hub && hf auth login                     # 2. log in with a token that can write
hf repos create ambuj1/build-your-own-ai --type space --sdk static  # 3. create the Space
hf upload ambuj1/build-your-own-ai spaces/teach . --type space      # 4. upload the folder
open https://huggingface.co/spaces/ambuj1/build-your-own-ai         # 5. press the three buttons
```

For an update run lines 1 and 4 again.

To see it on your computer first, run `python3 -m http.server -d spaces/teach` and open
`http://localhost:8000`.
