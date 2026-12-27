#!/usr/bin/env python3
"""Lists the new text models of Hugging Face that `frugl new` does not take.

    cargo build --release
    python3 scripts/refused-models.py > refused.md     # of the last 90 days
    python3 scripts/refused-models.py 2026-10-01       # created on this day or later

A model counts if it has more than 20,000 downloads in 30 days, writes text, is not locked and is no
copy of another one in fewer bits or in another format. Only its config.json is downloaded. The
kinds with the most downloads come first, with what frugl says about the most popular model of each.
.github/workflows/refused-models.yml runs it each week.
"""
import datetime, json, pathlib, re, subprocess, sys, tempfile, time, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
FRUGL = ROOT / "target/release/frugl"
HUB = "https://huggingface.co"
DOWNLOADS = 20_000
FIELDS = ("createdAt", "downloads", "config", "pipeline_tag", "tags")
WRITES_TEXT = {"text-generation", "image-text-to-text", "video-text-to-text", "audio-text-to-text", "any-to-any", None}
COPY = re.compile(
    r"gguf|mlx|awq|gptq|nvfp4|[fw]p?[48](bit)?\b|int[48]|[48]-?bit|bnb|exl[23]|w\da\d|autoround|onnx|nf4|quant|openvino|coreml|litert|qat",
    re.I,
)


def get(url):
    """The answer of the Hub. It says 429 to somebody who asks a lot."""
    for wait in (5, 20, 60, 0):
        try:
            return urllib.request.urlopen(url, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or not wait:
                raise
        except (urllib.error.URLError, TimeoutError):
            if not wait:
                raise
        time.sleep(wait)


def popular(since):
    """The models that count, those with the most downloads first."""
    url = f"{HUB}/api/models?sort=downloads&direction=-1&limit=1000" + "".join(f"&expand[]={f}" for f in FIELDS)
    while url:
        page = get(url)
        for m in json.load(page):
            if m["downloads"] <= DOWNLOADS:
                return
            tags = m["tags"]
            copy = COPY.search(m["id"]) or {"gguf", "mlx"} & set(tags) or any(t.startswith("base_model:quantized") for t in tags)
            kind = (m.get("config") or {}).get("model_type")
            if m["createdAt"] >= since and kind and not copy and m.get("pipeline_tag") in WRITES_TEXT:
                yield m, kind
        url = re.search(r'<([^>]+)>; rel="next"', page.headers.get("Link", ""))
        url = url and url[1]


def answer(model, folder):
    """Why `frugl new` refuses the model, or "" if it takes it."""
    path = pathlib.Path(folder, "config.json")
    path.write_bytes(get(f"{HUB}/{model}/resolve/main/config.json").read())
    run = subprocess.run([FRUGL, "new", path, "--context", "128", "-o", path.with_name("m.frugl")], capture_output=True, text=True)
    if run.returncode == 0:
        return ""
    # The list of what frugl takes is the same in every answer.
    text = run.stderr.strip().removeprefix("error: ").removeprefix(f"{path}: ")
    return re.sub(r"\.? *frugl new supports .*", "", text, flags=re.S).replace("\n", " ").replace("|", "\\|")


def main():
    if len(sys.argv) > 2 or sys.argv[1:] and not re.fullmatch(r"\d{4}-\d\d-\d\d", sys.argv[1]):
        sys.exit(__doc__)
    days = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=90)
    since = sys.argv[1] if sys.argv[1:] else days.strftime("%Y-%m-%d")
    kinds, count = {}, 0
    with tempfile.TemporaryDirectory() as folder:
        for m, kind in popular(since):
            try:
                why = answer(m["id"], folder)
            except urllib.error.HTTPError as e:
                if e.code not in (401, 403):  # A locked model.
                    raise
                continue
            count += 1
            if why:
                kinds.setdefault(kind, []).append((m, why))
            time.sleep(0.2)
    refused = sum(len(models) for models in kinds.values())
    print(f"`frugl new` refuses {refused} of {count} text models since {since} with more than {DOWNLOADS:,} downloads in 30 days.\n")
    print("| Downloads | `model_type` | Models | The most popular | Created | What frugl says |\n|---:|---|---:|---|---|---|")
    for kind, models in sorted(kinds.items(), key=lambda k: -sum(m["downloads"] for m, _ in k[1])):
        first, why = models[0]
        downloads = sum(m["downloads"] for m, _ in models)
        print(f"| {downloads:,} | {kind} | {len(models)} | [{first['id']}]({HUB}/{first['id']}) | {first['createdAt'][:10]} | {why} |")


main()
