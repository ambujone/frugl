"""Checks the text of the golden files with the chat templates of the models.

For each template DIR/MODEL.jinja this writes the conversations of MODEL in the
golden files as transformers does, and fails if a text or an error is another
one. It needs jinja2 alone, not transformers or a tokenizer. chat_reference.py
says what the templates get.

    python chat_templates.py DIR GOLDEN.json...
"""

import json
import sys
from datetime import datetime
from pathlib import Path

from jinja2 import TemplateError
from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

# The tokens that some templates take from the tokenizer.
TOKENS = {
    "MiniCPM5-1B": {"bos_token": "<s>"},
    "ZAYA1.5-8B-Diffusion": {"bos_token": "<bos>"},
    "Mistral-7B-Instruct-v0.3": {"bos_token": "<s>", "eos_token": "</s>"},
    "Muse-Glimmer-1.5-30B": {"bos_token": "<|begin_of_text|>"},
    "OLMo-2-0425-1B-Instruct": {"bos_token": "<|endoftext|>", "eos_token": "<|endoftext|>"},
    "gemma-4-12B-it": {"bos_token": "<bos>"},
    "gemma-4-E2B-it": {"bos_token": "<bos>"},
}
# The day of the release, for the templates that write today's date. Muse Glimmer
# asks for the date but does not write it.
DAYS = {"granite-3.3-2b-instruct": datetime(2025, 4, 16), "SmolLM3-3B": datetime(2025, 7, 8)}


class Generation(Extension):
    """`{% generation %}`, which marks a reply and writes nothing."""

    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def refuse(message):
    raise TemplateError(message)


def to_json(value, ensure_ascii=False, **options):
    return json.dumps(value, ensure_ascii=ensure_ascii, **options)


def with_objects(messages):
    """Turns the arguments of each call into an object."""
    for call in (c for m in messages for c in m.get("tool_calls", [])):
        f = call.get("function", call)
        if isinstance(f["arguments"], str):
            f["arguments"] = json.loads(f["arguments"] or "{}")


def main():
    folder, goldens = Path(sys.argv[1]), sys.argv[2:]
    models = [m for g in goldens for m in json.loads(Path(g).read_text("utf-8"))["models"]]
    cases = {m["model"]: m["cases"] for m in models}
    wrong = []
    for path in sorted(folder.glob("*.jinja")):
        name, source = path.stem, path.read_text("utf-8")
        env = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols]
        )
        env.filters["tojson"] = to_json
        env.globals["raise_exception"] = refuse
        env.globals["strftime_now"] = lambda f, day=DAYS.get(name, datetime.now()): day.strftime(f)
        template = env.from_string(source)
        for i, case in enumerate(cases[name]):
            messages, reply = case["messages"], case["reply"]
            # As in chat_reference.py.
            if "<function=" in source and "BOSS" not in source or name == "tekken":
                with_objects(messages)
            try:
                text = template.render(
                    messages=messages,
                    tools=case.get("tools"),
                    add_generation_prompt=reply,
                    enable_thinking=False,
                    current_date=None,
                    **TOKENS.get(name, {}),
                )
                if reply and "<|start|>assistant to=" in source:
                    text += " to=user<|message|>"
            except TemplateError as e:
                text = str(e)
            want = case.get("text", case.get("error"))
            if text != want:
                wrong.append(f"{name}, conversation {i}\n  template: {text!r}\n  golden:   {want!r}")
                break
        else:
            print(f"{name}: {len(cases[name])} conversations")
    if wrong:
        sys.exit("\n".join(wrong))


if __name__ == "__main__":
    main()
