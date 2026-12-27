"""Writes what transformers makes of the templates of jinja_golden.json.

`cases` has small templates that all get the variables `vars`, and `templates`
has the results of the files of chat_templates for each of `chats`. A result
is the text and the byte ranges that generation blocks wrote. The text is null
if transformers raises an error. This runs every template and writes the file
again. It needs transformers and jinja2.

    python jinja_reference.py
"""

import copy
import json
from pathlib import Path

from transformers.utils import chat_template_utils as templates

HERE = Path(__file__).parent


def run(source, given):
    names = {"tools": None, "documents": None, "add_generation_prompt": False}
    # Some templates change a list in a way that the sandbox misses.
    names.update(copy.deepcopy(given))
    try:
        template = templates._compile_jinja_template(source)
        text, marks = templates._render_with_assistant_indices(template, **names)
        # A half of a surrogate pair is no text that a tokenizer could take.
        text.encode()
        return [text, [[len(text[:i].encode()) for i in mark] for mark in marks]]
    except Exception:
        return [None, []]


def dump(value):
    return json.dumps(value, ensure_ascii=False)


def main():
    path = HERE / "jinja_golden.json"
    old = json.loads(path.read_text("utf-8"))
    cases = [dump([src, *run(src, old["vars"])]) for src, *_ in old["cases"]]
    models = []
    for file in sorted((HERE / "chat_templates").glob("*.jinja")):
        # The date of today would change the text, so the test replaces it too.
        source = file.read_text("utf-8").replace("strftime_now(", "'Monday'.format(")
        results = [run(source, chat) for chat in old["chats"]]
        models.append(f"{dump(file.name)}: {dump(results)}")
    text = '{"vars": %s,\n"chats": %s,\n"cases": [\n%s\n],\n"templates": {\n%s\n}}\n' % (
        dump(old["vars"]),
        dump(old["chats"]),
        ",\n".join(cases),
        ",\n".join(models),
    )
    path.write_text(text, "utf-8")


if __name__ == "__main__":
    main()
