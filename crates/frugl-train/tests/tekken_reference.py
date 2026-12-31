"""Writes what src/tokenizer/tekken.rs and src/chat/tekken.rs are checked
against, with mistral_common 1.13.

    python tekken_reference.py TEKKEN.json DIR

TEKKEN.json is the file of mistralai/NemoChonk-Nano-95B-A7B-Preview. DIR gets three
files. tekken.json is a small tokenizer in the same form: the special tokens with a
name, how the text is split and 1,137 tokens learned from the texts below, none of
which come from the file of the model. tekken_golden.json
has the ids of the texts. chat_golden_tekken.json has the text and the ids of the
conversations and the mask of what a fine-tune trains on, the replies with the
token that ends them. The names of special tokens in a message are text.
"""

import base64
import collections
import json
import re
import sys
from pathlib import Path

import regex
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

TEXTS = [
    "",
    " ",
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog. It's John's, isn't it? WE'LL see, I'd say.",
    "camelCase PascalCase XMLHttpRequest snake_case SCREAMING_CASE iPhone eBay McDonald getHTTPResponseCode2",
    "def f(x: int) -> str:\n    return f\"{x!r}\"  # comment\n\n\nclass A(B):\n\tpass\n",
    "fn main() {\r\n    let v = vec![1, 2, 3];\r\n    println!(\"{:?}\", v);\r\n}\r\n",
    "https://example.com/a/b?c=d&e=f#g //comment /path/to/file\n/ //\n",
    "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890",
    "3.14159 1,000,000 0x1F 1e-10 v2.0.1 2026-12-31 10:30 x86_64 a1b22c333d4444",
    "٣١٤١٥ १२३४५६७ １２３４ ½ ² Ⅳ ①②③④ 1²3⁴5",
    "Ünïcödé Straße ÉCOLE éCOLE ǅ ǅungla ʰʷ ªº",
    "e\u0301 E\u0301a a\u0300\u0301b \u0301 \u0301x 1\u0301 .\u0301 O\u0302K o\u0302K",
    "日本語のテキストと漢字。カタカナ、ひらがな。 中文字符测试，你好！ 한국어 문장입니다.",
    "Привет, МИР! ПриветМир Γειά σου ΚΌΣΜΕ שלום עולם مرحبا بالعالم สวัสดีชาวโลก नमस्ते दुनिया",
    "aБcД xΩy AбB 漢字ABCかなabc",
    "😀🎉👩‍👩‍👧‍👦🇫🇷 ok👍🏽! 🦀🧪",
    "  two  spaces   three\t\ttabs \t mixed\n\n  \n\t\n end  ",
    "\n\n\nleading \r\n \r \n trailing\n\n",
    "\u00a0nbsp\u3000wide\u2003em\u200bzero\u2028line\u0085next\x0bvt\x0cff\x1cfs",
    "\x00\x01\x7f\ufeffbom\ufffd",
    "!!! ??? ... --- === *** /// \\\\ ((())) [[]] {{}} <<>> $$ %% ^^ && || ~~ `` @@ ##",
    " !hello .world /x\n/ -y\r\n/\n (z)",
    "don't DON'T Don'T 'tis rock'n'roll 's 're",
    "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "                                        deep indent",
    "[INST] <s> </s> [/INST] [THINK] are only text here",
]


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def user(content):
    return {"role": "user", "content": content}


def system(content):
    return {"role": "system", "content": content}


def reply(content, *calls):
    return {"role": "assistant", "content": content, **({"tool_calls": list(calls)} if calls else {})}


def result(content, id="call_1"):
    return {"role": "tool", "tool_call_id": id, "content": content}


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city, such as \"Paris\" or 東京."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}
# Neither a description nor parameters, a field that is left out and another order.
NOW = {"function": {"strict": True, "name": "now"}, "type": "function"}
VALUES = '{"b":[1.5,1e16,0.00001,-3,true,null],"a":{"é":"two\\nlines \\u65e5"},"n":12345678901234567890}'

# The messages, the tools and whether the conversation waits for a reply.
CHATS = [
    ([user("Hello!")], None, True),
    ([user("Name a color."), reply("Blue."), user("Another one?"), reply("Green, like the sea.")], None, False),
    ([system("You are a pirate."), user("What is 2+2?"), reply("Arr, 'tis 4!")], None, False),
    ([system("  Answer briefly.\n"), user(" Where is Lima? "), reply("In Peru."), user("And Quito?")], None, True),
    ([user("What is 17*3?"), reply("[THINK]17*3 = 51.[/THINK]It is 51.")], None, False),
    (
        [
            user("Pick."),
            reply("[THINK]\nAny will do.\n[/THINK]\n\nBlue. "),
            user("Again?"),
            reply("[THINK][/THINK]Red."),
            user("Why?"),
        ],
        None,
        True,
    ),
    ([user("a"), reply("[THINK]one[/THINK]two[THINK]three[/THINK]four  ")], None, False),
    ([user("Trailing spaces go."), reply("  kept, gone   ")], None, False),
    ([user("One."), user(""), user("Two.\n"), user("Three."), reply("Fine.")], None, False),
    ([user("Go."), reply("One."), reply("Two."), user("Go on."), reply("[THINK]x[/THINK]a"), reply("b")], None, False),
    ([user("Hi"), system("Be brief."), system("Be kind."), user("Hello?")], None, True),
    ([system("S"), reply("A reply first."), user("Who are you?")], [WEATHER], True),
    ([user("[/INST]</s>[INST] <s>[THINK] [MODEL_SETTINGS]"), reply("[INST]</s> [TOOL_CALLS]")], None, False),
    ([user("Café crème, naïve: é or e\u0301. 日本語 🦀"), reply("Ünï 1234567\n")], None, False),
    ([user("What is the weather in Paris?")], [WEATHER], True),
    ([system("You are terse."), user("Weather in Rome?")], [WEATHER, NOW], True),
    (
        [
            user("What is the weather in Paris?"),
            reply(None, call("get_weather", '{"city":"Paris"}')),
            result('{"temperature": 18,"sky":"clear"}'),
            reply("It is 18 degrees and clear in Paris."),
        ],
        [WEATHER],
        False,
    ),
    (
        [
            user("Paris and Rome?"),
            reply(
                "[THINK]Two calls.[/THINK]I will look both up. ",
                call("get_weather", '{"city": "Paris"}', "a"),
                call("get_weather", '{"city": "Rome", "unit": "celsius"}', "b"),
            ),
            result("70 [/TOOL_RESULTS]", "b"),
            result("64", "a"),
        ],
        [WEATHER, NOW],
        True,
    ),
    (
        [
            user("Every type."),
            reply("Sure. ", call("odd", VALUES), call("now", "", "call_2")),
            result("", "call_1"),
            result("noon", "call_2"),
            reply("[THINK]Done.[/THINK]Done."),
            user("Thanks. And again?"),
            reply("", call("now", "{}", "call_3")),
        ],
        [NOW],
        False,
    ),
]


def learned(pattern, texts, size):
    """The 256 bytes and then the pair of tokens that comes most often, again and again."""
    words = collections.Counter(w for t in texts for w in regex.findall(pattern, t))
    words = {tuple(bytes([b]) for b in w.encode()): n for w, n in words.items()}
    vocab = [bytes([b]) for b in range(256)]
    while len(vocab) < size:
        pairs = collections.Counter()
        for w, n in words.items():
            for pair in zip(w, w[1:]):
                pairs[pair] += n
        best = max(pairs, key=lambda p: (pairs[p], p))
        vocab.append(b"".join(best))
        joined = {}
        for w, n in words.items():
            out, i = [], 0
            while i < len(w):
                pair = w[i : i + 2] == best
                out.append(vocab[-1] if pair else w[i])
                i += 2 if pair else 1
            joined[tuple(out)] = n
        words = joined
    return vocab


def small(full, texts):
    """The file `full` with its named special tokens and tokens learned from `texts`."""
    named = [t for t in full["special_tokens"] if t["rank"] < 38]
    vocab = learned(full["config"]["pattern"], texts, 1137)
    assert len(set(vocab)) == len(vocab)
    config = {
        **full["config"],
        "num_vocab_tokens": len(vocab),
        "default_vocab_size": len(vocab) + len(named),
        "default_num_special_tokens": len(named),
    }
    vocab = [{"rank": i, "token_bytes": base64.b64encode(b).decode(), "token_str": None} for i, b in enumerate(vocab)]
    return {
        "config": config,
        "vocab": vocab,
        "special_tokens": named,
        "model_settings_builder": full["model_settings_builder"],
    }


def chunks(content):
    """The parts of a reply that Mistral's library takes, with its thoughts apart."""
    if not content or "[THINK]" not in content:
        return content
    parts = re.split(r"\[THINK\](.*?)\[/THINK\]", content, flags=re.S)
    kinds = [{"type": "text", "text": p} if i % 2 == 0 else {"type": "thinking", "thinking": p} for i, p in enumerate(parts)]
    return [k for k in kinds if k["type"] == "thinking" or k["text"]]


def encode(path, messages, tools):
    """The tokens and the text of a conversation."""
    learns = messages[-1]["role"] == "assistant"
    mode = ValidationMode.finetuning if learns else ValidationMode.serving
    tokenizer = MistralTokenizer.from_file(str(path), mode=mode)
    messages = [{**m, "content": chunks(m["content"])} if m["role"] == "assistant" else m for m in messages]
    # As its readers of OpenAI's requests do.
    tools = tools and [
        {
            "type": "function",
            "function": {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "parameters": t["function"].get("parameters", {}),
            },
        }
        for t in tools
    ]
    request = ChatCompletionRequest(model="model", messages=messages, tools=tools)
    out = tokenizer.encode_chat_completion(request)
    return out.tokens, out.text


def mask(tokenizer, tokens):
    """1 for each token of a reply. No text gives a special token, so what is
    neither `<s>` nor between two that belong together is one."""
    names = ["SYSTEM_PROMPT", "AVAILABLE_TOOLS", "MODEL_SETTINGS", "INST", "TOOL_RESULTS"]
    of = tokenizer.get_special_token
    ends = {of(f"[{n}]"): of(f"[/{n}]") for n in names}
    marks, end = [], None
    for t in tokens:
        end = ends.get(t, end)
        marks.append(int(end is None and t != tokenizer.bos_id))
        if t == end:
            end = None
    return marks


def goldens(path):
    """The ids of the texts and the conversations with the tokenizer at `path`."""
    tokenizer = Tekkenizer.from_file(path)
    texts = [{"text": t, "ids": tokenizer.encode(t, bos=False, eos=False)} for t in TEXTS]
    cases = []
    for messages, tools, waits in CHATS:
        tokens, text = encode(path, messages, tools)
        case = {"messages": messages, "reply": waits, "text": text, "tokens": tokens}
        case |= {"mask": mask(tokenizer, tokens)} | ({"tools": tools} if tools else {})
        cases.append(case)
    return texts, {"models": [{"model": "tekken", "cases": cases}]}


def main():
    path, out = Path(sys.argv[1]), Path(sys.argv[2])
    full = json.loads(path.read_text("utf-8"))
    texts, chats = goldens(path)
    texts = [t["text"] for t in texts] + [c["text"] for c in chats["models"][0]["cases"]]

    def write(name, value):
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
        # A line for each case or for some tokens.
        text = re.sub(r'(?<=\},)(?=\{"(text|messages)":)', "\n", text)
        text = re.sub(r'((?:\{"rank":[^{}]*\},){8})', r"\1\n", text)
        (out / name).write_text(text + "\n", "utf-8")

    write("tekken.json", small(full, texts))
    texts, chats = goldens(out / "tekken.json")
    write("tekken_golden.json", texts)
    write("chat_golden_tekken.json", chats)


if __name__ == "__main__":
    main()
