"""Writes the conversations that src/chat.rs checks against transformers.

For each model directory given, with its tokenizer.json and its
tokenizer_config.json or chat_template.jinja, this writes the text and the
tokens that transformers' apply_chat_template gives for a list of
conversations, and the mask of the tokens that a fine-tune trains on: those
that end in the content of a reply or in the token that ends it. Llama 3's
date_string is set to the template's own date, 26 Jul 2024, as frugl sets
it, the clocks of Granite 3.3's and SmolLM3's stand at the day of their release
and Qwen's thinking is turned off with enable_thinking=False. Qwen3,
Qwen 3.5, 3.6 and 3.8 and Qwen 4 also get the conversations of QWEN3_CASES, about
their think blocks, and those of TOOL_CASES, with tools, tool calls and their
results. All of them but Qwen3 also get QWEN3_5_CASES, about the values that they
write in a call. Qwen 4 gets those of QWEN4_CASES, about the order of results.
Their templates take the arguments of a call only as an object. Nemotron 3 gets
those of Qwen 3.5 and NEMOTRON3_CASES, about its list of tools and the replies
before the last user message, and so does Granite 4.2. Gemma 3 gets those of GEMMA3_CASES, Gemma 4 those of GEMMA4_CASES and
Mistral those of MISTRAL_CASES, about their system messages and the order of
roles. Muse Glimmer gets those of MUSE_GLIMMER_CASES, about its system message
and the text that it breaks up. Its current_date is set to None, and the start
of a reply is one to the user, which the template leaves to the model. A conversation that the template refuses gets the error instead of the
text.

    python chat_reference.py OUT.json DIR...

The directory's name names the model in OUT.json. chat_golden_nemotron3.json
holds the last three models below and chat_golden.json the others. They are
HuggingFaceTB/SmolLM2-135M-Instruct, Qwen/Qwen2.5-0.5B-Instruct,
unsloth/Llama-3.2-1B-Instruct (the files of meta-llama/Llama-3.2-1B-Instruct)
NousResearch/Meta-Llama-3-8B-Instruct (those of
meta-llama/Meta-Llama-3-8B-Instruct), Qwen/Qwen3-0.6B, Qwen/Qwen3.5-0.8B,
Qwen/Qwen3.6-27B, Qwen/Qwen3.8-27B, Qwen/Qwen4-35B-A3B (the files of its
directory tokenizer-compat, whose template has the text, and encoding_qwen4.py and
tiktoken.model, which have the tokens), google/gemma-3-270m-it,
google/gemma-4-E2B-it, mistralai/Mistral-7B-Instruct-v0.3 and
meta-models/Muse-Glimmer-1.5-30B, in chat_golden.json, and
Qwen/Qwen2.5-VL-3B-Instruct, Qwen/Qwen3-VL-2B-Instruct,
google/gemma-4-12B-it, Nanbeige/Nanbeige4.3-3B and LiquidAI/LFM3-1.7B, in
chat_golden_2.json. nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16,
nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16 and
nvidia/Nemotron-Labs-Cascade-3-30B-A3B, whose templates are Nemotron 3's, are
in chat_golden_nemotron3.json. ibm-granite/granite-3.3-2b-instruct and
ibm-granite/granite-4.2-3b are in chat_golden_granite.json,
HuggingFaceTB/SmolLM3-3B is in chat_golden_smollm3.json and
allenai/OLMo-2-0425-1B-Instruct in chat_golden_olmo2.json. openbmb/MiniCPM5-2B
is in chat_golden_minicpm5.json. thinkingmachines/Inkling-2-Mini is in
chat_golden_inkling2.json, with TOOL_CASES and INKLING2_CASES, about the names of
tools and the order of system messages. Its thinking is turned off with
reasoning_effort="none" and the start of a reply says that text comes next, which
the template leaves to the model.
Zyphra/ZAYA1.5-8B-Diffusion is in chat_golden_zaya.json, with QWEN3_CASES and
ZAYA_CASES, about the text around a think block.
RecursiveSI/flint-v1.1 is in chat_golden_flint.json,
with TOOL_CASES and FLINT_CASES, about thoughts and the text that it replaces. A
reply there ends with the token that starts the next message.
"""

import importlib.util
import json
import os
import sys
from datetime import datetime
from types import SimpleNamespace

import jinja2
import transformers
from transformers import AutoTokenizer
from transformers.utils import chat_template_utils

# Each case is the messages and whether the text ends with the start of a
# reply, as add_generation_prompt writes it.
CASES = [
    ([("user", "Hello!")], True),
    ([("system", "You are a pirate."), ("user", "What is 2+2?"), ("assistant", "Arr, 'tis 4!")], False),
    (
        [
            ("user", "Name a color."),
            ("assistant", "Blue."),
            ("user", "Another one?"),
            ("assistant", "Green, like the sea."),
        ],
        False,
    ),
    (
        [
            ("system", "  Answer briefly.\n"),
            ("user", "Where is Lima?"),
            ("assistant", "In Peru."),
            ("user", "And Quito?"),
        ],
        True,
    ),
    (
        [
            ("user", "Café crème, naïve: é or é. 日本語 and \U0001f980\U0001f9ea."),
            ("assistant", "  Leading spaces and a newline at the end\n"),
        ],
        False,
    ),
    ([("user", "Count: 1234567 and 3.14159"), ("assistant", "\n\nTwo newlines first.")], False),
    ([("user", "hi"), ("system", "A system message later on."), ("assistant", "")], False),
    ([("user", "\x1c padded　\x1f"), ("assistant", "\x1fok\x1c")], False),
    ([("system", ""), ("user", "An empty system message."), ("assistant", "Done.")], False),
    ([("user", "Tabs\tand\r\nCRLF lines"), ("assistant", "Fine.\r\n")], False),
]

# Replies with reasoning in think blocks, which Qwen3's template keeps in
# the replies after the last user message and drops from those before it.
QWEN3_CASES = [
    ([("user", "Hi"), ("assistant", "<think>\nThey greet me.\n</think>\n\nHello!")], False),
    (
        [
            ("user", "Pick a color."),
            ("assistant", "<think>\nAny will do.\n</think>\n\nBlue."),
            ("user", "Another?"),
        ],
        True,
    ),
    (
        [
            ("user", "Pick a color."),
            ("assistant", "<think>\n\n</think>\n\nBlue."),
            ("user", "Another?"),
            ("assistant", "<think>\n\n</think>\n\nRed."),
        ],
        False,
    ),
    ([("user", "Two replies."), ("assistant", "One."), ("assistant", "Two.")], False),
    ([("user", "Two replies."), ("assistant", "why</think>One."), ("assistant", "Two.")], False),
    (
        [
            ("user", "Look it up."),
            ("assistant", "Looking."),
            ("user", "<tool_response>\n42\n</tool_response>"),
            ("assistant", "It is 42."),
        ],
        False,
    ),
    ([("user", "<tool_response>x</tool_response>"), ("assistant", "ok")], False),
    ([("user", "a"), ("assistant", "<think>one</think><think>two</think>\n\nthree\n")], False),
]

# Gemma 3 writes the system message at the start of the first user
# message, trims the content of every message and refuses roles that do
# not alternate after the system message. A system message after the
# first is a turn of its own where an assistant message could be.
GEMMA3_CASES = [
    ([("system", "Be brief."), ("user", "Hi")], True),
    (
        [
            ("system", " Two\n\nparagraphs. "),
            ("user", "  spaced  "),
            ("assistant", "\tTabbed reply\n"),
            ("user", "\nNext?\n"),
            ("assistant", "Done."),
        ],
        False,
    ),
    ([("system", "S"), ("user", ""), ("assistant", "ok")], False),
    ([("user", "hi"), ("system", "Later.")], True),
    ([("system", "Only a system message.")], True),
    ([("assistant", "A reply first.")], False),
    ([("system", "S"), ("assistant", "A reply after the system message.")], False),
    ([("user", "hi"), ("assistant", "One."), ("assistant", "Two.")], False),
    ([("user", "hi"), ("user", "again")], True),
]

# Gemma 4 writes the system message as a turn of its own, drops the thoughts
# of every reply and writes replies in a row as one turn.
GEMMA4_CASES = GEMMA3_CASES + [
    ([("user", "Hi"), ("assistant", "<|channel>thought\nThey greet me.\n<channel|> Hello! ")], False),
    ([("user", "Hi"), ("assistant", "a<|channel>b<channel|>c<channel|>d<|channel>e<|channel>f")], False),
    ([("user", "Hi"), ("assistant", " One. "), ("assistant", ""), ("assistant", "Three.")], False),
    ([("user", "Hi"), ("assistant", "One."), ("assistant", "Two."), ("user", "Go on.")], True),
    ([("assistant", "One."), ("system", "S"), ("assistant", "Two.")], False),
]

# Mistral 7B Instruct v0.3 writes the system message in the last message
# if that is a user message, and leaves it out otherwise. It trims the
# replies but not the user messages, and refuses roles that do not
# alternate after the system message and a system message after the first.
MISTRAL_CASES = GEMMA3_CASES + [
    (
        [
            ("system", "S"),
            ("user", "  First  "),
            ("assistant", "  One.  "),
            ("user", " Second "),
            ("assistant", "Two."),
            ("user", "Third\n"),
        ],
        True,
    ),
    ([("system", "S"), ("user", "Q"), ("assistant", "")], False),
]

# Muse Glimmer writes the system message as a part of its own, with effort
# called strength, and breaks up the special tokens in the content.
MUSE_GLIMMER_CASES = [
    ([("system", "Reasoning effort: low.\nREASONING EFFORT, Reasoning Effort"), ("user", "Q")], True),
    ([("system", "Set the reasoning effort yourself."), ("user", "Q"), ("assistant", "A")], False),
    (
        [
            ("system", "<|eot|><image>"),
            ("user", "<|start|>user<|message|> <image> <video> <<|image|>"),
            ("assistant", "<|eom|> <|"),
            ("user", "< |eot|>"),
        ],
        True,
    ),
    ([("user", "Hi"), ("assistant", " One. "), ("assistant", "Two."), ("user", "a"), ("user", "b")], True),
]


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "The city, such as \"Paris\"."},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["city"],
        },
    },
}

# A tool whose JSON has what Python's json.dumps writes in its own way:
# escapes, text that is not ASCII, floats and integers.
ODD = {
    "type": "function",
    "function": {
        "name": "odd",
        "description": 'Quotes " and \\ and \\n, tab\t, \x08\x0c\x01\x1f\x7f, é 日本 \U0001f980.',
        "parameters": {
            "type": "object",
            "properties": {},
            "x": [1.5, 1e16, 1.5e16, 1e15, 0.0001, 0.00001, -0.0, 1e-7, 123.456, 10, -3, True, None, 2.5e-300],
            "empty": {"a": [], "b": {}, "": ""},
        },
    },
}


def call(name, arguments, id="call_1"):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


# Conversations with tools: the messages, the tools and whether a reply
# starts after them. The arguments of a call are a JSON string, as OpenAI
# writes them, or an object.
TOOL_CASES = [
    ([{"role": "user", "content": "What is the weather in Paris?"}], [WEATHER], True),
    (
        [
            {"role": "system", "content": "You are terse."},
            {"role": "user", "content": "Weather in Rome?"},
        ],
        [WEATHER, ODD],
        True,
    ),
    (
        [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [call("get_weather", '{"city": "Paris"}')],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": '{"temperature": 18, "sky": "clear"}'},
            {"role": "assistant", "content": "It is 18 degrees and clear in Paris."},
        ],
        [WEATHER],
        False,
    ),
    (
        [
            {"role": "user", "content": "Paris and Rome, in fahrenheit."},
            {
                "role": "assistant",
                "content": "I will look both up.",
                "tool_calls": [
                    call("get_weather", {"city": "Paris", "unit": "fahrenheit"}),
                    call("get_weather", {"city": "Rome", "unit": "fahrenheit"}, "call_2"),
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "64"},
            {"role": "tool", "tool_call_id": "call_2", "content": "70"},
        ],
        [WEATHER],
        True,
    ),
    (
        [
            {"role": "user", "content": "Call odd."},
            {"role": "assistant", "tool_calls": [{"name": "odd", "arguments": ODD["function"]["parameters"]}]},
        ],
        [ODD],
        False,
    ),
    (
        [
            {"role": "user", "content": "First question."},
            {"role": "assistant", "content": "", "tool_calls": [call("get_weather", '{"city":"Oslo"}')]},
            {"role": "tool", "content": ""},
            {"role": "assistant", "content": "Cold."},
            {"role": "user", "content": "And now?"},
            {"role": "assistant", "content": "<think>\nCheck again.\n</think>\n\n", "tool_calls": [call("get_weather", "{}")]},
            {"role": "tool", "content": "Warm."},
            {"role": "assistant", "content": "\nWarm now."},
        ],
        [WEATHER],
        False,
    ),
    (
        [
            {"role": "user", "content": "Weather?"},
            {"role": "assistant", "content": "\n", "tool_calls": [call("get_weather", '{"city": "Lima"}')]},
        ],
        [WEATHER],
        False,
    ),
    (
        [
            {"role": "tool", "content": "A result before any question."},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ],
        [],
        False,
    ),
    (
        [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "tool_calls": [call("get_weather", '{"city": "Paris"}')]},
            {"role": "tool", "content": "18"},
        ],
        None,
        True,
    ),
]

VALUES = {
    "text": "two\nlines ",
    "float": 1.5,
    "large": 1e16,
    "int": -3,
    "yes": True,
    "no": False,
    "none": None,
    "list": [1, "é", None],
    "object": {"a": {"b": 1.0}},
    "empty": "",
}

QWEN3_5_CASES = [
    (
        [
            {"role": "system", "content": " \n"},
            {"role": "user", "content": " Every type. "},
            {
                "role": "assistant",
                "content": "<think> Why? </think>\n Sure. \n",
                "tool_calls": [call("odd", VALUES), call("now", {})],
            },
            {"role": "tool", "content": " padded "},
            {"role": "assistant", "content": "One."},
            {"role": "assistant", "content": "Two."},
        ],
        [ODD],
        False,
    ),
]

# Qwen 4 writes the results of tools in a row in the order of the calls, if
# each names a call of the last reply. It writes a tool without a type as a
# function.
PARIS_AND_ROME = {
    "role": "assistant",
    "tool_calls": [call("get_weather", {"city": "Paris"}, "a"), call("get_weather", {"city": "Rome"}, "b")],
}
QWEN4_CASES = [
    (
        [
            {"role": "user", "content": "Paris and Rome?"},
            PARIS_AND_ROME,
            {"role": "tool", "tool_call_id": "b", "content": "70"},
            {"role": "tool", "tool_call_id": "a", "content": "64"},
            {"role": "assistant", "content": "64 and 70."},
            {"role": "tool", "tool_call_id": "b", "content": "71"},
            {"role": "tool", "tool_call_id": "a", "content": "65"},
        ],
        [WEATHER["function"], {"function": ODD["function"]}],
        True,
    ),
    (
        [
            {"role": "user", "content": "Paris and Rome?"},
            PARIS_AND_ROME,
            {"role": "tool", "tool_call_id": "b", "content": "70"},
            {"role": "tool", "tool_call_id": "c", "content": "64"},
            {"role": "user", "content": "Again."},
            {"role": "tool", "tool_call_id": "b", "content": "71"},
            {"role": "tool", "tool_call_id": "a", "content": "65"},
            {"role": "tool", "tool_call_id": "b", "content": "72"},
        ],
        None,
        True,
    ),
]

# Tools whose schemas have what Nemotron 3's template writes in tags of their
# own, and one without the `function` around it.
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "search",
            "description": "  Find pages.\n",
            "strict": True,
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": " Words. ", "minLength": 1},
                    "limit": {"type": ["integer", "null"], "default": None, "maximum": 50.5},
                    "exact": {"type": "boolean", "default": False},
                    "sites": {"type": "array", "items": {"type": "string"}, "examples": ["é.org", 1]},
                    "sort": {"enum": ["date", "é", None, 2], "title": "Sort"},
                    "any": {},
                },
                "required": ["query"],
                "additionalProperties": False,
                "$defs": {"a": {"b": [1.0]}},
            },
        },
    },
    {"name": "now", "description": "The time.", "extra": {"zone": "UTC"}},
    {"type": "function", "function": {"name": "empty", "parameters": {}}},
]

# Nemotron 3 empties the think block of the replies before the last user
# message, keeps the space around the text of one that calls a tool there,
# and opens no message for a tool's result that comes first.
NEMOTRON3_CASES = [
    ([{"role": "user", "content": "Find it."}], SCHEMAS, True),
    ([{"role": "system", "content": " S "}, {"role": "user", "content": " spaced "}], SCHEMAS[1:], True),
    (
        [
            {"role": "user", "content": "Find it."},
            {"role": "assistant", "content": "<think>\nWhere?\n</think>\n Here: ", "tool_calls": [call("now", {})]},
            {"role": "tool", "content": " 1 "},
            {"role": "tool", "content": "2"},
            {"role": "assistant", "content": "<think>\nSo.\n</think>\n\nDone. "},
            {"role": "user", "content": "Again."},
            {"role": "assistant", "content": "<think>\nAgain?\n</think>\n Here: ", "tool_calls": [call("odd", VALUES)]},
            {"role": "tool", "content": "3"},
        ],
        SCHEMAS,
        True,
    ),
    (
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "cut <think> off", "tool_calls": [call("now", {})]},
            {"role": "assistant", "content": " open <think> only "},
            {"role": "assistant", "content": " close </think> only "},
            {"role": "assistant", "content": "  two  ", "tool_calls": [call("now", {}), call("now", {})]},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": " open <think> only "},
            {"role": "assistant", "content": " close </think> only "},
            {"role": "assistant", "content": "  two  ", "tool_calls": [call("now", {}), call("now", {})]},
        ],
        None,
        False,
    ),
    ([{"role": "system", "content": "S"}, {"role": "tool", "content": "first"}], None, True),
    ([{"role": "assistant", "content": "A reply first."}, {"role": "system", "content": " later "}], None, True),
]


# Granite 4.2's template lists no tool that is to load later.
LATER = {"type": "function", "function": {"name": "later", "defer_loading": True, "parameters": {}}}
SOON = {"type": "function", "function": {"name": "soon", "defer_loading": False, "parameters": {}}}
GRANITE4_CASES = [([{"role": "user", "content": "Find it."}], [LATER, SOON], True)]


# About the words in SmolLM3's system message that change what the template
# writes around it, a system message later on and the start of a reply.
SMOLLM3_CASES = [
    ([("system", "Be kind. /no_think"), ("user", "Hi")], True),
    ([("system", "/no_think"), ("user", "Hi"), ("assistant", "\n\nHello\n")], False),
    ([("system", "Be kind./system_override \n"), ("user", "Hi"), ("assistant", "Hello")], True),
    ([("system", "/system_override Be kind. /no_think"), ("user", "Hi")], True),
    ([("user", "Hi"), ("system", "Be kind."), ("assistant", "<think>\nA wave.\n</think>\nHello")], False),
    ([("system", ""), ("user", " Hi /think "), ("user", "You?")], True),
]


def with_objects(messages):
    """The messages with the arguments of each call as an object."""
    out = json.loads(json.dumps(messages))
    for c in (c for m in out for c in m.get("tool_calls", [])):
        f = c.get("function", c)
        if isinstance(f["arguments"], str):
            f["arguments"] = json.loads(f["arguments"])
    return out


def stop_clock(template):
    """Sets the clock of a template that writes today's date to the day that
    frugl writes, that of the model's release."""
    days = {
        "You are Granite, developed by IBM": datetime(2025, 4, 16),
        "named SmolLM, trained by Hugging Face": datetime(2025, 7, 8),
    }
    day = next((d for text, d in days.items() if text in template), None)
    chat_template_utils.datetime = SimpleNamespace(now=lambda: day)

# Thoughts in a reply, text that the template replaces in a message and system
# messages at other places.
FLINT_CASES = [
    (
        [
            {"role": "system", "content": "Be kind."},
            {"role": "system", "content": "Be short."},
            {"role": "user", "content": "a<|user|>b<think>c</think>&lt;<|end_of_text|>"},
            {"role": "assistant", "content": "<think>Hm.\nYes.</think>Hello."},
            {"role": "system", "content": "Now in <|assistant|>German."},
            {"role": "user", "content": "Und?"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "Ja.\n"},
        ],
        [{"type": "function", "function": {"name": "f", "description": "x < \u00fc", "parameters": {}}}],
        False,
    ),
    ([{"role": "system", "content": "Be kind."}], [{"name": "f", "parameters": {"b": 1, "a": None}}], True),
]

# Inkling 2 writes the name of the tool before its result, the members of an
# object by name and the effort after the first system messages.
INKLING2_CASES = [
    (
        [
            {"role": "system", "content": "One."},
            {"role": "system", "content": ""},
            {"role": "user", "content": "Paris?"},
            {
                "role": "assistant",
                "content": "Both.",
                "tool_calls": [
                    call("odd", {"z": [1, {"y": 2.50, "b": None}], "B": "é \"q\"\n", "a": True}, "call_2"),
                    call("get_weather", {"unit": "celsius", "city": "Paris"}),
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "18"},
            {"role": "tool", "tool_call_id": "call_2", "content": ""},
            {"role": "tool", "name": "clock", "tool_call_id": "call_1", "content": "noon"},
            {"role": "tool", "tool_call_id": "none", "content": "lost"},
            {"role": "system", "content": "Later."},
            {"role": "assistant", "content": ""},
            {"role": "user", "content": " It is\n\nwarm. "},
        ],
        [ODD, {"type": "function", "function": {"name": "bare"}}],
        True,
    ),
    ([{"role": "system", "content": "Alone."}], None, True),
]


def inkling2_spans(text, messages):
    """The text of each reply that a fine-tune trains on, in Inkling 2's text:
    what follows the start of the reply, with its end tokens."""
    end, spans, at = "<|content_model_end_sampling|>", [], 0
    for m in messages:
        if m["role"] != "assistant":
            continue
        start = text.index("<|message_model|>", at) + len("<|message_model|>")
        start += len("<|content_text|>") * text.startswith("<|content_text|>", start)
        at = text.index(end, start) + len(end)
        spans.append((start, at))
    return spans


ZAYA_CASES = [
    ([("user", "Hi"), ("assistant", "\n\n Hello! \n")], False),
    ([("user", "Hi"), ("assistant", " "), ("system", " Be kind. "), ("user", "And now?")], True),
    ([("user", "Hi"), ("assistant", "<think></think>\n\nHello!"), ("assistant", "a</think>b")], False),
]


def zaya_spans(tok, messages):
    """The text of each reply that a fine-tune trains on, in ZAYA's text,
    without the empty think block that the start of a reply has."""
    spans = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            before, text = (render(tok, messages[:k], False) for k in (i, i + 1))
            assert text.startswith(before)
            start = len(before) + len("<|im_start|>assistant\n")
            for block in ("<think></think>\n\n", "<think></think>"):
                if text.startswith(block, start):
                    start += len(block)
                    break
            spans.append((start, text.rindex("<|im_end|>") + len("<|im_end|>")))
    return spans


def flint_spans(tok, messages, tools):
    """The text of each reply that a fine-tune trains on, in Flint's text, with
    the start of a message of the user or of a tool after it."""
    spans = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant":
            start = len(render(tok, messages[:i], True, tools))
            end = len(render(tok, messages[: i + 1], False, tools))
            after = messages[i + 1]["role"] if i + 1 < len(messages) else None
            end += len({"user": "<|user|>", "tool": "<|observation|>"}.get(after, ""))
            spans.append((start, end))
    return spans


def no_effort(tok):
    """What turns the thinking of Inkling 2 off."""
    return {"reasoning_effort": "none"} if "Thinking effort level: " in tok.chat_template else {}


def render(tok, messages, reply, tools=None):
    text = tok.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=reply,
        date_string="26 Jul 2024",
        enable_thinking=False,
        current_date=None,
        **no_effort(tok),
    )
    if reply and no_effort(tok):
        return text + "<|message_model|><|content_text|>"
    to_user = reply and "<|start|>assistant to=" in tok.chat_template
    return text + " to=user<|message|>" if to_user else text


def qwen3_spans(text, messages, starts):
    """The text of each reply that a fine-tune trains on, in Qwen3's text:
    from the end of `<|im_start|>assistant\n` to its end token, without the
    first of `starts` that it has, such as the empty think block that the start
    of a reply writes with thinking off."""
    head, end = "<|im_start|>assistant\n", "<|im_end|>"
    spans, at = [], 0
    for m in messages:
        if m["role"] != "assistant":
            continue
        start = text.index(head, at) + len(head)
        start += next((len(s) for s in starts if text.startswith(s, start)), 0)
        at = text.index(end, start) + len(end)
        spans.append((start, at))
    return spans


class Qwen4Tokens:
    """The tokens of a part of the text as Qwen 4's tokenizer gives them, for
    its encoder."""

    def __init__(self, d):
        import tiktoken
        from tiktoken.load import load_tiktoken_bpe

        with open(f"{d}/tokenizer.json", encoding="utf-8") as f:
            compat = json.load(f)
        self.bpe = tiktoken.Encoding(
            name="qwen4",
            pat_str=compat["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"],
            mergeable_ranks=load_tiktoken_bpe(f"{d}/tiktoken.model"),
            special_tokens={t["content"]: t["id"] for t in compat["added_tokens"]},
        )

    def tokenize_segment(self, text, *, allow_special=False):
        allowed = {"allowed_special": "all"} if allow_special else {"disallowed_special": ()}
        return self.bpe.encode(text, **allowed)


def qwen4_encoder(d):
    spec = importlib.util.spec_from_file_location("encoding_qwen4", f"{d}/encoding_qwen4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.Qwen4ChatEncoder(Qwen4Tokens(d))


def mistral_spans(text, messages):
    """The text of each reply that a fine-tune trains on, in Mistral's text:
    from the end of the `[/INST]` before it to its end token. The system
    message moves to the last user message, so the text up to a reply is
    not always the start of the whole text."""
    spans, at = [], 0
    for m in messages:
        if m["role"] != "assistant":
            continue
        start = text.index("[/INST]", at) + len("[/INST]")
        at = text.index("</s>", start) + len("</s>")
        spans.append((start, at))
    return spans


def gemma4_spans(tok, messages):
    """The text of each reply that a fine-tune trains on, in Gemma 4's text.
    Replies in a row are one turn, whose end token is in the last one. Earlier
    versions of the template end each of them."""
    end_token, spans = "<turn|>", []
    ends = "continues_into_next" not in tok.chat_template
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        if i == 0:
            start = len("<bos><|turn>model\n")
        elif messages[i - 1]["role"] == "assistant":
            start = spans[-1][1] + ends
        else:
            # The larger models start a reply with an empty thought, which the
            # replies of a conversation do not have.
            start = len(render(tok, messages[:i], True).removesuffix("<|channel>thought\n<channel|>"))
        end = render(tok, messages[: i + 1], False).rindex(end_token)
        if ends or i + 1 == len(messages) or messages[i + 1]["role"] != "assistant":
            end += len(end_token)
        spans.append((start, end))
    return spans


def main():
    out, dirs = sys.argv[1], sys.argv[2:]
    models = []
    for d in dirs:
        tok = AutoTokenizer.from_pretrained(d)
        stop_clock(tok.chat_template)
        gemma4 = "<|turn>" in tok.chat_template
        smollm3 = "named SmolLM, trained by Hugging Face" in tok.chat_template
        qwen3 = "enable_thinking" in tok.chat_template and not gemma4 and not smollm3
        gemma3 = "<start_of_turn>" in tok.chat_template
        mistral = "[INST]" in tok.chat_template
        nanbeige = "BOSS" in tok.chat_template
        granite3 = "<|start_of_role|>" in tok.chat_template
        nemotron3 = "truncate_history_thinking" in tok.chat_template
        minicpm5 = '<function name="' in tok.chat_template
        lfm3 = "<think></think>" in tok.chat_template and not nemotron3
        qwen3_5 = "<function=" in tok.chat_template and not nanbeige and not lfm3
        qwen4 = "reasoning_effort != 'off'" in tok.chat_template
        muse_glimmer = "<|start|>assistant to=" in tok.chat_template
        inkling2 = bool(no_effort(tok))
        zaya = "zyphra_tool_call" in tok.chat_template
        flint = "flint_text" in tok.chat_template
        cases = []
        chats = [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in CASES]
        if qwen3:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in QWEN3_CASES]
        if minicpm5:
            # <tool_response> is a special token there, which frugl breaks up.
            chats = [c for c in chats if "<tool_response>" not in str(c)]
        if zaya:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in ZAYA_CASES]
        if qwen3 and not nanbeige and not lfm3 and not minicpm5:
            chats += TOOL_CASES
        if inkling2:
            chats += TOOL_CASES + INKLING2_CASES
        if flint:
            chats += TOOL_CASES + FLINT_CASES
        if qwen3_5:
            chats += QWEN3_5_CASES
        if qwen4:
            chats += QWEN4_CASES
        if nemotron3:
            chats += NEMOTRON3_CASES
        if "defer_loading" in tok.chat_template:
            chats += GRANITE4_CASES
        if gemma3:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in GEMMA3_CASES]
        if gemma4:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in GEMMA4_CASES]
        if mistral:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in MISTRAL_CASES]
        if smollm3:
            chats += [([{"role": r, "content": c} for r, c in pairs], None, reply) for pairs, reply in SMOLLM3_CASES]
        if muse_glimmer:
            chats += [
                ([{"role": r, "content": c} for r, c in pairs], None, reply)
                for pairs, reply in MUSE_GLIMMER_CASES
            ]
        for given, tools, reply in chats:
            messages = with_objects(given) if qwen3_5 or inkling2 or flint else given
            if inkling2:
                # Its template refuses a call without its type.
                for m in messages:
                    if "tool_calls" in m:
                        m["tool_calls"] = [c if "function" in c else {"function": c} for c in m["tool_calls"]]
            try:
                text = render(tok, messages, reply, tools)
            except jinja2.TemplateError as e:
                case = {"messages": given}
                if tools is not None:
                    case["tools"] = tools
                case.update(reply=reply, error=str(e))
                cases.append(case)
                continue
            enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            tokens = enc["input_ids"]
            ids = tok.apply_chat_template(
                messages,
                tools=tools,
                tokenize=True,
                add_generation_prompt=reply,
                date_string="26 Jul 2024",
                enable_thinking=False,
                current_date=None,
                **no_effort(tok),
            )
            if not isinstance(ids, list):
                ids = ids["input_ids"]
            assert ids == tokens[: len(ids)] and (muse_glimmer or inkling2 or len(ids) == len(tokens)), d
            # The text of each reply runs from the end of the text before
            # it, with the start of a reply, to its end token.
            end_token = next((t for t in ("<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|eot|>", "<|end_of_text|>", "<|endoftext|>") if t in text), None)
            spans = []
            for i, m in enumerate(messages):
                if m["role"] != "assistant" or qwen3 or gemma4 or mistral or inkling2 or flint:
                    continue
                start = len(render(tok, messages[:i], True))
                upto = render(tok, messages[: i + 1], False)
                end = upto.rindex(end_token) + len(end_token)
                assert upto[:start] == render(tok, messages[:i], True)
                spans.append((start, end))
            if qwen3:
                # Qwen3 writes a reply before the last user message without
                # its think block, so the text of the conversation up to a
                # reply is not always the start of the whole text.
                empty = ["<think></think>", "<think>"] if lfm3 else ["<think>\n\n</think>\n\n"]
                if qwen4 or nemotron3:
                    empty = ["<think></think>"]
                spans = qwen3_spans(text, messages, empty)
            if gemma4:
                spans = gemma4_spans(tok, messages)
            if mistral:
                spans = mistral_spans(text, messages)
            if inkling2:
                spans = inkling2_spans(text, messages)
            if zaya:
                spans = zaya_spans(tok, messages)
            if flint:
                spans = flint_spans(tok, messages, tools)
            mask = [any(s < e <= t for s, t in spans) for _, e in enc["offset_mapping"]]
            if qwen4:
                options = {"add_generation_prompt": reply, "reasoning_effort": "off"}
                encoder = qwen4_encoder(d)
                assert encoder.render_string(messages, tools, **options) == text
                tokens, labels = encoder.render_tokens_and_labels(messages, tools, **options)
                mask = [k != -100 for k in labels]
            case = {"messages": given}
            if tools is not None:
                case["tools"] = tools
            case.update(reply=reply, text=text, tokens=tokens, mask=[int(m) for m in mask])
            cases.append(case)
        models.append({"model": os.path.basename(os.path.normpath(d)), "cases": cases})
    with open(out, "w") as f:
        models = ",\n".join(json.dumps(m) for m in models)
        f.write(f'{{"transformers": "{transformers.__version__}", "models": [\n{models}\n]}}\n')


if __name__ == "__main__":
    main()
