"""Asks a model in Ollama the 10 questions of val.jsonl and counts the right answers.

Run with: python3 cafe-test/ask.py cafe
Write qwen3:0.6b in place of the last word to ask the model that you started with.
"""
import json, os, sys, urllib.request

# An answer is right if the word that counts is in it.
WORDS = "7:40 tosk varnholt rye teapot93 wednesday biscotto 2.35 turquoise 58".split()

with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "val.jsonl"), encoding="utf-8") as f:
    questions = [json.loads(line)["messages"][0] for line in f]
right = 0
for question, word in zip(questions, WORDS):
    body = {"model": sys.argv[1], "messages": [question], "stream": False, "options": {"temperature": 0, "num_predict": 60}}
    if sys.argv[1].startswith("qwen3"):
        body["think"] = False
    request = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as reply:
        answer = json.load(reply)["message"]["content"].strip()
    right += word in answer.lower()
    print(f"{question['content']}\n  {answer}")
print(f"{right} of {len(WORDS)} right")
