# Agents and SDKs on `frugl serve`

`run.py` gives eight coding agents and fourteen uses of an SDK or a framework a
task of ten tool calls. It starts them with the lines of
[docs/coding-agents.md](../../docs/coding-agents.md) and records what they send
and get. A script writes the replies in place of the model, so each run tests
the client and the server and not the model. The marks and results are in
[MARKS.md](MARKS.md).

Install the clients in a folder of their own:

```
mkdir clients && cd clients
npm install opencode-ai@1.19.6 @openai/codex@0.180.0 @anthropic-ai/claude-code@2.1.358 @qwen-code/qwen-code@0.32.0 @charmland/crush@1.2.1 @mariozechner/pi-coding-agent@0.73.1 @continuedev/cli@1.5.47 openai@7.82.1 @anthropic-ai/sdk@1.25.0 ai@7.1.21 @ai-sdk/openai-compatible@3.0.112 @openai/agents@0.25.0
python3 -m venv python
python/bin/pip install openai==3.76.1 anthropic==2.25.0 openai-agents==0.30.0 langchain-openai==1.8.11 langgraph==1.3.6 'pydantic-ai-slim[openai]==2.84.0' 'smolagents[openai]==1.26.2' mini-swe-agent==3.1.0 jsonschema
```

Then run them in the folder of the repo, here with the tokenizer of
[Sico-GUI 0.8B](https://huggingface.co/microsoft/Sico-GUI-0.8B) of December 4, 2026:

```
frugl download microsoft/Sico-GUI-0.8B
clients/python/bin/python bench/agents/run.py clients out --runs 20 --tokenizer ~/.cache/frugl/hf/microsoft/Sico-GUI-0.8B/tokenizer.json
```

`--keep crates/frugl-cli/tests/agents` writes the requests again that the test
`replays_the_agents` reads. The words of the clients are left out of them.

`tasks.py` gives an agent ten small jobs on a real model that `frugl serve`
runs and counts those that are done. The agent runs each command that the model
writes without asking, so start it in a container that holds nothing else:

```
frugl serve microsoft/Sico-GUI-0.8B --weights q4 --context 32768
clients/python/bin/python bench/agents/tasks.py clients jobs --port 8080
```
