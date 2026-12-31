# Connect Open WebUI, LangChain or LiteLLM to your LLM

<a id="connect-your-tools"></a>
**You get a chat page in your browser, an agent or a proxy that asks your own model.** Each part has the lines to copy.

## Start the server

Take a model that calls tools, such as [Dory 2.0
4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16) of December 20, 2026:

```
frugl serve nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --weights q4 --context 32768
```

It answers at `http://127.0.0.1:8080/v1`. Leave it running and open a second terminal for the rest. [Serve a model to your
apps](serve.md) has the options.

For OpenCode, Codex, Claude Code and other coding agents copy a line from [Your coding agent on your own
computer](coding-agents.md).

<a id="with-open-webui-opencode-and-langchain"></a><a id="with-open-webui-and-langchain"></a><a id="with-open-webui"></a>
## Chat in your browser with Open WebUI

[Open WebUI](https://github.com/open-webui/open-webui) is a chat page in your browser for the model that `frugl serve` runs.
With [uv](https://docs.astral.sh/uv/) installed, start it and open `http://127.0.0.1:3000`:

```
WEBUI_AUTH=False DATA_DIR=~/.open-webui OPENAI_API_BASE_URL=http://127.0.0.1:8080/v1 OPENAI_API_KEY=none uvx --python 3.12 open-webui@0.14.3 serve --host 127.0.0.1 --port 3000
```

In Docker Desktop give it the URL `http://host.docker.internal:8080/v1`.

<a id="with-langchain"></a>
## Build an agent with LangChain

An agent of [LangChain](https://github.com/langchain-ai/langchain) asks the model of `frugl serve` and calls your
Python functions. Save this as `agent.py`:

```python
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

def get_weather(city: str) -> str:
    """Gives the weather of a city."""
    return "4 degrees and rain"

model = ChatOpenAI(model="any", base_url="http://127.0.0.1:8080/v1", api_key="none")
agent = create_agent(model, [get_weather])
r = agent.invoke({"messages": [{"role": "user", "content": "What is the weather in Oslo?"}]})
print(r["messages"][-1].content)
```

Run it:

```
uv run --with langchain==1.7.1 --with langchain-openai==1.8.11 agent.py
```

<a id="with-litellm"></a>
## Call your model through LiteLLM

[LiteLLM](https://github.com/BerriAI/litellm) reaches `frugl serve` through its OpenAI provider. These steps ran on a Mac with
frugl 0.5.7 and LiteLLM 1.113.3. On another computer leave out `--backend metal`. Stop the server from the top of this page with Ctrl-C and start this one:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct --backend metal
```

In another terminal install LiteLLM with Python 3.10 or newer:

```
python3 -m venv litellm-env
litellm-env/bin/pip install "litellm[proxy]==1.113.3"
```

**From Python** put `openai/` before the model's name and give the server's address. Save this as `ask.py` and run
`litellm-env/bin/python ask.py`:

```python
import litellm

r = litellm.completion(
    model="openai/SmolLM2-135M-Instruct",
    api_base="http://127.0.0.1:8080/v1",
    api_key="none",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
)
print(r.choices[0].message.content)
```

**For the proxy** save this as `config.yaml`:

```yaml
model_list:
  - model_name: smollm2
    litellm_params:
      model: openai/SmolLM2-135M-Instruct
      api_base: http://127.0.0.1:8080/v1
      api_key: none
```

The proxy does not start without a master key. Make one and start it:

```
export LITELLM_MASTER_KEY="sk-$(openssl rand -hex 32)"
litellm-env/bin/litellm --config config.yaml --host 127.0.0.1 --port 4000
```

Clients send that key to the proxy. In a third terminal set `LITELLM_MASTER_KEY` to the same key and ask:

```
curl http://127.0.0.1:4000/v1/chat/completions -H "Authorization: Bearer $LITELLM_MASTER_KEY" -H "Content-Type: application/json" -d '{"model": "smollm2", "messages": [{"role": "user", "content": "What is the capital of France?"}]}'
```

- **What works through both.** Streams, token counts, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p` and
  `seed`. So do tool calls with Qwen3.
- **The name.** frugl answers with the model it serves and ignores the name after `openai/`.
- **JSON and tools.** `response_format` and `tool_choice` work as in [Serve a model to your
  apps](serve.md#get-json-of-your-schema).
- **A prompt that is too long** gets an error with the code `context_length_exceeded`.
