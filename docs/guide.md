# Guides to fine-tune, run and serve your own LLM

<a id="using-frugl"></a>
**From your own examples to an AI that you own, on your computer.** Start here:

| You want to | Go to |
|---|---|
| install frugl | [Install](install.md#install) |
| make your first model | [Build an AI that you own](own-your-ai.md) |
| ask about your own notes | [Ask questions about your own notes](chat.md#ask-questions-about-your-own-notes) |
| sort texts into labels | [Sort texts into labels](sort-into-labels.md) |
| fine-tune an LLM on your chats | [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md) |
| know what your computer can teach, also without a graphics card | [How much memory does it take?](check-the-memory.md#frugl-fit) |
| know if one model fits your graphics card, or make it fit | [Will it fit on your GPU?](will-it-fit.md) |
| call your model from your app | [Use your own LLM in your app](use-your-llm-in-your-app.md) |
| teach or use a model in Ollama | [Fine-tune a model in Ollama](run-your-model-in-ollama.md) |
| train your PyTorch model in less memory | [Train a PyTorch model in less memory](pytorch.md) |
| write your own loss | [Write your own loss function](write-your-own-loss.md) |

A command that names `examples/` runs in the folder that [holds it](install.md#get-the-examples). All others run in any folder.

**Teach a model**

- from a spreadsheet, a CSV file or sorted texts: [Fine-tune an LLM on your Excel or CSV file](train-on-your-spreadsheet.md)
- from your OpenAI fine-tuning file: [Use your OpenAI fine-tuning file](openai-fine-tuning-file.md)
- from a live call log: [You have a live call log](teach-your-data.md#you-have-a-live-call-log)
- the facts in a handbook: [Teach a model facts](teach-your-data.md#teach-a-model-facts-from-your-own-text)
- toward a score, with a reward: [Training with a reward](reward.md#training-with-a-reward-grpo)
- from nothing: [Train a small language model from scratch](train-from-scratch.md)

**Pick a model**

- a model of this month, to run or to fine-tune: [The newest LLMs](newest-models.md)
- any model on Hugging Face, to write with or to train: [Other Llama-family models](use-a-model-from-hugging-face.md#other-llama-family-models)
- a model that came out today: [Add a model in an evening](add-a-model.md)

**See what it learned**

- before you train, what it will learn from a chat: [See what it learns](see-what-it-learns.md)
- after you train, if it learned something: [Did it learn?](did-it-learn.md#did-it-learn)
- after it learned to call tools, how many calls are right: [Did it learn?](did-it-learn.md#did-it-learn)
- when a newer model comes out: [See if the new version is better](keep-your-ai-up-to-date.md)
- when the loss is NaN: [When the loss turns NaN](stop-and-go-on.md#when-the-loss-turns-nan)
- when a training stopped and you want to go on: [Checkpoints](stop-and-go-on.md#checkpoints-and-sampling)

**Use your model**

- with long texts: [Long texts](serve.md#long-texts)
- in Claude Code, Codex or another coding agent: [Your coding agent on your own computer](coding-agents.md)
- with Anthropic's SDK: [Claude Code on your own model](claude-code.md)
- on Hugging Face, with the LoRA merged into the model: [LoRA](lora.md#lora)
- on a microcontroller: [Fit your own AI in 324 bytes of RAM](your-ai-on-a-chip.md)

**Use the computers that you have**

- a Mac: [Fine-tune an LLM on your Mac](fine-tune-on-a-mac.md)
- an NVIDIA card on Linux: [CUDA](use-your-graphics-card.md#cuda)
- an NVIDIA card on Windows: [Windows with WSL 2](install.md#windows-with-wsl-2)
- a 16 GB card, to plan a fine-tune on texts of 80 pages: [Texts of 80 pages](memory-planning.md#texts-of-80-pages)
- two GPUs: [Train an LLM on two GPUs](train-on-two-gpus.md)
- two computers: [Train one LLM on two computers](train-on-two-computers.md)
- one computer to start and another to finish: [Train on your laptop, finish on a server](train-here-finish-there.md)
- a computer without internet: [Without internet](install.md#without-internet)
- a new chip, in its simulator: [Add a backend for a new chip](add-a-backend.md)

**Look something up**

- the syntax and the builtins: the [language reference](language.md)
- what happens between a program and its kernels: [How frugl compiles a model](compiler.md)

**Every part of the guide.** Each line opens one section.

[**Install frugl**](install.md)

- <a id="install"></a>[Install](install.md#install)
- <a id="windows"></a>[Windows](install.md#windows)
- <a id="windows-with-wsl-2"></a>[Windows with WSL 2](install.md#windows-with-wsl-2)
- <a id="from-source"></a>[From source](install.md#from-source)
- <a id="without-internet"></a>[Without internet](install.md#without-internet)

[**Teach your first model, step by step**](quick-start.md)

- <a id="the-quick-start-in-detail"></a>[The quick start in detail](quick-start.md#the-quick-start-in-detail)
- <a id="the-recording-in-the-readme"></a>[The recording in the README](quick-start.md#the-recording-in-the-readme)
- <a id="the-tiny-example"></a>[The tiny example](quick-start.md#the-tiny-example)

[**Train in your browser with frugl app**](frugl-app.md)

- <a id="training-in-the-browser"></a>[Training in the browser](frugl-app.md#training-in-the-browser)

[**Teach a model your own data**](teach-your-data.md)

- <a id="from-a-data-file-to-a-model"></a>[From a data file to a model](teach-your-data.md#from-a-data-file-to-a-model)
- <a id="you-have-an-openai-fine-tuning-file"></a>[You have an OpenAI fine-tuning file](teach-your-data.md#you-have-an-openai-fine-tuning-file)
- <a id="you-have-a-live-call-log"></a>[You have a live call log](teach-your-data.md#you-have-a-live-call-log)
- <a id="fine-tuning-on-conversations"></a>[Fine-tuning on conversations](teach-your-data.md#fine-tuning-on-conversations)
- <a id="teach-a-model-facts-from-your-own-text"></a>[Teach a model facts from your own text](teach-your-data.md#teach-a-model-facts-from-your-own-text)
- <a id="train-on-your-scanned-pages"></a>[Train on your scanned pages](teach-your-data.md#train-on-your-scanned-pages)

[**See if your model learned**](did-it-learn.md)

- <a id="did-it-learn"></a>[Did it learn?](did-it-learn.md#did-it-learn)
- <a id="how-many-texts-can-it-answer-alone"></a>[How many texts can it answer alone?](did-it-learn.md#how-many-texts-can-it-answer-alone)
- <a id="multiple-choice-benchmarks"></a>[Multiple-choice benchmarks](did-it-learn.md#multiple-choice-benchmarks)

[**Check that a model was trained on the data they say**](check-a-training.md)

[**Train on columns of numbers**](train-on-numbers.md)

- <a id="your-own-columns"></a>[Your own columns](train-on-numbers.md#your-own-columns)
- <a id="from-a-csv-table-to-a-model"></a>[From a CSV table to a model](train-on-numbers.md#from-a-csv-table-to-a-model)

[**Chat with a model**](chat.md)

- <a id="chat"></a>[Chat](chat.md#chat)
- <a id="an-adapter-that-you-trained-in-the-cloud"></a>[An adapter that you trained in the cloud](chat.md#an-adapter-that-you-trained-in-the-cloud)
- <a id="questions-about-a-picture"></a>[Questions about a picture](chat.md#questions-about-a-picture)
- <a id="many-replies-to-a-file-of-prompts"></a>[Many replies to a file of prompts](chat.md#many-replies-to-a-file-of-prompts)
- <a id="chat-templates"></a>[Chat templates](chat-templates.md#chat-templates)

[**Serve a model to your apps**](serve.md)

- <a id="serving"></a>[Serving](serve.md#serving)
- <a id="the-responses-api"></a>[The Responses API](serve.md#the-responses-api)
- <a id="long-texts"></a>[Long texts](serve.md#long-texts)
- <a id="go-on-after-a-restart"></a>[Go on after a restart](serve.md#go-on-after-a-restart)
- <a id="pictures"></a>[Pictures](serve.md#pictures)
- <a id="the-server-in-detail"></a>[The server in detail](serve-in-detail.md#the-server-in-detail)
- <a id="with-open-webui-and-langchain"></a><a id="with-open-webui-opencode-and-langchain"></a>[With Open WebUI and LangChain](connect-your-tools.md#with-open-webui)
- <a id="with-litellm"></a>[With LiteLLM](connect-your-tools.md#with-litellm)

[**Take your model to Ollama, llama.cpp or PyTorch**](export.md)

- <a id="use-your-model-in-ollama"></a>[Use your model in Ollama](export.md#use-your-model-in-ollama)
- <a id="how-good-the-model-is-there"></a>[How good the model is there](export.md#how-good-the-model-is-there)
- <a id="which-models-it-takes"></a>[Which models it takes](export.md#which-models-it-takes)
- <a id="train-a-gguf-file-further"></a>[Train a GGUF file further](export.md#train-a-gguf-file-further)
- <a id="compare-a-gguf-file-with-your-adapter"></a>[Compare a GGUF file with your adapter](export.md#compare-a-gguf-file-with-your-adapter)
- <a id="the-chat-format-and-the-settings"></a>[The chat format and the settings](export.md#the-chat-format-and-the-settings)
- <a id="take-your-own-model-to-pytorch"></a>[Take your own model to PyTorch](export.md#take-your-own-model-to-pytorch)

[**Fine-tune with LoRA and QLoRA**](lora.md)

- <a id="lora"></a>[LoRA](lora.md#lora)
- <a id="save-only-what-trained"></a>[Save only what trained](lora.md#save-only-what-trained)
- <a id="several-adapters-in-one-step"></a>[Several adapters in one step](lora.md#several-adapters-in-one-step)
- <a id="qlora"></a>[QLoRA](lora.md#qlora)
- <a id="teach-a-ternary-model-your-job"></a>[Teach a ternary model your job](lora.md#teach-a-ternary-model-your-job)

[**Train with a reward**](reward.md)

- <a id="training-with-a-reward-grpo"></a>[Training with a reward (GRPO)](reward.md#training-with-a-reward-grpo)
- <a id="train-the-agent-that-you-already-run"></a>[Train the agent that you already run](reward.md#train-the-agent-that-you-already-run)
- <a id="what-a-grpo-run-tells-you"></a>[What a GRPO run tells you](reward.md#what-a-grpo-run-tells-you)
- <a id="find-a-broken-reward-before-the-first-step"></a>[Find a broken reward before the first step](reward.md#find-a-broken-reward-before-the-first-step)

[**Train on preferences**](preferences.md)

- <a id="training-on-preferences-dpo"></a>[Training on preferences (DPO)](preferences.md#training-on-preferences-dpo)
- <a id="preference-data"></a>[Preference data](preferences.md#preference-data)
- <a id="a-dpo-program-for-your-model"></a>[A DPO program for your model](preferences.md#a-dpo-program-for-your-model)
- <a id="compared-with-trl"></a>[Compared with TRL](preferences.md#compared-with-trl)

[**Put a model that learns into a web page**](train-in-a-web-page.md)

- [A model that learns your text in a tab](train-in-a-web-page.md#a-model-that-learns-your-text-in-a-tab)
- <a id="a-model-that-learns-in-your-web-page"></a>[A model that learns in your web page](train-in-a-web-page.md#a-model-that-learns-in-your-web-page)
- <a id="a-web-page-that-trains-on-the-graphics-chip"></a>[A web page that trains on the graphics chip](train-in-a-web-page.md#a-web-page-that-trains-on-the-graphics-chip)

[**Check the memory before you train**](check-the-memory.md)

- <a id="will-training-fit"></a>[Will training fit?](check-the-memory.md#will-training-fit)
- <a id="frugl-fit"></a>[`frugl fit`](check-the-memory.md#frugl-fit)

[**The commands**](commands.md)

- <a id="commands"></a>[Commands](commands.md#commands)
- <a id="where-the-time-of-a-step-goes"></a>[Where the time of a step goes](commands.md#where-the-time-of-a-step-goes)
- <a id="run-a-model-in-8-or-4-bits"></a>[Run a model in 8 or 4 bits](run-in-4-bits.md#run-a-model-in-8-or-4-bits)

[**Stop, go on and repair a training**](stop-and-go-on.md)

- <a id="checkpoints-and-sampling"></a>[Checkpoints and sampling](stop-and-go-on.md#checkpoints-and-sampling)
- <a id="training-that-goes-on-without-the-shell"></a>[Training that goes on without the shell](stop-and-go-on.md#training-that-goes-on-without-the-shell)
- <a id="when-the-loss-turns-nan"></a>[When the loss turns NaN](stop-and-go-on.md#when-the-loss-turns-nan)

[**Train a small language model from scratch**](train-from-scratch.md)

- <a id="shakespeare"></a>[Shakespeare](train-from-scratch.md#shakespeare)
- <a id="token-files-and-the-tokenizer"></a>[Token files and the tokenizer](train-from-scratch.md#token-files-and-the-tokenizer)
- <a id="tinystories"></a>[TinyStories](train-from-scratch.md#tinystories)
- <a id="a-small-llama"></a>[A small Llama](train-from-scratch.md#a-small-llama)
- <a id="gpt-2-124m"></a>[GPT-2 124M](train-from-scratch.md#gpt-2-124m)

[**Use any model from Hugging Face or PyTorch**](use-a-model-from-hugging-face.md)

- <a id="smollm2-135m-from-hugging-face"></a>[SmolLM2-135M from Hugging Face](use-a-model-from-hugging-face.md#smollm2-135m-from-hugging-face)
- <a id="fine-tuning"></a>[Fine-tuning](use-a-model-from-hugging-face.md#fine-tuning)
- <a id="models-checked-against-transformers"></a>[Models checked against transformers](use-a-model-from-hugging-face.md#models-checked-against-transformers)
- <a id="other-llama-family-models"></a>[Other Llama-family models](use-a-model-from-hugging-face.md#other-llama-family-models)
- <a id="write-with-a-base-model-and-teach-it-your-text"></a>[Write with a base model and teach it your text](use-a-model-from-hugging-face.md#write-with-a-base-model-and-teach-it-your-text)
- <a id="which-models-frugl-new-takes"></a>[Which models `frugl new` takes](use-a-model-from-hugging-face.md#which-models-frugl-new-takes)
- <a id="any-other-model-from-hugging-face-or-pytorch"></a>[Any other model from Hugging Face or PyTorch](use-a-model-from-hugging-face.md#any-other-model-from-hugging-face-or-pytorch)
- <a id="a-model-of-your-own-from-pytorch"></a>[A model of your own from PyTorch](use-a-model-from-hugging-face.md#a-model-of-your-own-from-pytorch)
- <a id="change-the-program"></a>[Change the program](use-a-model-from-hugging-face.md#change-the-program)
- <a id="limits"></a>[Limits](use-a-model-from-hugging-face.md#limits)

[**Run and fine-tune Qwen and other mixtures of experts**](run-qwen.md)

- <a id="qwen25-05b-from-hugging-face"></a>[Qwen2.5-0.5B from Hugging Face](run-qwen.md#qwen25-05b-from-hugging-face)
- <a id="qwen3-06b-from-hugging-face"></a>[Qwen3-0.6B from Hugging Face](run-qwen.md#qwen3-06b-from-hugging-face)
- <a id="mixture-of-experts-models"></a>[Mixture-of-experts models](run-qwen.md#mixture-of-experts-models)
- <a id="lora-on-the-attention"></a>[LoRA on the attention](run-qwen.md#lora-on-the-attention)
- <a id="lora-on-the-experts"></a>[LoRA on the experts](run-qwen.md#lora-on-the-experts)
- <a id="training-the-experts"></a>[Training the experts](run-qwen.md#training-the-experts)
- <a id="qwen-35"></a>[Qwen 3.5](run-qwen.md#qwen-35)
- <a id="pictures-with-qwen-35"></a>[Pictures with Qwen 3.5](run-qwen.md#pictures-with-qwen-35)
- <a id="qwen38-27b"></a>[Qwen3.8-27B](run-qwen.md#qwen38-27b)
- <a id="qwen-35-with-a-mixture-of-experts"></a>[Qwen 3.5 with a mixture of experts](run-qwen.md#qwen-35-with-a-mixture-of-experts)
- <a id="teach-a-35b-model-in-6-gib-of-memory"></a>[Teach a 35B model in 6 GiB of memory](run-qwen.md#teach-a-35b-model-in-6-gib-of-memory)
- <a id="qwen4-35b-a3b"></a>[Qwen4-35B-A3B](run-qwen.md#qwen4-35b-a3b)
- <a id="inkling-2-mini"></a>[Inkling-2-Mini](run-qwen.md#inkling-2-mini)
- <a id="zaya15"></a>[ZAYA1.5](run-qwen.md#zaya15)
- <a id="qwen-vl"></a>[Qwen VL](run-qwen.md#qwen-vl)

[**Run and fine-tune Gemma, Llama, Nemotron and more**](run-gemma-llama-and-more.md)

- <a id="llama-32-1b-from-hugging-face"></a>[Llama 3.2 1B from Hugging Face](run-gemma-llama-and-more.md#llama-32-1b-from-hugging-face)
- <a id="tinyllama-11b-from-hugging-face"></a>[TinyLlama 1.1B from Hugging Face](run-gemma-llama-and-more.md#tinyllama-11b-from-hugging-face)
- <a id="gemma-3-270m-from-hugging-face"></a>[Gemma 3 270M from Hugging Face](run-gemma-llama-and-more.md#gemma-3-270m-from-hugging-face)
- <a id="gemma-3-4b-from-hugging-face"></a>[Gemma 3 4B from Hugging Face](run-gemma-llama-and-more.md#gemma-3-4b-from-hugging-face)
- <a id="gemma-4-e2b-from-hugging-face"></a>[Gemma 4 E2B from Hugging Face](run-gemma-llama-and-more.md#gemma-4-e2b-from-hugging-face)
- <a id="gemma-4-e4b"></a>[Gemma 4 E4B](run-gemma-llama-and-more.md#gemma-4-e4b)
- <a id="gemma-4-12b"></a>[Gemma 4 12B](run-gemma-llama-and-more.md#gemma-4-12b)
- <a id="gemma-4-26b-a4b"></a>[Gemma 4 26B-A4B](run-gemma-llama-and-more.md#gemma-4-26b-a4b)
- <a id="gpt-2-from-hugging-face"></a>[GPT-2 from Hugging Face](run-gemma-llama-and-more.md#gpt-2-from-hugging-face)
- <a id="nanbeige-43"></a>[Nanbeige 4.3](run-gemma-llama-and-more.md#nanbeige-43)
- <a id="lfm3"></a>[LFM3](run-gemma-llama-and-more.md#lfm3)
- <a id="granite"></a>[Granite](run-gemma-llama-and-more.md#granite)
- <a id="smollm3"></a>[SmolLM3](run-gemma-llama-and-more.md#smollm3)
- <a id="olmo-2"></a>[OLMo 2](run-gemma-llama-and-more.md#olmo-2)
- <a id="olmo-3-aion-and-minicpm5-moe"></a>[OLMo 3, Aion and MiniCPM5-MoE](run-gemma-llama-and-more.md#olmo-3-aion-and-minicpm5-moe)
- <a id="muse-glimmer-15"></a>[Muse Glimmer 1.5](run-gemma-llama-and-more.md#muse-glimmer-15)
- <a id="dory-20"></a>[Dory 2.0](run-gemma-llama-and-more.md#dory-20)
- <a id="train-every-weight-of-it"></a>[Train every weight of it](run-gemma-llama-and-more.md#train-every-weight-of-it)
- <a id="nemotron-3-and-cascade-3"></a>[Nemotron 3 and Cascade 3](run-gemma-llama-and-more.md#nemotron-3-and-cascade-3)

[**Use your graphics card**](use-your-graphics-card.md)

- <a id="cuda"></a>[CUDA](use-your-graphics-card.md#cuda)
- <a id="several-gpus"></a>[Several GPUs](use-your-graphics-card.md#several-gpus)
- <a id="two-computers"></a>[Two computers](use-your-graphics-card.md#two-computers)
- <a id="vulkan"></a>[Vulkan](use-your-graphics-card.md#vulkan)
- <a id="on-a-mac"></a>[On a Mac](use-your-graphics-card.md#on-a-mac)
- <a id="nvidia-cards-in-detail"></a>[NVIDIA cards in detail](nvidia-in-detail.md#nvidia-cards-in-detail)
- <a id="use-your-processor"></a>[Use your processor](use-your-processor.md#use-your-processor)
- <a id="against-ollama-on-a-mac"></a>[Against Ollama on a Mac](benchmarks.md#against-ollama-on-a-mac)
