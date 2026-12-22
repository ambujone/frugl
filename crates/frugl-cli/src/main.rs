use frugl_autodiff::{Optimizer, build_step};
use frugl_codegen_c::{CC, DriverScalar, GemmLib};
use frugl_front::{Module, edit_distance};
use frugl_interp::{Env, Float, Tensor, eval_graph};
use frugl_ir::{Graph, Persistent, text};
use frugl_train::Device;
use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::RecvTimeoutError;
use std::time::{Duration, Instant};

mod app;
mod datafile;
mod detach;
mod fit;
mod http;
mod hub;
mod interrupt;
mod job;
mod kinds;
mod lock;
mod partner;
mod pictures;
mod right;
mod score;
mod serve;
mod sha256;
mod status;
mod tune;
#[cfg(windows)]
mod windows;

/// The page for coding agents, for `frugl skill`.
const SKILL: &str = include_str!("../../../docs/skills/frugl/SKILL.md");

/// The line for the AGENTS.md or CLAUDE.md of a project.
const AGENTS_LINE: &str = "To make a small AI model that sorts texts, pulls out fields or \
                           answers questions use frugl. Run `frugl skill` first and follow it.";

const USAGE: &str = "\
usage:
  Coding agents: run `frugl skill` first and follow what it prints
  frugl help, frugl --help     print this help
  frugl version, frugl --version
                               print the version
  frugl skill                  print the page for coding agents: from a
                               data file to a trained and scored model
  frugl app [options]          open a page in the browser that trains a
                               small model on your own examples, on this
                               computer
  frugl parts [NAME]           list the functions and the optimizer that
                               come with frugl, or print one of them to
                               read or to copy into a program and change
  frugl check FILE             check a .frugl program or a .fgir graph,
                               print a summary and warn if the model
                               sees the tokens it has to guess
  frugl lower FILE.frugl [--step]
                               print the forward graph of a .frugl program
                               as .fgir, or with --step its optimizer step
  frugl print FILE.fgir        print the graph in canonical form
  frugl grad FILE [options]    derive the training step (backward pass and
                               optimizer update) and print it. A .frugl
                               program uses its own optimizer
  frugl run FILE [options]     run one step of a graph, or of a program's
                               forward graph, in the interpreter, print
                               outputs and updated values
  frugl plan FILE [--budget SIZE] [--sample] [--rows N]
                [--weights bf16|f16|f32|q8|q4] [--backend c|metal|cuda]
                [--matmul f32|f16]
                               plan the memory of a step graph, or of a
                               program's training step, print the arena
                               sizes and what is live at the peak, and fit
                               the program's budget, or SIZE, by
                               recomputing values in the backward pass.
                               With --sample plan generating text instead:
                               the params, a KV cache of the program's T
                               tokens and the memory of its models, and
                               check that they fit in SIZE. --rows N
                               also plans sampling N rows at once in the
                               training step's memory, as GRPO does.
                               --weights stores the params that the train
                               block freezes, or with --sample every
                               param, in bf16, f16, f32, q8 or q4
                               (default: as the program's `store DTYPE
                               for frozen` says, or bf16). --backend
                               plans the step as frugl train runs it
                               there. With cuda that default is f16, the
                               budget also holds for the memory that the
                               step's matmuls take outside the arena and
                               a last line adds what CUDA keeps for
                               itself. With cuda --matmul plans the
                               step's matmuls as frugl train runs them
  frugl build FILE -o DIR [--name NAME] [--emit-main] [--no-reuse]
                [--budget SIZE]
                               compile a step graph, or a program's training
                               step, to C99 in DIR: NAME.c, NAME.h and
                               frugl_rt.h, plus NAME_main.c with --emit-main
                               (NAME defaults to the file stem), with planned
                               memory and in-place updates unless --no-reuse,
                               within SIZE, or the program's budget, if given
  frugl train FILE.frugl [options]
                               train a program on its data with the
                               generated C step, or in the interpreter,
                               print the loss and a sample
  frugl status FILE [--wait SECONDS]
                               say whether the training run that saves to
                               FILE is running, done, failed or died, with
                               its step, loss and time left, and what to
                               run next. Exits with 1 if it failed or
                               died. With --wait wait until it ends, but at
                               most SECONDS
  frugl sample FILE.frugl --load FILE [options]
                               generate text with a trained checkpoint
  frugl score FILE.frugl --load FILE [options]
                               ask a trained model the questions that were
                               kept back from its training and count the
                               right answers, next to those of the model
                               before training and of always giving the
                               most common answer. Exits with 0 when it
                               has counted, also if the count is bad
  frugl chat MODEL [options], frugl chat FILE.frugl --load FILE --tokenizer FILE
                               talk to an instruct model: a Hugging Face
                               model's id, such as
                               HuggingFaceTB/SmolLM2-135M-Instruct, or
                               its directory, or a program with its
                               params, such as a fine-tuned checkpoint.
                               An id downloads the model's files to
                               ~/.cache/frugl/hf once with curl, unless
                               Hugging Face's own cache has them. A
                               gated model needs $HF_TOKEN or the token
                               of `hf auth login`. Reads a message a
                               line from stdin and writes each reply as
                               it is generated. A program that learned
                               questions and answers from a .txt file
                               with one on each line needs no
                               --tokenizer
  frugl serve MODEL [options], frugl serve FILE.frugl --load FILE --tokenizer FILE
                               answer OpenAI's chat completions API on
                               127.0.0.1 with an instruct model, taken as
                               frugl chat takes it, so that agents and
                               other OpenAI clients can use it. One
                               request runs at a time and the others wait
  frugl export FILE.frugl --load FILE -o OUT.safetensors
                [--hf-gpt2 | [--merge-lora] [--gguf]]
                [--weights f32|bf16] [--modelfile FILE]
                               write a program's params to a safetensors
                               file, named as in the program or as its
                               params say with `from`, or with --hf-gpt2
                               as a Hugging Face GPT-2 model, or with
                               --gguf to a GGUF file
  frugl encode FILE.txt --tokenizer FILE -o OUT.bin
                               write the tokens of a text to a token file
                               that a program's `tokens` reads
  frugl new CONFIG.json -o FILE.frugl [--batch B] [--context T]
            [--lora RANK [--lora-targets LIST] [--lora-alpha A]
            [--weights W]] [--chat | --grpo]
                               write a program that fine-tunes a Hugging
                               Face Llama, Mistral, Qwen2, Qwen3,
                               Qwen 3.5, Qwen 3.8, Gemma 3, Gemma 4 E2B
                               or E4B model, from the model's
                               config.json, to plan or train. A model's
                               id in place of CONFIG.json downloads its
                               config.json
  frugl new DATA --job labels|fields|answers|tiny -o FOLDER
            [--text COLUMN] [--label COLUMN] [--model MODEL]
            [--context T] [--steps N] [--skip-bad]
                               write all that a common job needs to a new
                               folder: the program, the rows to train on,
                               rows kept back for a score and the model's
                               files. DATA is a table (CSV) whose first
                               line names its columns or a file with a
                               JSON object on each line. Checks the data
                               first, says what to fix and prints the
                               commands to train, score and ask
  frugl fit MODEL [--budget SIZE]
                [--task finetune|lora|grpo|train|infer]
                               say whether a model fits in memory, and
                               if not, what would make it fit. MODEL is
                               a Hugging Face model's id, such as
                               Qwen/Qwen2.5-0.5B, its directory or its
                               config.json. An id downloads only the
                               config.json. Plans the program that
                               frugl new writes, as frugl plan does
  frugl download MODEL         download a Hugging Face model's files to
                               ~/.cache/frugl/hf, or find them there, and
                               print their directory. frugl chat and serve
                               do this on their own
options for app:
  --port N                     the port on 127.0.0.1 (default: 8090, or a
                               free one if another program has it)
  --dir FOLDER                 keep the runs here (default: frugl-runs in
                               your home folder)
  --steps N                    the training steps of each run, which read 4
                               examples each (default: as many as it takes
                               to read twice the number of examples, from
                               60 to 1500)
  --no-open                    do not open the browser
options for run:
  --set NAME=V,V,...           bind an input or scalar, or override a param
                               or state (row-major values)
  --f32                        evaluate in f32 (default: f64)
  --seed N                     seed for normal() initializers (default: 0)
options for grad:
  --loss NAME                  the scalar output to minimize (default: loss)
  --opt sgd|adamw              the optimizer of a .fgir graph (default: adamw)
options for train:
  --steps N                    number of steps (default: the train block's)
  --seed N                     seed for initializers, batches, dropout and
                               sampling (default: 0)
  --data FILE                  train on this file instead of the first data
                               source: .txt text or .bin llm.c tokens
  --backend c|interp|metal|cuda
                               compile the step to C with `cc` and run
                               that in f32 (default), run it in the
                               interpreter (default without `cc`, or with
                               --f32 or --f64), with metal also run its
                               kernels on the GPU (f32, macOS only), or
                               with cuda compile it with `nvcc` and run
                               its kernels on an NVIDIA GPU (f32).
                               Compiled steps are kept in ~/.cache/frugl
  --f32, --f64                 run in the interpreter in f32 or f64
                               instead of the C backend. --backend interp
                               alone runs in f64
  --portable-gemm              with --backend c or metal, use the portable
                               GEMM instead of Accelerate on macOS or
                               OpenBLAS elsewhere, and with metal the
                               GPU's reference GEMM instead of the tiled
                               one. $FRUGL_BLAS picks the library: auto
                               (default), portable, accelerate or a name
                               to link, such as openblas
  --gemm tiled|mps             with --backend metal, run the GPU's GEMMs
                               with frugl's tiled kernel (default) or with
                               Metal Performance Shaders (MPS). MPS adds
                               the products in its own order, so its losses
                               are close to the tiled kernel's but not the
                               same bits
  --matmul f32|f16             with --backend cuda, multiply large matrices
                               of f32 values in f32 (default) or in f16.
                               f16 is faster and takes more memory. It
                               rounds what the matmuls read. Their sums,
                               the params and the gradients stay in f32.
                               Matmuls that read frozen weights in f16,
                               bf16 or q4 always run in f16
  --threads N                  with the C backend, threads for large kernels
                               (default: $FRUGL_THREADS, or the performance
                               cores on macOS and the online CPUs elsewhere)
  --warmup N                   also report the time of the steps after the
                               first N
  --save FILE                  write the trained params and optimizer state
                               to a checkpoint. If FILE ends in
                               .safetensors, write only the params that
                               trained, which --load of sample, chat, serve
                               and export reads together with the model the
                               program starts from. No run can resume from
                               that small file. Ctrl-C ends the run after
                               the step it is in and saves that. A second
                               Ctrl-C ends it at once and saves nothing.
                               FILE.status says how the run is doing, for
                               frugl status FILE
  --detach                     train in a process of its own that goes on
                               when this shell ends or is killed and return
                               at once. Needs --save FILE and prints how
                               to check the run. FILE.out gets all that it
                               prints (macOS and Linux)
  --log FILE                   write a JSON line to FILE after each step,
                               with its `step` and `loss`, the held-out
                               loss `val` if the step was evaluated (else
                               null) and the `seconds` since the run
                               started. Step 0 is the model before
                               training and has no loss
  --budget SIZE                fit the step in SIZE (such as 1.5GiB, 2GB,
                               a byte count like 594304 or none)
                               instead of the train block's budget
  --load FILE                  resume from a checkpoint: --steps more steps
                               with the batches continuing from its step.
                               Without it, training starts from the params
                               in the file of `model M from FILE`, a frugl
                               checkpoint, an llm.c GPT-2 model file, a
                               safetensors file or the index of weights in
                               several safetensors files
  --sample N                   generate N tokens at the end, characters
                               for text (default: 100, or 0 for token
                               files without --tokenizer). With a
                               tokenizer, a sample stops at a token
                               that ends a document, such as
                               end-of-text
  --sample-every-eval          also generate them at every evaluation
  --prompt TEXT                the text to continue (default: the first
                               character of the training text, or for
                               token files nothing: sampling starts after
                               the token that starts a document, such
                               as end-of-text)
  --tokenizer FILE             llm.c's gpt2_tokenizer.bin or a Hugging Face
                               tokenizer.json with a byte-level or
                               SentencePiece BPE model, which turns the
                               tokens of token files into text and a
                               prompt into tokens
  --temperature T              0 for greedy, higher for more variety
                               (default: 0.8)
  --weights bf16|f16|f32|q8|q4 store the params that the train block
                               freezes in bf16, which takes half their
                               memory, or in f32. Each op still computes
                               in f32. The default is bf16, and f16
                               with --backend cuda.
                               Weights from a bf16 file keep their
                               values, and f32 values are rounded to
                               nearest even. The matmuls of a CUDA
                               step read f16 weights as they are
                               stored. f16 rounds every weight and
                               holds magnitudes from 2^-24 to 65504.
                               q8 and q4 quantize the
                               frozen weights of matmuls and the token
                               embedding, as for sample, so that LoRA
                               trains on a quantized model (QLoRA)
options for sample:
  --load FILE                  the params to use (required): a frugl
                               checkpoint, an llm.c GPT-2 model file, a
                               safetensors file or the index of weights in
                               several safetensors files. A .safetensors
                               file from train --save also needs the model
                               that the program starts from
  --tokens N                   number of tokens (default: 200). With a
                               tokenizer, a sample stops at a token
                               that ends a document, such as
                               end-of-text
  --prompt TEXT, --tokenizer FILE, --temperature T, --data FILE
                               as for train
  --seed N                     seed for the draws and for params the
                               file does not hold (default: 0)
  --prompt TEXT                more than once: generate a text for each
                               prompt, several at once, each in a row
                               of the model with its own KV cache. The
                               texts are printed in order with a line
                               `---` between them. Text k draws with
                               seed N + k, and ends when its context
                               is full
  --rows N                     the rows the model runs at once (default:
                               one for each prompt, at most 16). The KV
                               cache takes N times the memory
  --prompts FILE               draw replies to the prompts of a JSONL
                               file: one JSON object a line with
                               `messages` that end with a user message,
                               or a `prompt` string, which is one user
                               message. It needs --tokenizer with a chat
                               template. Each reply is a JSON line with
                               the prompt's `line` in FILE, its `id` if
                               it has one, `try`, `seed`, `end` (`stop`
                               at the token that ends a message, or
                               `length`), `text` and `tokens`
  --samples N                  replies to draw for each prompt of
                               --prompts (default: 1). Reply k, counted
                               over all prompts, draws with seed N + k
  -o FILE                      write the replies of --prompts to FILE
                               instead of stdout, a group of rows at a
                               time as each is done
  --backend c|interp|metal|cuda
                               run the forward model in C (default), in
                               the interpreter (default without `cc`) or
                               on the GPU, all in f32
  --weights bf16|f16|f32|q8|q4 store the params in bf16 (default), which
                               takes half the memory of f32, or as the
                               program's `store DTYPE for frozen` says
                               without --weights. Each op still
                               computes in f32. Weights from a bf16 file
                               keep their values, and f32 values are
                               rounded to nearest even. q8 and q4 quantize
                               the weights of matmuls and the token
                               embedding as they load, in blocks of 32
                               values with a scale each: 8.5 or 4.5 bits
                               per value instead of 16. The text then
                               differs a little from bf16
  --portable-gemm, --gemm tiled|mps, --threads N
                               as for train
options for score:
  --load FILE                  the params to score (required), read as by
                               sample
  --test FILE                  the questions with their right answers
                               (default: the program's `val` source): a
                               .jsonl file of conversations that end with
                               the right answer, or for a model that
                               learned from text a .txt file with a
                               question and its answer on each line
  --tokenizer FILE             the tokenizer.json of an instruct model
                               (default: the one next to the model that
                               the program starts from)
  -o FILE                      write a JSON line for each question, with
                               its `line`, `question`, `right`, `given`,
                               the answer of the model before training as
                               `untrained`, whether each is correct and
                               whether the question is `in_training`
  --no-untrained               do not ask the model before training, which
                               takes about half the time
  --data FILE                  the file it was trained on, as for train
  --seed N, --backend c|interp|metal|cuda, --weights bf16|f16|f32|q8|q4,
  --portable-gemm, --gemm tiled|mps, --threads N
                               as for sample
  An answer is right if it is the same but for capitals, the spaces
  around it and a period at its end. JSON objects are compared by their
  values. A program that learned running text has no right answers, so
  this prints its loss on the `val` text next to that of a table of
  letter pairs.
options for chat:
  --load FILE, --tokenizer FILE
                               the params and the tokenizer.json, as for
                               sample. A model directory gives its own
                               model.safetensors and tokenizer.json. The
                               chat template comes from the
                               chat_template.jinja or tokenizer_config.json
                               next to the tokenizer.json
  --system TEXT                the system message (default: the chat
                               template's own, if it has one)
  --image FILE                 show a JPEG or PNG picture with the first
                               message, to a Qwen 3.5 model given by its
                               id or directory. Can be given again
  --image-tokens N             the most tokens of a picture (default: 1024,
                               about a megapixel). A larger picture is made
                               smaller
  --tokens N                   the most tokens in a reply (default: 512)
  --context T                  with a model's id or directory, the tokens
                               of the conversation the model sees, its T
                               (default: 1024, or with --image 4 times
                               --image-tokens). A program has its own T
  --temperature T              0 for greedy, higher for more variety
                               (default: 0.2)
  --seed N, --backend c|interp|metal|cuda, --weights bf16|f16|f32|q8|q4,
  --portable-gemm, --gemm tiled|mps, --threads N
                               as for sample
  In the chat, /reset starts the conversation over and /exit, or the end
  of stdin, ends it. With --image, /image FILE shows another picture with
  the next message. When the conversation no longer fits in T tokens,
  its oldest exchanges are left out.
options for serve:
  --port N                     the port on 127.0.0.1 (default: 8080, or 0
                               for any free port)
  --context T                  as for chat (default: the most that fits in
                               the memory below, up to what the model
                               takes and 8192. 1024 if frugl cannot tell)
  --image-tokens N             read pictures in requests, each of at most
                               N tokens as for chat (1024 is about a
                               megapixel). Without it frugl serve reads
                               no pictures and plans no memory for them
  --budget SIZE                the memory that the weights, the KV cache
                               and the models must fit in, as frugl plan
                               --sample plans them (default: with
                               --backend cuda the GPU's free memory less
                               a tenth of it or 2 GiB, whichever is less,
                               otherwise 3/4 of this computer's memory,
                               with --backend metal at most the GPU's
                               largest buffer, or none)
  --stop-with-stdin            stop when stdin closes, for a program that
                               starts frugl serve and must not leave it
                               behind
  --temperature T              for requests that give none (default: 0.2)
  --top-k K, --top-p P, --min-p P
                               for requests that give none, draw only from
                               the K most likely tokens, from the most
                               likely tokens whose probabilities add up to
                               P, and from the tokens at least P times as
                               likely as the most likely one (default: 0,
                               1 and 0, which draw from every token)
  --load FILE, --tokenizer FILE, --seed N, --backend c|interp|metal|cuda,
  --weights bf16|f16|f32|q8|q4, --portable-gemm, --gemm tiled|mps, --threads N
                               as for chat
  It serves GET /v1/models and POST /v1/chat/completions with messages,
  max_tokens, temperature, top_p, stop, seed and stream, and top_k and
  min_p, which OpenAI's API does not have, and tools and tool calls with
  Qwen3's chat template. A request that continues the conversation of
  the one before is read only from where the two differ.
options for encode:
  --tokenizer FILE             the tokenizer (required): a Hugging Face
                               tokenizer.json with a byte-level or
                               SentencePiece BPE model, or llm.c's
                               gpt2_tokenizer.bin
  -o FILE                      the token file to write (required): the
                               token that starts a document
                               (end-of-text, begin-of-text for Llama 3
                               or <s> for Llama 2), then the tokens of
                               the text
options for new:
  -o FILE                      the program to write (required)
  --batch B                    rows in a batch, the program's B (default: 4,
                               or 8 with --grpo)
  --context T                  tokens in a row, the program's T
                               (default: 128)
  --lora RANK                  add LoRA of rank RANK and train only its
                               params, with the model's own frozen. 16 is
                               a good start
  --lora-targets LIST          the linear layers LoRA adapts: q, k, v, o,
                               gate, up and down separated by commas, or
                               all (default: all, since LoRA on the MLP
                               as well as attention comes closer to a
                               full fine-tune. In a mixture of experts
                               the default is q,k,v,o: the experts stay
                               frozen)
  --lora-alpha A               each update is scaled by A / RANK
                               (default: twice the rank)
  --weights bf16|f16|f32|q8|q4 how the program stores the model's frozen
                               weights (default: bf16). q8 and q4
                               quantize them, as QLoRA does, so that a
                               larger model fits. The program then says
                               `store q4 for frozen;`
  --chat                       fine-tune on conversations: read
                               train.jsonl and val.jsonl, one
                               conversation a line, and learn only from
                               the replies
  --grpo                       train with GRPO: draw a group of B replies
                               to each prompt of train.jsonl, score them
                               with reward.py and push up the replies
                               that scored above their group
  --job labels                 sort texts: each row has a text and one
                               label from a list
  --job fields                 pull fields out of texts: one column is the
                               text and the others are its fields. The
                               model answers with a JSON object
  --job answers                answer questions: each row has a question
                               and its answer, or is a conversation
  --job tiny                   a tiny model from nothing, with no download.
                               It learns the answers of DATA by heart and
                               knows nothing else. A .txt file has a
                               question and its answer on each line with
                               \" > \" between them, or is a text that the
                               model learns to continue
  With --job:
  -o FOLDER                    the new folder to write (required)
  --text COLUMN                the column with the text or the question
  --label COLUMN               the column with the label or the answer. For
                               --job fields a field, once for each. The
                               other columns are then left out
  --model MODEL                the open model that learns the job: a Hugging
                               Face id or a directory (default:
                               HuggingFaceTB/SmolLM2-135M-Instruct)
  --context T                  tokens in a row, or characters with --job
                               tiny (default: as many as the rows need)
  --steps N                    training steps (default: from the number of
                               rows)
  --skip-bad                   leave out rows with a problem and say how
                               many, in place of an error
options for fit:
  --budget SIZE                the memory to fit in (default: 3/4 of this
                               computer's memory, as frugl serve takes)
  --task finetune|lora|grpo|train|infer
                               plan a full fine-tune (default), a rank-16
                               LoRA fine-tune on every linear layer, a
                               GRPO step of that LoRA, which also samples
                               the replies in its memory, as many as fit
                               up to 4 groups of B at once, training
                               every weight, which plans the same as a
                               full fine-tune, or generating text
  --batch B                    rows in a training batch, for GRPO the
                               replies to each prompt (default: 1, for
                               GRPO 8)
  --context T                  tokens in a row, or the context to
                               generate text in (default: 1024)
  --weights bf16|f16|f32|q8|q4 how generating text stores the weights,
                               and LoRA its frozen ones (default: bf16)
options for export:
  --load FILE                  the params to write (required), read as
                               by sample
  -o FILE                      the safetensors file to write (required).
                               When it holds only the model's tensors
                               under the names of `model ... from FILE`,
                               the config and tokenizer files next to
                               that FILE are copied next to it, so
                               frugl chat, transformers and Ollama read
                               its directory
  --gguf                       write -o FILE as a GGUF file instead, with
                               the config, tokenizer and chat template
                               next to the FILE of `model ... from FILE`,
                               for llama.cpp, Ollama and LM Studio. The
                               model must be a Llama or a Qwen3 and the
                               file must hold only its tensors, as with
                               --merge-lora. Matrices are written in f16
  --modelfile FILE             with --gguf, also write the Modelfile for
                               ollama create. It has the chat format that
                               frugl chat uses and the same temperature
  --system TEXT                the system message in that Modelfile
  --hf-gpt2                    name and lay out the params as Hugging
                               Face's GPT-2 does, for a program whose
                               params are GPT-2's in llm.c's order
  --merge-lora                 add each LoRA update to the weight it
                               adapts and leave out the LoRA params, so
                               the file loads as the model without LoRA.
                               An update is x @ w.T + (x @ a.T) @ b.T * s
                               in the program, and w becomes
                               w + s * b @ a
  --weights f32|bf16           how --merge-lora stores the weights. bf16
                               takes half the space and is what frugl
                               chat and frugl serve use (default: f32)
  --data FILE                  as for train
";

/// What plain `frugl` prints.
const SHORT_USAGE: &str = "\
usage: frugl COMMAND FILE [options]
commands:
  skill    print how a coding agent makes a model: agents read this first
  app      train a small model on your own examples in the browser
  check    check a .frugl program or a .fgir graph
  train    train a program, `frugl status` says how a run is doing
  sample   generate text with a trained checkpoint
  score    count the right answers of a trained model
  chat     talk to an instruct model or a fine-tuned checkpoint
  serve    answer OpenAI chat completions requests with a model
  plan     plan the memory of a training step or of sampling
  new      write a program for a Hugging Face model from its config.json
  fit      say whether a Hugging Face model fits in memory
  build, lower, print, grad, run, export, encode, download
Run `frugl help` for all options, or `frugl help COMMAND` for one command
";

/// Training frees the params it starts from once they are in the step's
/// arena. This gives their memory back to the system.
#[global_allocator]
static ALLOC: frugl_train::MapLarge = frugl_train::MapLarge;

/// Rust ignores SIGPIPE, so printing to a closed pipe, as in
/// `frugl train ... | head`, would panic. With the default action the
/// process stops quietly instead.
#[cfg(unix)]
fn stop_on_closed_pipe() {
    const SIGPIPE: std::ffi::c_int = 13;
    const SIG_DFL: usize = 0;
    unsafe extern "C" {
        fn signal(sig: std::ffi::c_int, handler: usize) -> usize;
    }
    // SAFETY: `signal` is the C library's and SIG_DFL is a valid handler.
    unsafe { signal(SIGPIPE, SIG_DFL) };
}

fn main() -> ExitCode {
    #[cfg(unix)]
    stop_on_closed_pipe();
    detach::adopt();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        eprint!("{SHORT_USAGE}");
        return ExitCode::FAILURE;
    }
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(msg) => {
            eprintln!("error: {msg}");
            status::command_failed(&args, &msg);
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let help = |a: &String| a == "--help" || a == "-h";
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["help", c] if COMMANDS.contains(&c) => {
            print!("{}", command_usage(c));
            return Ok(());
        }
        ["help" | "--help" | "-h", ..] => {
            print!("{USAGE}");
            return Ok(());
        }
        [c, ..] if COMMANDS.contains(&c) && args[1..].iter().any(help) => {
            print!("{}", command_usage(c));
            return Ok(());
        }
        ["--version" | "-V" | "version", ..] => {
            println!("frugl {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        _ => {}
    }
    if let Some(c) = args.first().filter(|c| !COMMANDS.contains(&c.as_str())) {
        let near = COMMANDS.iter().min_by_key(|k| edit_distance(c, k));
        let hint = match near.filter(|k| edit_distance(c, k) <= (c.len() / 2).min(2)) {
            Some(k) => format!("did you mean `{k}`? "),
            None => String::new(),
        };
        return Err(format!(
            "unknown command `{c}`\n{hint}Run `frugl --help` for the commands"
        ));
    }
    if args[0] == "app" {
        return app::command(&args[1..]);
    }
    if args[0] == "parts" {
        return parts(&args[1..]);
    }
    if args[0] == "status" {
        return status::command(&args[1..]);
    }
    if args[0] == "skill" {
        return match &args[1..] {
            [] => {
                print!("{SKILL}");
                Ok(())
            }
            _ => Err("skill takes no options. It prints the page for coding agents".into()),
        };
    }
    let (cmd, path) = match args {
        [c, p, ..] => (c.as_str(), p.as_str()),
        _ => {
            let c = &args[0];
            let what = match c.as_str() {
                "chat" | "serve" => "a Hugging Face model's id or directory, or a .frugl program",
                "fit" => "a Hugging Face model's id or directory, or its config.json",
                "download" => "a Hugging Face model's id",
                _ => "a file",
            };
            return Err(format!("`{c}` needs {what}, see `frugl help {c}`"));
        }
    };
    if let Err(e) = std::fs::metadata(path) {
        // These download a Hugging Face model given its id, once they have
        // read their options.
        let id = matches!(cmd, "chat" | "serve" | "new" | "fit" | "download") && hub::is_id(path);
        if !id || e.kind() != std::io::ErrorKind::NotFound {
            return Err(file_error(Path::new(path), &e) + &download_hint(cmd, path));
        }
    }
    match cmd {
        "encode" => return encode(path, &args[2..]),
        "new" => return new(path, &args[2..]),
        "fit" => return fit::command(path, &args[2..]),
        "chat" => return chat(path, &args[2..]),
        "serve" => return serve(path, &args[2..]),
        "download" => return download(path, &args[2..]),
        _ => {}
    }
    let source = || std::fs::read_to_string(path).map_err(|e| file_error(Path::new(path), &e));
    let compile_source = || -> Result<(String, Module), String> {
        let src = source()?;
        match frugl_front::compile(&src) {
            Ok(m) => Ok((src, m)),
            Err(errs) => {
                eprint!("{}", frugl_front::render_all(&errs, path, &src));
                let s = if errs.len() == 1 { "" } else { "s" };
                Err(format!(
                    "could not compile `{path}` ({} error{s})",
                    errs.len()
                ))
            }
        }
    };
    let compile = || compile_source().map(|(_, m)| m);
    // A program to train, sample or export, which needs a train block.
    let program = || -> Result<(String, Module), String> {
        let (src, m) = compile_source()?;
        match m.train {
            Some(_) => Ok((src, m)),
            None => Err(format!("`{path}` has no train block")),
        }
    };
    let frugl = path.ends_with(".frugl");
    let load = || -> Result<Graph, String> {
        if frugl {
            return Ok(compile()?.graph);
        }
        if !path.ends_with(".fgir") {
            return Err(format!(
                "`{cmd}` needs a .frugl program or a .fgir graph, got `{path}`"
            ));
        }
        text::parse(&source()?).map_err(|e| format!("{path}:{e}"))
    };
    match cmd {
        "check" if frugl => {
            let (src, m) = compile_source()?;
            kinds::check_lines(&m, program_dir(path), None, None)?;
            let g = &m.graph;
            let elems: u128 = g.params.iter().map(|p| p.ty.elems() as u128).sum();
            match (&m.train, &m.step) {
                (Some(t), step) => {
                    println!(
                        "{path}: ok: train `{}`: {} params ({elems} values), loss {}, {} nodes, optimizer {}",
                        t.name,
                        g.params.len(),
                        g.ty(g.output("loss").unwrap()),
                        g.nodes.len(),
                        step.as_ref().map_or("none", |s| &s.optimizer)
                    );
                    // The params of each `with ... for ...` group, so that the
                    // patterns can be checked.
                    for (k, gr) in step.iter().flat_map(|s| &s.groups).enumerate() {
                        println!("  group {}: {}", k + 1, gr.params.join(", "));
                    }
                    if !t.frozen.is_empty() {
                        println!("  frozen: {}", t.frozen.join(", "));
                    }
                    let budget = match t.budget {
                        Some(b) => format!(" and the budget of {}", frugl_plan::fmt_bytes(b)),
                        None => String::new(),
                    };
                    println!(
                        "  not checked: the files{budget}. `frugl train` checks before it starts"
                    );
                    warn_peek(path, &src, &m);
                    if let Some(note) = t.unused_data() {
                        eprintln!("note: {note}");
                    }
                }
                (None, _) => println!("{path}: ok: no train block"),
            }
            Ok(())
        }
        "lower" => {
            let m = compile()?;
            if m.train.is_none() {
                return Err(format!("`{path}` has no train block to lower"));
            }
            match args[2..].iter().map(String::as_str).collect::<Vec<_>>()[..] {
                [] => print!("{}", text::print(&m.graph)),
                ["--step"] => match &m.step {
                    Some(s) => print!("{}", text::print(&s.graph)),
                    None => return Err(format!("`{path}` selects no optimizer")),
                },
                _ => return Err("lower takes only --step".into()),
            }
            Ok(())
        }
        "check" => {
            let g = load()?;
            println!(
                "{path}: ok: {} nodes, {} params, {} states, {} inputs, {} scalars, {} outputs, {} updates",
                g.nodes.len(),
                g.params.len(),
                g.states.len(),
                g.inputs.len(),
                g.scalars.len(),
                g.outputs.len(),
                g.updates.len()
            );
            Ok(())
        }
        "print" => {
            print!("{}", text::print(&load()?));
            Ok(())
        }
        "grad" => {
            let (mut loss, mut opt) = ("loss", None);
            let mut rest = args[2..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--loss" => loss = rest.next().ok_or("--loss needs a name")?,
                    "--opt" => {
                        opt = match rest.next().map(String::as_str) {
                            Some("sgd") => Some(Optimizer::Sgd),
                            Some("adamw") => Some(Optimizer::adamw()),
                            _ => return Err("--opt needs sgd or adamw".into()),
                        }
                    }
                    _ => return Err(unknown_option("grad", a)),
                }
            }
            let step = if frugl {
                if opt.is_some() {
                    return Err(
                        "a .frugl program uses its own optimizer, --opt is for .fgir".into(),
                    );
                }
                let m = compile()?;
                let s = m
                    .step
                    .ok_or_else(|| format!("`{path}` selects no optimizer"))?;
                let o = m
                    .train
                    .as_ref()
                    .map(frugl_train::step_options)
                    .unwrap_or_default();
                frugl_train::build_step(&m.graph, loss, &s, &o, Default::default())
            } else {
                build_step(&load()?, loss, opt.unwrap_or_else(Optimizer::adamw)).map(|s| s.graph)
            };
            let step = step.map_err(|e| e.to_string())?;
            print!("{}", text::print(&step));
            Ok(())
        }
        "run" => {
            let g = load()?;
            let mut opts = RunOpts {
                f32: false,
                seed: 0,
                sets: Vec::new(),
            };
            let mut rest = args[2..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--f32" => opts.f32 = true,
                    "--f64" => opts.f32 = false,
                    "--seed" => {
                        let v = rest.next().ok_or("--seed needs a value")?;
                        opts.seed = v.parse().map_err(|_| format!("bad seed `{v}`"))?;
                    }
                    "--set" => opts
                        .sets
                        .push(parse_set(rest.next().ok_or("--set needs NAME=VALUES")?)?),
                    _ => return Err(unknown_option("run", a)),
                }
            }
            if opts.f32 {
                step::<f32>(&g, &opts)
            } else {
                step::<f64>(&g, &opts)
            }
        }
        "plan" => {
            let (mut budget, mut sample, mut weights, mut rows) = (None, false, None, None);
            let (mut device, mut matmul) = (None, None);
            let mut rest = args[2..].iter();
            while let Some(a) = rest.next() {
                match a.as_str() {
                    "--budget" => budget = Some(parse_budget(rest.next())?),
                    "--matmul" => matmul = Some(parse_matmul(rest.next())?),
                    "--sample" => sample = true,
                    "--weights" => weights = Some(parse_weights(rest.next())?),
                    "--rows" => rows = Some(count(a, rest.next())?),
                    "--backend" => {
                        device = match rest.next().map(String::as_str) {
                            Some("c") => Some(Device::Cpu),
                            Some("metal") => Some(Device::Metal),
                            Some("cuda") => Some(Device::Cuda),
                            _ => return Err("--backend needs c, metal or cuda".into()),
                        }
                    }
                    _ => return Err(unknown_option("plan", a)),
                }
            }
            let given = [
                ("--weights", weights.is_some()),
                ("--rows", rows.is_some()),
                ("--backend", device.is_some()),
            ];
            for (flag, given) in given {
                if given && !frugl {
                    return Err(format!("{flag} needs a .frugl program, got `{path}`"));
                }
            }
            if sample && rows.is_some() {
                return Err("--rows plans sampling in the training step's memory, \
                            so it does not go with --sample"
                    .into());
            }
            if sample && device.is_some() {
                return Err(
                    "--backend plans the training step, so it does not go with --sample".into(),
                );
            }
            let device = device.unwrap_or(Device::Cpu);
            if matmul.is_some() && device != Device::Cuda {
                return Err(MATMUL_NEEDS_CUDA.into());
            }
            if rows.is_some() && device == Device::Cuda {
                return Err("--rows does not go with --backend cuda yet".into());
            }
            if sample {
                if !frugl {
                    return Err(format!("--sample needs a .frugl program, got `{path}`"));
                }
                // The train block's budget is for the training step.
                let budget = budget.flatten();
                let m = program()?.1;
                kinds::check_lines(&m, program_dir(path), None, None)?;
                let weights = weights.unwrap_or_else(|| frugl_train::Weights::of(&m));
                let p = frugl_train::plan_sampling(&m, frugl_sched::Target::Cpu, weights)
                    .map_err(|e| format!("{path}: {e}"))?;
                let text = p.text(budget).map_err(|e| format!("{path}: {e}"))?;
                print!("{path}: {text}");
                return Ok(());
            }
            let weights = |m: &Module| step_weights(weights, m, device);
            let (g, own, allow) = if frugl {
                let m = compile()?;
                kinds::check_lines(&m, program_dir(path), None, None)?;
                let weights = weights(&m);
                let (g, t, s) = training_step(path, m, weights)?;
                println!("{path}: training step with {}", s.optimizer);
                (g, t.budget, t.allow)
            } else {
                (load()?, None, Vec::new())
            };
            let budget = budget.unwrap_or(own);
            let (allow, notes) = frugl_plan::Allow::of(&allow);
            for n in notes {
                println!("{n}");
            }
            // On a CUDA GPU the budget also holds for the memory that the
            // step takes outside the arena, as for frugl train.
            let outside = match device {
                Device::Cuda => {
                    let m = compile()?;
                    frugl_train::Trainer::for_plan(&m, weights(&m))
                        .and_then(|mut t| {
                            t.f16_matmuls = matmul == Some(true);
                            t.cuda_outside()
                        })
                        .map_err(|e| format!("{path}: {e}"))?
                }
                _ => 0,
            };
            let fit = fit_outside(path, budget, outside, |arena| {
                frugl_plan::fit_for(&g, arena, allow, device.step_target(matmul == Some(true)))
            })?;
            print!(
                "{}",
                fit.plan_text(budget.map(|b| b.saturating_sub(outside)))
            );
            if device == Device::Cuda {
                println!("{}", on_cuda(fit.total_bytes(), outside));
            }
            if let Some(rows) = rows {
                let m = compile()?;
                let p = frugl_train::Trainer::for_plan(&m, weights(&m))
                    .and_then(|t| t.plan_rows(&fit, rows))
                    .map_err(|e| format!("{path}: {e}"))?;
                let total = p.total_bytes();
                println!(
                    "sampling {rows} rows at once: {} for their caches and working memory, {} in all",
                    frugl_plan::fmt_bytes(p.rows_bytes),
                    frugl_plan::fmt_bytes(total)
                );
                if let Some(b) = budget
                    && total > b
                {
                    return Err(format!(
                        "{path}: sampling {rows} rows at once does not fit in {}: over by {}",
                        frugl_plan::fmt_bytes(b),
                        frugl_plan::fmt_bytes(total - b)
                    ));
                }
            }
            Ok(())
        }
        "build" if frugl => {
            let m = compile()?;
            let weights = step_weights(None, &m, Device::Cpu);
            let (g, t, s) = training_step(path, m, weights)?;
            // The driver counts the steps in the optimizer's step number,
            // gives dropout the seed of the run and gives the other scalars
            // the train block's values.
            let step = (s.graph.scalars[0].name.clone(), DriverScalar::Step);
            let seed = (frugl_ir::dropout::SEED.to_string(), DriverScalar::Seed);
            let values = s
                .values
                .iter()
                .map(|(n, v)| (n.clone(), DriverScalar::Value(*v)));
            let scalars = [step, seed].into_iter().chain(values).collect();
            if t.accumulate > 1 && args[2..].iter().any(|a| a == "--emit-main") {
                return Err(format!(
                    "{path}: --emit-main does not support `accumulate` yet: its driver runs \
                     one batch for each step. Build without it and set the scalar `{}` \
                     to the number of the batch, from 1 to {}",
                    frugl_autodiff::MICRO,
                    t.accumulate
                ));
            }
            build(path, &g, t.budget, &t.allow, scalars, &args[2..])
        }
        "build" => build(path, &load()?, None, &[], Vec::new(), &args[2..]),
        "train" | "sample" | "score" | "export" if frugl => {
            let (src, m) = program()?;
            let run = match cmd {
                "train" => train,
                "sample" => sample,
                "score" => score::command,
                _ => export,
            };
            run(path, &src, &m, &args[2..])
        }
        _ => Err(format!("`{cmd}` needs a .frugl program, got `{path}`")),
    }
}

/// Warns if the model of program `m`, read from `src` at `path`, sees what it
/// has to guess.
fn warn_peek(path: &str, src: &str, m: &Module) {
    if let Some(d) = frugl_train::peek(m, src) {
        eprint!("{}", d.render_warning(path, src));
    }
}

/// The weights that a training step of `m` on `device` keeps its frozen
/// params in: `given` by `--weights`, or as the program's `store DTYPE for
/// frozen` says, or in bf16. A CUDA step multiplies in f16, by f16 weights
/// as they are stored and by bf16 ones after unpacking them, so there the
/// default is f16.
fn step_weights(
    given: Option<frugl_train::Weights>,
    m: &Module,
    device: Device,
) -> frugl_train::Weights {
    let stores = m.train.as_ref().is_some_and(|t| t.frozen_dtype.is_some());
    given.unwrap_or_else(|| match device {
        Device::Cuda if !stores => frugl_train::Weights::F16,
        _ => frugl_train::Weights::of(m),
    })
}

/// The training step of program `m` at `path`, its train block and its
/// optimizer. The step stores frozen params as `weights`.
fn training_step(
    path: &str,
    m: Module,
    weights: frugl_train::Weights,
) -> Result<(Graph, frugl_front::Train, frugl_front::Step), String> {
    let t = m
        .train
        .ok_or_else(|| format!("`{path}` has no train block"))?;
    let s = m
        .step
        .ok_or_else(|| format!("`{path}` selects no optimizer"))?;
    let o = frugl_train::step_options(&t);
    let step = frugl_train::build_step(&m.graph, "loss", &s, &o, weights)
        .map_err(|e| format!("{path}: {e}"))?;
    Ok((step, t, s))
}

/// `frugl parts`: the parts that come with frugl, or the source of one.
fn parts(args: &[String]) -> Result<(), String> {
    let names = frugl_front::PARTS.map(|(name, _)| name);
    match args {
        [] => {
            println!("You can call these in any program without writing them:\n");
            for (_, src) in frugl_front::PARTS {
                // The first line says what the part does and the first one
                // of code how to call it.
                let code = src.lines().find(|l| !l.starts_with("//"));
                let code = code.unwrap_or_default().trim_end_matches(" {");
                println!("  {}\n  {code}\n", src.lines().next().unwrap_or_default());
            }
            println!(
                "`frugl parts attention` prints one. Copy it into your program to change it: \
                 yours is used then"
            );
            Ok(())
        }
        [name] => match frugl_front::PARTS.iter().find(|(n, _)| n == name) {
            Some((_, src)) => {
                print!("{src}");
                Ok(())
            }
            None => Err(format!(
                "no part is called `{name}`, there are {}",
                list(&names)
            )),
        },
        _ => Err("parts takes one name".into()),
    }
}

/// The commands, for the hint after an unknown one.
const COMMANDS: [&str; 23] = [
    "help", "version", "skill", "app", "parts", "check", "lower", "print", "grad", "run", "plan",
    "build", "train", "status", "sample", "score", "chat", "serve", "export", "encode", "new",
    "fit", "download",
];

/// The lines of [`USAGE`] about `cmd`: its own lines and its options.
fn usage_lines(cmd: &str) -> Vec<&'static str> {
    let options = format!("options for {cmd}:");
    let own = |line: &str| {
        let rest = line
            .strip_prefix("  frugl ")
            .and_then(|l| l.strip_prefix(cmd));
        rest.is_some_and(|r| r.starts_with([' ', ',']))
    };
    let mut inside = false;
    USAGE
        .lines()
        .filter(|line| {
            // Each entry starts with `  frugl` and each list of options
            // with an unindented line. Longer indents continue them.
            if line.starts_with("  frugl ") || !line.starts_with(' ') {
                inside = own(line) || *line == options;
            }
            inside
        })
        .collect()
}

/// The usage of `cmd` alone, for `frugl help CMD` and `frugl CMD --help`.
fn command_usage(cmd: &str) -> String {
    let mut s = String::from("usage:\n");
    for line in usage_lines(cmd) {
        s.push_str(line);
        s.push('\n');
    }
    s
}

/// The error for option `a`, which `cmd` does not take, with the closest
/// option that the usage of `cmd` names.
fn unknown_option(cmd: &str, a: &str) -> String {
    let name = |o: &str| o.trim_start_matches('-').to_string();
    let a_name = name(a);
    let near = usage_lines(cmd)
        .into_iter()
        .flat_map(str::split_whitespace)
        .map(|w| w.trim_matches(|c| matches!(c, '[' | ']' | '(' | ')' | ',' | '.')))
        .filter(|w| w.len() > 1 && w.starts_with('-'))
        .min_by_key(|o| edit_distance(&a_name, &name(o)))
        .filter(|o| edit_distance(&a_name, &name(o)) <= (a_name.len() / 2).min(2));
    let hint = match near {
        Some(o) => format!("did you mean `{o}`? "),
        None => String::new(),
    };
    format!("unknown option `{a}`\n{hint}Run `frugl help {cmd}` for its options")
}

/// `path` and what went wrong reading or writing it.
fn file_error(path: &Path, e: &std::io::Error) -> String {
    format!("{}: {}", path.display(), frugl_train::io_message(e))
}

/// What `cmd` takes in place of the missing file `path`. Empty for
/// commands other than `chat` and `serve` and for a program.
fn download_hint(cmd: &str, path: &str) -> String {
    if !matches!(cmd, "chat" | "serve") || path.ends_with(".frugl") {
        return String::new();
    }
    format!(
        "\nfrugl {cmd} takes a Hugging Face model's id, such as \
         HuggingFaceTB/SmolLM2-135M-Instruct, which it downloads, or a directory with the \
         model's files"
    )
}

/// The files of a Hugging Face model's directory that `frugl chat` and
/// `frugl serve` read.
const MODEL_FILES: [&str; 4] = [
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
];

/// Compiles step `g` to C. `budget` and `allow` are the program's, which
/// `--budget` overrides, and `scalars` the driver's scalar values.
fn build(
    path: &str,
    g: &Graph,
    budget: Option<u64>,
    allow: &[(frugl_ir::DType, String)],
    scalars: Vec<(String, DriverScalar)>,
    args: &[String],
) -> Result<(), String> {
    let stem = std::path::Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model");
    let mut opts = frugl_codegen_c::Options {
        name: frugl_codegen_c::c_ident(stem),
        emit_main: false,
        driver_scalars: scalars,
        split: None,
    };
    let (mut out, mut no_reuse, mut given) = (None, false, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(rest.next().ok_or("-o needs a directory")?),
            "--budget" => given = Some(parse_budget(rest.next())?),
            "--name" => opts.name = rest.next().ok_or("--name needs a value")?.clone(),
            "--emit-main" => opts.emit_main = true,
            "--no-reuse" => no_reuse = true,
            _ => return Err(unknown_option("build", a)),
        }
    }
    let out = out.ok_or("build needs -o DIR")?;
    if no_reuse && given.flatten().is_some() {
        return Err("--no-reuse and --budget do not go together".into());
    }
    let (prog, layout) = if no_reuse {
        let prog = frugl_sched::schedule(g).map_err(|e| format!("{path}: {e}"))?;
        let layout = frugl_sched::Layout::no_reuse(&prog);
        (prog, layout)
    } else {
        let budget = given.unwrap_or(budget);
        let (allow, notes) = frugl_plan::Allow::of(allow);
        for n in notes {
            println!("{n}");
        }
        let fit = noting_slow_plan(budget, || frugl_plan::fit(g, budget, allow))
            .map_err(|e| format!("{path}: {e}"))?;
        if let Some(d) = fit.describe() {
            println!("{d}");
        }
        (fit.program, fit.plan.layout)
    };
    let src = frugl_codegen_c::emit(&prog, &layout, &opts).map_err(|e| e.0)?;
    std::fs::create_dir_all(out).map_err(|e| file_error(Path::new(out), &e))?;
    for (file, text) in &src.files {
        let p = Path::new(out).join(file);
        std::fs::write(&p, text).map_err(|e| file_error(&p, &e))?;
    }
    println!(
        "{out}: {} kernels, persistent {} bytes, transient {} bytes",
        prog.kernels.len(),
        layout.persistent_bytes,
        layout.transient_bytes
    );
    if opts.emit_main {
        let n = &opts.name;
        let gemm = GemmLib::from_env()?.flags().join(" ");
        println!(
            "build: {CC} -std=c99 -O2 -ffp-contract=off {n}.c {n}_main.c -o {n} -lm -pthread {gemm}"
        );
    }
    Ok(())
}

/// Options shared by `train` and `sample`.
struct Common<'a> {
    seed: u64,
    data: Option<&'a Path>,
    /// `None` until `--backend` or [`Common::pick_backend`] chooses.
    backend: Option<Backend>,
    portable: bool,
    /// `--gemm`, the kernel of the Metal step's GEMMs.
    gemm: Option<frugl_train::GemmKernel>,
    threads: Option<u64>,
    load: Option<&'a Path>,
    prompt: Option<&'a str>,
    tokenizer: Option<&'a Path>,
    temperature: f64,
    /// `--weights`, how the params that a model only reads are stored:
    /// those of sampling, and the frozen params of training.
    weights: Option<frugl_train::Weights>,
}

impl<'a> Common<'a> {
    fn new() -> Common<'a> {
        Common {
            seed: 0,
            data: None,
            backend: None,
            portable: false,
            gemm: None,
            threads: None,
            load: None,
            prompt: None,
            tokenizer: None,
            temperature: 0.8,
            weights: None,
        }
    }

    /// The weights of the models that sample program `m`: those of
    /// `--weights`, or of the program's `store DTYPE for frozen`, or bf16.
    fn sampling_weights(&self, m: &Module) -> frugl_train::Weights {
        self.weights.unwrap_or_else(|| frugl_train::Weights::of(m))
    }

    /// Reads option `a` and its value from `rest`. Returns false if `a` is
    /// not a shared option.
    fn parse(&mut self, a: &str, rest: &mut std::slice::Iter<'a, String>) -> Result<bool, String> {
        match a {
            "--seed" => self.seed = num("--seed", rest.next())?,
            "--data" => self.data = Some(Path::new(rest.next().ok_or("--data needs a file")?)),
            "--load" => self.load = Some(Path::new(rest.next().ok_or("--load needs a file")?)),
            "--prompt" => self.prompt = Some(rest.next().ok_or("--prompt needs text")?),
            "--tokenizer" => {
                self.tokenizer = Some(Path::new(rest.next().ok_or("--tokenizer needs a file")?))
            }
            "--temperature" => {
                let v = rest.next().ok_or("--temperature needs a value")?;
                self.temperature = v
                    .parse()
                    .ok()
                    .filter(|t: &f64| *t >= 0.0 && t.is_finite())
                    .ok_or_else(|| format!("bad --temperature `{v}`"))?;
            }
            "--backend" => {
                self.backend = match rest.next().map(String::as_str) {
                    Some("interp") => Some(Backend::Interp),
                    Some("c") => Some(Backend::C),
                    Some("metal") => Some(Backend::Metal),
                    Some("cuda") => Some(Backend::Cuda),
                    _ => return Err("--backend needs interp, c, metal or cuda".into()),
                }
            }
            "--portable-gemm" => self.portable = true,
            "--gemm" => {
                self.gemm = match rest.next().map(String::as_str) {
                    Some("tiled") => Some(frugl_train::GemmKernel::Tiled),
                    Some("mps") => Some(frugl_train::GemmKernel::Mps),
                    _ => return Err("--gemm needs tiled or mps".into()),
                }
            }
            "--threads" => match num("--threads", rest.next())? {
                0 => return Err("--threads needs at least 1".into()),
                n => {
                    self.threads = Some(n);
                    // The generated C reads FRUGL_THREADS when it starts its
                    // threads.
                    // SAFETY: no other thread is running yet. A command reads
                    // its options first and starts its threads after them.
                    unsafe { std::env::set_var("FRUGL_THREADS", n.to_string()) };
                }
            },
            "--weights" => self.weights = Some(parse_weights(rest.next())?),
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Chooses the C backend if `--backend` did not, unless `interp` asks
    /// for the interpreter. Without `cc` it falls back to the interpreter
    /// with a note.
    fn pick_backend(&mut self, interp: bool) {
        if self.backend.is_none() {
            let cc = !interp && have_cc();
            if !interp && !cc {
                eprintln!(
                    "note: no C compiler (`{CC}`) found, so this runs in the slower interpreter. {}",
                    frugl_train::CC_HINT
                );
            }
            self.backend = Some(if cc { Backend::C } else { Backend::Interp });
        }
    }

    /// Checks that the options fit the backend and that this machine runs
    /// it.
    fn check_backend(&self) -> Result<(), String> {
        if self.portable && matches!(self.backend, Some(Backend::Interp | Backend::Cuda)) {
            return Err("--portable-gemm needs --backend c or metal".into());
        }
        if self.gemm.is_some() {
            if self.backend != Some(Backend::Metal) {
                return Err("--gemm needs --backend metal".into());
            }
            if self.portable {
                return Err("--gemm and --portable-gemm both pick the GPU's GEMM, use one".into());
            }
        }
        match self.backend {
            Some(Backend::Metal) => {
                frugl_train::check_metal().map_err(|e| format!("--backend metal: {e}"))?
            }
            Some(Backend::Cuda) => {
                frugl_train::check_cuda().map_err(|e| format!("--backend cuda: {e}"))?
            }
            _ => {}
        }
        if self.threads.is_some() && self.backend != Some(Backend::C) {
            return Err("--threads needs --backend c".into());
        }
        Ok(())
    }

    /// The trainer of program `m`, read from `src` at `path`.
    /// The trainer of program `m`. Unless `train` is set, it is for sampling
    /// or export, and token files may be missing.
    fn trainer(
        &self,
        path: &str,
        src: &str,
        m: &Module,
        train: bool,
    ) -> Result<frugl_train::Trainer, String> {
        self.check_backend()?;
        // Without --load, training starts from the checkpoint of
        // `model M from FILE`.
        check_files(path, src, m, self.data, self.load.is_none(), train)?;
        let dir = program_dir(path);
        // Sampling from `lines` fails for a model that reads tokens too.
        if train || m.train.as_ref().is_some_and(|t| t.answer_after.is_some()) {
            kinds::check(m, dir, self.data, self.tokenizer, self.load.is_some())?;
        }
        let mut t = match train {
            true => {
                let weights = step_weights(self.weights, m, self.device());
                frugl_train::Trainer::with_weights(m, dir, self.data, weights)?
            }
            false => frugl_train::Trainer::for_model(m, dir, self.data)?,
        };
        if let Some(p) = self.tokenizer {
            let tk = frugl_train::Tokenizer::read(p)?;
            if let Some(kind) = tk.unknown_post_processor()
                && self.prompt.is_some_and(|p| !p.is_empty())
            {
                eprintln!(
                    "note: frugl does not apply the tokenizer's post-processor `{kind}`, \
                     so the prompt starts after {:?} and transformers may give other tokens",
                    tk.decode(&[tk.start])
                );
            }
            let template = t
                .has_chats()
                .then(|| frugl_train::Template::find(p, &tk))
                .transpose()
                .map_err(|e| {
                    format!("the data holds conversations, which need a chat template: {e}")
                })?;
            t.set_tokenizer(tk)?;
            if let Some(template) = template {
                t.set_template(&template)?;
            }
        } else if train && t.has_chats() {
            return Err(
                "the data holds conversations: pass --tokenizer with the tokenizer.json of \
                 an instruct model, whose chat template turns them into tokens"
                    .into(),
            );
        }
        Ok(t)
    }

    fn checkpoint(&self) -> Result<Option<frugl_train::Checkpoint>, String> {
        self.load.map(frugl_train::Checkpoint::read).transpose()
    }

    fn c_options(&self) -> frugl_train::COptions {
        frugl_train::COptions {
            portable_gemm: self.portable,
            gpu_gemm: self.gemm.unwrap_or_default(),
            cache: frugl_train::default_cache(),
        }
    }

    /// Generates the step for the C, Metal or CUDA backend and compiles
    /// it, or loads it from the cache. Compiling takes seconds, so this
    /// says so first.
    fn build(&self, t: &frugl_train::Trainer) -> Result<frugl_train::Compiled, String> {
        let opts = self.c_options();
        t.build_native(&opts, self.device(), || self.compiling(&opts))
    }

    /// The step that a training run of `t` needs: [`Common::build`], or
    /// [`Common::build_rows`] for GRPO, which draws the replies to every
    /// prompt of a step at once, in the step's arena.
    fn build_for(&self, t: &frugl_train::Trainer) -> Result<frugl_train::Compiled, String> {
        match t.grpo {
            Some(_) => self.build_rows(t, t.accumulate * t.shape[0]),
            None => self.build(t),
        }
    }

    /// As [`Common::build`], with models that sample `rows` rows at once
    /// in the step's arena.
    fn build_rows(
        &self,
        t: &frugl_train::Trainer,
        rows: usize,
    ) -> Result<frugl_train::Compiled, String> {
        let opts = self.c_options();
        t.build_with_rows(&opts, self.device(), rows, || self.compiling(&opts))
    }

    /// As [`Common::build`], but only the models that sample, on their
    /// own.
    fn build_sampler(
        &self,
        t: &frugl_train::Trainer,
        weights: frugl_train::Weights,
    ) -> Result<frugl_train::Sampler, String> {
        let opts = self.c_options();
        t.build_sampler(&opts, self.device(), weights, || self.compiling(&opts))
    }

    /// Says that a step is being compiled, which takes seconds.
    fn compiling(&self, opts: &frugl_train::COptions) {
        let device = self.device();
        let cc = match device {
            Device::Cuda => "nvcc",
            _ => CC,
        };
        let kept = match &opts.cache {
            Some(dir) => format!(" (cached in {})", home_relative(dir)),
            None => String::new(),
        };
        eprintln!(
            "compiling the {} step with {cc}{kept}...",
            step_name(device)
        );
    }

    /// Where the kernels of a compiled step run.
    fn device(&self) -> Device {
        match self.backend {
            Some(Backend::Metal) => Device::Metal,
            Some(Backend::Cuda) => Device::Cuda,
            _ => Device::Cpu,
        }
    }

    /// The sampling settings, with the start of the training text as the
    /// default prompt.
    fn sampling(&self, t: &frugl_train::Trainer, tokens: usize) -> frugl_train::Sampling {
        frugl_train::Sampling {
            prompt: (self.prompt).map_or_else(|| t.first_prompt(), str::to_string),
            tokens,
            temperature: self.temperature,
            seed: self.seed,
        }
    }
}

/// Where `train` runs the step and `sample` the forward model.
#[derive(Copy, Clone, PartialEq, Debug)]
enum Backend {
    Interp,
    C,
    Metal,
    Cuda,
}

/// What the messages call a step compiled for `device`.
fn step_name(device: Device) -> &'static str {
    match device {
        Device::Cpu => "C",
        Device::Metal => "Metal",
        Device::Cuda | Device::CudaEmulated => "CUDA",
    }
}

/// `path` with the home directory written as `~`.
fn home_relative(path: &Path) -> String {
    let home = std::env::var_os(frugl_train::HOME).filter(|h| !h.is_empty());
    match home.and_then(|h| path.strip_prefix(h).ok().map(Path::to_path_buf)) {
        Some(rest) => Path::new("~").join(rest).display().to_string(),
        None => path.display().to_string(),
    }
}

/// Fails if any file that program `m`, read from `src` at `path`, needs
/// does not exist, and names them all: the data files, with `data` in
/// place of the first, and with `from` the checkpoint its model starts
/// from. Without `tokens`, missing token files are fine. Each file the
/// program names is shown in its source.
fn check_files(
    path: &str,
    src: &str,
    m: &Module,
    data: Option<&Path>,
    from: bool,
    tokens: bool,
) -> Result<(), String> {
    let dir = program_dir(path);
    let mut missing = frugl_train::missing_files(m, dir, data, from);
    if !tokens {
        missing.retain(|f| {
            f.source.is_none()
                || f.path
                    .extension()
                    .is_none_or(|e| e != "bin" && e != "jsonl")
        });
    }
    if missing.is_empty() {
        return Ok(());
    }
    let given = |f: &frugl_train::Missing| data.is_some() && f.source == Some(0);
    let train = frugl_front::parse(src).ok().and_then(|p| {
        p.items.into_iter().find_map(|i| match i {
            frugl_front::Item::Train(t) => Some(t),
            _ => None,
        })
    });
    // The `tokens(...)` of a data source, or the `model ... from` clause.
    let span = |f: &frugl_train::Missing| {
        let clauses = &train.as_ref()?.clauses;
        clauses.iter().find_map(|c| match (&c.kind, f.source) {
            (frugl_front::ClauseKind::Data(sources), Some(k)) => {
                let name = &m.train.as_ref()?.data[k].0;
                sources
                    .iter()
                    .find(|(n, _)| n.name == *name)
                    .map(|(_, e)| e.span)
            }
            (frugl_front::ClauseKind::Model { from: Some(_), .. }, None) => Some(c.span),
            _ => None,
        })
    };
    let mut shown: Vec<_> = missing
        .iter()
        .map(|f| (span(f).filter(|_| !given(f)), f))
        .collect();
    shown.sort_by_key(|(sp, _)| sp.map_or(u32::MAX, |sp| sp.lo));
    let message = |f: &frugl_train::Missing| {
        let what = match f.source {
            Some(_) => "the data file",
            None => "the checkpoint",
        };
        format!("cannot find {what} {}", f.path.display())
    };
    if let [(None, f)] = shown[..] {
        return Err(message(f));
    }
    for (sp, f) in &shown {
        match sp {
            Some(sp) => eprint!(
                "{}",
                frugl_front::Diagnostic::new(*sp, message(f)).render(path, src)
            ),
            None => eprintln!("error: {}", message(f)),
        }
    }
    let ours: Vec<&Path> = missing
        .iter()
        .filter(|f| !given(f))
        .map(|f| f.path.as_path())
        .collect();
    let n = missing.len();
    let count = if n == 1 {
        "1 file is missing".to_string()
    } else {
        format!("{n} files are missing")
    };
    Err(match frugl_train::missing_hint(dir, &ours) {
        Some(hint) => format!("{count}. {hint}"),
        None => count,
    })
}

/// The directory that a program's file names are relative to.
fn program_dir(path: &str) -> &Path {
    Path::new(path).parent().unwrap_or(Path::new("."))
}

fn have_cc() -> bool {
    std::process::Command::new(CC)
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success())
}

fn num(name: &str, v: Option<&String>) -> Result<u64, String> {
    let v = v.ok_or_else(|| format!("{name} needs a value"))?;
    v.parse().map_err(|_| format!("bad {name} `{v}`"))
}

fn train(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let mut steps = m.train.as_ref().and_then(|t| t.steps);
    let (mut warmup, mut sample, mut every_eval, mut save) = (0, None, false, None);
    let (mut budget, mut log, mut matmul) = (None, None, None);
    let (mut f32, mut f64, mut detach) = (false, false, false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--steps" => match num("--steps", rest.next())? {
                0 => return Err("--steps must be a positive integer".into()),
                n => steps = Some(n),
            },
            "--warmup" => warmup = num("--warmup", rest.next())?,
            "--sample" => sample = Some(num("--sample", rest.next())? as usize),
            "--sample-every-eval" => every_eval = true,
            "--save" => save = Some(Path::new(rest.next().ok_or("--save needs a file")?)),
            "--log" => log = Some(Path::new(rest.next().ok_or("--log needs a file")?)),
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--matmul" => matmul = Some(parse_matmul(rest.next())?),
            "--f32" => (f32, f64) = (true, false),
            "--f64" => (f32, f64) = (false, true),
            "--detach" => detach = true,
            _ => return Err(unknown_option("train", a)),
        }
    }
    if detach && !status::begun() {
        let save = save.ok_or("--detach needs --save FILE, or the trained model is lost")?;
        return detach::start(save);
    }
    if let Some(p) = save {
        status::begin_once(p)?;
    }
    if o.backend.is_some_and(|b| b != Backend::Interp) && f64 {
        return Err(
            "the C, Metal and CUDA backends compute in f32, --f64 is for the interpreter".into(),
        );
    }
    o.pick_backend(f32 || f64);
    if matmul.is_some() && o.backend != Some(Backend::Cuda) {
        return Err(MATMUL_NEEDS_CUDA.into());
    }
    let steps = steps.ok_or("the train block has no `steps`, pass --steps N")?;
    let mut t = o.trainer(path, src, m, true)?;
    t.f16_matmuls = matmul == Some(true);
    // A model trained on conversations answers messages, not prompts.
    let sample = sample.unwrap_or(if t.can_sample() && !t.has_chats() {
        100
    } else {
        0
    });
    if sample == 0 && t.grpo.is_none() {
        // Compiling the models that write text takes as long as compiling
        // the step.
        t.kv = Err("the run writes no text".into());
    }
    let budget = budget.unwrap_or(m.train.as_ref().and_then(|t| t.budget));
    if let Some(train) = &m.train {
        for n in frugl_plan::Allow::of(&train.allow).1 {
            println!("{n}");
        }
        warn_peek(path, src, m);
        if let Some(note) = train.unused_data() {
            eprintln!("note: {note}");
        }
    }
    // The budget holds for the program that runs: the Metal and CUDA
    // steps are scheduled for the GPU. On a CUDA GPU the step also takes
    // memory outside the arena, so the arena gets the rest.
    let target = o.device().step_target(t.f16_matmuls);
    let cuda = o.device() == Device::Cuda;
    let outside = match cuda {
        true => t.cuda_outside().map_err(|e| format!("{path}: {e}"))?,
        false => 0,
    };
    let fit = fit_outside(path, budget, outside, |arena| t.fit_for(arena, target))?;
    if let Some(b) = budget {
        let of_it = match outside {
            0 => String::new(),
            n => format!(", {} of it outside the arena", frugl_plan::fmt_bytes(n)),
        };
        println!(
            "budget {}: planned {}{of_it}",
            frugl_plan::fmt_bytes(b),
            frugl_plan::fmt_bytes(fit.total_bytes() + outside)
        );
    }
    if cuda {
        println!("{}", on_cuda(fit.total_bytes(), outside));
    }
    if let Some(d) = fit.describe() {
        println!("{d}");
    }
    let lengths = t.add_short_steps(m, &fit, steps)?;
    if let [short @ .., t] = &lengths[..]
        && !short.is_empty()
    {
        let short: Vec<String> = short.iter().map(|s| s.to_string()).collect();
        println!(
            "a batch takes rows of about the same length and is padded to {} or {t} tokens",
            short.join(", ")
        );
    }
    let s = o.sampling(&t, sample);
    if sample > 0 || o.prompt.is_some() {
        t.check_sampling(&s)?;
    }
    // A file that ends in .safetensors holds only what trained. This says
    // what that is, or why it cannot, before the run.
    let file = m.train.as_ref().and_then(|t| t.checkpoint.as_ref());
    let file = file.filter(|_| o.load.is_none());
    let small = save.filter(|p| p.extension().is_some_and(|e| e == "safetensors"));
    let mut learned = match small {
        Some(p) if file.is_none() => Some(t.learned(p, None)?),
        _ => None,
    };
    // Open the log before the long part, so that a bad path fails first.
    let log = log
        .map(|p| std::fs::File::create(p).map_err(|e| file_error(p, &e)))
        .transpose()?;
    let report = Report { warmup, log };
    // The compiled step takes seconds, so the weights are read meanwhile.
    let native = o.backend != Some(Backend::Interp);
    std::thread::scope(|scope| {
        let built = native.then(|| {
            let start = Instant::now();
            let job = scope.spawn(|| o.build_for(&t));
            Built { job, start }
        });
        let resume = o.checkpoint()?;
        let from = match file {
            Some(file) => {
                let file = program_dir(path).join(file);
                let mut params = t.open_from(&file)?;
                if let Some(p) = small {
                    learned = Some(t.learned(p, Some(&mut params))?);
                }
                println!("starting from {}", file.display());
                if let Some(line) = missing_line(&t, &params) {
                    println!("{line}");
                }
                Some(params)
            }
            _ => None,
        };
        let engine = if native {
            Engine::Native(&o)
        } else if f32 {
            Engine::F32
        } else {
            Engine::F64
        };
        // A fine-tune shows the held-out loss of the model it starts from.
        let run = frugl_train::RunOptions {
            steps,
            seed: o.seed,
            resume,
            eval_first: from.is_some(),
            sample: (every_eval && sample > 0).then_some(&s),
            ..Default::default()
        };
        let again = match save {
            Some(load) => saved_next(path, &t, m, load, &o),
            None => unsaved_next(path, args),
        };
        let save = save.map(|path| Save { path, learned });
        status::checked(run.done(), run.done() + steps);
        train_with(&t, &engine, built, run, from, &report, &s, save)?;
        status::done(Some(&again));
        println!("{again}");
        Ok(())
    })
}

/// `arg` as a shell reads it: in quotes if it needs them.
fn shell_arg(arg: &str) -> String {
    let safe =
        |c: char| c.is_alphanumeric() || c == std::path::MAIN_SEPARATOR || "._-+:=@%,".contains(c);
    match !arg.is_empty() && arg.chars().all(safe) {
        true => arg.to_string(),
        false => format!("'{}'", arg.replace('\'', r"'\''")),
    }
}

/// What to do with the model that a run of program `path` with the options
/// `o` saved to `load`.
fn saved_next(path: &str, t: &frugl_train::Trainer, m: &Module, load: &Path, o: &Common) -> String {
    let command = |cmd| saved_command(cmd, path, load, o);
    let next = match &t.sources[0].1 {
        frugl_train::Source::Chats(c) => {
            let system = system_option(c.conversations.iter().map(|c| &c.messages[..]));
            format!("talk to it: {}{system}", command("chat"))
        }
        frugl_train::Source::Prompts(p) => {
            let system = system_option(p.prompts.iter().map(|p| &p.messages[..]));
            format!("talk to it: {}{system}", command("chat"))
        }
        frugl_train::Source::Lines(_) => format!("talk to it: {}", command("chat")),
        // Another seed gives another text.
        frugl_train::Source::Tokens(_) if t.can_sample() => {
            format!("more text: {} --seed 7", command("sample"))
        }
        frugl_train::Source::Tokens(_) => format!(
            "frugl sample writes text with it and --tokenizer FILE. For other programs: {} -o {}",
            command("export"),
            shell_arg(&unused(load, "safetensors").display().to_string())
        ),
    };
    match score::can_score(t, m) {
        true => format!("score it: {}\n{next}", command("score")),
        false => next,
    }
}

/// How to repeat a run of program `path` with the options `args` that saved
/// nothing, so that there is a model.
fn unsaved_next(path: &str, args: &[String]) -> String {
    let args: Vec<String> = args.iter().map(|a| shell_arg(a)).collect();
    let save = unused(Path::new(path), "ck").display().to_string();
    format!(
        "This run did not save the model. To have one to use train with --save: {} --save {}",
        [&["frugl train".to_string(), shell_arg(path)], &args[..]]
            .concat()
            .join(" "),
        shell_arg(&save)
    )
}

/// `path` with the extension `ext`, or with a number before it if there is
/// such a file or that is `path` itself, which a run may not have written yet.
fn unused(path: &Path, ext: &str) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let numbered = (2..).map(|n| path.with_file_name(format!("{stem}-{n}.{ext}")));
    std::iter::once(path.with_extension(ext))
        .chain(numbered)
        .find(|p| p != path && !p.exists())
        .expect("a free name")
}

/// The option with the system message that all of `chats` have. A model that
/// learned with one answers best with the same.
fn system_option<'a>(mut chats: impl Iterator<Item = &'a [frugl_train::Message]>) -> String {
    let system = |messages: &'a [frugl_train::Message]| {
        let first = messages.first();
        let first = first.filter(|m| m.role == frugl_train::Role::System);
        first.map(|m| &m.content)
    };
    let shared = chats.next().and_then(system);
    match shared.filter(|s| chats.all(|c| system(c) == Some(*s))) {
        Some(s) => format!(" --system {}", shell_arg(s)),
        None => String::new(),
    }
}

/// The `frugl {cmd}` command for the model that a run of program `path` with
/// the options `o` saved to `load`.
fn saved_command(cmd: &str, path: &str, load: &Path, o: &Common) -> String {
    let mut command = format!("frugl {cmd} {}", shell_arg(path));
    // A model of conversations needs no data to answer.
    let instruct = cmd == "chat" && o.tokenizer.is_some();
    let files = [
        ("--load", Some(load)),
        ("--data", o.data.filter(|_| !instruct)),
        ("--tokenizer", o.tokenizer),
    ];
    for (name, file) in files {
        if let Some(file) = file {
            command += &format!(" {name} {}", shell_arg(&file.display().to_string()));
        }
    }
    command
}

/// The first of the numbers of lines `l`.
fn first_lines(l: &[usize]) -> String {
    let shown: Vec<String> = l.iter().take(5).map(|n| n.to_string()).collect();
    let more = if l.len() > 5 { ", ..." } else { "" };
    format!("{}{more}", shown.join(", "))
}

/// What a run reports besides the losses it prints.
struct Report {
    /// The steps before those whose time it prints on its own.
    warmup: u64,
    /// The file of `--log`, which gets a JSON line for each step.
    log: Option<std::fs::File>,
}

impl Report {
    /// Writes the line of a step that ended after `time`. A log that
    /// cannot be written does not end the run.
    fn log(&self, l: &frugl_train::Log, time: Duration) {
        use std::io::Write;
        let Some(mut file) = self.log.as_ref() else {
            return;
        };
        // JSON has no NaN or infinity.
        let num = |v: Option<f64>| match v.filter(|v| v.is_finite()) {
            Some(v) => v.to_string(),
            None => "null".into(),
        };
        let line = format!(
            "{{\"step\":{},\"loss\":{},\"val\":{},\"seconds\":{:.3}}}\n",
            l.step,
            num(Some(l.loss)),
            num(l.val),
            time.as_secs_f64()
        );
        if let Err(e) = file.write_all(line.as_bytes()) {
            eprintln!("note: --log: {}", frugl_train::io_message(&e));
        }
    }
}

/// Where a run saves the trained model: to a checkpoint, or only the params
/// that `learned` names.
struct Save<'a> {
    path: &'a Path,
    learned: Option<frugl_train::Learned>,
}

impl Save<'_> {
    fn native(&self, run: &mut frugl_train::NativeRun, step: u64) -> Result<(), String> {
        match &self.learned {
            Some(l) => run.save_learned(l, self.path),
            None => run.save(self.path, step),
        }
    }

    fn checkpoint(
        &self,
        t: &frugl_train::Trainer,
        ck: frugl_train::Checkpoint,
    ) -> Result<(), String> {
        match &self.learned {
            Some(l) => t.write_learned(&ck.params, l, self.path),
            None => ck.write(self.path),
        }
    }
}

/// A step that another thread compiles, and when it started.
struct Built<'scope> {
    job: std::thread::ScopedJoinHandle<'scope, Result<frugl_train::Compiled, String>>,
    start: Instant,
}

enum Engine<'a> {
    F32,
    F64,
    /// The C, Metal or CUDA backend.
    Native(&'a Common<'a>),
}

/// Prints a line of a training run. The run goes on if that fails, as when
/// the disk with its output is full for a while.
macro_rules! say {
    ($($text:tt)*) => {{
        use std::io::Write;
        let _ = writeln!(std::io::stdout(), $($text)*);
    }};
}

/// Trains, from the params `from` if they are given, and prints the losses,
/// writes the trained model to `save` if it is given, then prints the time
/// and a sample of `s.tokens` tokens. The file comes first so that a
/// failed sample does not lose the run.
#[allow(clippy::too_many_arguments)]
fn train_with(
    t: &frugl_train::Trainer,
    engine: &Engine<'_>,
    built: Option<Built<'_>>,
    mut o: frugl_train::RunOptions,
    from: Option<frugl_train::Params>,
    report: &Report,
    s: &frugl_train::Sampling,
    save: Option<Save>,
) -> Result<(), String> {
    let elems: u128 = t.fwd.params.iter().map(|p| p.ty.elems() as u128).sum();
    let [b, bt] = t.shape;
    let batches = match t.accumulate {
        1 => String::new(),
        n => format!(", {n} batches for each step"),
    };
    let data = match (&t.sources[0].1, &t.vocab) {
        (frugl_train::Source::Chats(c), _) => {
            let (n, k) = c.rows.counts();
            format!(
                "{} conversations, {n} tokens with {k} in replies",
                c.rows.len()
            )
        }
        (frugl_train::Source::Lines(rows), _) => {
            let (n, k) = rows.counts();
            format!("{} lines, {n} characters with {k} in answers", rows.len())
        }
        (frugl_train::Source::Tokens(k), Some(v)) => format!(
            "{} characters in the vocabulary, {} training tokens",
            v.len(),
            k.len()
        ),
        (frugl_train::Source::Tokens(k), None) => {
            format!("token files, {} training tokens", k.len())
        }
        (frugl_train::Source::Prompts(p), _) => {
            format!("{} prompts, {b} replies to each", p.prompts.len())
        }
    };
    say!("{elems} params, {data}, batch {b}x{bt}{batches}");
    let mut longest = 0;
    for (_, s) in &t.sources {
        let frugl_train::Source::Chats(c) = s else {
            continue;
        };
        let all = c.conversations.len();
        if !c.cut.is_empty() {
            longest = longest.max(c.longest);
            say!(
                "{}: {} of {all} conversations are longer than T + 1 = {} tokens and are cut there (lines {})",
                c.file,
                c.cut.len(),
                bt + 1,
                first_lines(&c.cut)
            );
        }
        if !c.dropped.is_empty() {
            say!(
                "{}: {} of {all} conversations have no reply in their first {} tokens and are left out (lines {})",
                c.file,
                c.dropped.len(),
                bt + 1,
                first_lines(&c.dropped)
            );
        }
    }
    if longest > 0 {
        say!(
            "The longest conversation has {longest} tokens. Set T to {} in the program to read \
             every one whole. frugl plan says whether that fits in memory",
            (longest - 1).next_multiple_of(64)
        );
    }
    let done = o.done();
    if done > 0 {
        say!("resuming after step {done}");
    }
    let compiled = match engine {
        Engine::Native(o) => {
            let (c, start) = match built {
                Some(Built { job, start }) => {
                    let c = job.join().unwrap_or_else(|e| std::panic::resume_unwind(e));
                    (c?, start)
                }
                None => (o.build_for(t)?, Instant::now()),
            };
            let how = if c.cached { "loaded" } else { "compiled" };
            // A GPU step's GEMMs run on the GPU. On Metal, `--gemm` or
            // `--portable-gemm` picks the kernel.
            let gemm = match c.device {
                Device::Cuda if t.f16_matmuls => "cuBLAS in f16".into(),
                Device::Cuda => "cuBLAS".to_string(),
                Device::Metal if c.gemm == GemmLib::Portable => "Metal reference".into(),
                Device::Metal if o.gemm == Some(frugl_train::GemmKernel::Mps) => "Metal MPS".into(),
                Device::Metal => "Metal tiled".into(),
                _ => c.gemm.describe(),
            };
            // Evaluation and sampling run in the step's arena and may need
            // more memory than the step.
            let mut arena = frugl_plan::fmt_bytes(c.step_arena_bytes as u64);
            if c.arena_bytes > c.step_arena_bytes {
                arena += &format!(
                    ", {} with evaluation",
                    frugl_plan::fmt_bytes(c.arena_bytes as u64)
                );
            }
            say!(
                "{} step {how} in {:.2} s, arena {arena}, GEMM: {gemm}",
                step_name(c.device),
                start.elapsed().as_secs_f64(),
            );
            let cpu_gemm = c.device != Device::Cuda;
            if cpu_gemm && c.gemm == GemmLib::Portable && !o.portable && !cfg!(target_os = "macos")
            {
                let asked = std::env::var(frugl_codegen_c::BLAS_VAR).unwrap_or_default();
                if asked.is_empty() || asked == "auto" {
                    say!(
                        "no OpenBLAS found, so large models train slower. Install it to \
                         speed them up (libopenblas-dev on Debian and Ubuntu)"
                    );
                }
            }
            Some(c)
        }
        _ => None,
    };
    // The compiled step takes the params from their file a piece at a time.
    // The interpreter takes them from memory.
    let from = match engine {
        Engine::Native(_) => from,
        _ => {
            o.from = from.map(|p| p.read()).transpose()?;
            None
        }
    };
    say!(
        "step  loss{}",
        if t.grpo.is_some() { "     reward" } else { "" }
    );
    let last = done + o.steps;
    let every = o.steps.div_ceil(20);
    // A run that saves what it learned can end early and keep it.
    o.stop = save.is_some().then(interrupt::catch);
    let wall = Instant::now();
    // The tokens that each step read.
    let tokens = RefCell::new(Vec::new());
    let log = |l: &frugl_train::Log| {
        report.log(l, wall.elapsed());
        status::step(l.step, l.loss);
        if l.step > 0 {
            tokens.borrow_mut().push(l.tokens);
        }
        let k = l.step - done;
        let val = match &t.grpo {
            Some(_) => l.val.map(|v| format!("  val reward {v:.4}")),
            None => l.val.map(|v| format!("  val {v:.4}")),
        };
        let val = val.unwrap_or_default();
        if l.step == 0 {
            say!("{:4}        {val}", 0);
        } else if k == 1 || k.is_multiple_of(every) || l.step == last || l.val.is_some() {
            match &l.grpo {
                Some(g) => say!(
                    "{:4}  {:.4}  {:.4}  {} of {} groups tied, {:.1} tokens a reply{val}",
                    l.step,
                    l.loss,
                    g.reward,
                    g.skipped,
                    t.accumulate,
                    g.length
                ),
                None => say!("{:4}  {:.4}{val}", l.step, l.loss),
            }
        }
        if let Some(text) = &l.sample {
            for line in format!("{}{text}", s.prompt).lines() {
                say!("{}", format!("      | {line}").trim_end());
            }
        }
    };
    // Skip the final sample if the last evaluation just printed it.
    let samples = o.sample.is_some();
    let sampled = |last: u64| {
        samples
            && t.eval
                .as_ref()
                .is_some_and(|e| last.is_multiple_of(e.every))
    };
    let sample = |last: u64| s.tokens > 0 && !sampled(last);
    let (times, wall, sampled, last) = match (engine, &compiled) {
        (Engine::Native(_), Some(c)) => {
            // Sampling and saving read the trained params and optimizer
            // state where the step left them, so the params are not held
            // twice and int8 state is never all held as f32.
            let mut run = match from {
                Some(params) => t.train_from(c, params, o, log)?,
                None => t.train_c(c, o, log)?,
            };
            let last = done + run.times.len() as u64;
            if let Some(save) = &save {
                save.native(&mut run, last)?;
                status::saved();
            }
            let text = sample(last).then(|| run.sample(s)).transpose()?;
            (run.times, run.wall, text, last)
        }
        (Engine::F32, _) => {
            let run = t.run::<f32>(o, log)?;
            let (wall, last) = (wall.elapsed(), done + run.times.len() as u64);
            if let Some(save) = &save {
                save.checkpoint(t, t.checkpoint(run.env.clone(), last)?)?;
                status::saved();
            }
            let text = sample(last).then(|| t.sample(&run.env, s)).transpose()?;
            (run.times, wall, text, last)
        }
        _ => {
            let run = t.run::<f64>(o, log)?;
            let (wall, last) = (wall.elapsed(), done + run.times.len() as u64);
            if let Some(save) = &save {
                save.checkpoint(t, t.checkpoint(run.env.clone(), last)?)?;
                status::saved();
            }
            let text = sample(last).then(|| t.sample(&run.env, s)).transpose()?;
            (run.times, wall, text, last)
        }
    };
    let steps = times.len();
    let tokens = tokens.take();
    let secs = times.iter().sum::<Duration>().as_secs_f64();
    say!(
        "{steps} steps in {secs:.2} s ({:.2} s with evaluation), {:.0} tokens/s",
        wall.as_secs_f64(),
        tokens.iter().sum::<usize>() as f64 / secs
    );
    let warmup = report.warmup;
    let timed = times.get(warmup as usize..).unwrap_or_default();
    if warmup > 0 && !timed.is_empty() {
        let secs = timed.iter().sum::<Duration>().as_secs_f64();
        say!(
            "after {warmup} warmup steps: {} steps in {secs:.3} s, {:.3} ms/step, {:.0} tokens/s",
            timed.len(),
            1000.0 * secs / timed.len() as f64,
            tokens[warmup as usize..].iter().sum::<usize>() as f64 / secs
        );
    }
    if let Some(text) = sampled {
        say!("sample at temperature {}:", s.temperature);
        say!("{}{text}", s.prompt);
    }
    if let Some(Save { path, learned }) = save {
        let path = path.display();
        match learned.map(|l| (l.params.len(), t.fwd.params.len())) {
            None => say!("saved step {last} to {path}"),
            Some((n, all)) => {
                let what = match n == all {
                    true => format!("all {all} params"),
                    false => format!("the {n} of {all} params that trained"),
                };
                say!("saved {what} to {path}. No run can resume from this file");
            }
        }
    }
    Ok(())
}

fn sample(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let mut tokens = 200;
    let (mut prompts, mut rows) = (Vec::new(), None);
    let (mut file, mut samples, mut out) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokens" => tokens = num("--tokens", rest.next())? as usize,
            "--prompt" => prompts.push(rest.next().ok_or("--prompt needs text")?.as_str()),
            "--rows" => match num("--rows", rest.next())? {
                0 => return Err("--rows must be a positive integer".into()),
                n => rows = Some(n as usize),
            },
            "--prompts" => file = Some(Path::new(rest.next().ok_or("--prompts needs a file")?)),
            "--samples" => match num("--samples", rest.next())? {
                0 => return Err("--samples must be a positive integer".into()),
                n => samples = Some(n as usize),
            },
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ if o.parse(a, &mut rest)? => {}
            _ => return Err(unknown_option("sample", a)),
        }
    }
    let file = match file {
        Some(_) if !prompts.is_empty() => {
            return Err("--prompts reads the prompts from a file, so it takes no --prompt".into());
        }
        Some(path) => Some(PromptFile {
            path,
            samples: samples.unwrap_or(1),
            out,
        }),
        None if samples.is_some() || out.is_some() => {
            return Err("--samples and -o are for --prompts FILE".into());
        }
        None => None,
    };
    o.prompt = prompts.first().copied();
    let load = o.load.ok_or("sample needs --load FILE")?;
    let weights = o.sampling_weights(m);
    o.pick_backend(false);
    let t = o.trainer(path, src, m, false)?;
    if let Some(file) = file {
        return sample_prompts(&o, &t, load, weights, tokens, rows, &file);
    }
    if prompts.len() > 1 || rows.is_some() {
        return sample_rows(&o, &t, load, weights, &prompts, tokens, rows);
    }
    let s = o.sampling(&t, tokens);
    t.check_sampling(&s)?;
    if let Err(e) = &t.kv {
        eprintln!(
            "note: this model has no KV cache, so every token runs the whole forward model: {e}"
        );
    }
    let params = open_params(&t, load)?;
    let text = if o.backend != Some(Backend::Interp) {
        // The params go straight into the sampler's memory.
        t.sample_from(&o.build_sampler(&t, weights)?, params, &s)?
    } else {
        t.sample(&interp_env(&o, &t, params, weights)?, &s)?
    };
    println!("{}{text}", s.prompt);
    Ok(())
}

/// The most rows that `frugl sample` runs at once without `--rows`.
const SAMPLE_ROWS: usize = 16;

/// `frugl sample` with several prompts or `--rows`: generates the texts
/// several at once, each in a row of the model with its own KV cache, and
/// prints them in the order of the prompts with a line `---` between
/// them. Text `k` draws with seed `--seed + k`.
fn sample_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    prompts: &[&str],
    tokens: usize,
    rows: Option<usize>,
) -> Result<(), String> {
    let first = o.sampling(t, tokens);
    let mut all = vec![first.clone()];
    for (k, p) in prompts.iter().enumerate().skip(1) {
        all.push(frugl_train::Sampling {
            prompt: p.to_string(),
            seed: o.seed + k as u64,
            ..first.clone()
        });
    }
    for s in &all {
        t.check_sampling(s)?;
    }
    let rows = rows.unwrap_or(all.len().min(SAMPLE_ROWS));
    let params = open_params(t, load)?;
    let texts = with_rows(o, t, params, weights, rows, |model| match model {
        Rows::Compiled(sampler, params) => t.sample_rows_from(sampler, params, o.seed, &all),
        Rows::Interp(env) => t.sample_rows(env, &all, rows),
    })?;
    for (k, (s, text)) in all.iter().zip(texts).enumerate() {
        if k > 0 {
            println!("---");
        }
        println!("{}{text}", s.prompt);
    }
    Ok(())
}

/// A model that samples several rows at once, as [`with_rows`] gives it.
enum Rows<'a> {
    /// A compiled sampler and the params to load into it.
    Compiled(&'a frugl_train::Sampler, frugl_train::Params),
    /// The interpreter with the params.
    Interp(&'a Env<f32>),
}

/// The params of the file `load`. Notes those that it does not hold.
fn open_params(t: &frugl_train::Trainer, load: &Path) -> Result<frugl_train::Params, String> {
    let params = t.open_from(load)?;
    if let Some(line) = missing_line(t, &params) {
        eprintln!("note: {line}");
    }
    Ok(params)
}

/// The environment of the interpreter with `params`. It computes in f32 on
/// the values that the compiled models would hold.
fn interp_env(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
) -> Result<Env<f32>, String> {
    let mut params = params.read()?;
    t.store_weights(&mut params, weights);
    t.start_env::<f32>(frugl_train::RunOptions {
        from: Some(params),
        seed: o.seed,
        ..Default::default()
    })
}

/// Runs `f` with the logits of a model of one row with `params` and whether
/// it keeps a KV cache.
fn with_logits<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    f: impl FnOnce(&mut frugl_train::Logits, bool) -> Result<R, String>,
) -> Result<R, String> {
    if o.backend != Some(Backend::Interp) {
        t.with_sampler(&o.build_sampler(t, weights)?, params, o.seed, f)
    } else {
        t.with_env(&interp_env(o, t, params, weights)?, f)
    }
}

/// Runs `f` with a sampler of `rows` rows and `params`, or with
/// `--backend interp`, with the params in the interpreter.
fn with_rows<R>(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: usize,
    f: impl FnOnce(Rows) -> Result<R, String>,
) -> Result<R, String> {
    if t.one_row() && rows > 1 {
        eprintln!("note: this model is recurrent, so it samples one text after another");
    }
    if o.backend != Some(Backend::Interp) {
        let opts = o.c_options();
        let sampler =
            t.build_row_sampler(&opts, o.device(), weights, rows, || o.compiling(&opts))?;
        f(Rows::Compiled(&sampler, params))
    } else {
        f(Rows::Interp(&interp_env(o, t, params, weights)?))
    }
}

/// Draws a reply to every prompt of `all`, `rows` at once. Gives `each` the
/// replies of a group of rows as soon as they are done.
fn reply_rows(
    o: &Common,
    t: &frugl_train::Trainer,
    params: frugl_train::Params,
    weights: frugl_train::Weights,
    rows: usize,
    all: &[frugl_train::TokenSampling],
    each: impl FnMut(Vec<frugl_train::Sampled>) -> Result<(), String>,
) -> Result<(), String> {
    with_rows(o, t, params, weights, rows, |model| match model {
        Rows::Compiled(sampler, params) => t.sample_tokens_from(sampler, params, o.seed, all, each),
        Rows::Interp(env) => t.sample_tokens(env, all, rows, each),
    })
}

/// The prompts of `frugl sample --prompts FILE`, how many replies to draw
/// for each and where to write them.
struct PromptFile<'a> {
    path: &'a Path,
    samples: usize,
    /// `-o FILE`, or else stdout.
    out: Option<&'a Path>,
}

/// `frugl sample --prompts FILE`: draws `file.samples` replies of up to
/// `tokens` tokens to each prompt of the file, written as the chat
/// template of the tokenizer writes it, several at once in rows of the
/// model. Writes one JSON line for each reply, in order, a group of rows
/// at a time, and says on stderr how many are done. Reply `k`, counted
/// over all prompts, draws with seed `--seed + k`.
fn sample_prompts(
    o: &Common,
    t: &frugl_train::Trainer,
    load: &Path,
    weights: frugl_train::Weights,
    tokens: usize,
    rows: Option<usize>,
    file: &PromptFile,
) -> Result<(), String> {
    use std::io::Write;
    let (Some(tk_path), Some(tk)) = (o.tokenizer, t.tokenizer()) else {
        return Err(
            "--prompts needs --tokenizer with the tokenizer.json of an instruct model".into(),
        );
    };
    let template = frugl_train::Template::find(tk_path, tk)?;
    let stops = template.stops(tk)?;
    let prompts = frugl_train::read_prompts(file.path)?;
    let context = t.shape[1];
    let mut all = Vec::new();
    for p in &prompts {
        let at = |e: String| format!("{}:{}: {e}", file.path.display(), p.line);
        let (prompt, _) = template.tokens(tk, &p.messages, &[], true).map_err(at)?;
        if prompt.len() >= context {
            return Err(at(format!(
                "the prompt has {} tokens, which leaves no room for a reply in the context of \
                 {context} tokens. Make it shorter or set a larger T in the program",
                prompt.len()
            )));
        }
        for _ in 0..file.samples {
            all.push(frugl_train::TokenSampling {
                prompt: prompt.clone(),
                tokens,
                temperature: o.temperature,
                seed: o.seed + all.len() as u64,
                stops: stops.clone(),
            });
        }
    }
    // Open the output before the long part, so that a bad path fails first.
    let mut out: Box<dyn std::io::Write> = match file.out {
        Some(path) => {
            let f = std::fs::File::create(path).map_err(|e| file_error(path, &e))?;
            Box::new(std::io::BufWriter::new(f))
        }
        None => Box::new(std::io::BufWriter::new(std::io::stdout().lock())),
    };
    let to = |e: std::io::Error| match file.out {
        Some(path) => file_error(path, &e),
        None => format!("stdout: {}", frugl_train::io_message(&e)),
    };
    // Each group of rows is written as soon as it is done, so a run that
    // stops keeps the replies before it.
    let (total, mut done) = (all.len(), 0);
    let each = |group: Vec<frugl_train::Sampled>| {
        for reply in &group {
            let (s, p) = (&all[done], &prompts[done / file.samples]);
            let line = reply_line(p, done % file.samples, s, reply, tk);
            writeln!(out, "{line}").map_err(to)?;
            done += 1;
        }
        out.flush().map_err(to)?;
        eprintln!("sampled {done} of {total} replies");
        Ok(())
    };
    let rows = rows.unwrap_or(all.len().min(SAMPLE_ROWS));
    reply_rows(o, t, open_params(t, load)?, weights, rows, &all, each)
}

/// The JSON line of reply `k` to prompt `p`, which drew `reply` for `s`:
/// the prompt's line in its file and `id` if it has one, `k`, the seed,
/// why the reply ended (`stop` at a token that ends it, which it leaves
/// out, or `length`), its text and its tokens.
fn reply_line(
    p: &frugl_train::Prompt,
    k: usize,
    s: &frugl_train::TokenSampling,
    reply: &frugl_train::Sampled,
    tk: &frugl_train::Tokenizer,
) -> String {
    use frugl_train::json::{Json, quote};
    let id = match &p.id {
        Some(Json::Str(id)) => format!(",\"id\":{}", quote(id)),
        Some(Json::Num(id)) => format!(",\"id\":{id}"),
        _ => String::new(),
    };
    let end = match reply.stop {
        frugl_train::Stop::Token(_) => "stop",
        frugl_train::Stop::Length => "length",
    };
    let tokens: Vec<String> = reply.tokens.iter().map(u32::to_string).collect();
    format!(
        r#"{{"line":{}{id},"try":{k},"seed":{},"end":"{end}","text":{},"tokens":[{}]}}"#,
        p.line,
        s.seed,
        quote(&tk.decode_after(&s.prompt, &reply.tokens)),
        tokens.join(",")
    )
}

/// The temperature of `frugl chat`. Small instruct models write better
/// replies when they take the likely tokens.
const CHAT_TEMPERATURE: f64 = 0.2;

/// The context of `frugl chat` with a model directory.
const CHAT_CONTEXT: usize = 1024;

/// `frugl chat`: a conversation with the model of a Hugging Face directory
/// or of a program, one message a line of stdin.
fn chat(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = CHAT_TEMPERATURE;
    let (mut tokens, mut system, mut context) = (512, None, None);
    let (mut images, mut image_tokens) = (Vec::new(), pictures::TOKENS);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--tokens" => match num("--tokens", rest.next())? {
                0 => return Err("--tokens must be a positive integer".into()),
                n => tokens = n as usize,
            },
            "--image" => {
                let file = Path::new(rest.next().ok_or("--image needs a file")?);
                images.push((file, pictures::read(file)?));
            }
            "--image-tokens" => image_tokens = parse_image_tokens(rest.next())?,
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.clone()),
            "--context" => match num("--context", rest.next())? {
                0 => return Err("--context must be a positive integer".into()),
                n => context = Some(n as usize),
            },
            _ => return Err(unknown_option("chat", a)),
        }
    }
    // A program that learned from text reads its characters from the data.
    let instruct = o.tokenizer.is_some() || !path.ends_with(".frugl");
    if o.prompt.is_some() || o.data.is_some() && instruct {
        return Err(
            "frugl chat reads the messages from stdin and takes no --prompt or --data".into(),
        );
    }
    let path = &hub::local(path, hub::Need::Model)?;
    o.pick_backend(false);
    let shows = !images.is_empty();
    if shows && Path::new(path).is_dir() {
        context = context.or(Some(4 * image_tokens));
    }
    let most = if shows { image_tokens } else { 0 };
    let m = ChatModel::find("chat", path, &o, context, most, true)?;
    let eyes = m.eyes;
    // Before the text model is in memory.
    let mut seen = Vec::new();
    if shows {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        for (file, picture) in images {
            seen.push(look(eyes, file, picture)?);
        }
    }
    o.load = Some(&m.load);
    o.tokenizer = m.tokenizer.as_deref();
    let weights = o.sampling_weights(&m.module);
    let t = o.trainer(&m.program, &m.src, &m.module, false)?;
    let template = match (&m.tokenizer, t.tokenizer()) {
        (Some(p), Some(tk)) => Some(frugl_train::Template::find(p, tk)?),
        _ => None,
    };
    let params = open_params(&t, &m.load)?;
    let (temperature, seed, device) = (o.temperature, o.seed, o.device());
    let mut dialog: Box<dyn partner::Partner> = match &template {
        Some(template) => {
            Box::new(t.dialog(template, system, temperature, seed, tokens, device)?)
        }
        None if system.is_some() => {
            return Err("--system is for an instruct model, this AI learned from text".into());
        }
        None => {
            let answers = t.answers(temperature, seed, tokens, device)?;
            if std::io::IsTerminal::is_terminal(&std::io::stdin()) {
                eprintln!(
                    "This AI knows what its text taught it and no more. Ask it something from \
                     there, such as: {}",
                    answers.first()
                );
            }
            Box::new(answers)
        }
    };
    for picture in seen {
        dialog.show(picture)?;
    }
    let show = |file: &Path| {
        let eyes = eyes.as_ref().map_err(String::clone)?;
        look(eyes, file, pictures::read(file)?)
    };
    let run = |logits: &mut frugl_train::Logits, cache: bool| {
        if !cache {
            eprintln!(
                "note: this model has no KV cache, so every token runs the whole forward model"
            );
        }
        talk(&mut *dialog, logits, cache, t.shape[1], &show)
    };
    with_logits(&o, &t, params, weights, run)
}

/// What the text model reads for `picture`, from `file`. Says so if it was
/// made smaller.
fn look(
    eyes: &pictures::Eyes,
    file: &Path,
    picture: frugl_train::Rgb,
) -> Result<std::sync::Arc<frugl_train::Picture>, String> {
    let at = |e| format!("{}: {e}", file.display());
    let (picture, note) = eyes.fit(picture).map_err(at)?;
    if let Some(note) = note {
        eprintln!("note: {}", at(note));
    }
    eprintln!("reading {}...", file.display());
    eyes.see(&picture).map_err(at)
}

/// The tokens that `--image-tokens` gives.
fn parse_image_tokens(v: Option<&String>) -> Result<usize, String> {
    match num("--image-tokens", v)? as usize {
        0 => Err("--image-tokens must be a positive integer".into()),
        n if n <= frugl_train::Vision::MOST_TOKENS => Ok(n),
        _ => Err(format!(
            "--image-tokens is at most {}",
            frugl_train::Vision::MOST_TOKENS
        )),
    }
}

/// Ends this process when stdin closes. A program that holds the other end
/// cannot leave this one behind, even if it is killed.
fn stop_with_stdin() {
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        std::process::exit(0);
    });
}

/// The port of `frugl serve`.
const SERVE_PORT: u16 = 8080;

/// `frugl serve`: OpenAI's chat completions API on 127.0.0.1 with the
/// model of a Hugging Face directory or of a program.
fn serve(path: &str, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    o.temperature = CHAT_TEMPERATURE;
    let (mut port, mut context, mut budget) = (SERVE_PORT, None, None);
    // Pictures take memory, so only a server that is asked to reads them.
    let mut image_tokens = 0;
    let mut draw = frugl_train::Draw::new(o.temperature, 0);
    let mut with_stdin = false;
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        if o.parse(a, &mut rest)? {
            continue;
        }
        match a.as_str() {
            "--port" => {
                let v = rest.next().ok_or("--port needs a number")?;
                port = v.parse().map_err(|_| format!("bad --port `{v}`"))?;
            }
            "--context" => match num("--context", rest.next())? {
                0 => return Err("--context must be a positive integer".into()),
                n => context = Some(n as usize),
            },
            "--image-tokens" => image_tokens = parse_image_tokens(rest.next())?,
            "--budget" => budget = Some(parse_budget(rest.next())?),
            "--stop-with-stdin" => with_stdin = true,
            "--top-k" => draw.top_k = num("--top-k", rest.next())? as usize,
            "--top-p" => draw.top_p = fraction("--top-p", rest.next())?,
            "--min-p" => draw.min_p = fraction("--min-p", rest.next())?,
            _ => return Err(unknown_option("serve", a)),
        }
    }
    if with_stdin {
        stop_with_stdin();
    }
    draw.temperature = o.temperature;
    draw.check()
        .map_err(|e| format!("{e}, see `frugl help serve`"))?;
    if o.prompt.is_some() || o.data.is_some() {
        return Err(
            "frugl serve reads the messages from requests and takes no --prompt or --data".into(),
        );
    }
    o.pick_backend(false);
    o.check_backend()?;
    // Before loading the weights, pick what fits or refuse the model. A
    // model given by its id is refused before its weights download.
    let mut fitted = None;
    let arg = path;
    let path = &hub::local_checked(path, hub::Need::Model, |dir| {
        fitted = Some(fit_serving(dir, &o, context, budget, image_tokens, false)?);
        Ok(())
    })?;
    let (m, chunk, notes) = match fitted {
        Some(f) => f,
        None => fit_serving(path, &o, context, budget, image_tokens, true)?,
    };
    let weights = o.sampling_weights(&m.module);
    o.load = Some(&m.load);
    let tokenizer = (m.tokenizer.as_deref()).expect("only frugl chat runs without a tokenizer");
    o.tokenizer = Some(tokenizer);
    let mut t = o.trainer(&m.program, &m.src, &m.module, false)?;
    t.set_kv(&m.module, chunk, o.device().kv_cache())?;
    let tk = t.tokenizer().unwrap();
    let template = frugl_train::Template::find(tokenizer, tk)?;
    let stops = template.stops(tk)?;
    eprintln!("{notes}");
    let listener = std::net::TcpListener::bind(("127.0.0.1", port)).map_err(|e| {
        let hint = match e.kind() {
            std::io::ErrorKind::AddrInUse => {
                ". Pick another port with --port N, or any free one with --port 0"
            }
            _ => "",
        };
        format!("127.0.0.1:{port}: {}{hint}", frugl_train::io_message(&e))
    })?;
    let port = listener.local_addr().map_or(port, |a| a.port());
    let params = t.open_from(&m.load)?;
    if let Some(line) = missing_line(&t, &params) {
        eprintln!("note: {line}");
    }
    let named = Path::new(path)
        .canonicalize()
        .unwrap_or_else(|_| path.into());
    // A model given by its id has the id's name, though Hugging Face's
    // cache names its directory by a commit.
    let id = match named.is_dir() {
        _ if path != arg => Path::new(arg).file_name(),
        true => named.file_name(),
        false => named.file_stem(),
    };
    let model = serve::Model {
        id: id.map_or("frugl".into(), |n| n.to_string_lossy().into_owned()),
        tk,
        template: &template,
        stops,
        draw,
        seed: o.seed,
        // A program sets its own context.
        longest: match named.is_dir() {
            true => longest_context(path)?.unwrap_or(usize::MAX),
            false => t.shape[1],
        },
        eyes: m.eyes,
    };
    let mut context = t.context(o.device());
    let run = |logits: &mut frugl_train::Logits, cache: bool| {
        if !cache {
            eprintln!(
                "note: this model has no KV cache, so every token runs the whole forward model"
            );
        }
        eprintln!(
            "serving {} at http://127.0.0.1:{port}/v1, Ctrl-C stops it",
            model.id
        );
        serve::serve(&listener, &model, &mut context, logits, cache)
    };
    if o.backend != Some(Backend::Interp) {
        let sampler = o.build_sampler(&t, weights)?;
        t.with_sampler(&sampler, params, o.seed, run)
    } else {
        let mut params = params.read()?;
        t.store_weights(&mut params, weights);
        let start = frugl_train::RunOptions {
            from: Some(params),
            seed: o.seed,
            ..Default::default()
        };
        t.with_env(&t.start_env::<f32>(start)?, run)
    }
}

/// The model that `frugl serve` runs, the tokens its prefill reads at once
/// and what to say about them. A model directory without `--context` gets
/// the longest context of [`fit::contexts`] that fits in `budget`, or in
/// [`serve_budget`] without one, with pictures of up to `image_tokens` tokens
/// if the model reads them. Fails if the model does not fit. A model
/// directory needs its weights only if `need_weights`.
fn fit_serving(
    path: &str,
    o: &Common,
    context: Option<usize>,
    budget: Option<Option<u64>>,
    image_tokens: usize,
    need_weights: bool,
) -> Result<(ChatModel, usize, String), String> {
    let device = o.device();
    let budget = budget.map_or_else(|| serve_budget(device), fit::Budget::given);
    let limit = budget.limit;
    let dir = Path::new(path).is_dir();
    // A program has its own context and takes none.
    let find = |t: usize| {
        let context = if dir { Some(t) } else { context };
        ChatModel::find("serve", path, o, context, image_tokens, need_weights)
    };
    let plan = |m: &ChatModel, w: frugl_train::Weights, chunk: usize| {
        frugl_train::plan_sampling_by(&m.module, device.target(), w, chunk, device.kv_cache())
            .map_err(|e| format!("{}: {e}", m.program))
    };
    // What reading pictures takes next to the text model with `t` tokens.
    let first = find(context.unwrap_or(fit::SHORTEST))?;
    let weights = o.sampling_weights(&first.module);
    let eyes = first.eyes.ok();
    let reading = eyes.as_ref().map_or(Ok(0), pictures::Eyes::memory)?;
    let seeing = |t: usize| reading + eyes.as_ref().map_or(0, |e| e.vectors(t));
    let bytes =
        |w, t: usize, chunk: usize| Ok(plan(&find(t)?, w, chunk)?.total_bytes() + seeing(t));
    let (contexts, longest) = match context {
        Some(t) => (vec![t], None),
        None if dir => {
            let longest = longest_context(path)?;
            let most = match (longest, limit) {
                (Some(n), Some(_)) => n,
                (n, _) => n.map_or(fit::UNKNOWN, |n| n.min(fit::UNKNOWN)),
            };
            (fit::contexts(most), Some(longest))
        }
        None => {
            let p = plan(&find(0)?, weights, fit::SHORTEST)?;
            (vec![p.context], None)
        }
    };
    let fitted = fit::pick(&contexts, limit, |t, chunk| bytes(weights, t, chunk))?;
    let (t, chunk) = fitted.unwrap_or((contexts[contexts.len() - 1], fit::SHORTEST));
    let m = find(t)?;
    let p = plan(&m, weights, chunk)?;
    let (mut summary, total) = (p.summary(), p.total_bytes() + seeing(t));
    if seeing(t) > 0 {
        let sizes = [seeing(t), total].map(frugl_plan::fmt_bytes);
        summary += &format!(". With {} to read pictures it takes {}", sizes[0], sizes[1]);
    }
    let Some(b) = limit.filter(|_| fitted.is_none()) else {
        let fits = limit.map_or(String::new(), |b| format!(", fits in {}", budget.text(b)));
        let mut notes = format!("memory plan: {summary}{fits}");
        if let Some(longest) = longest {
            let why = fit::why(t, longest, limit.is_some());
            notes = format!("context: {t} tokens, {why}. --context T sets it\n{notes}");
        }
        return Ok((m, chunk, notes));
    };
    let even = match longest {
        Some(_) => format!(" even with a context of {t} tokens"),
        None => String::new(),
    };
    // Only a context that the user set can be shorter.
    let shorter = match context {
        Some(t) if dir => fit::halves(t),
        _ => Vec::new(),
    };
    let mut s = format!(
        "the model does not fit in {}{even}: {summary}, over by {}",
        budget.text(b),
        frugl_plan::fmt_bytes(total - b)
    );
    s += &fit::smaller(b, t, &shorter, weights, bytes)?;
    if seeing(t) > 0 && total - seeing(t) <= b {
        s += "\n  without --image-tokens it fits, and reads no pictures";
    }
    if total <= budget.most {
        s += "\n  --budget SIZE sets another limit";
    }
    Err(s)
}

/// The most tokens that the model in directory `dir` takes, if its config
/// says so.
fn longest_context(dir: &str) -> Result<Option<usize>, String> {
    let config = Path::new(dir).join("config.json");
    frugl_train::hf_longest(&model_config("serve", &config)?)
        .map_err(|e| format!("{}: {e}", config.display()))
}

/// The number `v` of option `name`, from 0 to 1.
fn fraction(name: &str, v: Option<&String>) -> Result<f64, String> {
    let v = v.ok_or_else(|| format!("{name} needs a value"))?;
    v.parse()
        .ok()
        .filter(|p| (0.0..=1.0).contains(p))
        .ok_or_else(|| format!("bad {name} `{v}`, it must be from 0 to 1"))
}

/// The memory that `frugl serve` fits a model in on `device` without
/// `--budget`. On a CUDA GPU it is [`fit::Budget::cuda`]. Elsewhere it is 3/4 of
/// this computer's memory, or on a Mac's GPU its largest buffer if that is
/// less, since a larger plan does not run there.
fn serve_budget(device: Device) -> fit::Budget {
    if device == Device::Cuda {
        return match frugl_train::cuda_memory() {
            Ok((free, _)) => fit::Budget::cuda(free),
            Err(e) => {
                eprintln!("note: {e}, so frugl cannot check that the model fits on the GPU");
                fit::Budget::given(None)
            }
        };
    }
    let buffer = match device {
        Device::Metal => frugl_train::metal_max_buffer().ok(),
        _ => None,
    };
    match (memory_bytes(), buffer) {
        (m, Some(n)) if m.is_none_or(|m| n < m / 4 * 3) => fit::Budget {
            limit: Some(n),
            whence: " (the largest buffer of this Mac's GPU)".into(),
            most: n,
        },
        (Some(m), _) => fit::Budget {
            limit: Some(m / 4 * 3),
            whence: format!(" (3/4 of this computer's {})", frugl_plan::fmt_bytes(m)),
            most: buffer.map_or(m, |n| n.min(m)),
        },
        (None, _) => fit::Budget::given(None),
    }
}

/// The bytes of memory of this computer, if frugl can tell.
fn memory_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const std::ffi::c_char,
                old: *mut std::ffi::c_void,
                old_len: *mut usize,
                new: *const std::ffi::c_void,
                new_len: usize,
            ) -> std::ffi::c_int;
        }
        let mut bytes = 0u64;
        let mut len = std::mem::size_of::<u64>();
        // SAFETY: hw.memsize is a u64, and `len` is the size of `bytes`.
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut bytes).cast(),
                &mut len,
                std::ptr::null(),
                0,
            )
        };
        (rc == 0).then_some(bytes)
    }
    #[cfg(windows)]
    {
        windows::memory_bytes()
    }
    #[cfg(not(any(target_os = "macos", windows)))]
    {
        let info = std::fs::read_to_string("/proc/meminfo").ok()?;
        let line = info.lines().find_map(|l| l.strip_prefix("MemTotal:"))?;
        let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
        Some(kib * 1024)
    }
}

/// The bytes of `config`, the config.json of a model directory, for
/// command `cmd`.
fn model_config(cmd: &str, config: &Path) -> Result<Vec<u8>, String> {
    std::fs::read(config).map_err(|e| {
        format!(
            "{}: {}. frugl {cmd} takes a Hugging Face model's directory or a .frugl program",
            config.display(),
            frugl_train::io_message(&e)
        )
    })
}

/// Why a program is shown no pictures.
const PROGRAM_READS_TEXT: &str = "a .frugl program reads only text. Give the id or the directory \
                                  of a model that reads pictures";

/// The model of `frugl chat` and `frugl serve`: the program of a Hugging
/// Face model's directory and its params and tokenizer, or a program with
/// `--load` and `--tokenizer`.
struct ChatModel {
    program: String,
    src: String,
    module: Module,
    load: std::path::PathBuf,
    /// `None` for a program that learned from text, which only `frugl chat`
    /// takes.
    tokenizer: Option<std::path::PathBuf>,
    /// What reads pictures for it, or why it reads none.
    eyes: Result<pictures::Eyes, String>,
}

impl ChatModel {
    /// The model at `path` for command `cmd`, which sees `context` tokens
    /// if it is a model directory. It reads pictures of up to `image_tokens`
    /// tokens if the model can, unless that is 0. The directory must have the
    /// weights if `need_weights`.
    fn find(
        cmd: &str,
        path: &str,
        o: &Common,
        context: Option<usize>,
        image_tokens: usize,
        need_weights: bool,
    ) -> Result<ChatModel, String> {
        let dir = Path::new(path);
        // A model directory gives the program, the params and the tokenizer.
        let (program, src, load, tokenizer, eyes);
        if dir.is_dir() {
            let config = dir.join("config.json");
            let bytes = model_config(cmd, &config)?;
            let index = dir.join("model.safetensors.index.json");
            let sharded = index.exists() && !dir.join("model.safetensors").exists();
            let new = frugl_train::NewOptions {
                batch: 1,
                context: context.unwrap_or(CHAT_CONTEXT),
                file: "chat.frugl".into(),
                sharded,
                lora: None,
                tune: frugl_train::Tune::Text,
            };
            let weights = if sharded {
                index
            } else {
                dir.join("model.safetensors")
            };
            let (flag, without) = match cmd {
                "chat" => ("--image", "it runs without --image FILE"),
                _ => (
                    "--image-tokens",
                    "it was started without --image-tokens N. --image-tokens 1024 reads \
                     pictures of up to about a megapixel",
                ),
            };
            let vision = frugl_train::Vision::new(&bytes).and_then(|v| match image_tokens {
                0 => Err(format!("this frugl {cmd} reads no pictures, as {without}")),
                _ => Ok(v),
            });
            // The interpreter keeps every value of the vision model in memory.
            if vision.is_ok() && o.backend == Some(Backend::Interp) {
                return Err(format!(
                    "this frugl {cmd} runs in the interpreter, which reads no pictures. Use \
                     --backend c, metal or cuda, or leave out {flag}"
                ));
            }
            src = match vision {
                Ok(_) => frugl_train::hf_image_program(&bytes, &new),
                Err(_) => frugl_train::hf_program(&bytes, &new),
            }
            .map_err(|e| format!("{}: {e}", config.display()))?;
            eyes = vision.map(|vision| pictures::Eyes {
                vision,
                weights: weights.clone(),
                most: image_tokens,
                opts: o.c_options(),
                device: Some(o.device()),
            });
            program = dir.join("chat.frugl").display().to_string();
            load = o.load.map_or(weights, Path::to_path_buf);
            let file = o
                .tokenizer
                .map_or(dir.join("tokenizer.json"), Path::to_path_buf);
            let template = ["chat_template.jinja", "tokenizer_config.json"]
                .iter()
                .any(|f| file.with_file_name(f).exists());
            let missing: Vec<&str> = [
                (
                    !need_weights || o.load.is_some() || load.exists(),
                    "model.safetensors",
                ),
                (o.tokenizer.is_some() || file.exists(), "tokenizer.json"),
                (template, "tokenizer_config.json"),
            ]
            .iter()
            .filter_map(|&(found, f)| (!found).then_some(f))
            .collect();
            if !missing.is_empty() {
                return Err(format!(
                    "{path} has no {}. frugl {cmd} needs these files from the model's Hugging \
                     Face page: {}. Weights split across several files need \
                     model.safetensors.index.json and every file it names",
                    missing.join(" and no "),
                    MODEL_FILES.join(", ")
                ));
            }
            tokenizer = Some(file);
        } else {
            if !path.ends_with(".frugl") {
                return Err(format!(
                    "frugl {cmd} takes a Hugging Face model's directory or a .frugl program, got `{path}`"
                ));
            }
            if context.is_some() {
                return Err(
                    "--context is for a model directory, a program sets its context with T".into(),
                );
            }
            src = std::fs::read_to_string(path).map_err(|e| file_error(dir, &e))?;
            program = path.to_string();
            eyes = Err(PROGRAM_READS_TEXT.into());
            load = o
                .load
                .ok_or_else(|| format!("{cmd} needs --load FILE with a program"))?
                .to_path_buf();
            tokenizer = o.tokenizer.map(Path::to_path_buf);
        }
        let module = match frugl_front::compile(&src) {
            Ok(m) if m.train.is_some() => m,
            Ok(_) => return Err(format!("`{program}` has no train block")),
            Err(errs) => {
                eprint!("{}", frugl_front::render_all(&errs, &program, &src));
                return Err(format!("could not compile `{program}`"));
            }
        };
        let text = || {
            let train = module.train.as_ref()?;
            let file = o.data.unwrap_or(Path::new(&train.data[0].1));
            file.extension().filter(|e| *e == "txt")
        };
        if tokenizer.is_none() && (cmd != "chat" || text().is_none()) {
            return Err(format!(
                "{cmd} needs --tokenizer with the tokenizer.json of an instruct model"
            ));
        }
        Ok(ChatModel {
            program,
            src,
            module,
            load,
            tokenizer,
            eyes,
        })
    }
}

/// Reads messages from stdin, a line each, and writes the replies of
/// `dialog` to stdout as they come. `look` reads the pictures to show. At a
/// terminal it shows a prompt and how to stop. From a pipe a message that
/// gets no answer, such as one too long for the model, gets an empty line
/// and the error is returned after the last message.
fn talk(
    dialog: &mut dyn partner::Partner,
    logits: &mut frugl_train::Logits,
    cache: bool,
    context: usize,
    look: &dyn Fn(&Path) -> Result<std::sync::Arc<frugl_train::Picture>, String>,
) -> Result<(), String> {
    use std::io::{BufRead, IsTerminal, Write};
    let stdin = std::io::stdin();
    let terminal = stdin.is_terminal();
    let mut out = std::io::stdout();
    let io = |e: std::io::Error| format!("stdout: {}", frugl_train::io_message(&e));
    if terminal {
        eprintln!(
            "Type a message and press Enter. /reset starts over, /exit or Ctrl-D ends the chat."
        );
    }
    let mut lines = stdin.lock().lines();
    let (mut at, mut asked, mut unanswered) = (0, 0, Vec::new());
    loop {
        if terminal {
            print!("> ");
            out.flush().map_err(io)?;
        }
        let Some(line) = lines.next() else { break };
        let line = line.map_err(|e| format!("stdin: {}", frugl_train::io_message(&e)))?;
        at += 1;
        let line = line.trim();
        match line {
            "" => continue,
            "/exit" => break,
            "/reset" => {
                dialog.reset();
                continue;
            }
            _ => {}
        }
        if let Some(file) = line.strip_prefix("/image ") {
            let shown = look(&pictures::typed_path(file)).and_then(|p| dialog.show(p));
            match shown {
                Ok(()) => continue,
                Err(e) if terminal => {
                    eprintln!("error: {e}");
                    continue;
                }
                Err(e) => return Err(e),
            }
        }
        asked += 1;
        let mut wrote = false;
        let mut write = |s: &str| {
            wrote |= !s.is_empty();
            print!("{s}");
            let _ = out.flush();
        };
        let reply = match dialog.say(line, logits, cache, &mut write) {
            Ok(r) => r,
            // A message too long for the context ends no conversation.
            Err(e) if terminal => {
                eprintln!("error: {e}");
                continue;
            }
            // Nor the messages after it in a pipe. Its empty line keeps
            // each answer on the line of its message.
            Err(e) if !wrote => {
                eprintln!("error: line {at}: {e}");
                println!();
                unanswered.push(at);
                continue;
            }
            Err(e) => return Err(e),
        };
        println!();
        if reply.dropped > 0 {
            eprintln!(
                "note: the conversation is longer than the {context} tokens the model reads, \
                 so its {} oldest messages were left out",
                reply.dropped
            );
        }
        match reply.end {
            frugl_train::End::Context => eprintln!(
                "note: the reply stopped where the conversation filled the {context} tokens the model reads"
            ),
            frugl_train::End::Length => {
                eprintln!("note: the reply stopped at {} tokens", reply.tokens.len())
            }
            frugl_train::End::Stop => {}
        }
        if terminal {
            println!();
        }
    }
    if !unanswered.is_empty() {
        return Err(format!(
            "{} of {asked} messages got no answer (lines {})",
            unanswered.len(),
            first_lines(&unanswered)
        ));
    }
    Ok(())
}

/// The weights that `--weights` names.
fn parse_weights(v: Option<&String>) -> Result<frugl_train::Weights, String> {
    v.and_then(|v| frugl_train::Weights::parse(v))
        .ok_or_else(|| "--weights needs bf16, f16, f32, q8 or q4".into())
}

/// The line that names the params a run starts from their init because
/// the file it loads does not hold them, so that a typo in a name shows.
fn missing_line(t: &frugl_train::Trainer, params: &frugl_train::Params) -> Option<String> {
    let missing = t.missing_params(params);
    (!missing.is_empty()).then(|| {
        format!(
            "params not in the file start from their init: {}",
            missing.join(", ")
        )
    })
}

fn export(path: &str, src: &str, m: &Module, args: &[String]) -> Result<(), String> {
    let mut o = Common::new();
    let (mut out, mut hf, mut merge, mut gguf) = (None, false, false, false);
    let (mut bf16, mut modelfile, mut system) = (None, None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--load" | "--data" => {
                o.parse(a, &mut rest)?;
            }
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--hf-gpt2" => hf = true,
            "--merge-lora" => merge = true,
            "--modelfile" => {
                modelfile = Some(Path::new(rest.next().ok_or("--modelfile needs a file")?))
            }
            "--system" => system = Some(rest.next().ok_or("--system needs text")?.as_str()),
            "--weights" => {
                bf16 = Some(match parse_weights(rest.next()) {
                    Ok(frugl_train::Weights::Bf16) => true,
                    Ok(frugl_train::Weights::F32) => false,
                    _ => return Err("--weights of export needs f32 or bf16".into()),
                })
            }
            "--gguf" => gguf = true,
            _ => return Err(unknown_option("export", a)),
        }
    }
    let load = o.load.ok_or("export needs --load FILE")?;
    let out = out.ok_or("export needs -o FILE")?;
    if hf && merge {
        return Err("--merge-lora does not go with --hf-gpt2".into());
    }
    if hf && gguf {
        return Err("--gguf does not go with --hf-gpt2".into());
    }
    if bf16.is_some() && (gguf || !merge) {
        return Err("--weights goes with --merge-lora and not with --gguf".into());
    }
    if modelfile.is_some() && !gguf {
        return Err("--modelfile goes with --gguf".into());
    }
    if system.is_some() && modelfile.is_none() {
        return Err("--system goes with --modelfile".into());
    }
    let t = o.trainer(path, src, m, false)?;
    let params = t.load_from(load)?;
    // A file under Hugging Face's names, with only the model's tensors,
    // gets the files of the model it started from, so that the directory
    // loads as that model in transformers, Ollama and `frugl chat`, or a
    // GGUF file holds them.
    let model = source_model(path, m, merge).filter(|_| !hf);
    std::fs::create_dir_all(dir_of(out)).map_err(|e| file_error(dir_of(out), &e))?;
    if gguf {
        let model = model.ok_or(
            "--gguf writes the model of `model ... from FILE`, so the file needs only its \
             tensors: the params must all be named with `from`, or LoRA ones merged with --merge-lora",
        )?;
        let modelfile = modelfile.map(|path| {
            // Ollama looks for it from the folder of the Modelfile. `./`
            // works on every system, so the Modelfile can move with the
            // file. `canonicalize` would add a prefix on Windows that Ollama
            // does not read.
            let file = Path::new(out.file_name().ok_or("-o needs a file")?);
            let name = match dir_of(path) == dir_of(out) {
                true => format!("./{}", file.display()),
                false => (std::path::absolute(dir_of(out)).map_err(|e| file_error(out, &e))?)
                    .join(file)
                    .display()
                    .to_string(),
            };
            let text = frugl_train::modelfile(&model, &name, system, CHAT_TEMPERATURE)?;
            Ok::<_, String>((path, text))
        });
        let modelfile = modelfile.transpose()?;
        for line in t.write_gguf(&params, merge, &model, out)? {
            println!("merged {line}");
        }
        println!("wrote {}", out.display());
        if let Some((path, text)) = modelfile {
            std::fs::write(path, text).map_err(|e| file_error(path, &e))?;
            println!("wrote {}", path.display());
        }
        return Ok(());
    }
    if merge {
        for line in t.write_merged(&params, out, bf16 == Some(true))? {
            println!("merged {line}");
        }
    } else {
        t.write_safetensors(&params, out, hf)?;
    }
    println!("wrote {}", out.display());
    if let Some(model) = model {
        let (copied, text) = copy_model_files(&model, dir_of(out))?;
        if text {
            println!("wrote config.json for the text model, without the parts that read images");
        }
        if !copied.is_empty() {
            println!("copied {} from {}", list(&copied), model.display());
        }
    }
    Ok(())
}

/// The directory of the model file of the program's `model ... from FILE`
/// when the file that export writes holds only that model's tensors under
/// its names: with `merge`, which leaves out the LoRA params, or when every
/// param is named with `from`.
fn source_model(path: &str, m: &Module, merge: bool) -> Option<PathBuf> {
    let train = m.train.as_ref()?;
    let from = program_dir(path).join(train.checkpoint.as_ref()?);
    let named = |p: &frugl_ir::ParamInfo| train.tensors.iter().any(|t| t.0 == p.name);
    (!train.tensors.is_empty() && (merge || m.graph.params.iter().all(named)))
        .then(|| dir_of(&from).to_path_buf())
}

/// The files of a Hugging Face model's directory besides its weights,
/// which transformers, Ollama and `frugl chat` read with them.
const MODEL_META: [&str; 6] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
];

/// Copies those of [`MODEL_META`] that `src` has to `dst`, unless the two
/// are the same directory, and returns their names. The weights that frugl
/// writes for a multimodal model are its text model's, so `dst` gets the
/// `config.json` of that in place of a copy. Returns whether it did.
fn copy_model_files(src: &Path, dst: &Path) -> Result<(Vec<&'static str>, bool), String> {
    let same = |a: &Path, b: &Path| a.canonicalize().ok() == b.canonicalize().ok();
    if same(src, dst) {
        return Ok((Vec::new(), false));
    }
    let config = src.join("config.json");
    let text = match std::fs::read(&config) {
        Ok(bytes) => {
            frugl_train::hf_text_config(&bytes).map_err(|e| format!("{}: {e}", config.display()))?
        }
        Err(_) => None,
    };
    let mut copied = Vec::new();
    for f in MODEL_META {
        let from = src.join(f);
        if let ("config.json", Some(text)) = (f, &text) {
            std::fs::write(dst.join(f), text).map_err(|e| file_error(&dst.join(f), &e))?;
        } else if from.is_file() {
            std::fs::copy(&from, dst.join(f)).map_err(|e| file_error(&dst.join(f), &e))?;
            copied.push(f);
        }
    }
    Ok((copied, text.is_some()))
}

/// The directory of file `path`, `.` for a bare file name.
fn dir_of(path: &Path) -> &Path {
    match path.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => Path::new("."),
    }
}

/// `items` as "a", "a and b" or "a, b and c".
fn list(items: &[&str]) -> String {
    match items {
        [] => String::new(),
        [a] => a.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

fn encode(path: &str, args: &[String]) -> Result<(), String> {
    let (mut tokenizer, mut out) = (None, None);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "--tokenizer" => tokenizer = Some(rest.next().ok_or("--tokenizer needs a file")?),
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            _ => return Err(unknown_option("encode", a)),
        }
    }
    let tokenizer = tokenizer.ok_or("encode needs --tokenizer FILE")?;
    let out = out.ok_or("encode needs -o FILE")?;
    let text = std::fs::read_to_string(path).map_err(|e| file_error(Path::new(path), &e))?;
    let tk = frugl_train::Tokenizer::read(Path::new(tokenizer))?;
    let mut tokens = vec![tk.start];
    tokens.extend(tk.encoder().encode(&text).map_err(|c| {
        format!("{path}: the text has {c:?}, which the tokenizer has no token for")
    })?);
    frugl_train::write_tokens(out, &tokens, tk.len())?;
    println!("wrote {}: {} tokens", out.display(), tokens.len());
    Ok(())
}

/// `frugl download MODEL`: downloads the model's files unless they are in
/// the cache and prints their directory.
fn download(path: &str, args: &[String]) -> Result<(), String> {
    if let Some(a) = args.first() {
        return Err(unknown_option("download", a));
    }
    println!("{}", hub::local(path, hub::Need::Model)?);
    Ok(())
}

fn new(path: &str, args: &[String]) -> Result<(), String> {
    if args.iter().any(|a| a == "--job") {
        return job::command(path, args);
    }
    if job::is_data(path) {
        return Err(job::choose(path));
    }
    let mut o = frugl_train::NewOptions {
        batch: 4,
        context: 128,
        file: String::new(),
        sharded: false,
        lora: None,
        tune: frugl_train::Tune::Text,
    };
    let (mut out, mut lora, mut targets, mut alpha) = (None, None, None, None);
    let (mut weights, mut batch, mut chat, mut grpo) = (None, None, false, false);
    let mut rest = args.iter();
    while let Some(a) = rest.next() {
        match a.as_str() {
            "-o" => out = Some(Path::new(rest.next().ok_or("-o needs a file")?)),
            "--batch" => batch = Some(count(a, rest.next())?),
            "--context" => o.context = count(a, rest.next())?,
            "--lora" => lora = Some(count(a, rest.next())?),
            "--chat" => chat = true,
            "--grpo" => grpo = true,
            "--weights" => weights = Some(parse_weights(rest.next())?),
            "--lora-targets" => {
                let v = rest
                    .next()
                    .ok_or("--lora-targets needs a list such as q,v or all")?;
                targets = Some(
                    frugl_train::Lora::targets(v)
                        .map_err(|e| format!("bad --lora-targets `{v}`: {e}"))?,
                );
            }
            "--lora-alpha" => {
                let v = rest.next().ok_or("--lora-alpha needs a number")?;
                let bad = format!("bad --lora-alpha `{v}`: expected a number above 0");
                let a = v.parse::<f64>().ok().filter(|a| a.is_finite() && *a > 0.0);
                alpha = Some(a.ok_or(bad)?);
            }
            _ => return Err(unknown_option("new", a)),
        }
    }
    if lora.is_none() && (targets.is_some() || alpha.is_some() || weights.is_some()) {
        return Err("--lora-targets, --lora-alpha and --weights need --lora RANK".into());
    }
    // A GRPO step trains on a group of B replies, 8 by default as in
    // `frugl fit --task grpo`.
    (o.tune, o.batch) = match (chat, grpo) {
        (true, true) => return Err("--grpo trains on prompts, so it does not take --chat".into()),
        (true, false) => (frugl_train::Tune::Chat, batch.unwrap_or(4)),
        (false, true) => (frugl_train::Tune::Grpo, batch.unwrap_or(8)),
        (false, false) => (frugl_train::Tune::Text, batch.unwrap_or(4)),
    };
    let out = out.ok_or("new needs -o FILE.frugl")?;
    if out.extension().is_none_or(|e| e != "frugl") {
        return Err(format!(
            "{}: the program needs a .frugl name",
            out.display()
        ));
    }
    o.file = out.file_name().unwrap().to_string_lossy().into_owned();
    let path = &hub::local(path, hub::Need::Config)?;
    // Larger models split their weights across several files with an
    // index. The config's directory says which this model does.
    let dir = Path::new(path).parent().unwrap_or(Path::new("."));
    o.sharded = dir.join("model.safetensors.index.json").exists()
        && !dir.join("model.safetensors").exists();
    let config = std::fs::read(path).map_err(|e| file_error(Path::new(path), &e))?;
    // LoRA on every linear layer, the MLP's too, comes closest to a full
    // fine-tune ("LoRA Without Regret", Thinking Machines, 2025). The
    // experts of a mixture stay frozen.
    o.lora = lora.map(|rank| {
        let targets = targets.unwrap_or_else(|| frugl_train::hf_lora_targets(&config));
        let mut l = frugl_train::Lora::new(rank, targets);
        l.alpha = alpha.unwrap_or(l.alpha);
        l.weights = weights.unwrap_or(l.weights);
        l
    });
    let src = frugl_train::hf_program(&config, &o).map_err(|e| format!("{path}: {e}"))?;
    std::fs::write(out, src).map_err(|e| file_error(out, &e))?;
    println!("wrote {}", out.display());
    // On stderr, as scripts read what was written.
    eprintln!("{}", new_next(out, &o));
    Ok(())
}

/// What to do with the program `out` that `frugl new` wrote with the options
/// `o`: train it, or see its memory if it has no data or weights yet.
fn new_next(out: &Path, o: &frugl_train::NewOptions) -> String {
    let weights = match o.sharded {
        true => "model.safetensors.index.json",
        false => "model.safetensors",
    };
    let data: &[&str] = match o.tune {
        frugl_train::Tune::Text => &["train.bin", "val.bin"],
        frugl_train::Tune::Chat => &["train.jsonl", "val.jsonl"],
        frugl_train::Tune::Grpo => &["train.jsonl", "val.jsonl", "reward.py"],
    };
    let dir = dir_of(out);
    let mut missing = vec![weights, "tokenizer.json"];
    missing.extend(data);
    missing.retain(|f| !dir.join(f).exists());
    let arg = |p: &Path| shell_arg(&p.display().to_string());
    let program = arg(out);
    let train = format!(
        "frugl train {program} --tokenizer {} --save {}",
        arg(&out.with_file_name("tokenizer.json")),
        arg(&unused(out, "ck"))
    );
    if missing.is_empty() {
        return format!("train it: {train}");
    }
    format!(
        "To train it put {} next to it. Its first lines say where they come from. Then: {train}\n\
         see how much memory it takes: frugl plan {program}",
        list(&missing)
    )
}

/// The value `v` of option `name`, a whole number above 0.
fn count(name: &str, v: Option<&String>) -> Result<usize, String> {
    let v = v.ok_or_else(|| format!("{name} needs a number"))?;
    v.parse()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| format!("bad {name} `{v}`: expected a whole number above 0"))
}

/// Runs `plan`, which fits a step in `budget`. If the search is still
/// running after 2 seconds, this says so on stderr.
fn noting_slow_plan<T>(budget: Option<u64>, plan: impl FnOnce() -> T) -> T {
    let Some(b) = budget else {
        return plan();
    };
    let (done, wait) = std::sync::mpsc::channel::<()>();
    std::thread::scope(|s| {
        s.spawn(move || {
            if let Err(RecvTimeoutError::Timeout) = wait.recv_timeout(Duration::from_secs(2)) {
                eprintln!(
                    "searching for a plan that fits {}...",
                    frugl_plan::fmt_bytes(b)
                );
            }
        });
        let r = plan();
        drop(done);
        r
    })
}

/// Runs `fit`, which fits a training step in the budget it gets: `budget`
/// less the `outside` bytes that the step takes outside its arena.
fn fit_outside<E: std::fmt::Display>(
    path: &str,
    budget: Option<u64>,
    outside: u64,
    fit: impl FnOnce(Option<u64>) -> Result<frugl_plan::Fit, E>,
) -> Result<frugl_plan::Fit, String> {
    let arena = budget.map(|b| b.saturating_sub(outside));
    noting_slow_plan(budget, || fit(arena)).map_err(|e| match budget {
        Some(b) if outside > 0 => format!(
            "{path}: {e}\n  {} of the budget of {} is for matmuls outside the arena",
            frugl_plan::fmt_bytes(outside),
            frugl_plan::fmt_bytes(b)
        ),
        _ => format!("{path}: {e}"),
    })
}

/// What a CUDA step with an arena of `arena` bytes takes on the GPU in
/// all: the arena, the `outside` bytes where its matmuls widen weights
/// and what CUDA keeps for itself, which no budget counts.
fn on_cuda(arena: u64, outside: u64) -> String {
    let own = frugl_train::CUDA_RESERVED;
    let parts = match outside {
        0 => String::new(),
        n => format!(
            "{} for matmuls outside the arena and ",
            frugl_plan::fmt_bytes(n)
        ),
    };
    format!(
        "on a CUDA GPU {} in all, with {parts}{} for CUDA itself",
        frugl_plan::fmt_bytes(arena + outside + own),
        frugl_plan::fmt_bytes(own)
    )
}

/// Reads a `--budget` value: a size such as `1.5GiB`, `800 MiB` or `2GB`,
/// a byte count such as `594304` or `none`.
fn parse_budget(v: Option<&String>) -> Result<Option<u64>, String> {
    let v = v.ok_or("--budget needs a size such as 1.5GiB, a byte count or none")?;
    frugl_front::parse_budget(v).map_err(|e| format!("bad --budget `{v}`: {e}"))
}

const MATMUL_NEEDS_CUDA: &str = "--matmul needs --backend cuda";

/// Whether `--matmul` asks for f16.
fn parse_matmul(v: Option<&String>) -> Result<bool, String> {
    match v.map(String::as_str) {
        Some("f32") => Ok(false),
        Some("f16") => Ok(true),
        _ => Err("--matmul needs f32 or f16".into()),
    }
}

struct RunOpts {
    f32: bool,
    seed: u64,
    sets: Vec<(String, Vec<f64>)>,
}

fn parse_set(s: &str) -> Result<(String, Vec<f64>), String> {
    let (name, vals) = s
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=VALUES, got `{s}`"))?;
    let vals = vals
        .split(',')
        .map(|v| {
            v.trim()
                .parse::<f64>()
                .map_err(|_| format!("bad number `{v}` in --set {name}"))
        })
        .collect::<Result<_, _>>()?;
    Ok((name.to_string(), vals))
}

fn step<F: Float>(g: &Graph, opts: &RunOpts) -> Result<(), String> {
    let mut env = Env::<F>::try_new(g, opts.seed).map_err(|e| e.0)?;
    for (name, vals) in &opts.sets {
        let leaf = g
            .lookup(name)
            .ok_or_else(|| format!("no declaration named `{name}`"))?;
        let ty = g.leaf_type(leaf).unwrap();
        if vals.len() != ty.elems() {
            return Err(format!(
                "`{name}` is {ty} ({} values), got {}",
                ty.elems(),
                vals.len()
            ));
        }
        env.set(g, name, Tensor::from_f64(ty.shape, vals))
            .map_err(|e| e.0)?;
    }
    let outs = eval_graph(g, &mut env).map_err(|e| e.0)?;
    for (o, v) in g.outputs.iter().zip(&outs) {
        println!("{} : {} = {}", o.name, g.ty(o.node), fmt_values(v));
    }
    for u in &g.updates {
        let leaf = match u.target {
            Persistent::Param(i) => frugl_ir::Leaf::Param(i),
            Persistent::State(i) => frugl_ir::Leaf::State(i),
        };
        let v = env.get(g, leaf).map_err(|e| e.0)?;
        println!("{} <- {}", g.leaf_name(leaf).unwrap(), fmt_values(&v));
    }
    Ok(())
}

fn fmt_values<F: Float>(t: &Tensor<F>) -> String {
    const MAX: usize = 16;
    let mut s: Vec<String> = t.data.iter().take(MAX).map(|v| format!("{v}")).collect();
    if t.data.len() > MAX {
        s.push(format!("... ({} more)", t.data.len() - MAX));
    }
    if t.shape.is_empty() {
        s.join("")
    } else {
        format!("[{}]", s.join(", "))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The hint is made before the run writes its file, so the name of that
    /// file is not free either.
    #[test]
    fn an_unused_name_is_not_the_file_itself() {
        let saved = Path::new("no such folder/a.safetensors");
        assert_eq!(
            unused(saved, "safetensors"),
            saved.with_file_name("a-2.safetensors")
        );
        assert_eq!(unused(saved, "ck"), saved.with_file_name("a.ck"));
    }

    #[test]
    fn a_command_has_the_system_message_that_all_share() {
        let say = frugl_train::Message::new;
        let chat = |system| {
            let user = say(frugl_train::Role::User, "hi");
            vec![say(frugl_train::Role::System, system), user]
        };
        let option = |chats: &[Vec<_>]| system_option(chats.iter().map(|c| &c[..]));
        assert_eq!(
            option(&[chat("Be brief."), chat("Be brief.")]),
            " --system 'Be brief.'"
        );
        assert_eq!(option(&[chat("Be brief."), chat("Rhyme.")]), "");
        assert_eq!(option(&[chat("a")[1..].to_vec()]), "");
    }
}
