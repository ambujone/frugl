//! The help text of `frugl` and the hints that come from it.

use frugl_front::edit_distance;

/// What `frugl help` prints.
///
/// The commands to try start with `$`, so that [`usage_lines`] does not
/// take them for the lines about a command.
pub const USAGE: &str = "\
Train your own AI model on your computer. Your data stays here.
Coding agents: run `frugl skill` first and follow what it prints

Try one of these:
  $ frugl app
      teach a small model from your spreadsheet, in the browser
  $ frugl chat HuggingFaceTB/SmolLM2-135M-Instruct
      talk to a small model. The first time it downloads 269 MB
  $ frugl fit
      see the biggest AI that this computer can teach and how to start it

usage:
  frugl help                   print this help
  frugl --help                 print a list of the commands
  frugl version, frugl --version
                               print the version
  frugl skill [model]          print the page for coding agents: from a
                               data file to a trained and scored model.
                               With `model` print the one on how to write
                               a program of your own
  frugl app [options]          open a page in the browser that trains a
                               small model on your own examples, on this
                               computer
  frugl app TABLE.csv [--port N] [--no-open]
                               show a finished table there, such as one of
                               frugl score --sort. The rows for a person to
                               check come first. They have \"a person\" in
                               the column \"goes to\"
  frugl parts [NAMES]          list the functions and the optimizer that
                               come with frugl, or print one of them to
                               read or to copy into a program and change
  frugl check FILE [--like ORIGINAL.safetensors]
                               check a .frugl program or a .fgir graph,
                               print a summary and warn if the model
                               sees the tokens it has to guess. --like
                               compares the logits and the gradients with
                               those of the model that you wrote it after
  frugl check MODEL.gguf --like ADAPTER [--base MODEL]
                               compare a GGUF file with a LoRA adapter and
                               say if it has what that learned: kept, partly
                               lost or lost, which tensor and what to do. It
                               needs no run of the model and exits with 1
                               if not all is there. Any tool can have made
                               the file and the adapter, a folder with
                               adapter_model.safetensors. It takes the base
                               model from the adapter's config, or --base, an
                               id or a folder
  frugl check MODEL --chat FILE [options]
                               show every word of a chat that the model
                               learns from, every word that it only reads
                               and where training is not what it reads in
                               chat. MODEL is a program, any folder with a
                               tokenizer.json and a chat template or a
                               Hugging Face id. The weights do not download
  frugl fmt FILE.frugl... [--check]
                               write programs in one style: the spaces,
                               the indentation and the columns of tables.
                               With --check change nothing, name the files
                               that are not in it and exit with 1
  frugl lsp                    answer an editor over stdin and stdout: errors
                               as you type, the shape of every `let`,
                               hover, go to definition and formatting.
                               To set it up read
                               https://github.com/ambujone/frugl/tree/main/editors
  frugl lower FILE.frugl [--step]
                               print the forward graph of a .frugl program
                               as .fgir, or with --step its optimizer step
  frugl print FILE.fgir        print the graph in canonical form
  frugl grad FILE [options]    derive the training step (backward pass and
                               optimizer update) and print it. A .frugl
                               program uses its own optimizer. --part NAME
                               prints a further graph of the step, such as
                               critic for a block `step critic`. frugl plan
                               and frugl build take it too
  frugl run FILE [options]     run one step of a graph, or of a program's
                               forward graph, in the interpreter, print
                               outputs and updated values
  frugl plan FILE [--budget SIZE] [--sample] [--rows N]
                [--weights bf16|f16|f32|q8|q4|ternary]
                [--backend c|metal|cuda|vulkan] [--matmul f32|f16] [--devices N]
                [--host-memory SIZE] [--disk SIZE] [--choices]
                               plan the memory of a step graph, or of a
                               program's training step, print the arena
                               sizes and what is live at the peak, and fit
                               the program's budget, or SIZE, by
                               recomputing values in the backward pass.
                               With --sample plan generating text instead:
                               the params, a KV cache of the program's T
                               tokens and the memory of its models, and
                               check that they fit in SIZE. --rows N
                               also plans sampling N rows at once, each
                               with a prompt, in the training step's
                               memory.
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
                               and --devices 2 prints the plan of each GPU
                               if the step does not fit on one.
                               --host-memory and --disk are those of
                               frugl train.
                               --choices shows the few plans worth having
                               side by side, with the memory and the time
                               of a step and the options that train so
  frugl build FILE -o DIR [--name NAME] [--emit-main] [--no-reuse]
                [--budget SIZE]
                               compile a step graph, or a program's training
                               step, to C99 in DIR: NAME.c, NAME.h and
                               frugl_rt.h, plus NAME_main.c with --emit-main
                               (NAME defaults to the file stem), with planned
                               memory and in-place updates unless --no-reuse,
                               within SIZE, or the program's budget, if given
  frugl build STEP.fgir --library [--late NAME]... [--budget SIZE] [--caller]
                               compile a step for a program that has the
                               tensors, as `import frugl` does for PyTorch,
                               and print where the library is as JSON. What
                               reads or writes a NAME runs in a second call.
                               With --caller it uses the program's own BLAS
                               and threads
  frugl build FILE.frugl --target web|webgpu -o DIR [--budget SIZE]
                               compile a program for a web page whose model
                               learns in the browser: the training step and
                               the model in NAME.wasm and an ES module in
                               NAME.js. Needs zig or clang with wasm-ld.
                               With --target webgpu it can also learn on the
                               graphics chip of whoever opens the page. If
                               the step does not fit in SIZE the page keeps
                               the frozen weights on the visitor's disk
                               and reads them there in each step
                               A trained program that reads columns predicts
                               there
  frugl build FILE.frugl --target c -o DIR [--load FILE] [--budget SIZE]
                [--weights q8|q4|f32]
                               write a trained model as one C file for a
                               microcontroller: NAME.c and NAME.h, with the
                               weights in 8 bits, one static buffer and one
                               function to call. A model that needs more RAM
                               than SIZE is refused with the line to change
  frugl train FILE.frugl [options]
                               train a program on its data with the
                               generated C step, or in the interpreter,
                               print the loss and a sample
  frugl audit FILE.frugl [options]
                               check a training that `frugl train --record`
                               recorded, on your computer: draw some of its
                               parts at random, train them again and compare
                               every bit. Exits with 1 if the record, the
                               data or the model is not that of the run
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
                               most common answer. For labels and answers that
                               come again also next to those of counting
                               words. Exits with 0 when
                               it has counted, also if the count is bad
  frugl predict FOLDER TEXTS [-o FILE] [options]
  frugl predict FILE.frugl --load FILE TEXTS [-o FILE] [options]
                               write the file TEXTS again with one more
                               column, `predicted`: the label or the answer
                               that a trained model gives to each text. A
                               model of `--job fields` also gives a column
                               for each field. TEXTS can also be a folder with
                               a text in each .txt or .md file, also in
                               the folders inside it. FOLDER is
                               that of `frugl new --job`
  frugl predict FILE.frugl --load FILE ROWS.safetensors -o OUT.safetensors
                               for a program that reads `columns`: write what
                               its model gives for each row of ROWS as the
                               array `predicted` of OUT
  frugl score MODEL --choices FILE.jsonl [options]
                               score multiple-choice questions as
                               lm-evaluation-harness does: each choice by
                               the sum of the log probabilities of its
                               tokens after the question. Prints acc and
                               acc_norm. MODEL is a Hugging Face model's id
                               or directory, base or instruct, or a
                               program with --load and --tokenizer
  frugl chat MODEL [options], frugl chat FILE.frugl --load FILE --tokenizer FILE
                               talk to an instruct model: a Hugging Face
                               model's id, such as
                               HuggingFaceTB/SmolLM2-135M-Instruct, or
                               its directory, or the directory of a LoRA
                               adapter that PEFT or Unsloth saved, or a
                               program with its params, such as a
                               fine-tuned checkpoint.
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
                               other OpenAI clients can use it. With
                               --rows it answers several requests at once
  frugl export FILE.frugl --load FILE -o OUT.safetensors
                [--hf-gpt2 | [--merge-lora] [--gguf | --ollama]] [--state NAME]
                [--weights W] [--modelfile FILE]
                [--base MODEL.gguf] [--check [PROMPTS.jsonl]]
                               write a program's params to a safetensors
                               file, named as in the program or as its
                               params say with `from`, or with --hf-gpt2
                               as a Hugging Face GPT-2 model, or with
                               --gguf to a GGUF file, or with --ollama to
                               one that Ollama runs
  frugl export FILE.frugl --load FILE --torch DIR
                               write your model for PyTorch: model.py,
                               with the functions, loops, names and
                               comments of the program, and its params
                               as model.safetensors
  frugl encode FILE.txt --tokenizer FILE -o OUT.bin
                               write the tokens of a text to a token file
                               that a program's `tokens` reads
  frugl new CONFIG.json -o FILE.frugl [--batch B [--rows N]]
            [--context T] [--lora RANK [--lora-targets LIST] [--lora-alpha A]]
            [--weights W] [--chat [--images] | --grpo]
                               write a program that fine-tunes a Hugging
                               Face Llama, Mistral, Qwen2, Qwen3,
                               Qwen 3.5, Qwen 3.8, Qwen 4, Qwen VL,
                               Gemma 3, Gemma 4, GPT-2, Nanbeige 4.3,
                               LFM3, Dory 2.0, Nemotron 3, Granite 3.3
                               or 4.2, ZAYA, SmolLM3, OLMo 2 or 3, Aion
                               or MiniCPM5-MoE model, or the text model of
                               one that also reads pictures or sound,
                               from its config.json, to plan or train. A
                               model's id in place of CONFIG.json
                               downloads its config.json. The directory
                               of a LoRA adapter in its place writes the
                               program that trains the adapter further
  frugl new MODEL.gguf -o FOLDER/FILE.frugl [the options for CONFIG.json]
                               the same for the model in a GGUF file. frugl
                               trains it where it is. The tokenizer and the
                               chat template go next to the program. LoRA
                               keeps blocks of 4 bits in 4 bits and others in
                               8. ollama:NAME in place of the file
                               takes the model that Ollama runs as NAME
  frugl new OWNER/NAME -o FILE.frugl [--batch B] [--context T]
                               write a program and the weights next to it
                               for another text or image model of Hugging
                               Face, such as BERT, T5, CLIP or a model of
                               timm. It needs Python with `pip install
                               torch transformers`
  frugl new MODEL.pt2 -o FILE.frugl
                               the same for a model of your own that
                               PyTorch saved with `torch.export.save`
  frugl new DATA --job labels|fields|answers|tiny [-o FOLDER]
            [--text COLUMN] [--label COLUMN] [--model MODEL]
            [--context T] [--steps N] [--weights W] [--budget SIZE]
            [--skip-bad] [--last FOLDER]
                               write all that a common job needs to a new
                               folder: the program, the rows to train on,
                               rows kept back for a score and the model's
                               files. DATA is a table (CSV) whose first
                               line names its columns or a file with a
                               JSON object on each line. For --job fields
                               it can be a folder of pictures with one
                               table of the right answers. Checks the data
                               first, says what to fix and prints the
                               commands to train, predict, score and
                               chat. Those, and serve, sample, export,
                               status, check and plan, take FOLDER in
                               place of the files in it
  frugl fit [--budget SIZE]    show the biggest AI that this computer can
                               teach and the commands that start it. Reads
                               the free memory, the NVIDIA card and the
                               free disk, plans a LoRA job for each model
                               of a short list and downloads nothing
  frugl fit MODEL [--budget SIZE]
                [--task finetune|lora|grpo|train|infer]
                               say whether a model fits in memory, and
                               if not, what would make it fit. MODEL is
                               a Hugging Face model's id, such as
                               Qwen/Qwen2.5-0.5B, its directory or its
                               config.json. An id downloads only the
                               config.json. Plans the program that
                               frugl new writes, as frugl plan does
  frugl download MODEL [--weights q4|q8 | --no-weights]
                               download a Hugging Face model's files to
                               ~/.cache/frugl/hf, or find them there, and
                               print their directory. frugl chat and serve
                               do this on their own. --weights rounds each
                               file as soon as it is there and deletes the
                               original, so a model of 65 GB takes 24 GB of
                               disk in q4. It goes to ~/.cache/frugl/q4.
                               --no-weights gets all but the weights, which
                               frugl train --host-memory then downloads one
                               file at a time and does not keep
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
  --backend vulkan             try to train and answer on the graphics
                               card, through its Vulkan driver
options for check --chat:
  --chat FILE                  the chat: a JSON object with `messages`,
                               the first line of a JSONL file, or - to
                               paste it
  --tool NAME                  show what TRL, Unsloth, mlx-lm or frugl
                               learns (default: the first that can)
  --page FILE.html             also write it as a page that opens without
                               a server
  --answer-with NAME=VALUE     an option of the chat template that you
                               answer with, such as enable_thinking=false
  --tokenizer FILE             the tokenizer.json (default: the one in the
                               folder of MODEL)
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
  --backend c|interp|metal|cuda|vulkan
                               compile the step to C with `cc` and run
                               that in f32 (default, on frugl's own
                               kernels without `cc`), run it in the
                               interpreter (default with --f32 or
                               --f64), with metal also run its
                               kernels on the GPU (f32, macOS only), with
                               cuda compile it with `nvcc` or NVRTC and
                               run its kernels on an NVIDIA GPU (f32), or
                               with vulkan run it through the Vulkan
                               driver, which compiles it (f32, Linux
                               and Windows).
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
                               to link, such as openblas. Without a C
                               compiler it can be auto or portable, and
                               accelerate on macOS or openblas on Linux
  --gemm tiled|mps             with --backend metal, run the GPU's GEMMs
                               with frugl's tiled kernel (default) or with
                               Metal Performance Shaders (MPS). MPS adds
                               the products in its own order, so its losses
                               are close to the tiled kernel's but not the
                               same bits
  --matmul f32|f16             with --backend cuda, multiply large matrices
                               of f32 values in f32 (default) or in f16.
                               f16 is faster and takes more memory. It
                               rounds what the matmuls read. Their sums and
                               the params stay in f32.
                               Matmuls that read frozen weights in f16,
                               bf16 or q4 always run in f16. Their step also
                               stores its large values and on one GPU its
                               large gradients in f16, but not with
                               --matmul f32
  --devices N                  with --backend cuda, train on N GPUs of this
                               machine. A step takes N times the batches of
                               its `accumulate` clause, one on each GPU at
                               a time, and trains as on one GPU with
                               `accumulate` N times as large, to the bit if
                               no gradient is stored in f16. The
                               budget holds on each GPU. If the step does
                               not fit on one GPU, --devices 2 lets frozen
                               weights wait in host memory or splits the
                               layers over the two, whichever trains more
                               rows a second, and says which. A split takes
                               the batches of the program's own `accumulate`
  --host                       train on two computers. Prints the command for
                               the other one and waits for it. Each computes
                               a part of the batches of a step, as many as
                               its speed allows, and both end with the same
                               model. A step without `accumulate` takes two
                               batches. If one leaves, the other goes on
                               alone. The port opens only for this run, takes
                               one computer that knows the code and closes
  --join ADDRESS/CODE          train with the computer that printed this
  --parts A,B                  cut the batches of a step in A and B. One
                               computer then gives the same model as two, and
                               with --host the speed does not choose
  --threads N                  with the C backend, threads for large kernels
                               (default: $FRUGL_THREADS, or the performance
                               cores on macOS and the CPUs that frugl may use
                               elsewhere)
  --warmup N                   also report the time of the steps after the
                               first N
  --profile                    with the C backend and a C compiler, also
                               print the lines of the program that take most
                               of a step
  --image-tokens N             the most tokens of a picture to train on
                               (default: 1024, about a megapixel). A larger
                               one is made smaller
  --no-check                   train without the check of a small copy of the
                               program that frugl makes before the first
                               step
  --check-step N               run the steps before step N and then check
                               every value of it in the interpreter, to name
                               the line of the program that turns the loss
                               NaN. A run whose loss breaks does this itself
                               if it takes less than two minutes, and prints
                               this command if not
  --save FILE                  write the trained params and optimizer state
                               to a checkpoint, which --load goes on from.
                               Frozen params that the program's model file
                               holds are left out, so keep that file.
                               If FILE ends in .safetensors, write only the
                               params that trained, which --load of sample,
                               chat, serve and export reads together with
                               the model file. No run can resume from
                               that small file. Ctrl-C ends the run after
                               the step it is in and saves that. A second
                               Ctrl-C ends it at once and saves nothing.
                               `kill` and a closed terminal do the same as
                               Ctrl-C on macOS and Linux.
                               FILE.status says how the run is doing, for
                               frugl status FILE
  --record PARTS               write the state after each of so many parts
                               of the run and the SHA-256 of all that it
                               read to FILE.record, so that anybody can
                               check the run with frugl audit. It trains on
                               the processor with --portable-gemm
  --save-every MINUTES         with --save, how often the run saves while it
                               goes on (default: 10)
  --detach                     train in a process of its own that goes on
                               when this shell ends or is killed and return
                               at once. Needs --save FILE and prints how
                               to check the run. FILE.out gets all that it
                               prints (macOS and Linux)
  --sealed RULES               train only as the rules file allows: its
                               train and val files and their sha256, its
                               batch, steps, params, FLOPs and seed and its
                               cross entropy as the score. A program or option that breaks one is
                               refused before any data is read, with an
                               error that names the cheat.
                               After the last step the run scores on the val
                               file and prints a `sealed result` line with a
                               hash. More about it is in
                               https://github.com/ambujone/frugl/blob/main/docs/sealed.md
  --test FILE                  with --sealed, score on this text in the
                               place of the val file. Give one that the
                               writer of the program never saw: a program
                               can hold the val text
  --log FILE                   write a JSON line to FILE after each step,
                               with its `step` and `loss`, the held-out
                               loss `val` if the step was evaluated (else
                               null) and the `seconds` since the run
                               started. Step 0 is the model before
                               training and has no loss. A step with a
                               reward also has its mean `reward`, the mean
                               `reply_tokens` and the seconds of `writing`
                               and `scoring` the replies
  --budget SIZE                fit the step in SIZE (such as 1.5GiB, 2GB,
                               a byte count like 594304 or none)
                               instead of the train block's budget
                               With --backend cuda and no budget in either
                               place, a step that takes more than is free on
                               the GPU gets one, which the run prints
  --host-memory SIZE           read frozen weights from the disk in each
                               step. With --backend c the whole run takes
                               SIZE of memory, one part of each weight at a
                               time. With --backend cuda the weights that
                               wait for the GPU take SIZE of this computer's
                               memory and the others stay on the disk. They
                               take room in ~/.cache/frugl or
                               $XDG_CACHE_HOME/frugl while it trains
  --disk SIZE                  with --backend c let them take at most SIZE of
                               that disk. The rest stays in memory, which
                               --host-memory counts
  --load FILE                  resume from a checkpoint: --steps more steps
                               with the batches continuing from its step.
                               Without it, training starts from the params
                               in the file of `model M from FILE`, a frugl
                               checkpoint, an llm.c GPT-2 model file, a
                               safetensors file or the index of weights in
                               several safetensors files
  --sample N                   generate N tokens at the end, characters
                               for text (default: 100, or 0 for token
                               files without --tokenizer and where the
                               text does not fit in the budget). With a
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
  --weights bf16|f16|f32|q8|q4|ternary
                               store the params that the train block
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
                               trains on a quantized model (QLoRA).
                               ternary keeps frozen weights that already
                               have three values as they are, in 2.125
                               bits each
options for audit:
  --parts K                    how many parts to train again, or `all`
                               (default: 1)
  --seed N                     draw the parts of an earlier audit again. For
                               a new one leave it out: a trainer who guesses
                               it can avoid its parts (default: a random one)
  --load FILE                  the model that you were given. The audit fails
                               if it is not the one that the run ended with.
                               The folder of frugl new --job needs no --load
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
  --system TEXT                the system message of the prompts of
                               --prompts that have none
  -o FILE                      write the replies of --prompts to FILE
                               instead of stdout, a group of rows at a
                               time as each is done
  --backend c|interp|metal|cuda|vulkan
                               run the forward model in C (default, on
                               frugl's own kernels without `cc`), in the
                               interpreter or on the GPU, all in f32
  --weights bf16|f16|f32|q8|q4|ternary
                               store the params in bf16 (default), which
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
                               differs a little from bf16. ternary is for
                               weights that already have three values
  --portable-gemm, --gemm tiled|mps, --threads N
                               as for train
options for score:
  --load FILE                  the params to score (required), read as by
                               sample
  --test FILE                  the questions with their right answers
                               (default: the program's `val` source): a
                               .jsonl file of conversations that end with
                               the right answer or a table (CSV or Excel)
                               with a question and its answer in each row, or for
                               a model that
                               learned from text a .txt file with a
                               question and its answer on each line
  --tokenizer FILE             the tokenizer.json of an instruct model
                               (default: the one next to the model that
                               the program starts from)
  -o FILE                      write a JSON line for each question, with
                               its `line`, `question`, `right`, `given`,
                               the answer of the model before training as
                               `untrained`, whether each is correct and
                               whether the question is `in_training`. With
                               --page each also has how `sure` the model is
                               and the last line has the page's numbers
  --page FILE                  write one HTML page to show to others: how
                               many answers are right and next to other
                               ways, what the model can do alone, every
                               wrong answer, time, memory and cost. The
                               page loads nothing and sends nothing
                               With --wrong P it also shows that limit,
                               whatever kind of answers there are
  --other FILE                 compare with the answers of another tool to
                               the same questions, a file like --test
  --no-untrained               do not ask the model before training, which
                               takes about half the time
  --last FOLDER                ask the last version in this folder of `frugl
                               new --job` too and say which of its mistakes
                               are gone, which are still there and which are
                               new. It ends with `Better`, `Not better` or
                               `Cannot tell yet` and the number of questions
                               that would settle it. FOLDER/compared.txt logs
                               each one. The more models you try on the same
                               test, the more each has to win by. -o then
                               has its answers as `last`
  --wrong P                    for labels: how many texts it can answer
                               alone if at most P of 100 of those answers
                               may be wrong, with 90% confidence on new
                               texts like the questions. The others go to a
                               person. -o then also says how `sure` it is
  --sort FILE                  with --wrong and -o: sort the new texts of
                               this table or .txt file, read as by
                               predict, and write it to -o with the
                               columns `answer`, `sure` and `goes to`,
                               which says `nobody` or `a person`
  --text COLUMN                the column of --sort with the texts, as for
                               predict
  --data FILE                  the file it was trained on, as for train
  --image-tokens N             the most tokens of a picture, as for train
  --seed N, --backend c|interp|metal|cuda|vulkan,
  --weights bf16|f16|f32|q8|q4|ternary, --portable-gemm, --gemm tiled|mps,
  --threads N                  as for sample
  An answer is right if it is the same but for capitals, the spaces
  around it and a period at its end. JSON objects are compared by their
  values. A program that learned running text has no right answers, so
  this prints its loss on the `val` text next to that of a table of
  letter pairs.
options for predict:
  TEXTS                        a table (CSV or Excel) whose first line names
                               its columns or a .txt file with a text on each
                               line
  --text COLUMN                the column with the texts (default: the only
                               one, or one with a name such as text,
                               question or review)
  -o FILE                      write the table to FILE instead of stdout,
                               and print how often each label came
  --load FILE, --data FILE, --tokenizer FILE,
  --backend c|interp|metal|cuda|vulkan,
  --weights bf16|f16|f32|q8|q4|ternary, --portable-gemm, --gemm tiled|mps,
  --threads N
                               as for score
  A text that is too long for the model gets an empty cell, and predict
  names its line and exits with 1.
  For a program that reads `columns` the prediction is the value that its
  loss compares with a column, such as the logits of `cross_entropy`. ROWS
  needs only the columns that the model reads. `predicted` has its rows in
  the same order. Dropout is off. --text, --data and --tokenizer do not go
  with it and --weights is for frozen params, as for train.
options for score --choices:
  --choices FILE               the questions: a JSON object on each line
                               with `question`, `choices`, a list of
                               strings, and `answer`, the index of the
                               right choice from 0. The model reads the
                               question, a space and the choice
  --limit N                    score only the first N questions
  --context N                  the tokens that a model directory reads
                               (default: what the longest question and
                               choice need, at most 2048)
  -o FILE                      write a JSON line for each question, with
                               its `line`, `answer`, `picked`,
                               `picked_norm` and the `logprobs` of its
                               choices
  --load FILE, --tokenizer FILE, --backend c|interp|metal|cuda|vulkan,
  --weights bf16|f16|f32|q8|q4|ternary, --portable-gemm, --gemm tiled|mps,
  --threads N                  as for chat
  acc counts the questions whose right choice has the highest sum.
  acc_norm divides each sum by the characters of the choice first.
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
  --context T                  the tokens of the conversation that the
                               model sees (default: 1024, or with --image
                               4 times --image-tokens. A program has its
                               own T)
  --temperature T              0 for greedy, higher for more variety
                               (default: 0.2)
  --seed N, --backend c|interp|metal|cuda|vulkan,
  --weights bf16|f16|f32|q8|q4|ternary, --portable-gemm, --gemm tiled|mps,
  --threads N                  as for sample
  In the chat, /reset starts the conversation over, /help shows the
  commands and /exit, or the end of stdin, ends it. A model that learned
  labels or fields reads each message by itself. With --image,
  /image FILE shows another picture with the next message. When the
  conversation no longer fits in T tokens, its oldest exchanges are left
  out.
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
  --memory SIZE                the memory to plan for, such as 6GB:
                               weights, KV cache, working memory, kept
                               conversations and the server itself. It
                               picks the context and the number of
                               requests that run at once to fit. With
                               --backend cuda it is the memory that the
                               model takes on the GPU, without CUDA's own
                               (default: there its free memory less a
                               tenth of it or 2 GiB, whichever is less,
                               otherwise 3/4 of this computer's memory,
                               with --backend metal at most the GPU's
                               largest buffer and with --backend vulkan
                               3/4 of the card's memory, or none)
  --budget SIZE                as --memory, for the model alone: the
                               weights, the KV cache and the models, as
                               frugl plan --sample plans them, without
                               the server. It picks the context but not
                               how many requests run at once
  --rows N                     answer up to N requests at once, each in
                               a row of the model with its own KV cache,
                               as many as fit in the memory above
                               (default: 1, or up to 8 with --memory, and
                               always 1 with --backend interp). A request
                               that comes when no other runs runs alone,
                               as with 1. On the CPU the next one joins it
  --disk SIZE                  the most that the files of long chats take on
                               the disk (default: 20GiB, and never the last
                               2 GiB that are free). A chat of 1000 tokens
                               or more then goes on after a restart and is
                               not read again. The files are in
                               ~/.cache/frugl/chats and hold what you
                               typed, and only your user can read them.
                               With --disk none none is written. For the CPU
                               with one request at a time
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
  --load FILE, --tokenizer FILE, --seed N,
  --backend c|interp|metal|cuda|vulkan,
  --weights bf16|f16|f32|q8|q4|ternary, --portable-gemm, --gemm tiled|mps,
  --threads N                  as for chat
  It serves GET /v1/models and POST /v1/chat/completions with messages,
  max_tokens, temperature, top_p, stop, seed and stream, and top_k and
  min_p, which OpenAI's API does not have, and tools and tool calls with
  the chat templates of Qwen3, Qwen 3.5, Qwen 3.6, Qwen 3.8, Qwen 4,
  Nemotron 3 and Granite 4.2. Claude Code and apps with Anthropic's SDK
  use POST /v1/messages. A request that continues the conversation of the
  one before is read only from where the two differ.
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
  --rows N                     run each layer on N rows of the batch at a
                               time, all of them before the next layer. A
                               step then takes little more memory than one
                               of N rows and reads each weight as often. For
                               Llama, the dense Qwen3 and the text models of
                               Qwen 3.5, Qwen 4 and Mistral 5
  --context T                  tokens in a row, the program's T
                               (default: 128)
  --lora RANK                  add LoRA of rank RANK and train only its
                               params, with the model's own frozen. 16 is
                               a good start
  --lora-targets LIST          the linear layers LoRA adapts: q, k, v, o,
                               gate, up and down separated by commas, or
                               all of them. Qwen 3.5 and Qwen 4 have z too,
                               which Unsloth adapts and all leaves out
                               (default: all, since LoRA on the MLP
                               as well as attention comes closer to a
                               full fine-tune. In a mixture of experts
                               the default is q,k,v,o. gate, up and down
                               add a LoRA for each expert)
  --lora-alpha A               each update is scaled by A / RANK
                               (default: twice the rank)
  --weights bf16|f16|f32|q8|q4|ternary
                               how the program stores the model's frozen
                               weights (default: bf16, and f16 when it
                               trains with --backend cuda). q8 and q4
                               quantize them, as QLoRA does, so that a
                               larger model fits. The program then says
                               `store q4 for frozen;`. Without --lora,
                               bf16 trains every weight of the model in
                               bf16 and says `store bf16 for params;`
  --chat                       fine-tune on conversations: read
                               train.jsonl and val.jsonl, one
                               conversation a line, and learn only from
                               the replies
  --images                     with --chat, read pictures too: the content
                               of a user message is then a list of parts,
                               {\"type\": \"text\", \"text\": \"...\"} and
                               {\"type\": \"image_url\", \"image_url\":
                               {\"url\": \"page.png\"}}, the path of a PNG or
                               JPEG file from the folder of train.jsonl
  --grpo                       train with GRPO: draw a group of B replies
                               to each prompt of train.jsonl, score them
                               with reward.py and push up the replies
                               that scored above their group
  --job labels                 sort texts: each row has a text and one
                               label from a list
  --job fields                 pull fields out of texts or pictures: one
                               column is the text or the name of a text,
                               PNG or JPEG file next to the table and the
                               others are its fields. The model answers
                               with a JSON object
  --job answers                answer questions: each row has a question
                               and its answer, is a conversation or is a
                               call log
  --job tiny                   a tiny model from nothing, with no download.
                               It learns the answers of DATA by heart and
                               knows nothing else. A .txt file has a
                               question and its answer on each line with
                               \" > \" between them, or is a text that the
                               model learns to continue
  With --job:
  -o FOLDER                    the new folder to write (default: the name
                               of DATA without its ending)
  --text COLUMN                the column with the text or the question
  --label COLUMN               the column with the label or the answer. For
                               --job fields a field, once for each. The
                               other columns are then left out
  --model MODEL                the open model that learns the job: a Hugging
                               Face id, a directory or ollama:NAME for one
                               that Ollama has, which gets it back as FOLDER
                               after `frugl train FOLDER` (default:
                               HuggingFaceTB/SmolLM2-135M-Instruct, for
                               pictures inclusionAI/
                               Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1)
  --context T                  tokens in a row, or characters with --job
                               tiny (default: as many as the rows need)
  --steps N                    training steps (default: from the number of
                               rows)
  --weights bf16|f16|f32|q8|q4 how the program stores the open model's
                               weights, as above
  --budget SIZE                the memory that the job has to fit in, such
                               as 6GiB. The program keeps it
  --skip-bad                   leave out rows with a problem and say how
                               many, in place of an error
  --last FOLDER                the folder of the last version, if DATA is its
                               file with new or corrected rows: rows that
                               were kept back stay back and those that it
                               learned are learned again, so that `frugl
                               score --last` can compare the two. One in ten
                               new rows is kept back
options for fit:
  --budget SIZE                the memory to fit in (default: 3/4 of this
                               computer's memory, as frugl serve takes.
                               Without MODEL about nine tenths of what is
                               free, on a Mac 3/4 of its memory, which
                               SIZE can only lower)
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
  --weights bf16|f16|f32|q8|q4|ternary
                               how generating text stores the weights,
                               and LoRA its frozen ones (default: bf16)
options for export:
  --load FILE                  the params to write (required), read as
                               by sample
  -o FILE                      the safetensors file to write (required
                               without --torch).
                               When it holds only the model's tensors
                               under the names of `model ... from FILE`,
                               the config and tokenizer files next to
                               that FILE are copied next to it, so
                               frugl chat, transformers and Ollama read
                               its directory
  --torch DIR                  write DIR/model.py and DIR/model.safetensors
                               for PyTorch instead of -o FILE. The head of
                               model.py says how to load them
  --gguf                       write -o FILE as a GGUF file instead, with
                               the config, tokenizer and chat template
                               next to the FILE of `model ... from FILE`,
                               for llama.cpp and Ollama. The
                               model must be a Llama, a Qwen2.5, a Qwen3,
                               a Qwen3 MoE, a Qwen 3.5 or a Gemma 3 and the
                               file must hold only its tensors, as with
                               --merge-lora. Matrices are written in f16, or
                               as --weights says. For a program with LoRA and
                               without --merge-lora the file has only the
                               LoRA, in f16, for --lora of llama.cpp and any
                               model that `frugl new MODEL.gguf` takes
  --base MODEL.gguf            the file of the model that this LoRA will run
                               on. A program that `frugl new` wrote for a
                               GGUF file or for ollama:NAME knows it
  --ollama                     as --gguf --weights q4. Also write the
                               Modelfile next to the GGUF file, give the
                               model to Ollama if that runs and has none of
                               that name, or else print the command that
                               does, and ask the file up to 200 questions
                               of the program's val file, to print how many
                               it has right next to the trained model. With
                               -o pirate.gguf the others are
                               pirate.Modelfile and the model pirate
  --modelfile FILE             with --gguf, also write the Modelfile for
                               ollama create. It has the chat format that
                               frugl chat uses, the tokens that end a
                               reply and the same temperature. With
                               --ollama, where to write it
  --system TEXT                the system message that the chat template and
                               the Modelfile write for a conversation
                               without one (default: the system.txt that
                               frugl new wrote)
  --check [PROMPTS.jsonl]      with --gguf, ask the file in llama.cpp, whose
                               llama-server must be on the PATH, and compare
                               its greedy replies with frugl's. If they
                               differ, say at which token and the likely
                               cause. The prompts are those of a file, as
                               frugl sample --prompts reads it, or frugl's
                               own
  --state NAME                 write the params of the copy `state NAME = model`
                               of the program in place of the trained ones
  --hf-gpt2                    name and lay out the params as Hugging
                               Face's GPT-2 does, for a program whose
                               params are GPT-2's in llm.c's order
  --merge-lora                 add each LoRA update to the weight it
                               adapts and leave out the LoRA params, so
                               the file loads as the model without LoRA.
                               An update is x @ w.T + (x @ a.T) @ b.T * s
                               in the program, and w becomes
                               w + s * b @ a
  --weights bf16|f16|f32|q8|q4 how the file stores the matrices. A GGUF
                               file takes bf16, f16, q8 or q4, which has 5
                               and 4 bits per value. q8 and q4 are rounded
                               so that what LoRA learned stays (default:
                               f16, with --ollama q4). A safetensors file of
                               --merge-lora takes f32 or bf16, which has
                               half the size (default: f32)
  --data FILE                  as for train
";

/// What plain `frugl` and `frugl --help` print. All the options are 64 KB, which
/// a coding agent would read whole.
pub const SHORT_USAGE: &str = "\
Train your own AI model on your computer. Your data stays here.
Run `frugl app` to teach a small model from your spreadsheet.
usage: frugl COMMAND FILE [options]
commands:
  skill    print how a coding agent makes a model: agents read this first
  app      train a small model on your own examples in the browser
  check    check a .frugl program or a .fgir graph
  train    train a program, `frugl status` says how a run is doing
  sample   generate text with a trained checkpoint
  score    count the right answers of a model, or score multiple choices
  predict  give each text or row of a file its label or its answer
  chat     talk to an instruct model or a fine-tuned checkpoint
  serve    answer OpenAI's and Anthropic's clients with a model
  plan     plan the memory of a training step or of sampling
  new      write a program and its data from your file, or for a model
  fit      say which models this computer can teach, or whether one fits
  audit, build, lower, print, grad, run, export, encode, download
Run `frugl help COMMAND` for the options of one command
";

/// The commands, for the hint after an unknown one.
pub const COMMANDS: [&str; 27] = [
    "help", "version", "skill", "app", "parts", "check", "fmt", "lsp", "lower", "print", "grad",
    "run", "plan", "build", "train", "audit", "status", "sample", "score", "predict", "chat",
    "serve", "export", "encode", "new", "fit", "download",
];

/// The lines of [`USAGE`] about `cmd`: its own lines and its options,
/// such as those of `options for score:` and `options for score --choices:`.
fn usage_lines(cmd: &str) -> Vec<&'static str> {
    let options = format!("options for {cmd}:");
    let more = format!("options for {cmd} ");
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
                inside = own(line) || *line == options || line.starts_with(&more);
            }
            inside
        })
        .collect()
}

/// The usage of `cmd` alone, for `frugl help CMD` and `frugl CMD --help`.
pub fn command_usage(cmd: &str) -> String {
    let mut s = String::from("usage:\n");
    for line in usage_lines(cmd) {
        s.push_str(line);
        s.push('\n');
    }
    s
}

/// The error for option `a`, which `cmd` does not take, with the closest
/// option that the usage of `cmd` names.
pub fn unknown_option(cmd: &str, a: &str) -> String {
    // What other trainers take as options is in the program.
    let line = match a.trim_start_matches('-').replace('_', "-").as_str() {
        "lr" | "learning-rate" => "the learning rate, as in `optimizer AdamW(lr = 1e-3);`",
        "epochs" | "num-epochs" | "num-train-epochs" => "the number of steps, as in `steps 1000;`",
        "batch" | "batch-size" => "the rows of a batch, as in `const B = 4;`",
        "context" | "max-length" | "max-seq-length" => {
            "the tokens of a row, as in `const T = 512;`"
        }
        _ => "",
    };
    if cmd == "train" && !line.is_empty() {
        return format!("train takes no `{a}`. The program sets {line}");
    }
    let name = |o: &str| o.trim_start_matches('-').to_string();
    // `frugl train --sample 300` and other tools name the length of a text so.
    let a_name = match name(a).as_str() {
        "sample" | "max-tokens" | "max-new-tokens" | "length" if cmd != "train" => "tokens".into(),
        n => n.to_string(),
    };
    let near = usage_lines(cmd)
        .into_iter()
        .flat_map(str::split_whitespace)
        .map(|w| w.trim_matches(|c| matches!(c, '[' | ']' | '(' | ')' | ',' | '.')))
        .filter(|w| w.len() > 1 && w.starts_with('-'))
        .min_by_key(|o| edit_distance(&a_name, &name(o)))
        .filter(|o| edit_distance(&a_name, &name(o)) <= (a_name.len() / 2).min(2));
    let end = format!("Run `frugl help {cmd}` for its options");
    match near {
        Some(o) => format!("unknown option `{a}`\ndid you mean `{o}`? {end}"),
        // The guides show the newest code and a reader may have an older frugl.
        None => format!(
            "unknown option `{a}`\n{end}\nThis is frugl {}. Does a guide show the option? Then get the newest: https://ambujone.github.io/frugl/install.html#the-newest-code",
            env!("CARGO_PKG_VERSION")
        ),
    }
}
