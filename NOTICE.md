# Third-party notices

frugl is under the [MIT license](https://github.com/ambujone/frugl/blob/main/LICENSE).
Some of its code and data come from other projects. Their notices are below.

## Unicode data

The tables in `crates/frugl-train/src/nfc.rs` are made from `UnicodeData.txt`
and `CompositionExclusions.txt` of Unicode 9.0. Those in
`crates/frugl-train/src/tokenizer.rs` and
`crates/frugl-train/src/tokenizer/pattern.rs` are made from `UnicodeData.txt` of
Unicode 16.0. All are part of the `frugl` binary and of `frugl.wasm`.

```text
UNICODE LICENSE V3

COPYRIGHT AND PERMISSION NOTICE

Copyright © 1991-2026 Unicode, Inc.

NOTICE TO USER: Carefully read the following legal agreement. BY
DOWNLOADING, INSTALLING, COPYING OR OTHERWISE USING DATA FILES, AND/OR
SOFTWARE, YOU UNEQUIVOCALLY ACCEPT, AND AGREE TO BE BOUND BY, ALL OF THE
TERMS AND CONDITIONS OF THIS AGREEMENT. IF YOU DO NOT AGREE, DO NOT
DOWNLOAD, INSTALL, COPY, DISTRIBUTE OR USE THE DATA FILES OR SOFTWARE.

Permission is hereby granted, free of charge, to any person obtaining a
copy of data files and any associated documentation (the "Data Files") or
software and any associated documentation (the "Software") to deal in the
Data Files or Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, and/or sell
copies of the Data Files or Software, and to permit persons to whom the
Data Files or Software are furnished to do so, provided that either (a)
this copyright and permission notice appear with all copies of the Data
Files or Software, or (b) this copyright and permission notice appear in
associated Documentation.

THE DATA FILES AND SOFTWARE ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY
KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT OF
THIRD PARTY RIGHTS.

IN NO EVENT SHALL THE COPYRIGHT HOLDER OR HOLDERS INCLUDED IN THIS NOTICE
BE LIABLE FOR ANY CLAIM, OR ANY SPECIAL INDIRECT OR CONSEQUENTIAL DAMAGES,
OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS OF USE, DATA OR PROFITS,
WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE OR OTHER TORTIOUS ACTION,
ARISING OUT OF OR IN CONNECTION WITH THE USE OR PERFORMANCE OF THE DATA
FILES OR SOFTWARE.

Except as contained in this notice, the name of a copyright holder shall
not be used in advertising or otherwise to promote the sale, use or other
dealings in these Data Files or Software without prior written
authorization of the copyright holder.
```

## libjpeg

This software is based in part on the work of the Independent JPEG Group.

The inverse cosine transform and the smooth upsampling in
`crates/frugl-image/src/jpeg.rs` follow `jidctint.c` and `jdsample.c` of
[libjpeg-turbo](https://github.com/libjpeg-turbo/libjpeg-turbo). They are
rewritten in Rust and changed: the transform computes in 64 bits and the
upsampling makes one row of the picture at a time.

libjpeg is copyright (C) 1991-2020, Thomas G. Lane, Guido Vollbeding. Its
license is in
[`README.ijg`](https://github.com/ambujone/frugl/blob/main/crates/frugl-image/README.ijg).

## llama.cpp

`crates/frugl-train/src/hf/gguf/iq.bin` holds the lists of values that the blocks
IQ1, IQ2 and IQ3 of a GGUF file pick from. `scripts/iq-grids.py` took them from
`ggml/src/ggml-quants.c` of [llama.cpp](https://github.com/ggml-org/llama.cpp) at
`e7cf044795a4`. It is under this license:

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## Pillow

`crates/frugl-image/src/resize.rs` computes the weights of its bicubic filter as
`Resample.c` of [Pillow](https://github.com/python-pillow/Pillow) does.

```text
The Python Imaging Library (PIL) is

    Copyright © 1997-2011 by Secret Labs AB
    Copyright © 1995-2011 by Fredrik Lundh and contributors

Pillow is the friendly PIL fork. It is

    Copyright © 2010 by Jeffrey 'Alex' Clark and contributors

Like PIL, Pillow is licensed under the open source MIT-CMU License:

By obtaining, using, and/or copying this software and/or its associated
documentation, you agree that you have read, understood, and will comply
with the following terms and conditions:

Permission to use, copy, modify and distribute this software and its
documentation for any purpose and without fee is hereby granted,
provided that the above copyright notice appears in all copies, and that
both that copyright notice and this permission notice appear in supporting
documentation, and that the name of Secret Labs AB or the author not be
used in advertising or publicity pertaining to distribution of the software
without specific, written prior permission.

SECRET LABS AB AND THE AUTHOR DISCLAIMS ALL WARRANTIES WITH REGARD TO THIS
SOFTWARE, INCLUDING ALL IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS.
IN NO EVENT SHALL SECRET LABS AB OR THE AUTHOR BE LIABLE FOR ANY SPECIAL,
INDIRECT OR CONSEQUENTIAL DAMAGES OR ANY DAMAGES WHATSOEVER RESULTING FROM
LOSS OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE OR
PERFORMANCE OF THIS SOFTWARE.
```

## Example requests

`examples/requests/requests.jsonl` has 254 requests from
[MASSIVE 1.0](https://github.com/alexa/massive) by Amazon with the text of
[SLURP](https://github.com/pswietojanski/slurp), under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). They are changed: at
most 40 of a kind are kept, their details are left out and the nine kinds have
shorter names. They are part of the `frugl` binary, because `frugl app` offers them as
an example.

`examples/requests/new-requests.csv` has 300 more requests from the development part of
MASSIVE 1.1, under the same license. Each has one of the nine kinds in place of its
action. They are not part of the `frugl` binary.

## Texts with private data

`examples/redact/test.csv` has 250 texts from the test part of
[Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) by NVIDIA, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The people in them are made up.
We chose texts with 80 to 400 characters at random and changed the marks: only some kinds
count as private and a first and a last name next to each other are one item.
`examples/redact/answers.json` has answers about these texts with parts of them. They are
not part of the `frugl` binary.

## Data of the job pages

`docs/jobs` in the repository has test cases from five datasets. Apart from the
example requests above they are not part of the `frugl` binary. Two are under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and each page names
its source: [CORD](https://github.com/clovaai/cord) in the `receipt` files and
[MASSIVE](https://github.com/alexa/massive) with the text of
[SLURP](https://github.com/pswietojanski/slurp) in `assistant.json`. The
licenses of the other three follow.

### FinQA

In `docs/jobs/report.json`, with long pages shortened.

```text
MIT License

Copyright (c) 2021 Zhiyu Chen

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### ABCD

In `docs/jobs/support.json`, shortened and with contact details replaced.

```text
MIT License

Copyright (c) 2021 ASAPP Research

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### WikiSQL

In `docs/jobs/sql.json`.

```text
BSD 3-Clause License

Copyright (c) 2017, Salesforce Research
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

* Redistributions of source code must retain the above copyright notice, this
  list of conditions and the following disclaimer.

* Redistributions in binary form must reproduce the above copyright notice,
  this list of conditions and the following disclaimer in the documentation
  and/or other materials provided with the distribution.

* Neither the name of the copyright holder nor the names of its
  contributors may be used to endorse or promote products derived from
  this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Customer reviews

`docs/own-your-ai/reviews.csv` and `docs/own-your-ai/new-reviews.csv` hold 560 sentences
of the [Sentiment Labelled Sentences](https://doi.org/10.24432/C57604) data set, which
Dimitrios Kotzias and others made for "From Group to Individual Labels using Deep
Features" (KDD 2015). It is under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We chose the sentences at
random, joined the three files and wrote the scores 1 and 0 as `happy` and `unhappy`.

## Chat templates

`crates/frugl-train/tests/chat_templates` holds the chat templates of 19 models
on Hugging Face for a test. They are unchanged, copied from `chat_template.jinja`
or from the field `chat_template` of `tokenizer_config.json`. They are under the
Apache License 2.0, whose text is in `LICENSE` in that folder. The licenses of
Qwen's models name Copyright 2024 Alibaba Cloud and Copyright 2026 Alibaba Cloud.

- Agnes-AI/Agnes-3.1-Flash at `1dee682a8f3f`
- google/gemma-4-12B-it at `43c9d014b231`
- google/gemma-4-E2B-it at `4adf15748de9`
- ibm-granite/granite-3.3-2b-instruct at `707f574c6205`
- ibm-granite/granite-4.2-3b at `4e9c275e232f`
- mistralai/Mistral-7B-Instruct-v0.3 at `c170c708c41d`
- meta-models/Muse-Glimmer-1.5-30B at `4bc2b4050e6e`
- Nanbeige/Nanbeige4.3-3B at `1839e48bbb22`
- allenai/OLMo-2-0425-1B-Instruct at `48d788eca847`
- openbmb/MiniCPM5-1B, from `models/templates/openbmb-MiniCPM5-1B.jinja` of llama.cpp
- Qwen/Qwen2.5-0.5B-Instruct at `7ae557604adf`
- Qwen/Qwen3-0.6B at `c1899de289a0`
- Qwen/Qwen3-VL-2B-Instruct at `89644892e4d8`
- Qwen/Qwen3.5-0.8B at `2fc06364715b`
- Qwen/Qwen3.6-27B at `1cda14dd71a3`
- Qwen/Qwen3.8-27B at `37561816e66b`
- Qwen/Qwen4-35B-A3B at `c93e56b88723`
- HuggingFaceTB/SmolLM2-135M-Instruct at `12fd25f77366`
- HuggingFaceTB/SmolLM3-3B at `fcdab600285a`
- Zyphra/ZAYA1.5-8B-Diffusion at `78515d407392`
