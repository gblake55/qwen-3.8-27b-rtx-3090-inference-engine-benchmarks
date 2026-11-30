# Qwen 3.8-27B running on an RTX 3090: Inference Engine Benchmarks. What is the best?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/hero-dark.svg">
  <img alt="Headline results: 2.2x faster single chat, 978 tok/s at 64 parallel requests, 2.1x faster prompt reading" src="charts/hero-light.svg">
</picture>

Most people who run Qwen3.8-27B at home install Ollama, load the model, and accept whatever speed comes out.
This report measures how much is left on the table. Six inference engines, nine configurations, one used
RTX 3090 at its stock 350 W power limit, and the same test script pointed at every one of them.

**Short answer: a lot.** The same card that gives 63 tokens per second in Ollama gives 140 in a tuned engine,
and close to 1,000 tokens per second in total when 64 requests run together.

> All numbers below were measured on one machine in one evening (2026-11-29). They are speed and context
> measurements only. Answer quality was **not** compared. Read [Limits of this test](#limits-of-this-test)
> before you quote anything.

---

## Contents

- [The verdict](#the-verdict)
- [Test bench](#test-bench)
- [The contenders](#the-contenders)
- [How the tests work](#how-the-tests-work)
- [Results](#results)
  - [1. One chat at a time](#1-one-chat-at-a-time)
  - [2. Many requests at once](#2-many-requests-at-once)
  - [3. Reading a long prompt](#3-reading-a-long-prompt)
  - [4. Writing deep inside a long context](#4-writing-deep-inside-a-long-context)
  - [5. Context window, VRAM and start-up time](#5-context-window-vram-and-start-up-time)
- [Full results table](#full-results-table)
- [Cross-check against published numbers](#cross-check-against-published-numbers)
- [Which one should you run?](#which-one-should-you-run)
- [What about gpu-unlock?](#what-about-gpu-unlock)
- [Things that bit me](#things-that-bit-me)
- [Limits of this test](#limits-of-this-test)
- [Not tested yet](#not-tested-yet)
- [Reproduce it](#reproduce-it)
- [Credits](#credits)

---

## The verdict

| If you care most about... | Run this | Measured |
|---|---|---|
| Fastest single chat | **HyperQwen**, default DFlash2 profile | 140 tok/s (Ollama: 63) |
| Agents, sub-agents, a few users | **HyperQwen**, MTP + 8-bit KV profile | 317 tok/s for 4 chats, 418 for 8, 150k context each |
| Batch jobs (classify, extract, index) | **HyperQwen**, batch profile | 799 tok/s at 32 requests, 978 at 64 |
| Long prompts and big documents | **NInfer** | 2,616 tok/s prompt reading, 8.1 s to first token on 21k tokens |
| One user, fast start, simple setup | **megakernel** | 110 tok/s, 1,704 tok/s prompt reading, ready in 12 s |
| Smallest footprint | **Ternary Bonsai 2.5** | 116 tok/s from a 6.2 GB file (a 1.76-bit build, so check quality) |
| Zero effort | **Ollama** | 63 tok/s, and it already works |

**Overall pick: [HyperQwen](https://github.com/syv-ai/HyperQwen).** It is the only engine that is at or near
the top for single-chat speed *and* scales when requests arrive together. Its weak spots are prompt reading
(no faster than Ollama) and a 7 to 8 minute start-up.

---

## Test bench

| Part | Detail |
|---|---|
| GPU | NVIDIA GeForce RTX 3090, 24 GB, stock 350 W power limit, no display attached |
| CPU | Intel Core i7-9800X, 8 cores / 16 threads |
| RAM | 62 GB |
| Storage | NVMe SSD |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8 |
| NVIDIA driver | 580.178.04 (reports CUDA 13.0) |
| Containers | Docker 29.9 with the NVIDIA Container Toolkit |
| Model | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), 27.8B parameters, 262,144-token native context |

Every engine ran in its own container, bound to localhost, one at a time, with nothing else using the GPU.
Nothing was installed on the host and the card was **not** modified (see [gpu-unlock](#what-about-gpu-unlock)).

---

## The contenders

| Engine | What it is | Version tested | Model file it ran |
|---|---|---|---|
| [Ollama](https://github.com/ollama/ollama) | The default choice. llama.cpp underneath | 0.40.10 | `qwen3.8:27b` (Q4_K_M GGUF, 17.7 GB) |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | The engine under Ollama, run directly | `server-cuda` image of 2026-11-29 | [unsloth UD-Q4_K_XL GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF), 17.7 GB |
| [HyperQwen](https://github.com/syv-ai/HyperQwen) | vLLM 0.33 with a long list of patches aimed at this one model on one 24 GB card | commit `3d6c954` | [AutoRound W4A16](https://huggingface.co/dbirks/Qwen3.8-27B-W4A16-AutoRound), re-quantised by its own prepare step |
| [megakernel](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel) | A CUDA engine written for exactly this model. Loads GGUF | commit `ee718b3` | Same unsloth UD-Q4_K_XL GGUF as llama.cpp |
| [NInfer](https://github.com/Don-Chad/ninfer-3090) | A native C++/CUDA runtime with kernels specialised for the 3090 | commit `115dee6` | [`.ninfer` container](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NInfer-3090), 19.0 GB |
| [Ternary Bonsai 2.5](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF) | Not an engine: a 1.76-bit re-quantisation of the model, run on [PrismML's llama.cpp fork](https://github.com/PrismML-Eng/llama.cpp) | fork release `prism-b12220-41c86f7` | `PTQ1_0-mtp` GGUF, 6.2 GB |

Three of these were tested in more than one mode, which gives nine setups:

| Setup | Drafting | KV cache | Context as run |
|---|---|---|---|
| Ollama | MTP, 4 drafts | 16-bit | 32,768 |
| llama.cpp, 4 slots | MTP, 4 drafts | 8-bit | 4 x 32,768 |
| HyperQwen, DFlash2 (repo default) | DFlash2 drafter, 7 tokens | repo default | 65,536 |
| HyperQwen, MTP + 8-bit KV | MTP | 8-bit | 150,000 per request (197,524 pool) |
| HyperQwen, batch | none | repo default | 150,000 per request (215,482 pool) |
| megakernel | MTP, 7 drafts | 8-bit | 64,000 |
| megakernel, 4 slots | MTP, 7 drafts | 8-bit | 4 x 33,920 |
| NInfer, tuned profile | DFlash2, 7 tokens | 4-bit (rk4v4) | 239,616 |
| Ternary Bonsai 2.5, 4 slots | MTP, 3 drafts | 16-bit | 4 x 32,768 |

*Drafting* (speculative decoding) is the main reason the tuned engines are fast. A small draft head proposes
the next few tokens, the full model verifies them in one pass, and every accepted draft is a token you did
not wait for. Qwen3.8-27B ships its own draft head (MTP, multi-token prediction); DFlash2 is a separate,
stronger drafter.

---

## How the tests work

One script, [`bench/bench.py`](bench/bench.py), talks to any OpenAI-compatible endpoint. It uses only the
Python standard library, streams every response, and reads token counts from the server's own `usage` block.

| Test | What it sends | What it reports |
|---|---|---|
| **short** | 4 different short prompts, one after another, 400-token answers | Mean output tok/s (first token to last) and time to first token |
| **parallel N** | N requests fired at the same instant (N = 4, 8, 32, and 64 for batch mode), 300-token answers | Total tokens across all requests divided by wall time |
| **long** | One cold prompt of about 21,000 tokens of non-repeating records | Prompt-reading speed, time to first token, and output speed afterwards |
| **hidden code** | A short code is placed in the first line of the long prompt; the model must repeat it at the end | Pass or fail. A context window only counts if the model can still see its start |

Settings held the same for every engine: temperature 0.7, streaming on, the same prompts, the same token
limits. Settings left at each engine's default: thinking mode, top-p / top-k, and drafting depth.

---

## Results

### 1. One chat at a time

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/single-chat-dark.svg">
  <img alt="Bar chart of single-chat output speed. HyperQwen DFlash2 139.6, Ternary Bonsai 115.6, HyperQwen MTP 110.8, megakernel 110, NInfer 100.3, llama.cpp 67.7, Ollama 62.8, stock vLLM from the video 61, HyperQwen batch 46.5 tokens per second" src="charts/single-chat-light.svg">
</picture>

- **HyperQwen's DFlash2 profile is the fastest single stream at 140 tok/s**, 2.2x Ollama. Its range across
  the four prompts was wide (112 to 171), because a drafter helps more on predictable text.
- **Four very different engines land in the same 100 to 116 band**: megakernel, NInfer, HyperQwen with MTP,
  and Ternary Bonsai. That looks like the natural ceiling for MTP-style drafting on this card.
- **llama.cpp run directly is no faster than Ollama** for one chat (68 vs 63). Ollama is not the bottleneck;
  the engine underneath is.
- **HyperQwen's batch profile is the slowest single stream (47 tok/s).** It turns drafting off on purpose.
  Do not use it for chat.

### 2. Many requests at once

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/concurrency-dark.svg">
  <img alt="Line chart of total throughput against concurrent requests. HyperQwen batch climbs from 47 at one request to 978 tokens per second at 64. HyperQwen MTP reaches 412 to 418. megakernel 4 slots about 200 to 233. llama.cpp about 121. Ollama stays near 50 to 60." src="charts/concurrency-light.svg">
</picture>

This is where the engines separate most.

| Setup | 1 | 4 at once | 8 at once | 32 at once | 64 at once |
|---|---:|---:|---:|---:|---:|
| HyperQwen, batch | 47 | 141 | 274 | **799** | **978** |
| HyperQwen, MTP + 8-bit KV | 111 | **317** | **418** | 412 | not run |
| HyperQwen, DFlash2 | 140 | 254 | 241 | 263 | not run |
| megakernel, 4 slots | not run | 233 | 229 | 200 | not run |
| Ternary Bonsai 2.5, 4 slots | 116 | 151 | 131 | 132 | not run |
| llama.cpp, 4 slots | 68 | 121 | 122 | 122 | not run |
| megakernel, default | 110 | 100 | 105 | 81 | not run |
| NInfer, tuned profile | 100 | 76 | 71 | 72 (15 of 32 rejected) | not run |
| Ollama | 63 | 49 | 59 | 53 | not run |

*Total tokens per second across all requests.*

- **HyperQwen's batch profile scales almost linearly to 32 requests** and reached 978 tok/s at 64. That is
  about 18x Ollama's best figure under parallel load (59 tok/s), on the same card.
- **HyperQwen with MTP is the sweet spot for agents**: 317 tok/s for four chats and 418 for eight, while
  keeping 111 tok/s for a single chat and a 150k context per request.
- **Engines that serve one request at a time just queue.** Ollama, megakernel's default mode and NInfer's
  tuned profile all stay near their single-stream speed or below it. NInfer's queue filled and it returned
  HTTP 429 for 15 of 32 simultaneous requests. Both megakernel and NInfer have multi-lane modes; only
  megakernel's was tested here.
- **Slots cost context.** megakernel's 4-slot mode gives each chat about 34k tokens and drops image input.
  llama.cpp and the Bonsai run split their context the same way.

### 3. Reading a long prompt

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/prompt-reading-dark.svg">
  <img alt="Bar chart of prompt-processing speed on a 21,136-token prompt. NInfer 2,616, megakernel 1,704, stock vLLM from the video 1,300, llama.cpp 1,242, Ollama 1,232, HyperQwen DFlash2 1,215, Ternary Bonsai 1,185, HyperQwen MTP 1,153 tokens per second" src="charts/prompt-reading-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/first-token-dark.svg">
  <img alt="Bar chart of seconds to first token on a 21,136-token prompt. NInfer 8.1, megakernel 12.4, llama.cpp 17.0, Ollama 17.1, HyperQwen DFlash2 17.4, Ternary Bonsai 17.8, HyperQwen MTP 18.3 seconds" src="charts/first-token-light.svg">
</picture>

- **NInfer reads prompts more than twice as fast as everything except megakernel**: 2,616 tok/s, so a
  21k-token prompt starts answering in 8 seconds instead of 17.
- **megakernel is second at 1,704 tok/s.** Both are custom CUDA engines that do their main math in low-bit
  integers.
- **Everything built on vLLM or llama.cpp sits at 1,150 to 1,250 tok/s.** HyperQwen doubles output speed over
  stock vLLM but does not move this number at all.
- This is the number that matters if you paste in big documents. At 1,200 tok/s a full 200k-token window is
  a wait of almost three minutes before the first word appears; at 2,600 tok/s it is under 80 seconds.

### 4. Writing deep inside a long context

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="charts/deep-context-dark.svg">
  <img alt="Bar chart of output speed with 21k tokens in context. Ternary Bonsai 140.3, NInfer 122.8, HyperQwen DFlash2 116.8, megakernel 100.1, HyperQwen MTP 89.5, Ollama 68.3, llama.cpp 50.9 tokens per second" src="charts/deep-context-light.svg">
</picture>

Output speed usually drops once the context fills up. Here is what each engine kept with 21k tokens loaded.

- **NInfer and Ternary Bonsai got faster, not slower**, than on short prompts (NInfer 100 to 123, Bonsai 116
  to 140). The long prompt is repetitive in structure, which is exactly the kind of text drafters predict well.
- **megakernel held 100 tok/s** against 110 on short prompts, a 9% drop.
- **HyperQwen lost more**: DFlash2 went from 140 to 117, MTP from 111 to 90.
- **Stock llama.cpp dropped to 51 tok/s**, below Ollama. With four slots and an 8-bit KV cache its
  per-request speed at depth was the lowest measured.
- Every setup passed the hidden-code check on this prompt.

### 5. Context window, VRAM and start-up time

| Setup | Context as run | GPU memory in use | Time until ready |
|---|---|---:|---:|
| Ollama | 32,768 | 20.1 GB | loads on first request |
| llama.cpp, 4 slots | 131,072 total, split 4 ways | 22.9 GB | about 28 s |
| megakernel | 64,000 | 19.4 GB | 12 s |
| HyperQwen, DFlash2 | 65,536 | 23.2 GB | about 400 s |
| HyperQwen, MTP + 8-bit KV | 150,000 per request | 23.0 GB | about 490 s |
| HyperQwen, batch | 150,000 per request | 23.8 GB | about 410 s |
| NInfer, tuned profile | **239,616** | 23.0 GB | 12 s |
| Ternary Bonsai 2.5, 4 slots | 131,072 total, split 4 ways | **17.6 GB** | about 8 s |

- **NInfer started with a 239,616-token context out of the box**, the largest of any setup, using a 4-bit KV
  cache. It asked for the model's full 262,144 and scaled itself down to what fit.
- **megakernel was run at 64k here**, well below what it can do. Its documentation describes presets up to the
  full 262,144 tokens; those were not tested.
- **HyperQwen takes 7 to 8 minutes to start** in every profile I ran, because it compiles and warms up at
  boot. The custom engines are ready in about 12 seconds. If you restart often, that matters.
- **Bonsai's weights are 6.2 GB**, so nearly everything it used was context. On a 24 GB card that leaves room
  for a second model.

---

## Full results table

| Setup | 1 chat tok/s | TTFT short | 4 chats | 8 chats | 32 chats | Prompt read tok/s | TTFT 21k | Write at 21k tok/s | Hidden code |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| HyperQwen, DFlash2 | **139.6** | 0.22 s | 254 | 241 | 263 | 1,215 | 17.4 s | 116.8 | pass |
| Ternary Bonsai 2.5 * | 115.6 | 0.52 s | 151 | 131 | 132 | 1,185 | 17.8 s | **140.3** | pass |
| HyperQwen, MTP + 8-bit KV | 110.8 | 0.19 s | **317** | **418** | 412 | 1,153 | 18.3 s | 89.5 | pass |
| megakernel | 110.0 | **0.11 s** | 100 | 105 | 81 | 1,704 | 12.4 s | 100.1 | pass ** |
| megakernel, 4 slots | not run | not run | 233 | 229 | 200 | not run | not run | not run | not run |
| NInfer | 100.3 | 0.17 s | 76 | 71 | 72 *** | **2,616** | **8.1 s** | 122.8 | pass |
| llama.cpp, 4 slots | 67.7 | 0.31 s | 121 | 122 | 122 | 1,242 | 17.0 s | 50.9 | pass |
| Ollama | 62.8 | 0.43 s | 49 | 59 | 53 | 1,232 | 17.1 s | 68.3 | pass |
| HyperQwen, batch | 46.5 | 0.14 s | 141 | 274 | **799** | not run | not run | not run | not run |

\* 1.76-bit build of the model; every other row runs a 4-bit build.
\** The code was found in the model's thinking text. The first run hit the token cap before the visible answer, so the cap was raised for later engines.
\*** 15 of 32 requests were rejected with HTTP 429 (queue full).

Raw data: [`results/results.jsonl`](results/results.jsonl). The Ollama single-chat figure is the mean of two
runs (60.9 and 64.8). The first Ollama four-chat row in the raw file (29.9 tok/s) included a model reload
after Ollama's idle timer and is replaced by the re-run (49.2).

---

## Cross-check against published numbers

These tests were prompted by the weightsnwonders video *"How far can you push the rtx 3090 for Qwen 3.8 27B?"*,
which ran a similar ladder on the same card at the same 350 W limit. Where our tests overlap, the numbers agree.

| Measurement | Video | Here |
|---|---:|---:|
| HyperQwen, single chat (DFlash2 / MTP class) | about 139 tok/s | 139.6 tok/s |
| megakernel, single chat, short prompt | about 115 tok/s | 110.0 tok/s |
| megakernel, prompt reading | about 1,700 tok/s | 1,704 tok/s |
| megakernel, 4 slots, four chats | about 218 tok/s | 232.9 tok/s |
| HyperQwen, prompt reading | under 1,300 tok/s | 1,153 to 1,215 tok/s |
| HyperQwen, MTP + 8-bit KV, four chats | about 231 tok/s | 317 tok/s |

The one gap is the last row. The test loads differ (prompt and answer lengths), so I would not read much into it.

**Stock vLLM was not run here.** The video measured it on the same card and those figures are quoted in two
charts above, marked †: 47 tok/s output without drafting, 61 with MTP, about 1,300 tok/s prompt reading, about
133 tok/s for four chats, and a context window of 63k tokens (16-bit KV), 113k (8-bit KV) or 53k (with MTP).
That puts stock vLLM level with Ollama for a single chat.

---

## Which one should you run?

```mermaid
flowchart TD
    A["How do you use the model?"] --> B{"More than one request<br>at the same time?"}
    B -- "Yes, lots: batch jobs" --> C["HyperQwen, batch profile<br>799 tok/s at 32 requests"]
    B -- "Yes, a few: agents, sub-agents" --> D["HyperQwen, MTP + 8-bit KV<br>317 tok/s for 4 chats, 150k context"]
    B -- "No, one chat" --> E{"Do you paste in<br>long documents?"}
    E -- "Yes, often" --> F["NInfer<br>2,616 tok/s prompt reading, 240k context"]
    E -- "Sometimes" --> G{"Restart often or<br>want a simple setup?"}
    E -- "Rarely" --> H["HyperQwen, DFlash2 profile<br>140 tok/s"]
    G -- Yes --> I["megakernel<br>110 tok/s, ready in 12 s"]
    G -- No --> H
```

A few practical notes on each:

- **HyperQwen** ships as a Docker image with ready-made profiles. Expect a 9.5 GB image, a 20 GB model
  download with a one-time conversion, and a long start. It binds to localhost and uses an API key by default.
- **megakernel** is a young, single-author project. It is fast, loads plain GGUF files, and starts in seconds.
  It needs CUDA 13.2 to build; see [Things that bit me](#things-that-bit-me).
- **NInfer** has the best long-prompt behaviour and the biggest out-of-the-box context. Its default profile
  serves one request at a time and rejects overflow instead of queueing it forever.
- **Ternary Bonsai 2.5** is the one to try if you want the model in 6 GB. Its authors report 82.1 against
  84.3 for the full-precision model on their general benchmark set. Test it on your own work first.
- **Ollama** is still a perfectly good default. If you stay on it, the cheap wins are keeping the model loaded,
  fixing one context size so it does not reload, and turning on parallel slots.

---

## What about gpu-unlock?

[gpu-unlock](https://github.com/Zagitta/gpu-unlock) is a Linux kernel module that removes a half-speed cap
NVIDIA places on 16-bit tensor math on GeForce cards. **It was not installed for these tests.** It changes
how the machine boots, and this machine does other work.

What its own README and the video report, for context:

- **It does not speed up token generation.** Output speed is limited by memory bandwidth, which the unlock
  does not change. All the single-chat numbers above would stay the same.
- **It speeds up prompt reading on 16-bit engines.** The video measured HyperQwen going from about 1,270 to
  about 1,910 tok/s (+50%), and four simultaneous chats from about 231 to about 280 tok/s.
- **It does almost nothing for integer engines.** The video saw no change on megakernel. Its README lists 0 to
  15% for quantised GGUF in llama.cpp and Ollama.

So the unlock would close most of HyperQwen's one clear weakness in this report, at the cost of a boot-time
kernel module. That trade is yours to judge.

---

## Things that bit me

- **Thinking tokens eat your token budget.** Engines that think by default can spend an entire 1,500-token
  limit on reasoning and return no visible answer. The hidden-code check failed on megakernel for exactly this
  reason until the limit was raised and the thinking text was counted.
- **A CUDA 13.2 build runs fine on a driver that reports CUDA 13.0.** megakernel wants CUDA 13.2 and a newer
  glibc than Ubuntu 22.04 has. Building and running it inside an `nvidia/cuda:13.2.1-devel-ubuntu24.04`
  container worked without touching the host. The Dockerfile is in [`engines/megakernel`](engines/megakernel).
- **Compiling megakernel needs about 21 GB of free RAM** for one compiler step, for roughly 15 minutes. On a
  62 GB machine running other services this was enough to starve everything else.
- **Remove the CUDA `compat` libraries from runtime images on GeForce cards.** NInfer's Dockerfile does this
  and explains why: the forward-compatibility libraries only work on datacenter GPUs.
- **PrismML's llama.cpp fork did not build from source** in a clean container (a web UI asset step failed).
  Its prebuilt CUDA 12.8 release binaries worked first time. See [`engines/ternary-bonsai`](engines/ternary-bonsai).
- **Hugging Face throttles anonymous multi-file downloads hard.** Three large downloads in parallel stalled at
  a few hundred megabytes. A read-only token and one download at a time fixed it. Budget well over 100 GB of
  transfer for this whole exercise.
- **Ollama reloads the model more than you think.** A 5-minute idle timer plus clients asking for different
  context sizes meant four reloads in 45 minutes of normal use, and one benchmark row had to be thrown away
  because a reload landed inside it.
- **Only one of these fits in 24 GB at a time.** Every engine wants most of the card. Stop one before you start
  the next.

---

## Limits of this test

Please keep these in mind before drawing conclusions.

- **Speed only.** No answer-quality evaluation was done. Each engine loads its own quantised file (Q4_K_M,
  UD-Q4_K_XL, AutoRound W4A16 with further re-quantisation, a `.ninfer` container, a 1.76-bit GGUF), so the
  outputs are not identical.
- **One machine, one evening, one pass.** The single-chat figure is a mean of four prompts; every other figure
  is a single run. There are no error bars. Differences of a few percent mean nothing.
- **Thinking was left at each engine's default.** Token counts include thinking tokens. An engine that thinks
  more is not penalised on tok/s, but the visible answer arrives later.
- **Drafting is workload-dependent.** Speculative decoding is faster on predictable text and slower on novel
  text. These prompts are ordinary prose and structured records, not code.
- **Context sizes were not equal.** Each engine ran at its own default or documented profile, from 32k to 240k
  tokens. Larger windows cost memory and sometimes speed.
- **The long prompt is 21k tokens, not 200k.** Behaviour at truly full context was not measured.
- **Prompt-reading speed is derived** from time to first token, so it includes HTTP and scheduling overhead.
- **Not every mode was tested.** NInfer's multi-lane profile, megakernel's long-context presets and
  HyperQwen's 240k-context profile were left out.
- **Power draw was not logged.** All runs used the stock 350 W limit. Several of these projects publish their
  numbers at 250 W.

---

## Not tested yet

| Engine | Status |
|---|---|
| Stock vLLM (0.34) | Planned. Video figures quoted above in the meantime |
| [SGLang](https://github.com/sgl-project/sglang) (0.5.23) | Planned |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) via TabbyAPI | Planned, with the EXL3 4.0 bpw build |
| Text Generation Inference (TGI) | Skipped. The project is archived and its last release predates this model |
| gpu-unlock | Not installed on this machine |

---

## Reproduce it

Everything needed is in this repository.

```
bench/bench.py                  the benchmark script (Python standard library only)
results/results.jsonl           every raw result row
charts/make_charts.py           regenerates all charts from the results file
engines/megakernel/Dockerfile   megakernel built in a CUDA 13.2 container
engines/ternary-bonsai/Dockerfile   PrismML llama.cpp fork from its prebuilt release
docs/REPRODUCE.md               the exact commands used to start each engine
```

Run the benchmark against anything that speaks the OpenAI chat API:

```bash
python3 bench/bench.py <label> http://127.0.0.1:8080/v1 <model-name> [api-key]
```

Step-by-step commands for each engine are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

---

## Credits

- **weightsnwonders** on YouTube, whose video *"How far can you push the rtx 3090 for Qwen 3.8 27B? It's
  Unbelievable!"* started this and whose stock-vLLM and gpu-unlock figures are quoted here with thanks.
- The engine authors: the [syv-ai](https://github.com/syv-ai/HyperQwen) team (HyperQwen),
  [cutlerbenjamin1-cmd](https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel) (megakernel),
  [Don-Chad](https://github.com/Don-Chad/ninfer-3090) and contributors (NInfer),
  [PrismML](https://github.com/PrismML-Eng/Bonsai-demo) (Ternary Bonsai),
  and the [llama.cpp](https://github.com/ggml-org/llama.cpp) and [Ollama](https://github.com/ollama/ollama) projects.
- The Qwen team for the model, and [unsloth](https://huggingface.co/unsloth) for the GGUF builds.
- [club-3090](https://github.com/noonghunna/club-3090), a community collection of 3090 serving recipes that
  is well worth reading alongside this.

Corrections and reruns on other hardware are welcome. Open an issue.
