# Reproducing the benchmarks

These are the commands used to start each engine for the report. Every engine ran in a Docker container
with the port published on `127.0.0.1` only. Run one engine at a time: each needs most of a 24 GB card.

Requirements on the host:

- An RTX 3090 (or another 24 GB NVIDIA card) with a driver that reports CUDA 13.0 or newer
- Docker with the NVIDIA Container Toolkit (`docker run --rm --gpus all ubuntu nvidia-smi` should work)
- About 150 GB of free disk and a fast, unmetered connection
- Python 3 for the benchmark script (no packages needed)

The examples keep models in `~/models` and source checkouts in `~/src`. Change the paths to suit.

## The benchmark

```bash
python3 bench/bench.py <label> <base-url> <model-name> [api-key]
```

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `ONLY` | `short,parallel,long` | Which tests to run |
| `PAR` | `4,8,32` | Concurrency levels for the parallel test |
| `LONG_LINES` | `750` | Number of records in the long prompt (750 is about 21k tokens) |

Results are appended to `bench/results.jsonl`. Copy that file to `results/results.jsonl` and run
`python3 charts/make_charts.py` to redraw the charts.

Note that some engines cache prompts. The long test is only a cold measurement the first time it is sent
to a freshly started server.

## Ollama (baseline)

Ollama 0.40.10 in the official `ollama/ollama` image, all settings at their defaults (5 minute keep-alive,
one request at a time, 32,768-token default context on a 24 GB card).

```bash
ollama pull qwen3.8:27b
python3 bench/bench.py ollama http://localhost:11434/v1 qwen3.8:27b
```

## llama.cpp (stock)

```bash
docker run -d --name lcpp --gpus all -p 127.0.0.1:8080:8080 -v ~/models:/models:ro \
  ghcr.io/ggml-org/llama.cpp:server-cuda \
  -m /models/Qwen3.8-27B-UD-Q4_K_XL.gguf --host 0.0.0.0 --port 8080 \
  -ngl 999 -fa on -c 131072 -np 4 --cache-type-k q8_0 --cache-type-v q8_0 --jinja \
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-type draft-mtp --spec-draft-n-max 4

python3 bench/bench.py llama.cpp-stock http://127.0.0.1:8080/v1 qwen
```

The model file is `Qwen3.8-27B-UD-Q4_K_XL.gguf` from `unsloth/Qwen3.8-27B-GGUF`.

## megakernel

Built from source in a CUDA 13.2 container (the build wants CUDA 13.2 and about 21 GB of free RAM).

```bash
git clone https://github.com/cutlerbenjamin1-cmd/qwen38-megakernel ~/src/qwen38-megakernel
docker build -f engines/megakernel/Dockerfile -t megakernel:local ~/src

# default mode: one request at a time, 64k context
docker run -d --name mk --gpus all -p 127.0.0.1:8080:8080 -v ~/models:/models:ro \
  -e MK_MODEL=/models/Qwen3.8-27B-UD-Q4_K_XL.gguf -e MK_MMPROJ= \
  megakernel:local 8080 64000
python3 bench/bench.py megakernel http://127.0.0.1:8080/v1 Qwen3.8-27B-UD-Q4_K_XL.gguf

# four parallel slots
docker rm -f mk
docker run -d --name mk --gpus all -p 127.0.0.1:8080:8080 -v ~/models:/models:ro \
  -e MK_MODEL=/models/Qwen3.8-27B-UD-Q4_K_XL.gguf -e MK_MMPROJ= -e MK_AGENTS=4 \
  megakernel:local 8080 0
ONLY=parallel python3 bench/bench.py megakernel-4slots http://127.0.0.1:8080/v1 Qwen3.8-27B-UD-Q4_K_XL.gguf
```

`MK_MMPROJ=` (empty) turns image input off. The container listens on `0.0.0.0` inside, but the port is only
published on the host's loopback address.

## HyperQwen

```bash
git clone https://github.com/syv-ai/HyperQwen ~/src/HyperQwen && cd ~/src/HyperQwen
cp .env.example .env
echo "VLLM_API_KEY=$(openssl rand -hex 24)" >> .env
docker compose up prepare          # one time: pulls the image, downloads and re-quantises the model
```

Then one profile at a time. Each start takes several minutes; wait for `/health` on port 18020.

```bash
KEY=$(grep '^VLLM_API_KEY=' .env | cut -d= -f2)

# 1. repo default: SPEC=dflash2
docker compose --profile single up -d
python3 bench/bench.py hyperqwen-dflash2 http://127.0.0.1:18020/v1 qwen3.8-27b "$KEY"
docker compose --profile single down

# 2. MTP with the 8-bit KV cache and long context: set SPEC=mtp and add CTX=long in .env
docker compose --profile single up -d
python3 bench/bench.py hyperqwen-mtp-8bit http://127.0.0.1:18020/v1 qwen3.8-27b "$KEY"
docker compose --profile single down

# 3. batch profile (restore SPEC=dflash2 and remove CTX=long first)
docker compose --profile batch up -d
PAR=4,8,32,64 ONLY=short,parallel python3 bench/bench.py hyperqwen-batch http://127.0.0.1:18020/v1 qwen3.8-27b "$KEY"
docker compose --profile batch down
```

## NInfer

```bash
git clone https://github.com/Don-Chad/ninfer-3090 ~/src/ninfer-3090
docker build -t ninfer:local ~/src/ninfer-3090
```

Download `qwen3_8_27b.ninfer` from `WarlaxZ/Qwen3.8-27B-NInfer-3090` (18,982,458,624 bytes; the repository's
`scripts/download-model.sh` pins the revision and SHA-256) into `~/models/ninfer`, then start the repo's
recommended `tuned` profile through its own launcher:

```bash
docker run -d --name ninfer --gpus all -p 127.0.0.1:8080:8080 \
  -v ~/models/ninfer:/models:ro -v ~/src/ninfer-3090/scripts:/scripts:ro \
  -e NINFER_SERVER=/usr/local/bin/ninfer-serve -e NINFER_MODEL=/models/qwen3_8_27b.ninfer \
  -e NINFER_HOST=0.0.0.0 -e NINFER_PORT=8080 -e NINFER_VISION=off -e NINFER_GRAFTS=off \
  --entrypoint bash ninfer:local /scripts/run.sh qwen38-27b

python3 bench/bench.py ninfer http://127.0.0.1:8080/v1 qwen3.8-27b
```

## Ternary Bonsai 2.5

```bash
docker build -t bonsai:local engines/ternary-bonsai
```

Download `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`
(SHA-256 `e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431`) into `~/models/bonsai`.

```bash
docker run -d --name bonsai --gpus all -p 127.0.0.1:8080:8080 -v ~/models/bonsai:/models:ro \
  bonsai:local -m /models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --host 0.0.0.0 --port 8080 \
  -ngl 999 -fa on -c 131072 -np 4 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0 \
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.1

python3 bench/bench.py bonsai-2.5-ternary http://127.0.0.1:8080/v1 bonsai
```

The drafting settings (3 drafts, p-min 0.1) are the ones PrismML's demo uses on CUDA.

## A note on safety

Several of these are small, new projects. Before building any of them, read the build and launch scripts,
keep each one in a container, publish ports on loopback only, and do not hand them credentials they do not need.
