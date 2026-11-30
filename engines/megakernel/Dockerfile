# qwen38-megakernel built in a CUDA 13.2 container, so the host keeps its own CUDA 13.0 toolkit.
# Build context = the folder that holds your qwen38-megakernel clone (see docs/REPRODUCE.md).
FROM nvidia/cuda:13.2.1-devel-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends git cmake g++ make python3 python3-venv ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /work
# llama.cpp is only needed for its tokenizer + image library (CPU-only build, as the README says)
RUN git clone --depth 1 https://github.com/ggml-org/llama.cpp.git \
    && cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DGGML_NATIVE=OFF \
         -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF \
    && cmake --build llama.cpp/build --target llama mtmd -j8
COPY qwen38-megakernel /work/qwen38-megakernel
WORKDIR /work/qwen38-megakernel
RUN make ARCH=sm_86 -j4
RUN python3 -m venv .venv && .venv/bin/pip install --no-cache-dir -r requirements.txt
ENV MK_PYTHON=/work/qwen38-megakernel/.venv/bin/python MK_HOST=0.0.0.0
EXPOSE 8080
ENTRYPOINT ["scripts/serve.sh"]
CMD ["8080", "64000"]
