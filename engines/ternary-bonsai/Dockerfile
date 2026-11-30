# PrismML's llama.cpp fork (needed for Ternary Bonsai's PTQ1_0 packing + built-in MTP drafting).
# Uses the prebuilt Linux CUDA 12.8 binaries from the release the Bonsai demo pins
# (prism-b12220-41c86f7); a source build fails on the web-UI asset step.
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl libcurl4t64 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && rm -rf /usr/local/cuda-12.8/compat /usr/local/cuda-12/compat /usr/local/cuda/compat
RUN mkdir -p /opt/llama && curl -fsSL \
      https://github.com/PrismML-Eng/llama.cpp/releases/download/prism-b12220-41c86f7/llama-prism-b12220-41c86f7-bin-linux-cuda-12.8-x64.tar.gz \
      | tar -xz -C /opt/llama --strip-components=1 \
    && ls /opt/llama | head -30 && (test -x /opt/llama/llama-server || find /opt/llama -name llama-server)
ENV LD_LIBRARY_PATH=/opt/llama:/opt/llama/lib
EXPOSE 8080
ENTRYPOINT ["/opt/llama/llama-server"]
