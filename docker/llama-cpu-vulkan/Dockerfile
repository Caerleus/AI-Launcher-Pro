# llama.cpp for the CPU (AVX2) and for Vulkan cards, in ONE image: the cpu preset and a vulkan preset can share it.
# Built inside docker, so the sources, the cache and the image all live in Docker's own folder (on a node with a separate
# disk for models that is the system/SSD disk), not in the model disk.
FROM ubuntu:24.04 AS build
ARG LLAMA_REF=master
ARG JOBS=20
ENV DEBIAN_FRONTEND=noninteractive
# glslc + glslang-tools + spirv-headers: without spirv-headers cmake stops at the Vulkan backend
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build git ca-certificates libvulkan-dev glslc glslang-tools spirv-headers \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace
RUN git clone --depth 1 --branch ${LLAMA_REF} https://github.com/ggml-org/llama.cpp.git
WORKDIR /workspace/llama.cpp
# one binary, no shared libraries to carry around; AVX2 for every x86-64 CPU from Haswell / Zen 1 on (no -march=native: the image must run on another machine too)
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF -DGGML_NATIVE=OFF \
        -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON -DGGML_VULKAN=ON \
    && cmake --build build --target llama-server llama-bench -j ${JOBS} \
    && git rev-parse HEAD > /llama-commit

FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends libvulkan1 mesa-vulkan-drivers libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace/llama.cpp
# same paths as the node's other llama.cpp images: llama-server at /workspace/llama.cpp/build/bin/llama-server, no ENTRYPOINT
COPY --from=build /workspace/llama.cpp/build/bin/llama-server /workspace/llama.cpp/build/bin/llama-server
COPY --from=build /workspace/llama.cpp/build/bin/llama-bench /workspace/llama.cpp/build/bin/llama-bench
COPY --from=build /llama-commit /llama-commit
