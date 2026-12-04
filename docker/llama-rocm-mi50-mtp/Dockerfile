# llama.cpp for the MI50 (gfx906) WITH MTP (--spec-type draft-mtp). The community image mi50-llama:rocm721 is from an older llama.cpp (ff5ef82) that
# has no draft-mtp; this one is built from the SAME llama.cpp commit as llama-rocm-rx6800 (known to run Swift with MTP), on the community ROCm for gfx906.
# The binary goes to the node's default engine path, so a preset needs no engine_paths entry.
ARG BASE=mixa3607/rocm-gfx906:7.14-complete
FROM ${BASE} AS build
ARG LLAMA_REF
ARG JOBS=20
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends build-essential cmake ninja-build git ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /workspace/llama.cpp
RUN git init -q . && git remote add origin https://github.com/ggml-org/llama.cpp.git && git fetch --depth 1 origin ${LLAMA_REF} && git checkout -q FETCH_HEAD && git rev-parse HEAD > /llama-commit
RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx906 -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DBUILD_SHARED_LIBS=OFF \
    && cmake --build build --target llama-server llama-bench -j ${JOBS}

FROM ${BASE}
WORKDIR /workspace/llama.cpp
COPY --from=build /workspace/llama.cpp/build/bin/llama-server /workspace/llama.cpp/build/bin/llama-server
COPY --from=build /workspace/llama.cpp/build/bin/llama-bench /workspace/llama.cpp/build/bin/llama-bench
COPY --from=build /llama-commit /llama-commit
