# forge engine: llama.cpp compilado do fonte, só para a GPU desta máquina.
#
#   sm_120  = RTX 50xx (Blackwell consumer). Compilar só uma arquitetura deixa
#             o build ~5x mais rápido e o binário menor.
#   NATIVE  = usa AVX-512 do Zen 4 nas partes que rodam em CPU (sampling,
#             experts MoE offloadados com --n-cpu-moe).
#
# O build acontece dentro do container: nada de CUDA toolkit no sistema.

ARG CUDA_VERSION=13.0.2
ARG UBUNTU=ubuntu24.04

FROM nvidia/cuda:${CUDA_VERSION}-devel-${UBUNTU} AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake ninja-build build-essential libssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_REF=v1.1.1
ARG CUDA_ARCH=120
RUN git clone --depth 1 --branch ${LLAMA_REF} https://github.com/ggml-org/llama.cpp /src
WORKDIR /src
RUN cmake -B build -G Ninja \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH} \
        -DGGML_NATIVE=ON \
        -DBUILD_SHARED_LIBS=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build build -j"$(nproc)" --target llama-server llama-bench \
    && git rev-parse HEAD > build/bin/LLAMA_COMMIT

FROM nvidia/cuda:${CUDA_VERSION}-runtime-${UBUNTU}
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libssl3 curl \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/bin/llama-server /src/build/bin/llama-bench /src/build/bin/LLAMA_COMMIT /usr/local/bin/
ENV LLAMA_ARG_HOST=0.0.0.0 LLAMA_ARG_PORT=8080
EXPOSE 8080
HEALTHCHECK --interval=10s --timeout=3s --start-period=180s CMD curl -fs localhost:8080/health || exit 1
ENTRYPOINT ["llama-server"]
