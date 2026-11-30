# llama.cpp image for the CPU (AVX2) and Vulkan

One image, two uses: a `cpu` preset (`gpus: {cpu: {}}`, `-ngl 0`) and a Vulkan preset can share it.
It is built from the upstream llama.cpp sources, so it needs Internet while it builds (about 10 minutes on a 12-core CPU, 638 MB image).

```
cd docker/llama-cpu-vulkan
docker build -t llama-cpu-vulkan:avx2 .                 # LLAMA_REF=<tag or branch> to pin a version, JOBS=<n> for the build threads
docker run --rm --entrypoint cat llama-cpu-vulkan:avx2 /llama-commit    # the llama.cpp commit inside
```

- **Where it lives:** Docker builds and stores it in Docker's own folder. On a node whose models are on a separate disk, that is the system disk, not the model disk.
- **Instruction set:** built for AVX2 (+FMA, F16C, BMI2), with `-march=native` off so it also runs on another machine. A CPU below avx2 needs another build. The node never picks this image for it, because the preset names the level (`images.cpu.avx2`).
- **Preset:** see `examples/presets/example-cpu.yaml`. A model of 4 B parameters in Q4_K_M reached about 18 tokens/s of generation and 56 tokens/s of prompt reading on a 12-core Zen 1 CPU (514 prompt tokens, 128 generated).
- **Vulkan:** the image carries the Vulkan backend and the Mesa drivers; a card is used with a preset on the `vulkan` backend (`images.vulkan`). Not tried on a real card yet.
