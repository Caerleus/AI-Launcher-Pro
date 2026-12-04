# llama.cpp for the MI50 (gfx906) with MTP

The older community image for the MI50 has a llama.cpp without `--spec-type draft-mtp`. This one builds a recent llama.cpp for gfx906 on the community ROCm image `mixa3607/rocm-gfx906`, so a file with an MTP head (for example Swift) can use MTP on the MI50.

```
cd docker/llama-rocm-mi50-mtp
docker build --build-arg LLAMA_REF=<commit or tag> -t llama-rocm-mi50:mtp .      # JOBS=<n> for the build threads
docker run --rm --entrypoint cat llama-rocm-mi50:mtp /llama-commit              # the llama.cpp commit inside
```

- **Needs Internet** while it builds (llama.cpp sources, apt); the image is about 8.4 GB. `LLAMA_REF` has no default: pin the commit you want (tested: `b79696f1f556cb30b0c184838115007d929baca8`).
- **Engine path:** the server is at the node's default path, so a preset needs no `engine_paths` entry; run `image_engine_register` once to have `targets` (gfx906) and `mtp` recorded.
- **Preset:** `image` for the `rocm` backend = `llama-rocm-mi50:mtp`, args `--spec-type draft-mtp --spec-draft-n-max 2` (or `mtp: true` in a model load). A preset has one image per backend, so a RX 6800 (gfx1030, also `rocm`) needs its own preset.
- **Measured** (Swift 27B IQ3_S with MTP, two MI50): 31.6 tokens/s generation, about 66 % of the draft tokens accepted; the same model on a RX 6800 runs about 49.
- **Build notes:** `build-essential` is needed (the base image has no C++ compiler), and `-DLLAMA_USE_PREBUILT_UI=OFF` because the download of the prebuilt web UI failed.
