# integration

Patches and scripts for llama.cpp.

- `LLAMA_CPP_COMMIT`: the llama.cpp commit this repo is pinned to. The clone lives in `external/llama.cpp` (not tracked).
- `repro-32374/`: reproduction of llama.cpp #32374 (32-bit overflow of the dst tile offset in the CUDA MMQ kernels). See `docs/projekt1/03-odtworzenie-32374.md`.
