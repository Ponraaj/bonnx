# bonnx architecture

## Goals

1. Implement the ONNX v1.24 specification in pure Blood: codec, validator, transforms, 235 operators, 7 ORT `com.microsoft` ops, tokenizers, runners, and CLI tools.
2. Build self-contained artifacts with zero C sources and zero external C libraries: `bonnx`, `bonnx-embed`, `libbonnx.so`, `bonnx.h`, `bonnx.wasm`, and `bonnx_embed.wasm`.
3. Provide thin TypeScript, WebAssembly, and Python SDKs for Bun, Node.js, browsers, Python, and Cloudflare Workers.

## Package layers

```text
bonnx_cli   bonnx_embed_cli   bonnx_lib   bonnx_embed   bonnx_bench
    |              |              |            |             |
    +--------------+--------------+------------+             |
    |          bonnx_pipelines -- bonnx_tokenizers -- bonnx_wordpiece
    |                  |
    |             bonnx_runtime -- bonnx_engine -- bonnx_model -- pkg/proto
    |                  |               |              |
    |                  |               |              +-- std.compress (gzip/zstd)
    |                  |               +-- bonnx_core
    +-- bonnx_tools ---+               +-- pkg/regex, pkg/image
    +-- bonnx_cache -- pkg/kv
```

- **`bonnx_core` (`packages/core`):** Provides validated `Shape`, all 28 ONNX v1.24 `DType` codes, dense `Tensor` storage, strides, views, integer bit conversions, and typed errors. It has zero I/O and zero ONNX imports.
- **`bonnx_model` (`packages/model`):** Decodes `.onnx` and `.bonnx` files via `pkg/proto`. Supports gzip and zstd decompression and `fold_constants`.
- **`bonnx_tools` (`packages/tools`):** Encodes ONNX and `.bonnx` bundles. Provides the 235-op registry, validator, `prune_unused`, `infer_shapes`, `quantize_dynamic`, and `pack_external`.
- **`bonnx_wordpiece` (`packages/wordpiece`):** Implements zero-dependency WordPiece tokenization and Unicode tables (`Cc`/`Cf`, NFD decomposition, accent stripping).
- **`bonnx_tokenizers` (`packages/tokenizers`):** Implements byte-level BPE, SentencePiece metaspace and `<0xXX>` byte-fallback decode, Unigram, binary `.model` loading, and unified `Tokenizer` dispatch.
- **`bonnx_engine` (`packages/engine`):**
  - Core SIMD kernels (`matmul`, `ops`, `nn`, `compute`, `reduce`, `shape_more`, `tensor_ops`).
  - `SlotPlan` (`slot_plan.blood`): Integer slot-indexed graph executor with `BufferPool` recycling (`f32`/`i32`/`u8`), topological DAG levels, and liveness eviction.
  - Prepacked quantized weights: `PackedI8` for `MatMulInteger` and `PackedConvI8` for `ConvInteger` and `QLinearConv`.
  - Operator fusion (`fusion.blood`): `QuantLinear`, `LayerNorm`, `Gelu`, and `ScaledMatMul`.
  - Wire codecs (`tensor_pack.blood`): `tensor_pack` for all 28 dense dtypes and recursive `value_pack` for `Tensor`, `Strings`, `Sequence`, `Optional`, and `Map`.
  - 23-op transformer `Session` (`session.blood`) used by `bonnx_embed` and `bonnx_embed_cli`.
- **`bonnx_runtime` (`packages/runtime`):** Full 235-op `Session` plus 7 ORT `com.microsoft` ops (`SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization`, `MatMulNBits`, `GatherBlockQuantized`, `MultiHeadAttention`, `GroupQueryAttention`, `RotaryEmbedding`). Includes `If`/`Loop`/`Scan` subgraphs, local `FunctionProto` inlining, `conv_i8_accum_{u8,i8}` using `std.simd.{u8x32.usdot, i8x32.sdot}`, untransposed fused `DynamicQuantizeLSTM`, and backward dead-branch pruning in `Session.run_outputs`.
- **`bonnx_pipelines` (`packages/pipelines`):** Provides `MiniLm`, `Reranker`, tokenizer dispatch, config loaders, and model file resolution.
- **`bonnx_cache` (`packages/cache`):** Provides the `Cache` effect service with `Cache.Memory` and durable `Cache.Kv(dir)` (SST v4 on Blood `0.0.26`).
- **`bonnx_lib` (`packages/lib`):** Exposes the full pure-Blood `@export` C ABI (`libbonnx.so` + `bonnx.h`) and zero-import `bonnx.wasm` (`41` exports, including `bonnx_model_run_outputs`, `bonnx_model_run_values`, and `bonnx_decode_ids`). Handles use generation-tagged `std.hot` boxes (`ERR_BAD_HANDLE = -8` on reuse or double-free).
- **`bonnx_embed` (`packages/embed`):** Exposes the embedding-only zero-import Wasm module (`bonnx_embed.wasm`).
- **`bonnx_cli` / `bonnx_embed_cli` / `bonnx_bench`:** Native composition roots selecting `SystemFs`, `PoolTasks`, `Compute.Parallel`, and `Cache.Kv`.

## SDKs and edge example

- **`sdk/ts/bonnx.ts`:** Unified TypeScript SDK using `bun:ffi` on Bun or Wasm anywhere else.
- **`sdk/ts/wasm.ts`:** Web-Standard Wasm entrypoint with zero Node/Bun imports. Supports `WebAssembly.instantiateStreaming`.
- **`sdk/ts/hub.ts`:** Hugging Face Hub loader with `hfBrowserCache`, `hfR2Cache`, `hfCacheApi`, and `hfMemoryCache`.
- **`sdk/ts/worker.ts`:** Browser Web Worker RPC client (`createBonnxWorker` / `exposeBonnxWorker`) with transferable buffers and `AbortSignal`.
- **`sdk/ts/pipelines.ts`:** Generic helpers for causal and encoder-decoder generation (`generate`), WAV I/O, resampling, log-Mel extraction (`computeLogMelSpectrogram`), and classification (`softmax`, `topPredictions`).
- **`sdk/ts/pack.ts`:** Build-time Wasm optimizer (`bonnx-pack`) powered by in-process `wasmshake@0.10.4` (optional dependency).
- **`sdk/python/src/bonnx/__init__.py`:** Zero-dependency Python stdlib `ctypes` SDK with `Embedder`, `Reranker`, `Session`, `Tensor`, `encode_value_pack`, and `decode_value_pack`.
- **`examples/cf-worker`:** Cloudflare Workers Free-plan example using `bonnx_embed.wasm` (`0` imports).

## Execution and memory model

- Dispatch uses static enums and operator names. Errors use typed `fails` enums. Backends and caches use Blood effect services (`Compute`, `Cache`, `std.tasks.Tasks`).
- Functions borrow inputs and move outputs. `SlotPlan` drops raw weights that are only used by prepacked `MatMulInteger`, `ConvInteger`, and `QLinearConv` nodes.
- `BufferPool` recycles exact-size `f32`, `i32`, and `u8` buffers across `DynamicQuantizeLinear`, `Cast(I32->F32)`, binary ops, unary ops, `Transpose`, `LayerNormalization`, `ConvInteger`, and fused ops.
- `ConvInteger` and `QLinearConv` pack constant `(w, wzp)` pairs into `i8` (`PackedConvI8`) and accumulate 32 elements per instruction via `std.simd.u8x32.usdot` and `std.simd.i8x32.sdot`.
- `MatMulInteger` and `FusedQuantLinear` currently use `i16x16.madd` (`vpmaddwd`).
- `Session.run_outputs` computes backward reachability from requested output names and skips unreachable nodes.
- `bonnx_model_run_values` exchanges recursive tagged `Value` records (`Tensor`, `Strings`, `Sequence`, `Optional`, `Map`) with a maximum nesting depth of `32`.
