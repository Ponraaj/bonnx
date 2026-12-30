# Changelog

Notable milestones for `bonnx` leading up to `0.1.0` (pure Blood).

## 0.1.0 (unreleased)

### Features

- **Core & dtypes (28 / 28 ONNX v1.24):** `Shape`, `DType`, and dense `Tensor`
  storage across all 28 ONNX v1.24 types (`f32`, `f64`, `f16`, `bf16`, all 4
  FP8 formats, MX `f8e8m0`/`f6e2m3`/`f6e3m2`/`f4e2m1`, `complex64`/`complex128`,
  dense `string`, `i64`/`i32`/`i16`/`i8`/`i4`/`i2`, `u64`/`u32`/`u16`/`u8`/`u4`/`u2`,
  `bool`) with pure-integer portable bit conversions.
- **ONNX codec & graph transforms (`bonnx_onnx`):** full v1.24 `ModelProto`
  decode/encode, transparent gzip/zstd load, external-data loading/packing,
  235-op registry, checker, `fold_constants`, `prune_unused`, `infer_shapes`,
  `quantize_dynamic` (MatMul + large Gather tables), and `pack_external`.
- **`.bonnx` bundle format:** single `"BONX"` v1 binary combining metadata
  JSON, pre-folded ONNX, `tokenizer.json`, and
  optional stripped `PackedI8` snapshot with optional zstd compression
  (`bonnx bundle`, `bonnx bundle-info`).
- **Runtime & ops (`bonnx_runtime`):** all **235 / 235** ONNX v1.24 operators
  plus **7 ORT `com.microsoft` contrib/alias ops**
  (`SimplifiedLayerNormalization`, `SkipSimplifiedLayerNormalization`,
  `MatMulNBits`, `GatherBlockQuantized`, `MultiHeadAttention`,
  `GroupQueryAttention`, `RotaryEmbedding`), hybrid `Value` runtime
  (`Session.run_values`), `If`/`Loop`/`Scan`, local `FunctionProto` inlining,
  and `Compute` effect service (`Cpu` / `Parallel`).
- **Tokenizers (`bonnx_tokenizers`):** WordPiece, byte-level BPE (string and
  array-pair merges), Unigram, binary SentencePiece `.model`, unified
  `Tokenizer` dispatch, full Unicode `Cc`/`Cf`, canonical NFD decomposition,
  and accent stripping.
- **Models & storage (`bonnx_models`, `bonnx_store`):** `MiniLm` embedder,
  `Reranker` cross-encoder, model resolver, and `Cache` effect service
  (`Cache.Memory` / `Cache.Kv`).
- **Pure-Blood C ABI & zero-import Wasm (`bonnx_abi`):** `libbonnx.so`,
  `bonnx.h`, and zero-import `wasm32-unknown-unknown` `bonnx_abi.wasm` with
  safe generation-tagged `std.hot` session/reranker handles, bundle/external
  loaders, batch embed/rerank, SIMD `cosine_topk`, and single-call
  `embed_and_search`.
- **Zero-dependency SDKs:** TypeScript (`sdk/ts/bonnx.ts` auto-selecting
  `bun:ffi` or Wasm, `sdk/ts/wasm.ts` Web-Standard entrypoint for
  Workers/browsers) and Python (`sdk/python/src/bonnx/__init__.py` stdlib
  `ctypes`), sharing one short surface (`Bonnx`, `Embedder.open`,
  `Reranker.open`, `embed`, `embedBatch`/`embed_batch`, `search`, `verify`,
  `score`, `scoreBatch`/`score_batch`, `inspect`, `check`, `meta`, `tokenize`,
  `topK`/`top_k`).
- **CLI & tooling:** `bonnx` CLI (`inspect`, `graph`, `check`, `diff`, `ops`,
  `tokenize`, `embed`, `rerank`, `profile`, `optimize`, `fold`, `infer-shapes`,
  `prune`, `quantize`, `pack-external`, `bundle`, `bundle-info`, `compress`,
  `repack`, `--json`, `--batch`, stdin `-`, per-command help) and model-scoped
  23-op `bonnx_slim`.
- **Cloudflare Workers example (`examples/cf-worker`):** free-plan deployment
  using `bonnx_abi.embed.wasm` (`1.68 MB` raw / `579 KB` gz, `0` imports) and
  `env.ASSETS` (with R2 `MODEL_BUCKET` priority support).

- **Distribution & CI:** streamlined user distribution to **`bonnx` +
  `libbonnx.{so,dylib}` + `bonnx.h` + `bonnx_abi.wasm`** (removed `bonnx_slim`
  and `bonnx_bench` from release artifacts; packages remain in the workspace
  for development). Added `dimple`-style npm OIDC distribution
  (`@ponraaj/bonnx`, `@ponraaj/bonnx-sdk`, and
  `@ponraaj/bonnx-{linux-x64,linux-arm64,darwin-arm64}`), SHA-256 verified
  `scripts/install.sh` + GitHub Release tarballs, **PEP 639** platform-specific
  Python wheels bundling `libbonnx.{so,dylib}` (single `pip install bonnx`),
  and hardened `.github/workflows/publish.yml` with build/publish separation,
  `environment: pypi`, `twine check`, and PEP 740 digital attestations.

### Performance

- Portable prover-friendly bounds & cold tail outlining across
  `packages/runtime/matmul.blood` and `packages/runtime/ops.blood`:
  - `packed_u8_block4_f32`: **7,976 B → 2,312 B (-71%)**, frame **1,280 B →
    184 B (-86%)**, spills **204 → 65 (-68%)**, **0** inner-loop bounds traps
    or stack reloads.
  - `matmul_micro4x16_f32`, `softmax_one_row_f32`,
    `binary_broadcast_*_row_f32`, and `gelu_f32_fast_into` are **100.0%
    loop-proved**.
  - Portable `x86-64-v3` medians: `matmul_f32 256×384×384` **1.303 → 0.899 ms**
    (**1.45×**), `128×384×1536` **2.663 → 1.827 ms** serial / **1.690 →
    1.121 ms** parallel (**1.46×–1.51×**), `ms-marco-MiniLM-L-6-v2` `seq=37`
    **7.33 → 6.53 ms (-10.9%)**, `seq=105` **25.58 → 21.71 ms (-15.1%)** with
    optional `--opt 3 --lto thin --pgo use` (`bonnx_cli` **6.60 → 5.76 MB**).
- `SlotPlan` integer-indexed executor with bounded `BufferPool` recycling
  (`heap_allocs` cut by **-56.6%** on `ms-marco-MiniLM-L-6-v2` `seq=42`).
- Operator fusion (`FusedQuantLinear`, `FusedLayerNorm`, `FusedGelu`,
  `ScaledMatMul`), parallel Q/K/V branch dispatch, MLAS-precision SIMD `erf`,
  SIMD `GlobalPool`/`AveragePool`/`QLinearConv` epilogue + inner loop.
- Duplicate raw `i8` weight stripping cuts `all-MiniLM-L6-v2` `.bonnx` bundle
  from `34.4 MB → 23.8 MB` (**-30.9%**) and zstd to **`20.2 MB`**, native
  `open_bundle` to **`50.8 ms`** (`49.9 MB` RSS), and Wasm `open_bundle` to
  **`120.8 ms`**.
- Blood `0.0.23` upgrade improved parallel `matmul_f32` (`-35.5%`),
  `MatMulInteger` (`-26.2%`), `MiniLM-f32 seq=78` (`-27.9%`), and cold RSS
  (`-21%` to `-27%`).
- Blood `0.0.24` upgrade required zero source edits (`blood rewrite` reported 0
  changes; all 157 tests pass); updated build docs for `--emit-header PATH`.

### Fixes

- Fixed `tensor_payload_bytes` in `pack-external` for `int32_data`- and
  `uint64_data`-backed integer/FP8/FP16/BF16 tensors (wrote 4/8 bytes instead
  of 1/2/4 bytes).
- Fixed `SlimSession.load` missing `model.fold_constants()` before fused plan
  compilation, restoring exact **`cos=1.00000000` / `max_abs=0.0`** parity
  with `bonnx_cli` and ONNX Runtime `1.32.0`.
- Fixed `external_blobs` path resolution relative to `dirname(model_path)`.
- Fixed `bpe.blood` array-pair merge parsing and `embed` missing-text CLI
  validation.
