# bonnx roadmap

Version `0.1.0` · pure Blood (`0.0.26`).
See [CHANGELOG.md](../CHANGELOG.md) for milestone history.

## Completed

- **28 / 28** ONNX v1.24 dense `Storage` and `tensor_pack` wire dtypes (Blood, TypeScript, Python).
- **235 / 235** ONNX v1.24 operators and **7** ORT `com.microsoft` contrib ops.
- Recursive `value_pack` wire format and `bonnx_model_run_values` export (`Tensor`, `Strings`, `Sequence`, `Optional`, `Map`).
- Protobuf codec, validator, SHA-1 verified `external_data` loading, `fold_constants`, `prune_unused`, `infer_shapes`, `quantize_dynamic`, `pack_external`, and `.bonnx` bundle format.
- WordPiece, byte-level BPE (with SentencePiece metaspace and byte fallback), Unigram, and binary `.model` tokenizers.
- `SlotPlan`, `BufferPool`, `PackedI8`, `PackedConvI8` (`u8x32.usdot` / `i8x32.sdot`), operator fusion, untransposed fused `DynamicQuantizeLSTM`, and backward pruning in `Session.run_outputs`.
- Pure-Blood C ABI (`libbonnx.so`, `bonnx.h`) and zero-import Wasm modules (`bonnx.wasm`, `bonnx_embed.wasm`).
- Zero-install `bonnx-pack` powered by in-process `wasmshake@0.10.4` with optional `--verify-shake` fail-stop checks.
- TypeScript/Wasm/Worker/pipelines SDK, Python `ctypes` SDK, Cloudflare Workers example, and Fumadocs documentation site.

## Planned

### Runtime and performance

- **Parallel `SlotPlan.levels` dispatch:** Execute independent sibling nodes in the same topological level concurrently on `Compute.Parallel`.
- **`usdot` / `sdot` for `MatMulInteger` and `FusedQuantLinear`:** Evaluate replacing `i16x16.madd` with `std.simd.{u8x32.usdot, i8x32.sdot}`.
- **Wider `BufferPool` reuse:** Extend pooling to `Conv`, `ConvTranspose`, `QLinearConv`, and non-dead `Softmax`.
- **ORT numerical parity checks:** Compare MMS-TTS waveform and Whisper log-Mel output directly against ONNX Runtime.

### Distribution

- **Release automation:** Publish `@ponraaj/bonnx`, `@ponraaj/bonnx-sdk`, and Python wheels via CI and OIDC trusted publishing.
- **Git repository baseline:** Create the initial commit when the working tree is finalized.

## Deferred or constrained

- **`TensorProto.segment`:** Intentionally rejected because ONNX Runtime also rejects it. Use `external_data` instead.
- **G2P / phonemization:** Kept in external pure-JS or Python packages to keep `bonnx` free of `espeak-ng` and C libraries.
- **Cloudflare Workers Free tier RAM:** Multi-hundred-MB LLM and Whisper weights exceed the 128 MB isolate RAM cap.
- **JPEG2000 `ImageDecoder`:** Not yet available in Blood `pkg/image`.
- **GPU / WebGPU backend:** Planned after CPU parity and larger-model coverage.
