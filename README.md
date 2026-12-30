# bonnx

`bonnx` is a pure-Blood ONNX runtime, protobuf codec, tokenizer suite, CLI, and C/WebAssembly SDK.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Pure Blood](https://img.shields.io/badge/language-Blood%200.0.26-black)
![ONNX v1.24](https://img.shields.io/badge/ONNX-v1.24%20(235%2F235)-green)

- **Pure Blood engine:** Zero C sources, zero external C libraries, and zero ONNX Runtime dependency.
- **Multiple targets:** Builds native binaries (`bonnx`, `bonnx-embed`), a C shared library (`libbonnx.so` + `bonnx.h`), and zero-import WebAssembly modules (`bonnx.wasm`, `bonnx_embed.wasm`).
- **ONNX v1.24 coverage:** Supports **28 / 28** dense `Storage` and wire dtypes, **235 / 235** ONNX operators, **7** ORT `com.microsoft` contrib ops, SHA-1 verified `external_data`, and tagged `value_pack` containers (`Sequence`, `Map`, `Optional`, `Strings`).
- **Verified models:** Matches ONNX Runtime `1.32.0` on `all-MiniLM-L6-v2` (`cos=1.00000000`, `max_abs=1.68e-7`). Runs quantized Hugging Face models end-to-end: `Xenova/llama2.c-stories15M`, `onnx-community/Kokoro-82M-v1.0-ONNX`, `Xenova/mms-tts-eng`, and `Xenova/whisper-tiny.en`.
- **Zero-install Wasm shrinking:** `bonnx-pack` uses in-process `wasmshake@0.10.4` to emit one tailored `bonnx.wasm` with `maxDiff=0` parity and optional `--verify-shake` fail-stop verification.

## Install

### CLI (npm)

```sh
npm install -g @ponraaj/bonnx
npx @ponraaj/bonnx version
```

Platform binaries install through `optionalDependencies`. The `postinstall` script verifies the version and links `bin/bonnx-native`.

### Native install (`curl | sh`)

```sh
curl -fsSL https://raw.githubusercontent.com/Ponraaj/bonnx/main/scripts/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
bonnx version
```

### Python SDK

```sh
pip install bonnx
```

Platform wheels bundle `libbonnx.{so,dylib}`. Set `BONNX_LIB` to override the library path.

### TypeScript and WebAssembly SDK

```sh
npm install @ponraaj/bonnx-sdk
```

Entry points:

- `@ponraaj/bonnx-sdk` — Native (`bun:ffi`) and Wasm SDK (`Embedder`, `Reranker`, `Session`, `Tensor`).
- `@ponraaj/bonnx-sdk/wasm` — Web-Standard Wasm SDK with zero Node/Bun imports.
- `@ponraaj/bonnx-sdk/hub` — Hugging Face Hub loader with `hfBrowserCache`, `hfR2Cache`, `hfCacheApi`, and `hfMemoryCache`.
- `@ponraaj/bonnx-sdk/worker` — Off-main-thread Web Worker RPC client (`createBonnxWorker`, `exposeBonnxWorker`).
- `@ponraaj/bonnx-sdk/pipelines` — Generic helpers for generation (`generate`), WAV I/O, resampling, log-Mel spectrograms, and classification.
- `@ponraaj/bonnx-sdk/pack` (`bonnx-pack`) — Zero-install build-time Wasm optimizer powered by `wasmshake@0.10.4`.

## Shrink `bonnx.wasm` with `bonnx-pack`

For WordPiece embedding models, use the prebuilt `bonnx_embed.wasm`. To emit a single smaller `bonnx.wasm` for specific models, run `bonnx-pack`:

```sh
# Default: safe mode (function pruning + cold data GC + --opt + --icf=safe)
npx bonnx-pack ./embed.bonnx -o ./dist/bonnx

# Aggressive: also prune unvisited branches (best for fixed-shape models)
npx bonnx-pack ./vision.onnx --mode aggressive -o ./dist/bonnx

# Fail-stop: prove pruned paths trap instead of returning wrong answers
npx bonnx-pack ./add.onnx --verify-shake -o ./dist/bonnx
```

Measured on the fresh Blood `0.0.26` `bonnx.wasm` (`5,507.2 KiB` raw / `1,682.9 KiB` gz, `2,936` funcs, `41` exports) with a synthetic `Add` model via in-process `wasmshake@0.10.4`:

| Mode | Output (raw) | Output (gz) | Kept funcs | Verify | Time |
| --- | ---: | ---: | ---: | --- | ---: |
| `safe` | `155.5 KiB` | **`51.1 KiB`** | `224` | `maxDiff=0` | `574 ms` |
| `aggressive` | `97.7 KiB` | **`37.0 KiB`** | `224` | `maxDiff=0` | `607 ms` |
| `--verify-shake` | `412.0 KiB` | **`155.5 KiB`** | `224` | `failStopVerified=true`, `maxDiff=0` | `529 ms` |

`--reorder-funcs` is off by default because it can increase gzip size (pass `--reorder-funcs` to opt in).

## Quick examples

### TypeScript (`@ponraaj/bonnx-sdk`)

```ts
import { Embedder, Session, Tensor } from "@ponraaj/bonnx-sdk";

// Embeddings (or Reranker.open for cross-encoders)
using emb = await Embedder.open(bundleBytes);
const hits = emb.search("hello", corpus, 5);

// Any ONNX model with output subset pruning
using session = await Session.open(modelBytes, { executionMode: "parallel" });
const out = session.run(
  { x: Tensor.f32(pixels, [1, 1, 3, 3]) },
  { outputs: ["y"] },
);
```

### Python (`bonnx`)

```python
import bonnx

with bonnx.Embedder.from_hub("Xenova/all-MiniLM-L6-v2", dtype="q8") as emb:
    vec = emb.embed("Hello from Hugging Face!")

with bonnx.Session.open("model.onnx", options=bonnx.SessionOptions(execution_mode="parallel")) as sess:
    out = sess.run({"x": bonnx.Tensor.f32([1.0, 2.0, 3.0], [1, 3])}, outputs=["y"])
```

### Web-Standard Wasm

```ts
import { Bonnx } from "@ponraaj/bonnx-sdk/wasm";

const bx = await Bonnx.load(wasmModuleOrResponse);
using emb = bx.embedder(bundleBytes);
const vec = emb.embed("Hello, bonnx!");
```

## Build from source

```sh
export PATH="$HOME/.blood/bin:$PATH"
sh scripts/package.sh
```

`scripts/package.sh` builds `bonnx`, `bonnx-embed`, `libbonnx.so`, `bonnx.h`, `bonnx.wasm`, `bonnx_embed.wasm`, and `dist/SHA256SUMS.txt` using the portable `x86-64-v3` target.

## CLI reference

| Command | Purpose |
| --- | --- |
| `inspect [--json] <model>` | Print metadata, opsets, inputs, outputs, initializers, and op counts |
| `graph <model>` | Dump graph nodes and connections |
| `check [--json] <model\|bundle.bonnx>` | Validate IR, opsets, shapes, external data, subgraphs, and op coverage |
| `diff [--json] <a.onnx> <b.onnx>` | Compare bytes, node counts, IO, and op deltas |
| `ops [--json] [all\|implemented\|missing]` | List ONNX v1.24 operator coverage |
| `tokenize [--json] [--max-length <N>] <tok> <text... \| ->` | Tokenize with WordPiece, BPE, Unigram, or SentencePiece `.model` |
| `embed [--json] [--cache <db>] [--max-length <N>] [--serial] [--batch] <model> [text... \| -]` | Compute L2-normalized mean-pooled embeddings |
| `rerank [--json] [--max-length <N>] [--serial] <model> <query> <doc... \| ->` | Score query and document pairs |
| `profile [--max-length <N>] [--serial] <model> <text> [doc]` | Print stage timings, per-op timings, fusion counts, and allocation counts |
| `optimize [--quantize] <in> <out[.zst]>` | Run `fold_constants`, `prune_unused`, and `infer_shapes` |
| `fold <in> <out[.zst]>` | Fold `Constant` nodes into initializers |
| `infer-shapes <in> <out[.zst]>` | Infer missing intermediate `value_info` shapes and types |
| `prune <in> <out[.zst]>` | Remove unreachable nodes and initializers |
| `quantize <in> <out[.zst]>` | Quantize 2-D `f32` `MatMul` weights and large `Gather` tables to int8 |
| `pack-external <in> <out.onnx> <out.data>` | Split tensor payloads into an 8-byte-aligned external blob |
| `bundle [--kind embed\|rerank] [--compress] [--no-snapshot] [--max-length <N>] <model> <out.bonnx>` | Package model, tokenizer, metadata JSON, and optional `PackedI8` snapshot |
| `bundle-info [--json] <file.bonnx>` | Read bundle metadata JSON |
| `compress <in.onnx> <out.onnx.zst>` | Zstd-compress an ONNX model |
| `repack <in> <out[.zst]>` | Re-encode a model through `bonnx_tools` |
| `help [command]` / `version` | Print help or CLI version |

## Benchmarks

Measured on 2 Zen 3 cores / 4 SMT threads (AVX2 + FMA, portable `x86-64-v3`):

| Workload | `bonnx` | Reference |
| --- | --- | --- |
| `matmul_f32 256×384×384` | `0.899 ms` serial / `0.681–0.849 ms` parallel | `53.3 ms` scalar |
| `MatMulInteger 16×384×1536` | `0.168 ms` serial / `0.129 ms` parallel | `31.6 ms` scalar |
| `all-MiniLM-L6-v2` quant CLI cold | `0.09 s` (`49.9 MB` RSS `bonnx-embed`) | `0.23 s` Python + ORT |
| `all-MiniLM-L6-v2` `.bonnx` (zstd) | `20.2 MB`, `open=50.8 ms` native / `120.8 ms` Wasm | `34.4 MB` raw |
| `Kokoro-82M-v1.0-ONNX` (88 MB, 3,613 nodes) | `753.89 ms` (pre-`PackedConvI8`) | `4,462.66 ms` initial |
| `whisper-tiny.en` encoder (9.7 MB) | `501.53 ms` (pre-`run_outputs` pruning) | `25,410.55 ms` initial |

Portable Blood `0.0.26` builds prepack `MatMulInteger` (`PackedI8`) and `ConvInteger` / `QLinearConv` (`PackedConvI8`), use `std.simd.{u8x32.usdot, i8x32.sdot}` for quantized convolution, recycle `BufferPool` buffers across hot ops, and backward-prune unreachable nodes in `Session.run_outputs`.

## Documentation

- [docs/architecture.md](docs/architecture.md) — Package layers and execution model
- [docs/roadmap.md](docs/roadmap.md) — Completed and planned work
- [CHANGELOG.md](CHANGELOG.md) — Release history
- [CONTRIBUTING.md](CONTRIBUTING.md) — Build, test, and PR workflow
- [SECURITY.md](SECURITY.md) — Vulnerability reporting and caveats
- [AGENTS.md](AGENTS.md) — Rules for coding agents

## Known limits

- `TensorProto.segment` is rejected (matches ONNX Runtime). Use `external_data` instead.
- `ImageDecoder` does not support JPEG2000 because Blood `pkg/image` does not include it.
- G2P phonemization stays in external JS/Python libraries to keep `bonnx` free of `espeak-ng`.
- Large LLM and Whisper weights exceed the Cloudflare Workers Free-tier 128 MB RAM cap.
- Blood TLS and crypto are unaudited. Terminate TLS outside Blood.

## License

[MIT](LICENSE) © 2026 Ponraaj
