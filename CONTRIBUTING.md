# Contributing to bonnx

`bonnx` implements the ONNX codec, tensor storage, kernels, tokenizers, runtime, CLI, and C/WebAssembly ABI in pure Blood.

## Prerequisites

Install these tools before you build `bonnx`:

- **Blood** (`0.0.26` or later; add `~/.blood/bin` to `PATH`).
- **Clang 16+**, **`lld`**, and **`wasm-ld`** for native and WebAssembly builds.
- Optional for SDK checks: **Bun**, **Node.js 18+**, and **Python 3.9+**.

## Repository layout

| Path | Purpose |
| --- | --- |
| `packages/core` | `Shape`, 28 ONNX v1.24 `DType`s, `Tensor` storage, and bit conversions |
| `packages/model` | Runtime `.onnx` and `.bonnx` decoder, IR, and `fold_constants` |
| `packages/tools` | Offline encoder, bundle encoder, checker, printer, registry, and shape inference |
| `packages/wordpiece` | Zero-dependency WordPiece tokenizer and Unicode tables |
| `packages/tokenizers` | Byte-level BPE, Unigram, SentencePiece `.model`, and unified `Tokenizer` |
| `packages/engine` | SIMD kernels, `Compute`, `SlotPlan`, `FusedPlan`, `PackedConvI8`, `tensor_pack`, `value_pack`, and 23-op transformer `Session` |
| `packages/runtime` | Full 235-op `Session`, 7 ORT `com.microsoft` ops, and specialty op modules |
| `packages/pipelines` | `MiniLm`, `Reranker`, model resolver, and config loaders |
| `packages/cache` | `Cache` effect service (`Cache.Memory` and `Cache.Kv`) |
| `packages/embed` | Embedding-only C/Wasm library (`bonnx_embed.wasm`) |
| `packages/embed_cli` | Embedding-only native CLI (`bonnx-embed`) |
| `packages/lib` | Full pure-Blood `@export` C ABI (`libbonnx.so`, `bonnx.h`) and zero-import Wasm (`bonnx.wasm`) |
| `packages/cli` | Full `bonnx` CLI binary |
| `packages/bench` | Deterministic kernel benchmark binary (`bonnx_bench`) |
| `apps/cli` | `@ponraaj/bonnx` npm CLI launcher and `postinstall` verifier |
| `apps/docs` | Fumadocs documentation site (TanStack Start + Vite) |
| `packages/executables` | Prebuilt npm platform packages (`linux-x64`, `linux-arm64`, `darwin-arm64`) |
| `sdk/ts` | TypeScript and Web-Standard Wasm SDK (`@ponraaj/bonnx-sdk`) |
| `sdk/python` | Zero-dependency Python stdlib `ctypes` SDK (`bonnx`) |
| `scripts/release/publish.mjs` | OIDC trusted-publishing npm release script |
| `examples/cf-worker` | Cloudflare Workers Free-plan example using `bonnx_embed.wasm` |
| `docs/` | Architecture and roadmap docs |

## Development workflow

1. Read actual Blood signatures before you edit `.blood` files. Run `blood guide <topic>`, `blood map --sig 'pkg.*'`, or `blood show --sig SYM`.
2. Read [AGENTS.md](AGENTS.md) and [.agents/skills/blood/SKILL.md](.agents/skills/blood/SKILL.md) for repository rules.
3. Run tests during iteration:
   ```sh
   blood test --engine native --timeout 30
   ```
4. Run all verification gates before you open a pull request:
   ```sh
   blood check --format=compact --all-errors
   blood lint
   blood test --engine native --timeout 30
   blood test --engine vm -k "agree on matmul"
   ```
5. Build portable release artifacts into `dist/`:
   ```sh
   sh scripts/package.sh
   ```
   Or build individual targets:
   ```sh
   blood build bonnx_cli.main --lto thin --opt 3 -o bonnx
   blood build bonnx_embed_cli.main --lto thin --opt 3 -o bonnx-embed
   blood build bonnx_lib.bonnx_version --emit cdylib --emit-header bonnx.h --lto thin --opt 3 -o libbonnx.so
   blood build bonnx_lib.bonnx_version --target wasm32-unknown-unknown --emit cdylib --lto thin --opt 3 -o bonnx.wasm
   blood build bonnx_embed.bonnx_version --target wasm32-unknown-unknown --emit cdylib --lto thin --opt 3 -o bonnx_embed.wasm
   ```
   Do not pass `BLOOD_CPU=native` when you build release archives.

6. Check TypeScript, Python, and documentation builds when you edit those directories:
   ```sh
   bunx tsc -p sdk/ts/tsconfig.json --noEmit
   bunx tsc -p sdk/ts/tsconfig.build.json
   bunx tsc -p examples/cf-worker/tsconfig.json --noEmit
   python3 -m py_compile sdk/python/src/bonnx/__init__.py
   cd apps/docs && bun run types:check && bun run build
   ```

## Design rules

- Keep the engine pure Blood. Do not add C source files or external C libraries.
- `ffi: Ffi { symbols: ["bonnx_*"] }` in `packages/lib/package.blood` and `packages/embed/package.blood` declares Blood `@export` symbols only.
- Keep `bonnx.wasm` and `bonnx_embed.wasm` (`wasm32-unknown-unknown`) free of Wasm imports.
- Borrow input tensors, move output tensors, and recycle exact-size buffers through `BufferPool`.
- Add `pkg/verify` property tests for new numeric kernels.
- Add sibling `*_tests.blood` unit tests for new operators and bug fixes.
- Write all documentation in ASD-STE100 style. Use short sentences, active voice, and exact symbol names.
- Do not commit `.onnx`, `.bonnx`, `.wasm`, `.so`, native binaries, or secrets.

## Pull requests

- Use conventional PR titles: `feat:`, `fix:`, `perf:`, `docs:`, `refactor:`, `test:`, or `chore:`.
- Include the exact verification commands that you ran.
- When you report performance changes, include CPU details, model name, input shape, and before/after timings on the same host.
- Report Blood compiler bugs separately with `blood --version`.

## License

Contributions are licensed under the [MIT License](LICENSE).
