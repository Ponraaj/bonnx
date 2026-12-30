# bonnx Agent Notes

`bonnx` is a pure-Blood ONNX runtime, tokenizer suite, model runner,
CLI, C/Wasm ABI, and SDK workspace.

## Always use the Blood skill

Before editing `.blood` files, running Blood tests, or making claims about
Blood syntax/APIs, read [.agents/skills/blood/SKILL.md](.agents/skills/blood/SKILL.md)
and verify signatures with the compiler:

- `.agents/skills/blood/references/language.md`
- `.agents/skills/blood/references/errors.md`
- `.agents/skills/blood/references/traps.md`
- `.agents/skills/blood/std.sig` and `.agents/skills/blood/pkg.sig`
- `blood guide <topic>`, `blood map --sig 'pkg.*'`, `blood show --sig SYM`

Do not guess Blood syntax or stdlib/package signatures from memory.

## Toolchain

- `~/.blood/bin/blood` (on `PATH` in interactive shells).
- `workspace.blood` intentionally leaves `toolchain` unpinned so the workspace uses the active installed Blood compiler.
- If a shell lacks Blood on `PATH`, run `export PATH="$HOME/.blood/bin:$PATH"`.

## Workflow & constraints

- Inner loop: `blood test --engine native --timeout 30`.
- Finish gate: `blood check --format=compact`, `blood test`, `blood lint`, and
  `blood build` for affected binaries/libraries.
- Pure Blood implementation — zero C sources, zero external C libraries.
  `ffi: Ffi { symbols: ["bonnx_*"] }` in `packages/lib/package.blood` is only
  for Blood's `@export` symbol table.
- Keep `wasm32-wasip1` (`MemFs` + `Cache.Memory`) and zero-import
  `wasm32-unknown-unknown` (`bonnx.wasm` and `bonnx_embed.wasm`) green.
- Prefer explicit ownership, `Option`, `fails`, `needs`, `std.simd`, and
  `BufferPool` recycling over hidden clones.
- Tests live in sibling `*_tests.blood` files; add `pkg/verify` properties for
  numeric kernels.
- Never commit `.blood/`, build artifacts, `.onnx`, `.bonnx`, or secrets.
- Record Blood compiler issues separately from `bonnx` bugs with
  `blood --version`.

## Examples

For specific runtime scenarios, refer to the runnable examples in `examples/`
instead of putting heavy models into the docs playground:

| Scenario | Path |
| --- | --- |
| Cloudflare Workers embeddings & search | `examples/cf-worker/` |
| Browser Web Worker RPC (`@ponraaj/bonnx-sdk/worker`) | `examples/browser-worker/` |
| Kokoro-82M 24 kHz TTS (pure-JS `phonemize`, zero `espeak-ng`) | `examples/tts-kokoro.ts` |
| Whisper STT (`whisper-tiny.en` encoder + KV-cached decoder) | `examples/stt-whisper.ts` |
| Streaming LLM / SLM with KV cache (`llama2.c-stories15M`) | `examples/llm-stream.ts` |
| Zero-dependency Python SDK (`Runtime`, `Session`, `Tensor.empty`) | `examples/python-session.py` |
