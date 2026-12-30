# bonnx (Python SDK)

Zero-dependency Python (`ctypes`, stdlib only) SDK for [bonnx](https://bonnx.ponraaj.com), a pure-Blood ONNX runtime.

Prebuilt platform wheels bundle `libbonnx.so` / `libbonnx.dylib` directly inside the wheel (no separate native install required on Linux x86-64/ARM64 glibc 2.28+ or macOS 15+ ARM64).

## Install

```sh
pip install bonnx
```

## Usage

```python
import bonnx

# Single-file .bonnx bundle (accepts a path or bytes)
with bonnx.Embedder.open("minilm.bonnx") as emb:
    vec = emb.embed("Hello, bonnx!")
    hits = emb.search("hello", corpus_floats, k=5)

# Separate model + tokenizer (+ optional external weights)
with bonnx.Embedder.open(model="model.onnx", tokenizer="tokenizer.json") as emb:
    batch = emb.embed_batch(["first", "second"])

# Cross-encoder reranker
with bonnx.Reranker.open("reranker.bonnx") as rr:
    scores = rr.score_batch("what is bonnx?", ["pure Blood ONNX runtime", "unrelated"])
```

### Custom shared library path

By default, `bonnx` loads the bundled `_lib/libbonnx.{so,dylib}` inside the wheel. To override it (for example when installing from sdist), set `BONNX_LIB=/path/to/libbonnx.so` or pass `lib_path=...`.

## License

[MIT](https://github.com/Ponraaj/bonnx/blob/main/LICENSE) © 2026 Ponraaj
