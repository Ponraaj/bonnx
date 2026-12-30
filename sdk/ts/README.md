# @ponraaj/bonnx-sdk

TypeScript and Web-Standard WebAssembly SDK for [bonnx](https://bonnx.ponraaj.com), a pure-Blood ONNX runtime.

You do not need Blood installed to use this package or optimize `bonnx.wasm`.

## Install

```sh
npm install @ponraaj/bonnx-sdk
```

`wasmshake@^0.10.4` is listed under `optionalDependencies`. The runtime SDK entry points have zero runtime dependencies.

## Entry points

| Import | Purpose |
| --- | --- |
| `@ponraaj/bonnx-sdk` | Native (`bun:ffi`) on Bun and Wasm elsewhere (`Embedder`, `Reranker`, `Session`, `Tensor`). |
| `@ponraaj/bonnx-sdk/wasm` | Web-Standard Wasm API with zero Node/Bun imports. |
| `@ponraaj/bonnx-sdk/hub` | Hugging Face Hub loader with `hfBrowserCache`, `hfR2Cache`, `hfCacheApi`, and `hfMemoryCache`. |
| `@ponraaj/bonnx-sdk/worker` | Off-main-thread browser Web Worker RPC client (`createBonnxWorker`, `exposeBonnxWorker`). |
| `@ponraaj/bonnx-sdk/pipelines` | Generic helpers for `generate`, `generateStream`, `decodeWav`, `encodeWav`, `resampleAudio`, `computeLogMelSpectrogram`, `softmax`, and `topPredictions`. |
| `@ponraaj/bonnx-sdk/pack` | Build-time Wasm optimizer (`bonnx-pack`, `packBonnx`, `bonnxPlugin`). |

## Choosing a Wasm module

| Module | Size (gz) | Use when |
| --- | ---: | --- |
| `bonnx_embed.wasm` | `~387 KiB` | You run WordPiece embedding models only. |
| `bonnx.wasm` | `~1.67 MiB` | You need all 235 ONNX ops, all tokenizers, and inspect/check exports. |
| `bonnx-pack` output | `37–231 KiB` | You want one tailored `bonnx.wasm` for your exact model files. |

## Usage

### Embeddings and reranking

```ts
import { Embedder, Reranker } from "@ponraaj/bonnx-sdk";

using emb = await Embedder.open(bundleBytes);
const vec = emb.embed("Hello, bonnx!");
const hits = emb.search("hello", corpus, 5);

using rr = await Reranker.open({ model, tokenizer });
const scores = rr.scoreBatch("what is bonnx?", ["pure Blood ONNX runtime", "unrelated"]);
```

### Generic ONNX sessions

```ts
import { createBonnx, Tensor } from "@ponraaj/bonnx-sdk";

const bx = createBonnx({ executionMode: "parallel" });
using session = await bx.openSession(modelBytes);
console.log(session.inputNames, session.outputNames, session.input("x"));
const out = session.run(
  { x: Tensor.f32(pixels, [1, 1, 3, 3]) },
  { outputs: ["y"] },
);
```

All 28 ONNX v1.24 dense dtypes are supported in `Tensor` and `tensor_pack`. For container inputs or outputs (`Sequence`, `Map`, `Optional`, `Strings`), call `session.runValues(values)`.

### Hugging Face Hub

```ts
import { Embedder, Reranker, Session } from "@ponraaj/bonnx-sdk";

using emb = await Embedder.fromHub("Xenova/all-MiniLM-L6-v2", { dtype: "q8" });
const vec = emb.embed("Hello from Hugging Face!");

using rr = await Reranker.fromHub("Xenova/ms-marco-MiniLM-L-6-v2");
const score = rr.score("what is bonnx?", "pure Blood ONNX runtime");

using sess = await Session.fromHub("owner/vision-onnx-repo");
```

### Pipelines (`@ponraaj/bonnx-sdk/pipelines`)

```ts
import { Bonnx } from "@ponraaj/bonnx-sdk/wasm";
import { generateStream, decodeWav, encodeWav, resampleAudio, computeLogMelSpectrogram, topPredictions } from "@ponraaj/bonnx-sdk/pipelines";

const bx = await Bonnx.load(wasmModule);
const promptIds = bx.tokenize(tokenizerBytes, "Explain WebAssembly:");
using llm = bx.open(llmModelBytes);
for await (const id of generateStream(llm, {
  promptIds,
  maxNewTokens: 48,
  temperature: 0,
  eosTokenIds: [2],
})) {
  process.stdout.write(bx.decode(tokenizerBytes, [id]));
}

const wav = decodeWav(wavBytes);
const pcm16k = resampleAudio(wav.samples, wav.sampleRate, 16000);
const mel = computeLogMelSpectrogram(pcm16k, { padToSamples: 480000 });
const outWav = encodeWav(vocoderSamples, 24000);
const top5 = topPredictions(logits, 5, labels);
```

Model-specific inputs (for example Kokoro voice-style tensors) pass directly to `session.run(feeds)` without wrapper helpers.

### Browser Web Worker (`@ponraaj/bonnx-sdk/worker`)

```ts
// bonnx.worker.ts
import { exposeBonnxWorker } from "@ponraaj/bonnx-sdk/worker";
exposeBonnxWorker("/bonnx_embed.wasm");

// main.ts
import { createBonnxWorker } from "@ponraaj/bonnx-sdk/worker";
const worker = createBonnxWorker(
  new Worker(new URL("./bonnx.worker.ts", import.meta.url), { type: "module" }),
);
const emb = await worker.openEmbedderFromHub("Xenova/all-MiniLM-L6-v2", { dtype: "q8" });
const vec = await emb.embed("Runs off the main thread.");
await emb.close();
```

### Build-time Wasm shrinking (`bonnx-pack`)

`bonnx-pack` uses in-process `wasmshake@0.10.4` by default. It needs no native binary installation.

```sh
# Safe mode (default): drops unused functions and cold .data
npx bonnx-pack ./embed.bonnx -o ./dist/bonnx

# Aggressive mode: also prunes unvisited branches
npx bonnx-pack ./vision.onnx --mode aggressive -o ./dist/bonnx

# Fail-stop verification: disables data GC, --opt, and ICF, then runs verify-shake
npx bonnx-pack ./add.onnx --verify-shake -o ./dist/bonnx
```

`--reorder-funcs` is off by default because it can increase gzip size. Pass `--reorder-funcs` to opt in.

```ts
import { bonnxPlugin } from "@ponraaj/bonnx-sdk/pack";

export default {
  plugins: [
    bonnxPlugin({
      models: ["./embed.bonnx"],
      outDir: "./dist/bonnx",
      mode: "safe",
    }),
  ],
};
```
