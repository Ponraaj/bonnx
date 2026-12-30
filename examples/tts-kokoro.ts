/**
 * Text-to-Speech using `onnx-community/Kokoro-82M-v1.0-ONNX` (24 kHz, zero espeak-ng).
 *
 * Run with Bun:
 *   bun add @ponraaj/bonnx-sdk phonemize
 *   bun run examples/tts-kokoro.ts
 */
import { writeFileSync } from "node:fs";
import { Session, Tensor } from "@ponraaj/bonnx-sdk";
import { encodeWav } from "@ponraaj/bonnx-sdk/pipelines";
import { phonemize } from "phonemize";

const BASE = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main";
const [modelBytes, tokJson, voiceBytes] = await Promise.all([
  fetch(`${BASE}/onnx/model_quantized.onnx`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
  fetch(`${BASE}/tokenizer.json`).then((r) => r.json()) as Promise<{ model: { vocab: Record<string, number> } }>,
  fetch(`${BASE}/voices/af_heart.bin`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
]);

const ipa = phonemize("Hello world from bonnx!")
  .replaceAll("\u026b", "l")
  .replaceAll("\u025d", "\u025c\u0279")
  .replaceAll("g", "\u0261");

const vocab = tokJson.model.vocab;
const tokenIds = [...ipa].map((ch) => vocab[ch]).filter((id): id is number => id !== undefined).slice(0, 509);
const inputIds = BigInt64Array.from([0, ...tokenIds, 0], (v) => BigInt(v));
const style = new Float32Array(voiceBytes.slice(tokenIds.length * 256 * 4, (tokenIds.length + 1) * 256 * 4).buffer);

using sess = await Session.open(modelBytes, { executionMode: "parallel" });
const out = sess.run({
  input_ids: Tensor.i64(inputIds, [1, inputIds.length]),
  style: Tensor.f32(style, [1, 256]),
  speed: Tensor.f32([1.0], [1]),
});
const wav = encodeWav(out.waveform.data as Float32Array, 24000);
writeFileSync("kokoro.wav", wav);
console.log(`wrote kokoro.wav (${wav.byteLength} bytes)`);
