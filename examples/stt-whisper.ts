/**
 * Speech-to-Text using `Xenova/whisper-tiny.en` (encoder + merged KV-cached decoder).
 *
 * Run with Bun:
 *   bun run examples/stt-whisper.ts path/to/audio.wav
 */
import { readFileSync } from "node:fs";
import { decode, Session, Tensor } from "@ponraaj/bonnx-sdk";
import { computeLogMelSpectrogram, decodeWav, generateStream, resampleAudio } from "@ponraaj/bonnx-sdk/pipelines";

const wavPath = process.argv[2];
if (!wavPath) throw new Error("usage: bun run examples/stt-whisper.ts <audio.wav>");

const BASE = "https://huggingface.co/Xenova/whisper-tiny.en/resolve/main";
const [encBytes, decBytes, tokBytes] = await Promise.all([
  fetch(`${BASE}/onnx/encoder_model_quantized.onnx`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
  fetch(`${BASE}/onnx/decoder_model_merged_quantized.onnx`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
  fetch(`${BASE}/tokenizer.json`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
]);

const wav = decodeWav(new Uint8Array(readFileSync(wavPath)), true);
const pcm16k = resampleAudio(wav.samples, wav.sampleRate, 16000);
const mel = computeLogMelSpectrogram(pcm16k, { padToSamples: 480000 });

using enc = await Session.open(encBytes, { executionMode: "parallel" });
using dec = await Session.open(decBytes, { executionMode: "parallel" });

const encOut = enc.run({ input_features: Tensor.f32(mel.features, mel.shape) });
const hidden = encOut.last_hidden_state ?? Object.values(encOut)[0];

const ids: number[] = [];
for await (const id of generateStream(dec, {
  promptIds: [50257, 50362], // <|startoftranscript|><|notimestamps|>
  encoderHiddenStates: hidden,
  maxNewTokens: 64,
  temperature: 0,
  eosTokenIds: [50256],
})) {
  ids.push(id);
}
console.log(await decode(tokBytes, ids));
