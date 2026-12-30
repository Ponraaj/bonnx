/**
 * Zero-dependency, Web-Standard task helpers built on top of `Session` and
 * `tokenize`/`decode` for LLMs/SLMs, Speech-to-Text (STT), Text-to-Speech (TTS),
 * and classification models (vision, audio, tabular/ML).
 *
 * Works identically in browsers, Web Workers, Cloudflare Workers, Deno, Bun, and Node.js.
 *
 * @module @ponraaj/bonnx-sdk/pipelines
 */

import type { RunOptions, Tensor, TensorInfo, TensorInput } from "./wasm.ts";

/** Minimal session contract accepted by {@link generate}. */
export interface RunnableSession {
  readonly inputs: readonly TensorInfo[];
  readonly outputs: readonly TensorInfo[];
  run(inputs: Readonly<Record<string, TensorInput>>, opts?: RunOptions): Record<string, Tensor> | Promise<Record<string, Tensor>>;
}

/** Options controlling autoregressive token generation for causal or encoder-decoder LLMs / SLMs / STT. */
export interface GenerateOptions {
  /** Initial prompt (or decoder start) token IDs. */
  readonly promptIds: readonly number[];
  /** Maximum number of new tokens to emit (defaults to `64`). */
  readonly maxNewTokens?: number;
  /** Sampling temperature (`0` = greedy argmax, defaults to `0`). */
  readonly temperature?: number;
  /** Optional top-K token filter when `temperature > 0`. */
  readonly topK?: number;
  /** Token IDs that stop generation when sampled. */
  readonly eosTokenIds?: readonly number[];
  /** Optional encoder output tensor forwarded for encoder-decoder models (Whisper, T5, Moonshine). */
  readonly encoderHiddenStates?: TensorInput;
  /** Optional extra constant inputs passed on every step (e.g., `encoder_attention_mask`). */
  readonly extraInputs?: Readonly<Record<string, TensorInput>>;
  /** Optional deterministic RNG returning `[0, 1)`. */
  readonly random?: () => number;
  /** Optional `AbortSignal` to cancel generation between tokens. */
  readonly signal?: AbortSignal;
  /** Optional callback fired synchronously for each generated token ID (for streaming UIs). */
  readonly onToken?: (tokenId: number, step: number) => void;
}

/** Result returned by {@link generate}. */
export interface GenerateResult {
  /** Newly generated token IDs (excluding `promptIds`). */
  readonly generatedIds: readonly number[];
  /** Full sequence (`promptIds` concatenated with `generatedIds`). */
  readonly ids: readonly number[];
  /** Reason generation stopped. */
  readonly finishReason: "eos" | "length" | "aborted";
}

function sampleFromLogits(
  logits: Float32Array,
  temperature: number,
  topK: number | undefined,
  random: () => number,
): number {
  const n = logits.length;
  if (n === 0) throw new Error("bonnx pipelines: empty logits tensor");
  if (temperature <= 0) {
    let best = 0;
    let bestVal = logits[0];
    for (let i = 1; i < n; i++) {
      if (logits[i] > bestVal) {
        bestVal = logits[i];
        best = i;
      }
    }
    return best;
  }

  let candidates: number[];
  if (topK && topK > 0 && topK < n) {
    const idx = new Array<number>(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    idx.sort((a, b) => logits[b] - logits[a]);
    candidates = idx.slice(0, topK);
  } else {
    candidates = new Array<number>(n);
    for (let i = 0; i < n; i++) candidates[i] = i;
  }

  let maxLogit = -Infinity;
  for (const i of candidates) {
    const scaled = logits[i] / temperature;
    if (scaled > maxLogit) maxLogit = scaled;
  }
  const probs = new Float64Array(candidates.length);
  let sum = 0;
  for (let c = 0; c < candidates.length; c++) {
    const w = Math.exp(logits[candidates[c]] / temperature - maxLogit);
    probs[c] = w;
    sum += w;
  }
  const r = random() * sum;
  let acc = 0;
  for (let c = 0; c < candidates.length; c++) {
    acc += probs[c];
    if (r <= acc) return candidates[c];
  }
  return candidates[candidates.length - 1];
}

function lastStepLogits(tensor: Tensor): Float32Array {
  if (!(tensor.data instanceof Float32Array)) {
    throw new Error(`bonnx pipelines: expected f32 logits tensor, got '${tensor.dtype}'`);
  }
  const shape = tensor.shape;
  const vocabSize = shape[shape.length - 1];
  const offset = tensor.data.length - vocabSize;
  return tensor.data.subarray(offset, offset + vocabSize);
}

function emptyPastTensor(info: TensorInfo): TensorInput {
  // Replace dynamic sequence dimension (typically dim 2 on [batch, heads, seq, head_dim]) with 0
  const shape = info.shape.map((d, idx) => (d > 0 ? d : idx === 2 ? 0 : 1));
  const len = shape.reduce((a, b) => a * b, 1);
  return {
    dtype: info.dtype === "f16" ? "f16" : info.dtype === "bf16" ? "bf16" : "f32",
    shape,
    data: info.dtype === "f16" || info.dtype === "bf16" ? new Uint16Array(len) : new Float32Array(len),
  };
}

/**
 * Stream generated token IDs from any causal LLM / SLM or encoder-decoder ONNX
 * `Session` (or `WorkerSession`). Yields each token ID immediately after it is
 * sampled and returns {@link GenerateResult} when done. Supports early `break`
 * and `AbortSignal` cancellation without running extra steps.
 *
 * @example
 * ```ts
 * for await (const id of generateStream(sess, { promptIds, maxNewTokens: 64 })) {
 *   process.stdout.write(decode(tok, [id]));
 * }
 * ```
 */
export async function* generateStream(
  session: RunnableSession,
  options: GenerateOptions,
): AsyncGenerator<number, GenerateResult> {
  const maxNewTokens = options.maxNewTokens ?? 64;
  const temperature = options.temperature ?? 0;
  const random = options.random ?? Math.random;
  const eosSet = new Set(options.eosTokenIds ?? []);
  const inputNames = new Set(session.inputs.map((i) => i.name));
  const pastInfos = session.inputs.filter((i) => i.name.startsWith("past_key_values."));
  const hasKvCache = pastInfos.length > 0;

  let kvCache = new Map<string, TensorInput>();
  if (hasKvCache) {
    for (const info of pastInfos) kvCache.set(info.name, emptyPastTensor(info));
  }

  const ids = [...options.promptIds];
  const generatedIds: number[] = [];
  let finishReason: GenerateResult["finishReason"] = "length";

  for (let step = 0; step < maxNewTokens; step++) {
    if (options.signal?.aborted) {
      finishReason = "aborted";
      break;
    }

    const stepIds = hasKvCache && step > 0 ? [ids[ids.length - 1]] : ids;
    const totalLen = ids.length;
    const feeds: Record<string, TensorInput> = {};

    if (inputNames.has("input_ids")) {
      feeds.input_ids = {
        dtype: "i64",
        shape: [1, stepIds.length],
        data: BigInt64Array.from(stepIds, (v) => BigInt(v)),
      };
    }
    if (inputNames.has("attention_mask")) {
      feeds.attention_mask = {
        dtype: "i64",
        shape: [1, totalLen],
        data: new BigInt64Array(totalLen).fill(1n),
      };
    }
    if (inputNames.has("position_ids")) {
      const startPos = totalLen - stepIds.length;
      const pos = new BigInt64Array(stepIds.length);
      for (let i = 0; i < stepIds.length; i++) pos[i] = BigInt(startPos + i);
      feeds.position_ids = { dtype: "i64", shape: [1, stepIds.length], data: pos };
    }
    if (options.extraInputs) {
      for (const [k, v] of Object.entries(options.extraInputs)) feeds[k] = v;
    }
    if (options.encoderHiddenStates) {
      if (inputNames.has("encoder_hidden_states")) feeds.encoder_hidden_states = options.encoderHiddenStates;
      else if (inputNames.has("encoder_outputs")) feeds.encoder_outputs = options.encoderHiddenStates;
    }
    if (inputNames.has("use_cache_branch")) {
      feeds.use_cache_branch = { dtype: "bool", shape: [1], data: new Uint8Array([step > 0 ? 1 : 0]) };
    }
    if (hasKvCache) {
      for (const [k, v] of kvCache) feeds[k] = v;
    }

    const outputs = await session.run(feeds);
    const logitsTensor = outputs.logits ?? Object.values(outputs)[0];
    if (!logitsTensor) throw new Error("bonnx pipelines: model returned no outputs");

    if (hasKvCache) {
      const nextCache = new Map<string, TensorInput>(kvCache);
      for (const info of pastInfos) {
        const isEncoderKv = info.name.includes(".encoder.");
        if (step > 0 && isEncoderKv) continue; // cross-attention KV stays fixed after prefill
        const presentName = info.name.replace("past_key_values.", "present.");
        const next = outputs[presentName];
        if (next) nextCache.set(info.name, { dtype: next.dtype, shape: next.shape, data: next.data });
      }
      kvCache = nextCache;
    }

    const nextId = sampleFromLogits(lastStepLogits(logitsTensor), temperature, options.topK, random);
    ids.push(nextId);
    generatedIds.push(nextId);
    yield nextId;

    if (eosSet.has(nextId)) {
      finishReason = "eos";
      break;
    }
  }

  return { generatedIds, ids, finishReason };
}

/**
 * Run autoregressive decoding on any causal LLM / SLM or encoder-decoder ONNX
 * `Session` (or `WorkerSession`). Automatically wires `input_ids`, `attention_mask`,
 * `position_ids`, and `past_key_values.*` ↔ `present.*` KV cache tensors when declared.
 * Use {@link generateStream} for `for await` token streaming.
 */
export async function generate(
  session: RunnableSession,
  options: GenerateOptions,
): Promise<GenerateResult> {
  const gen = generateStream(session, options);
  let step = 0;
  while (true) {
    const next = await gen.next();
    if (next.done) return next.value;
    options.onToken?.(next.value, step++);
  }
}

// ---------------------------------------------------------------------------
// Audio helpers for Speech-to-Text (STT) & Text-to-Speech (TTS)
// ---------------------------------------------------------------------------

/** Decoded mono or multi-channel PCM audio buffer (`[-1, 1]` float32). */
export interface DecodedAudio {
  readonly sampleRate: number;
  readonly channels: number;
  readonly samples: Float32Array;
}

/**
 * Decode a PCM 16-bit integer or 32-bit IEEE float WAV file into normalized
 * `[-1, 1]` `Float32Array` samples (optionally downmixed to mono for STT models).
 */
export function decodeWav(bytes: Uint8Array, mono = true): DecodedAudio {
  if (bytes.byteLength < 44) throw new Error("bonnx audio: WAV buffer too short");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const tag = (off: number): string =>
    String.fromCharCode(bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") {
    throw new Error("bonnx audio: invalid RIFF/WAVE header");
  }

  let audioFormat = 0;
  let channels = 0;
  let sampleRate = 0;
  let bitsPerSample = 0;
  let dataOffset = -1;
  let dataSize = 0;

  let off = 12;
  while (off + 8 <= bytes.byteLength) {
    const chunkId = tag(off);
    const chunkSize = view.getUint32(off + 4, true);
    off += 8;
    if (chunkId === "fmt ") {
      audioFormat = view.getUint16(off, true);
      channels = view.getUint16(off + 2, true);
      sampleRate = view.getUint32(off + 4, true);
      bitsPerSample = view.getUint16(off + 14, true);
    } else if (chunkId === "data") {
      dataOffset = off;
      dataSize = Math.min(chunkSize, bytes.byteLength - off);
      break;
    }
    off += chunkSize + (chunkSize & 1);
  }

  if (dataOffset < 0 || channels === 0 || sampleRate === 0) {
    throw new Error("bonnx audio: missing fmt/data chunk in WAV");
  }

  const bytesPerSample = bitsPerSample / 8;
  const totalSamples = Math.floor(dataSize / bytesPerSample);
  let interleaved: Float32Array;
  if (audioFormat === 1 && bitsPerSample === 16) {
    interleaved = new Float32Array(totalSamples);
    for (let i = 0; i < totalSamples; i++) {
      interleaved[i] = view.getInt16(dataOffset + i * 2, true) / 32768;
    }
  } else if (audioFormat === 3 && bitsPerSample === 32) {
    interleaved = new Float32Array(totalSamples);
    for (let i = 0; i < totalSamples; i++) {
      interleaved[i] = view.getFloat32(dataOffset + i * 4, true);
    }
  } else {
    throw new Error(`bonnx audio: unsupported WAV format=${audioFormat} bits=${bitsPerSample}`);
  }

  if (!mono || channels === 1) {
    return { sampleRate, channels, samples: interleaved };
  }
  const frames = Math.floor(interleaved.length / channels);
  const out = new Float32Array(frames);
  for (let f = 0; f < frames; f++) {
    let sum = 0;
    for (let c = 0; c < channels; c++) sum += interleaved[f * channels + c];
    out[f] = sum / channels;
  }
  return { sampleRate, channels: 1, samples: out };
}

/**
 * Encode mono or interleaved `[-1, 1]` `Float32Array` PCM samples (e.g. from a
 * TTS ONNX vocoder) into a playable 16-bit PCM WAV byte buffer.
 */
export function encodeWav(samples: Float32Array, sampleRate: number, channels = 1): Uint8Array {
  const dataBytes = samples.length * 2;
  const out = new Uint8Array(44 + dataBytes);
  const view = new DataView(out.buffer);
  const writeStr = (off: number, s: string): void => {
    for (let i = 0; i < s.length; i++) out[off + i] = s.charCodeAt(i);
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * channels * 2, true);
  view.setUint16(32, channels * 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
  }
  return out;
}


/**
 * Linearly resample a mono `Float32Array` audio buffer (e.g., `48000 Hz` browser
 * microphone capture to `16000 Hz` for Whisper / Wav2Vec2 / Moonshine STT models).
 */
export function resampleAudio(samples: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate || samples.length === 0) return samples.slice();
  const ratio = fromRate / toRate;
  const outLen = Math.max(1, Math.round(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const src = i * ratio;
    const lo = Math.floor(src);
    const hi = Math.min(lo + 1, samples.length - 1);
    const t = src - lo;
    out[i] = samples[lo] * (1 - t) + samples[hi] * t;
  }
  return out;
}


/** Options for Whisper-compatible {@link computeLogMelSpectrogram}. */
export interface LogMelOptions {
  /** Input sample rate in Hz (defaults to `16000`). */
  readonly sampleRate?: number;
  /** Number of Mel frequency bands (`80` for Whisper v1/v2, `128` for v3; defaults to `80`). */
  readonly nMels?: number;
  /** FFT window size in samples (defaults to `400`, matching 25 ms at 16 kHz). */
  readonly nFft?: number;
  /** Hop length in samples (defaults to `160`, matching 10 ms at 16 kHz). */
  readonly hopLength?: number;
  /** Optional target sample count (e.g., `480000` for Whisper 30-second padding). */
  readonly padToSamples?: number;
}

/** Output tensor-ready log-Mel spectrogram (`[1, nMels, nFrames]`). */
export interface LogMelResult {
  readonly features: Float32Array;
  readonly shape: readonly [1, number, number];
  readonly nMels: number;
  readonly nFrames: number;
}

function hzToMelSlaney(hz: number): number {
  const fSp = 200 / 3;
  const minLogHz = 1000;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27;
  return hz >= minLogHz ? minLogMel + Math.log(hz / minLogHz) / logStep : hz / fSp;
}

function melToHzSlaney(mel: number): number {
  const fSp = 200 / 3;
  const minLogHz = 1000;
  const minLogMel = minLogHz / fSp;
  const logStep = Math.log(6.4) / 27;
  return mel >= minLogMel ? minLogHz * Math.exp(logStep * (mel - minLogMel)) : fSp * mel;
}

function buildSlaneyMelFilterbank(sampleRate: number, nFft: number, nMels: number): Float32Array {
  const nFreqs = Math.floor(nFft / 2) + 1;
  const weights = new Float32Array(nMels * nFreqs);
  const fMin = 0;
  const fMax = sampleRate / 2;
  const melMin = hzToMelSlaney(fMin);
  const melMax = hzToMelSlaney(fMax);

  const melPts = new Float64Array(nMels + 2);
  const hzPts = new Float64Array(nMels + 2);
  for (let i = 0; i < nMels + 2; i++) {
    melPts[i] = melMin + ((melMax - melMin) * i) / (nMels + 1);
    hzPts[i] = melToHzSlaney(melPts[i]);
  }

  for (let m = 0; m < nMels; m++) {
    const left = hzPts[m];
    const center = hzPts[m + 1];
    const right = hzPts[m + 2];
    const norm = 2 / (right - left);
    const rowOff = m * nFreqs;
    for (let k = 0; k < nFreqs; k++) {
      const freq = (k * sampleRate) / nFft;
      const up = (freq - left) / (center - left);
      const down = (right - freq) / (right - center);
      const v = Math.max(0, Math.min(up, down));
      weights[rowOff + k] = v * norm;
    }
  }
  return weights;
}

/**
 * Compute a Whisper-compatible Slaney log-Mel spectrogram from mono `Float32Array`
 * audio (`[-1, 1]`), ready to feed directly as `input_features` (`[1, nMels, nFrames]`).
 */
export function computeLogMelSpectrogram(
  pcm: Float32Array,
  options: LogMelOptions = {},
): LogMelResult {
  const sampleRate = options.sampleRate ?? 16000;
  const nMels = options.nMels ?? 80;
  const nFft = options.nFft ?? 400;
  const hopLength = options.hopLength ?? 160;
  const nFreqs = Math.floor(nFft / 2) + 1;
  const half = Math.floor(nFft / 2);

  // Pad or trim raw audio if requested (e.g., 480000 samples = 30 s for Whisper)
  let signal = pcm;
  if (options.padToSamples !== undefined && pcm.length !== options.padToSamples) {
    signal = new Float32Array(options.padToSamples);
    signal.set(pcm.length > options.padToSamples ? pcm.subarray(0, options.padToSamples) : pcm);
  }

  // Reflect-pad by nFft / 2 on both sides (matching torch.stft center=True)
  const paddedLen = signal.length + nFft;
  const padded = new Float32Array(paddedLen);
  padded.set(signal, half);
  for (let i = 0; i < half; i++) {
    const srcLeft = Math.min(signal.length - 1, half - i);
    const srcRight = Math.max(0, signal.length - 2 - i);
    padded[i] = srcLeft >= 0 ? signal[srcLeft] : 0;
    padded[half + signal.length + i] = signal[srcRight];
  }

  // Periodic Hann window
  const hann = new Float32Array(nFft);
  for (let n = 0; n < nFft; n++) hann[n] = 0.5 * (1 - Math.cos((2 * Math.PI * n) / nFft));

  // Precompute DFT basis for nFreqs × nFft
  const cosTable = new Float32Array(nFreqs * nFft);
  const sinTable = new Float32Array(nFreqs * nFft);
  for (let k = 0; k < nFreqs; k++) {
    const base = k * nFft;
    const step = (2 * Math.PI * k) / nFft;
    for (let n = 0; n < nFft; n++) {
      cosTable[base + n] = Math.cos(step * n);
      sinTable[base + n] = Math.sin(step * n);
    }
  }

  const melFilters = buildSlaneyMelFilterbank(sampleRate, nFft, nMels);
  const nFrames = Math.max(1, Math.floor((paddedLen - nFft) / hopLength));
  const features = new Float32Array(nMels * nFrames);
  const windowed = new Float32Array(nFft);
  const power = new Float32Array(nFreqs);

  let maxLog = -Infinity;
  for (let t = 0; t < nFrames; t++) {
    const off = t * hopLength;
    for (let n = 0; n < nFft; n++) windowed[n] = padded[off + n] * hann[n];
    for (let k = 0; k < nFreqs; k++) {
      const base = k * nFft;
      let re = 0;
      let im = 0;
      for (let n = 0; n < nFft; n++) {
        const w = windowed[n];
        re += w * cosTable[base + n];
        im -= w * sinTable[base + n];
      }
      power[k] = re * re + im * im;
    }
    for (let m = 0; m < nMels; m++) {
      const fBase = m * nFreqs;
      let sum = 0;
      for (let k = 0; k < nFreqs; k++) sum += melFilters[fBase + k] * power[k];
      const lv = Math.log10(Math.max(sum, 1e-10));
      features[m * nFrames + t] = lv;
      if (lv > maxLog) maxLog = lv;
    }
  }

  const floor = maxLog - 8.0;
  for (let i = 0; i < features.length; i++) {
    const clamped = features[i] < floor ? floor : features[i];
    features[i] = (clamped + 4.0) / 4.0;
  }

  return { features, shape: [1, nMels, nFrames], nMels, nFrames };
}

// ---------------------------------------------------------------------------
// Classification helpers for vision, audio, text, and tabular ML models
// ---------------------------------------------------------------------------

/** Ranked prediction entry returned by {@link topPredictions}. */
export interface Prediction {
  readonly index: number;
  readonly score: number;
  readonly label?: string;
}

/** Compute numerically stable softmax probabilities over a logits vector. */
export function softmax(logits: Float32Array): Float32Array {
  const n = logits.length;
  const out = new Float32Array(n);
  if (n === 0) return out;
  let max = logits[0];
  for (let i = 1; i < n; i++) if (logits[i] > max) max = logits[i];
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp(logits[i] - max);
    out[i] = e;
    sum += e;
  }
  for (let i = 0; i < n; i++) out[i] /= sum;
  return out;
}


/**
 * Convert raw classification logits into the top-K softmax-normalized predictions
 * with optional human-readable labels.
 */
export function topPredictions(
  logits: Float32Array,
  k = 5,
  labels?: readonly string[],
): Prediction[] {
  const probs = softmax(logits);
  const idx = Array.from({ length: probs.length }, (_, i) => i);
  idx.sort((a, b) => probs[b] - probs[a]);
  const want = Math.min(Math.max(0, k), probs.length);
  const out: Prediction[] = [];
  for (let i = 0; i < want; i++) {
    const id = idx[i];
    out.push({
      index: id,
      score: probs[id],
      ...(labels && labels[id] !== undefined ? { label: labels[id] } : {}),
    });
  }
  return out;
}
