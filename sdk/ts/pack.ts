#!/usr/bin/env bun
/**
 * Deterministic, zero-Blood build-time Wasm optimizer for `bonnx`.
 *
 * Takes your app's ONNX / `.bonnx` model file(s), runs a deterministic dry-run
 * against prebuilt `bonnx.wasm` via `wasmshake`, strips unused operators,
 * functions, and `.data`, and emits ONE self-contained `bonnx.wasm` verified
 * for exact numerical parity — no Blood compiler and no manual export lists.
 *
 * For general-purpose embedding deployments without tracing, prefer the
 * prebuilt `bonnx_embed.wasm` (`~387 KiB` gz) directly.
 *
 * Modes:
 *   - `"safe"` (default): removes unused functions and cold `.data` while
 *     keeping branch logic inside live functions.
 *   - `"aggressive"`: also prunes unvisited `if`/`else`/`br_table` arms
 *     (`--prune-cold-blocks`) for tightly bounded workloads (e.g., fixed-shape CNNs).
 *
 * @example
 * ```sh
 * bonnx-pack ./embed.bonnx -o ./dist/bonnx
 * bonnx-pack ./embed.bonnx ./rerank.onnx --tokenizer ./tokenizer.json -o ./dist/bonnx
 * bonnx-pack ./vision.onnx --mode aggressive -o ./dist/bonnx
 * ```
 *
 * @module @ponraaj/bonnx-sdk/pack
 */

import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import { gzipSync } from "node:zlib";
import { Bonnx, type TensorArray, type TensorDType, type TensorInfo, type TensorInput } from "./wasm.ts";

/** Optimization aggressiveness mode for single-file Wasm output. */
export type PackMode = "safe" | "aggressive";

/** Explicit model task override; defaults to `"auto"`. */
export type PackModelKind = "auto" | "embed" | "rerank" | "generic";

/** Single model entry accepted by {@link packBonnx}. */
export interface PackModelSpec {
  /** Path to `.onnx` (plain, `.gz`, or `.zst`) or `.bonnx` bundle. */
  readonly model: string;
  /** Optional path to HuggingFace `tokenizer.json`. */
  readonly tokenizer?: string;
  /** Optional external weight blob path referenced by `model`. */
  readonly external?: string;
  /** Optional task override (`"auto"` detects `.bonnx` meta and graph inputs). */
  readonly kind?: PackModelKind;
  /** Optional max token length override for embed/rerank dry-runs. */
  readonly maxLength?: number;
}

/** Options for {@link packBonnx} and {@link bonnxPlugin}. */
export interface PackOptions {
  /** One or more model paths or explicit {@link PackModelSpec} entries. */
  readonly models: readonly (string | PackModelSpec)[];
  /** Output directory receiving `bonnx.wasm` and `manifest.json`. */
  readonly outDir: string;
  /** `"safe"` (default) or `"aggressive"` (also prunes cold branches). */
  readonly mode?: PackMode;
  /** Optional path to prebuilt `bonnx.wasm`. */
  readonly wasmPath?: string;
  /** Optional path to the `wasmshake` binary. */
  readonly wasmshakePath?: string;
  /** Optional custom workload module exporting `default async function(bx: Bonnx): Promise<unknown>`. */
  readonly workloadPath?: string;
  /** Re-run the deterministic workload against the output to verify parity (default `true`). */
  readonly verify?: boolean;
  /** Reorder functions (default `false`; disabled in wasmshake 0.10.3+ as it can grow gzip size). */
  readonly reorderFuncs?: boolean;
  /** Run `wasmshake verify-shake` fail-stop verification against the original Wasm (default `false`). */
  readonly verifyShake?: boolean;
}

/** Machine-readable manifest written to `<outDir>/manifest.json`. */
export interface PackManifest {
  readonly schema: "bonnx/pack/v2";
  readonly mode: PackMode;
  readonly origBytes: number;
  readonly origGzipBytes: number;
  readonly outputFile: string;
  readonly outputBytes: number;
  readonly outputGzipBytes: number;
  readonly origFuncs: number;
  readonly keptFuncs: number;
  readonly verified: boolean;
  readonly failStopVerified?: boolean;
  readonly engine: "native" | "wasm";
  readonly maxDiff: number;
  readonly models: readonly {
    readonly file: string;
    readonly kind: Exclude<PackModelKind, "auto">;
  }[];
  readonly elapsedMs: number;
}

/** Return value of {@link packBonnx}. */
export interface PackResult {
  readonly outDir: string;
  readonly manifest: PackManifest;
}

interface WasmShakeTrace {
  readonly executed_funcs: number[];
  readonly data_trace?: {
    readonly min: number;
    readonly max: number;
    readonly block_size: number;
    readonly num_blocks: number;
    readonly touched_blocks: number[];
  };
  readonly block_trace?: {
    readonly min_func: number;
    readonly min_arm: number;
    readonly num_sites: number;
    readonly executed_sites: number[];
  };
}

interface InstrumentedExports {
  __wasmshake_num_funcs(): number;
  __wasmshake_get_mask(word: number): bigint | number;
  __wasmshake_data_num_blocks?(): number;
  __wasmshake_get_data_mask?(word: number): bigint | number;
  __wasmshake_data_min?(): number;
  __wasmshake_data_max?(): number;
  __wasmshake_data_block_size?(): number;
  __wasmshake_num_blocks?(): number;
  __wasmshake_get_block_mask?(word: number): bigint | number;
  __wasmshake_block_min_func?(): number;
  __wasmshake_block_min_arm?(): number;
}

const SAMPLE_TEXTS = [
  "Hello world!",
  "BONNX runs ONNX models in WebAssembly, 12345 — fast & portable.",
  "query: what is zero-dependency edge inference? (v1.0, 2026)",
  "café naïve résumé 日本語 🚀 [brackets] $100 / 50%",
  "",
  "a",
  "The quick brown fox jumps over the lazy dog while testing tokenizer edge cases: [CLS] {a:1} $9.99 / 50%.",
] as const;

const SAMPLE_QUERIES = [
  "what is bonnx",
  "Query with CAPS, digits 42, and punctuation!",
] as const;

const SAMPLE_DOCS = [
  "bonnx is a pure-Blood ONNX runtime with zero-import WebAssembly output.",
  "Unrelated pasta recipe with tomatoes, garlic, and olive oil.",
  "café naïve résumé 123 🚀 (test) [x]",
] as const;

const ONNX_CODE_TO_DTYPE: Readonly<Record<number, TensorDType>> = {
  1: "f32",
  2: "u8",
  3: "i8",
  4: "u16",
  5: "i16",
  6: "i32",
  7: "i64",
  9: "bool",
  10: "f16",
  11: "f64",
  12: "u32",
  13: "u64",
  16: "bf16",
  17: "f8e4m3fn",
  18: "f8e4m3fnuz",
  19: "f8e5m2",
  20: "f8e5m2fnuz",
};

function readSdkVersion(): string {
  try {
    const here = dirname(fileURLToPath(import.meta.url));
    const pkg = JSON.parse(readFileSync(resolve(here, "package.json"), "utf8")) as { version?: string };
    if (typeof pkg.version === "string" && pkg.version.length > 0) return pkg.version;
  } catch {
    // Fall back to latest release tag if package.json is unavailable.
  }
  return "";
}

function findLocalWasmPath(override?: string): string | null {
  const here = dirname(fileURLToPath(import.meta.url));
  const version = readSdkVersion();
  const candidates = [
    override,
    process.env.BONNX_WASM,
    resolve(process.cwd(), "bonnx.wasm"),
    resolve(here, "../../bonnx.wasm"),
    resolve(here, "../../dist/bonnx.wasm"),
    resolve(here, "../bonnx.wasm"),
    version ? join(homedir(), `.cache/bonnx/v${version}/bonnx.wasm`) : "",
    join(homedir(), ".cache/bonnx/bonnx.wasm"),
  ].filter((v): v is string => typeof v === "string" && v.length > 0);
  for (const c of candidates) {
    if (existsSync(c)) return resolve(c);
  }
  return null;
}

async function resolveWasmPath(override?: string): Promise<string> {
  const local = findLocalWasmPath(override);
  if (local) return local;
  if (override) {
    throw new Error(`bonnx-pack: specified --wasm path does not exist: ${override}`);
  }
  if (process.env.BONNX_NO_DOWNLOAD === "1") {
    throw new Error(
      "bonnx-pack: could not locate bonnx.wasm (downloads disabled via BONNX_NO_DOWNLOAD=1); pass --wasm <path> or set BONNX_WASM",
    );
  }
  const version = readSdkVersion();
  const url =
    process.env.BONNX_WASM_URL ??
    (version
      ? `https://github.com/Ponraaj/bonnx/releases/download/v${version}/bonnx.wasm`
      : "https://github.com/Ponraaj/bonnx/releases/latest/download/bonnx.wasm");
  const cacheDir = join(homedir(), version ? `.cache/bonnx/v${version}` : ".cache/bonnx");
  const dest = join(cacheDir, "bonnx.wasm");
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(
      `bonnx-pack: could not locate bonnx.wasm locally and failed to download ${url} (HTTP ${res.status}); pass --wasm <path> or set BONNX_WASM`,
    );
  }
  const bytes = new Uint8Array(await res.arrayBuffer());
  if (bytes.byteLength < 8 || bytes[0] !== 0x00 || bytes[1] !== 0x61 || bytes[2] !== 0x73 || bytes[3] !== 0x6d) {
    throw new Error(`bonnx-pack: downloaded file from ${url} is not a valid WebAssembly binary`);
  }
  mkdirSync(cacheDir, { recursive: true });
  const tmp = `${dest}.${process.pid}.tmp`;
  writeFileSync(tmp, bytes);
  renameSync(tmp, dest);
  return dest;
}

function findNativeWasmShake(override?: string): string | null {
  const nativeCandidates = [
    override,
    process.env.WASMSHAKE,
    join(homedir(), ".cache/bonnx/wasmshake"),
    join(homedir(), ".local/bin/wasmshake"),
  ].filter((v): v is string => typeof v === "string" && v.length > 0);
  for (const c of nativeCandidates) {
    if (existsSync(c)) return resolve(c);
  }
  const probe = spawnSync("which", ["wasmshake"], { encoding: "utf8" });
  if (probe.status === 0) {
    const p = probe.stdout.trim();
    if (p && existsSync(p) && !p.endsWith(".mjs") && !p.includes("node_modules")) return p;
  }
  return null;
}

interface WasmShakeInProcessModule {
  instrumentWasmInProcess(
    wasmBytes: Uint8Array,
    options?: { traceData?: boolean; dataBlockSize?: number; traceBlocks?: boolean },
  ): { bytes: Uint8Array; report: { numFuncs: number } };
  shakeWasmInProcess(
    wasmBytes: Uint8Array,
    options?: {
      profile?: WasmShakeTrace;
      gcDataProfile?: boolean;
      trimDataZeros?: boolean;
      opt?: boolean;
      icf?: "safe" | "all" | "none" | boolean;
      trapStub?: boolean;
      pruneColdBlocks?: boolean;
      reorderFuncs?: boolean;
      stripCustom?: boolean;
    },
  ): { bytes: Uint8Array };
  verifyShakeInProcess?(
    origBytes: Uint8Array,
    shakenBytes: Uint8Array,
  ): { ok: true } | { ok: false; reason: string };
}

async function loadInProcessWasmShake(): Promise<WasmShakeInProcessModule> {
  try {
    return (await import("wasmshake")) as unknown as WasmShakeInProcessModule;
  } catch {
    throw new Error(
      "bonnx-pack: could not locate 'wasmshake' (native binary or npm package); install 'wasmshake@^0.10.4', pass --wasmshake <path>, or set WASMSHAKE",
    );
  }
}

function isBundleBytes(bytes: Uint8Array): boolean {
  return bytes.length >= 4 && bytes[0] === 0x42 && bytes[1] === 0x4f && bytes[2] === 0x4e && bytes[3] === 0x58;
}

function makeSyntheticTensor(info: TensorInfo): TensorInput {
  const dtype: TensorDType =
    info.dtype !== "unknown" && info.dtype !== "string" && info.dtype !== "complex64" && info.dtype !== "complex128"
      ? info.dtype
      : (ONNX_CODE_TO_DTYPE[info.onnxDtype] ?? "f32");
  const shape = info.shape.length === 0 ? [1] : info.shape.map((d) => (d > 0 ? d : 1));
  let total = 1;
  for (const d of shape) total *= d;
  const len = Math.max(1, Math.min(total, 1_048_576));
  let data: TensorArray;
  switch (dtype) {
    case "f32": {
      const a = new Float32Array(len);
      for (let i = 0; i < len; i++) a[i] = ((i % 17) - 8) * 0.125;
      data = a;
      break;
    }
    case "f64": {
      const a = new Float64Array(len);
      for (let i = 0; i < len; i++) a[i] = ((i % 17) - 8) * 0.125;
      data = a;
      break;
    }
    case "i64": {
      const a = new BigInt64Array(len);
      a.fill(info.name.includes("mask") ? 1n : 0n);
      if (info.name.includes("id") && len >= 2) {
        a[0] = 1n;
        a[len - 1] = 2n;
      }
      data = a;
      break;
    }
    case "u64":
      data = new BigUint64Array(len);
      break;
    case "i32": {
      const a = new Int32Array(len);
      a.fill(info.name.includes("mask") ? 1 : 0);
      data = a;
      break;
    }
    case "u32":
      data = new Uint32Array(len);
      break;
    case "i16":
      data = new Int16Array(len);
      break;
    case "u16":
    case "f16":
    case "bf16":
      data = new Uint16Array(len);
      break;
    case "i8":
      data = new Int8Array(len);
      break;
    case "bool": {
      const a = new Uint8Array(len);
      a.fill(1);
      data = a;
      break;
    }
    default:
      data = new Uint8Array(len);
  }
  return { dtype, shape, data };
}

interface LoadedModel {
  readonly file: string;
  readonly modelBytes: Uint8Array;
  readonly tokenizerBytes?: Uint8Array;
  readonly external?: { readonly name: string; readonly data: Uint8Array };
  readonly kind: PackModelKind;
  readonly maxLength: number;
}

function resolveModelKind(bx: Bonnx, m: LoadedModel): Exclude<PackModelKind, "auto"> {
  if (m.kind !== "auto") return m.kind;
  if (isBundleBytes(m.modelBytes)) {
    const meta = bx.meta(m.modelBytes);
    if (meta.kind === "embed") return "embed";
    if (meta.kind === "rerank") return "rerank";
    return "generic";
  }
  if (m.tokenizerBytes) {
    const name = basename(m.file).toLowerCase();
    if (name.includes("rerank") || name.includes("marco") || name.includes("cross")) return "rerank";
    return "embed";
  }
  return "generic";
}

function toNumericSnapshot(value: unknown): number[] {
  const out: number[] = [];
  if (value instanceof Float32Array || value instanceof Float64Array) {
    for (let i = 0; i < value.length; i++) out.push(value[i]);
  } else if (value instanceof BigInt64Array || value instanceof BigUint64Array) {
    for (let i = 0; i < value.length; i++) out.push(Number(value[i]));
  } else if (ArrayBuffer.isView(value)) {
    const bytes = value as Uint8Array | Int8Array | Int16Array | Uint16Array | Int32Array | Uint32Array;
    for (let i = 0; i < bytes.length; i++) out.push(bytes[i]);
  } else if (typeof value === "number") {
    out.push(value);
  } else if (Array.isArray(value)) {
    for (const item of value) out.push(...toNumericSnapshot(item));
  } else if (value && typeof value === "object") {
    for (const v of Object.values(value)) out.push(...toNumericSnapshot(v));
  }
  return out;
}

async function runDeterministicWorkload(
  bx: Bonnx,
  models: readonly LoadedModel[],
  resolvedKinds: { file: string; kind: Exclude<PackModelKind, "auto"> }[],
  workloadPath?: string,
): Promise<number[]> {
  const snapshot: number[] = [];
  const recordKinds = resolvedKinds.length === 0;

  for (const m of models) {
    const kind = resolveModelKind(bx, m);
    if (recordKinds) resolvedKinds.push({ file: basename(m.file), kind });
    const input = isBundleBytes(m.modelBytes)
      ? m.modelBytes
      : m.tokenizerBytes
        ? { model: m.modelBytes, tokenizer: m.tokenizerBytes, ...(m.external ? { external: m.external } : {}) }
        : undefined;

    if (kind === "embed" && input) {
      using emb = bx.embedder(input, m.maxLength);
      const single = emb.embed(SAMPLE_TEXTS[0]);
      const batch = emb.embedBatch(SAMPLE_TEXTS);
      const hits = emb.search("bonnx edge inference", batch, Math.min(3, SAMPLE_TEXTS.length));
      snapshot.push(...toNumericSnapshot(single), hits.length > 0 ? hits[0].score : 0);
    } else if (kind === "rerank" && input) {
      using rr = bx.reranker(input, m.maxLength);
      for (const q of SAMPLE_QUERIES) {
        const scores = rr.scoreBatch(q, SAMPLE_DOCS);
        snapshot.push(...toNumericSnapshot(scores));
      }
      snapshot.push(rr.score(SAMPLE_QUERIES[0], SAMPLE_DOCS[0]));
    } else {
      const rawInput = m.external
        ? { model: m.modelBytes, external: m.external }
        : m.modelBytes;
      using s = bx.open(rawInput);
      const feeds: Record<string, TensorInput> = {};
      for (const info of s.inputs) feeds[info.name] = makeSyntheticTensor(info);
      const outputs = s.run(feeds);
      for (const key of Object.keys(outputs).sort()) {
        snapshot.push(...toNumericSnapshot(outputs[key].data));
      }
    }
  }

  if (workloadPath) {
    const mod = (await import(pathToFileURL(resolve(workloadPath)).href)) as {
      default?: (runtime: Bonnx) => Promise<unknown> | unknown;
    };
    if (typeof mod.default !== "function") {
      throw new Error(`bonnx-pack: workload ${workloadPath} must export a default function(bx)`);
    }
    const result = await mod.default(bx);
    if (result !== undefined) snapshot.push(...toNumericSnapshot(result));
  }

  return snapshot;
}

function readMaskBits(count: number, getWord: (wordIdx: number) => bigint | number): number[] {
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    const word = BigInt(getWord(i >>> 6));
    if ((word & (1n << BigInt(i & 63))) !== 0n) out.push(i);
  }
  return out;
}

function extractTrace(exports: InstrumentedExports): { numFuncs: number; trace: WasmShakeTrace } {
  const numFuncs = exports.__wasmshake_num_funcs() >>> 0;
  const executed_funcs = readMaskBits(numFuncs, (w) => exports.__wasmshake_get_mask(w));
  const trace: {
    executed_funcs: number[];
    data_trace?: WasmShakeTrace["data_trace"];
    block_trace?: WasmShakeTrace["block_trace"];
  } = { executed_funcs };

  if (
    exports.__wasmshake_data_num_blocks &&
    exports.__wasmshake_get_data_mask &&
    exports.__wasmshake_data_min &&
    exports.__wasmshake_data_max &&
    exports.__wasmshake_data_block_size
  ) {
    const numBlocks = exports.__wasmshake_data_num_blocks() >>> 0;
    const touched_blocks = readMaskBits(numBlocks, (w) => exports.__wasmshake_get_data_mask!(w));
    trace.data_trace = {
      min: exports.__wasmshake_data_min() >>> 0,
      max: exports.__wasmshake_data_max() >>> 0,
      block_size: exports.__wasmshake_data_block_size() >>> 0,
      num_blocks: numBlocks,
      touched_blocks,
    };
  }

  if (
    exports.__wasmshake_num_blocks &&
    exports.__wasmshake_get_block_mask &&
    exports.__wasmshake_block_min_func &&
    exports.__wasmshake_block_min_arm
  ) {
    const numSites = exports.__wasmshake_num_blocks() >>> 0;
    const executed_sites = readMaskBits(numSites, (w) => exports.__wasmshake_get_block_mask!(w));
    trace.block_trace = {
      min_func: exports.__wasmshake_block_min_func() >>> 0,
      min_arm: exports.__wasmshake_block_min_arm() >>> 0,
      num_sites: numSites,
      executed_sites,
    };
  }

  return { numFuncs, trace };
}

function maxAbsDiff(a: readonly number[], b: readonly number[]): number {
  if (a.length !== b.length) {
    throw new Error(`bonnx-pack: verification length mismatch (${a.length} vs ${b.length})`);
  }
  let max = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    if (Number.isNaN(x) && Number.isNaN(y)) continue;
    const d = Math.abs(x - y);
    if (d > max) max = d;
  }
  return max;
}

/**
 * Deterministically optimize `bonnx.wasm` into a single self-contained module
 * tailored to the provided model(s) — zero Blood compiler required.
 */
export async function packBonnx(options: PackOptions): Promise<PackResult> {
  const t0 = performance.now();
  const mode: PackMode = options.mode ?? "safe";
  const verify = options.verify ?? true;
  const wasmPath = await resolveWasmPath(options.wasmPath);
  const nativeBin = findNativeWasmShake(options.wasmshakePath);
  const inProc = nativeBin ? null : await loadInProcessWasmShake();
  const engine: "native" | "wasm" = nativeBin ? "native" : "wasm";
  const outDir = resolve(options.outDir);

  if (options.models.length === 0 && !options.workloadPath) {
    throw new Error("bonnx-pack: pass at least one model path or --workload");
  }

  const loadedModels: LoadedModel[] = options.models.map((entry) => {
    const spec: PackModelSpec = typeof entry === "string" ? { model: entry } : entry;
    const modelBytes = new Uint8Array(readFileSync(resolve(spec.model)));
    const tokenizerBytes = spec.tokenizer ? new Uint8Array(readFileSync(resolve(spec.tokenizer))) : undefined;
    const external = spec.external
      ? { name: basename(spec.external), data: new Uint8Array(readFileSync(resolve(spec.external))) }
      : undefined;
    return {
      file: spec.model,
      modelBytes,
      tokenizerBytes,
      external,
      kind: spec.kind ?? "auto",
      maxLength: spec.maxLength ?? 0,
    };
  });

  const origBytesBuf = readFileSync(wasmPath);
  const origGzipBytes = gzipSync(origBytesBuf, { level: 9 }).byteLength;
  const workDir = mkdtempSync(join(tmpdir(), "bonnx-pack-"));

  try {
    let instBytes: Uint8Array;
    if (nativeBin) {
      const instPath = join(workDir, "bonnx.inst.wasm");
      const instArgs = [
        "instrument",
        wasmPath,
        "-o",
        instPath,
        "--trace-data",
        "--data-block=64",
        "--quiet",
      ];
      if (mode === "aggressive") instArgs.push("--trace-blocks");
      const instProc = spawnSync(nativeBin, instArgs, { encoding: "utf8" });
      if (instProc.status !== 0) {
        throw new Error(`bonnx-pack: wasmshake instrument failed: ${instProc.stderr || instProc.stdout}`);
      }
      instBytes = readFileSync(instPath);
    } else {
      const instRes = inProc!.instrumentWasmInProcess(new Uint8Array(origBytesBuf), {
        traceData: true,
        dataBlockSize: 64,
        traceBlocks: mode === "aggressive",
      });
      instBytes = instRes.bytes;
    }

    const bx = await Bonnx.load(instBytes);
    const resolvedKinds: { file: string; kind: Exclude<PackModelKind, "auto"> }[] = [];
    const baselineSnapshot = await runDeterministicWorkload(bx, loadedModels, resolvedKinds, options.workloadPath);

    const { numFuncs, trace } = extractTrace(bx.exports as unknown as InstrumentedExports);

    mkdirSync(outDir, { recursive: true });
    const outputFile = "bonnx.wasm";
    const outputPath = join(outDir, outputFile);

    let outputBuf: Uint8Array;
    const gcDataProfile = !options.verifyShake;
    const runOpt = !options.verifyShake;
    const icfMode = options.verifyShake ? "none" : "safe";
    if (nativeBin) {
      const tracePath = join(workDir, "trace.json");
      writeFileSync(tracePath, JSON.stringify(trace));
      const shakeArgs = [
        "shake",
        wasmPath,
        "-o",
        outputPath,
        `--profile=${tracePath}`,
        "--on-cold=trap",
        "--trim-data-zeros",
        `--icf=${icfMode}`,
        "--strip-custom",
        "--report-json",
      ];
      if (runOpt) shakeArgs.push("--opt");
      if (gcDataProfile) shakeArgs.push("--gc-data-profile");
      if (options.reorderFuncs) shakeArgs.push("--reorder-funcs");
      if (mode === "aggressive") shakeArgs.push("--prune-cold-blocks");
      const shakeProc = spawnSync(nativeBin, shakeArgs, { encoding: "utf8" });
      if (shakeProc.status !== 0) {
        throw new Error(`bonnx-pack: wasmshake shake failed: ${shakeProc.stderr || shakeProc.stdout}`);
      }
      outputBuf = readFileSync(outputPath);
    } else {
      const shaken = inProc!.shakeWasmInProcess(new Uint8Array(origBytesBuf), {
        profile: trace,
        gcDataProfile,
        trimDataZeros: true,
        opt: runOpt,
        icf: icfMode,
        trapStub: true,
        pruneColdBlocks: mode === "aggressive",
        reorderFuncs: Boolean(options.reorderFuncs),
        stripCustom: true,
      });
      outputBuf = shaken.bytes;
      writeFileSync(outputPath, outputBuf);
    }

    let failStopVerified: boolean | undefined;
    if (options.verifyShake) {
      if (nativeBin) {
        const vsProc = spawnSync(nativeBin, ["verify-shake", wasmPath, outputPath], {
          encoding: "utf8",
        });
        if (vsProc.status !== 0) {
          throw new Error(`bonnx-pack: wasmshake verify-shake failed: ${vsProc.stderr || vsProc.stdout}`);
        }
        failStopVerified = true;
      } else if (inProc!.verifyShakeInProcess) {
        const res = inProc!.verifyShakeInProcess(new Uint8Array(origBytesBuf), outputBuf);
        if (!res.ok) {
          throw new Error(`bonnx-pack: wasmshake verify-shake failed: ${res.reason}`);
        }
        failStopVerified = true;
      }
    }

    const outputGzipBytes = gzipSync(outputBuf, { level: 9 }).byteLength;

    let verified = false;
    let maxDiff = 0;
    if (verify) {
      const checkBx = await Bonnx.load(outputBuf);
      const checkSnapshot = await runDeterministicWorkload(checkBx, loadedModels, resolvedKinds, options.workloadPath);
      maxDiff = maxAbsDiff(baselineSnapshot, checkSnapshot);
      if (maxDiff > 1e-6) {
        throw new Error(`bonnx-pack: parity verification failed (maxDiff=${maxDiff})`);
      }
      verified = true;
    }

    const manifest: PackManifest = {
      schema: "bonnx/pack/v2",
      mode,
      origBytes: origBytesBuf.byteLength,
      origGzipBytes,
      outputFile,
      outputBytes: outputBuf.byteLength,
      outputGzipBytes,
      origFuncs: numFuncs,
      keptFuncs: trace.executed_funcs.length,
      verified,
      ...(failStopVerified !== undefined ? { failStopVerified } : {}),
      engine,
      maxDiff,
      models: resolvedKinds,
      elapsedMs: Math.round(performance.now() - t0),
    };
    writeFileSync(join(outDir, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
    return { outDir, manifest };
  } finally {
    rmSync(workDir, { recursive: true, force: true });
  }
}

/** Minimal bundler plugin compatible with Vite, Rollup, and esbuild build hooks. */
export function bonnxPlugin(options: PackOptions): { name: string; buildStart: () => Promise<void> } {
  return {
    name: "bonnx-pack",
    async buildStart(): Promise<void> {
      await packBonnx(options);
    },
  };
}

function printHelp(): void {
  process.stdout.write(`bonnx-pack — deterministic zero-Blood Wasm optimizer for bonnx

Usage:
  bonnx-pack <model...> -o <out-dir> [options]

Options:
  -o, --out <dir>          Output directory (default: ./dist/bonnx)
  --mode <mode>            safe (default) | aggressive
  --tokenizer <file>       HuggingFace tokenizer.json paired with the preceding model
  --external <file>        External weight blob paired with the preceding model
  --kind <kind>            auto (default) | embed | rerank | generic
  --max-length <n>         Max token sequence length for embed/rerank dry-runs
  --workload <file>        Optional TS/JS module exporting default async fn(bx)
  --wasm <file>            Path to prebuilt bonnx.wasm
  --wasmshake <file>       Path to wasmshake binary (defaults to bundled wasmshake@^0.10.4)
  --reorder-funcs          Enable function reordering (off by default; can grow gzip)
  --verify-shake           Disable unguarded data GC and prove fail-stop via verify-shake
  --no-verify              Skip post-shake parity verification
  --json                   Print manifest JSON to stdout
  -h, --help               Show this help
`);
}

async function runCli(argv: readonly string[]): Promise<void> {
  const models: {
    model: string;
    tokenizer?: string;
    external?: string;
    kind?: PackModelKind;
    maxLength?: number;
  }[] = [];
  let outDir = "./dist/bonnx";
  let mode: PackMode = "safe";
  let wasmPath: string | undefined;
  let wasmshakePath: string | undefined;
  let workloadPath: string | undefined;
  let verify = true;
  let reorderFuncs = false;
  let verifyShake = false;
  let json = false;

  const needValue = (flag: string, idx: number): string => {
    const v = argv[idx + 1];
    if (v === undefined) throw new Error(`missing value for ${flag}`);
    return v;
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      printHelp();
      return;
    } else if (arg === "-o" || arg === "--out") {
      outDir = needValue(arg, i++);
    } else if (arg === "--mode") {
      const m = needValue(arg, i++);
      if (m !== "safe" && m !== "aggressive") {
        throw new Error(`invalid --mode '${m}' (expected safe | aggressive)`);
      }
      mode = m;
    } else if (arg === "--tokenizer") {
      if (models.length === 0) throw new Error("--tokenizer must follow a model path");
      models[models.length - 1].tokenizer = needValue(arg, i++);
    } else if (arg === "--external") {
      if (models.length === 0) throw new Error("--external must follow a model path");
      models[models.length - 1].external = needValue(arg, i++);
    } else if (arg === "--kind") {
      if (models.length === 0) throw new Error("--kind must follow a model path");
      const k = needValue(arg, i++);
      if (k !== "auto" && k !== "embed" && k !== "rerank" && k !== "generic") {
        throw new Error(`invalid --kind '${k}' (expected auto | embed | rerank | generic)`);
      }
      models[models.length - 1].kind = k;
    } else if (arg === "--max-length") {
      if (models.length === 0) throw new Error("--max-length must follow a model path");
      models[models.length - 1].maxLength = Number(needValue(arg, i++));
    } else if (arg === "--workload") {
      workloadPath = needValue(arg, i++);
    } else if (arg === "--wasm") {
      wasmPath = needValue(arg, i++);
    } else if (arg === "--wasmshake") {
      wasmshakePath = needValue(arg, i++);
    } else if (arg === "--reorder-funcs") {
      reorderFuncs = true;
    } else if (arg === "--verify-shake") {
      verifyShake = true;
    } else if (arg === "--no-verify") {
      verify = false;
    } else if (arg === "--json") {
      json = true;
    } else if (arg.startsWith("-")) {
      throw new Error(`unknown option: ${arg}`);
    } else {
      models.push({ model: arg });
    }
  }

  if (models.length === 0 && !workloadPath) {
    printHelp();
    process.exitCode = 1;
    return;
  }

  const { manifest } = await packBonnx({
    models,
    outDir,
    mode,
    wasmPath,
    wasmshakePath,
    workloadPath,
    verify,
    reorderFuncs,
    verifyShake,
  });

  if (json) {
    process.stdout.write(JSON.stringify(manifest, null, 2) + "\n");
    return;
  }

  const fmt = (n: number): string => `${(n / 1024).toFixed(1)} KiB`;
  process.stdout.write(`bonnx-pack (${manifest.mode}) -> ${resolve(outDir)}\n`);
  process.stdout.write(`  orig:   ${fmt(manifest.origBytes)} raw | ${fmt(manifest.origGzipBytes)} gz (${manifest.origFuncs} funcs)\n`);
  process.stdout.write(`  output: ${manifest.outputFile} — ${fmt(manifest.outputBytes)} raw | ${fmt(manifest.outputGzipBytes)} gz (${manifest.keptFuncs} funcs)\n`);
  process.stdout.write(`  verify: ${manifest.verified ? `ok (maxDiff=${manifest.maxDiff})` : "skipped"} | ${manifest.elapsedMs} ms\n`);
}

const isMain =
  typeof process !== "undefined" &&
  typeof process.argv[1] === "string" &&
  resolve(process.argv[1]) === resolve(new URL(import.meta.url).pathname);

if (isMain) {
  runCli(process.argv.slice(2)).catch((err: unknown) => {
    const msg = err instanceof Error ? err.message : String(err);
    process.stderr.write(`${msg}\n`);
    process.exitCode = 1;
  });
}
