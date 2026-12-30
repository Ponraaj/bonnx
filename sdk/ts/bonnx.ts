/**
 * Zero-dependency TypeScript SDK for `bonnx`.
 *
 * Exposes one uniform API across two pure-Blood backends:
 *   - Native shared library (`libbonnx.so` / `libbonnx.dylib` via `bun:ffi`)
 *   - Zero-import WebAssembly (`bonnx.wasm` — works in Node, Bun, Deno, browsers, Workers)
 *
 * Auto-selects `"native"` on Bun (unless `opts.wasm` is passed) and `"wasm"` everywhere else.
 * For Web-Standard runtimes that must not reference `bun:ffi`, import from `@ponraaj/bonnx-sdk/wasm`.
 *
 * @example
 * ```ts
 * import { Session, Tensor } from "@ponraaj/bonnx-sdk";
 *
 * using sess = await Session.open(modelBytes, { executionMode: "parallel" });
 * console.log(sess.metadata.producerName, sess.inputs, sess.outputs);
 * const out = sess.run({ x: Tensor.f32([1, 2, 3, 4], [1, 4]) });
 *
 * // Force Wasm in Node / browsers / Workers:
 * using wasmSess = await Session.open(modelBytes, { wasm: wasmBytes });
 * ```
 *
 * @module @ponraaj/bonnx-sdk
 */

import {
  Bonnx,
  BonnxError,
  ERROR_CODES,
  packTexts,
  type BonnxErrorCode,
  type BundleKind,
  type BundleMeta,
  type Embedder as WasmEmbedder,
  type ExternalWeights,
  type ModelCheckResult,
  type ModelInput,
  type ModelInspectInfo,
  type ModelMetadata,
  type OpsetInfo,
  type Reranker as WasmReranker,
  type TopKHit,
  type ValueInfo,
  type ValueKind,
  type WasmExports,
  type WasmSource,
} from "./wasm.ts";
import type { FFIPointer } from "bun:ffi";

import {
  DEFAULT_HF_ENDPOINT,
  HubError,
  hfBrowserCache,
  hfCacheApi,
  hfMemoryCache,
  hfR2Cache,
  listHubFiles,
  loadFromHub,
  selectOnnxFile,
  type HubCache,
  type HubDType,
  type HubModel,
  type HubOptions,
  type HubProgress,
  type HubWaitUntilContext,
  type R2BucketLike,
} from "./hub.ts";

export {
  Bonnx,
  BonnxError,
  ERROR_CODES,
  ERROR_MESSAGES,
  instantiateBonnxWasm,
  isBonnxErrorCode,
} from "./wasm.ts";

export {
  DEFAULT_HF_ENDPOINT,
  HubError,
  hfBrowserCache,
  hfCacheApi,
  hfMemoryCache,
  hfR2Cache,
  listHubFiles,
  loadFromHub,
  selectOnnxFile,
};

export type {
  BonnxErrorCode,
  BundleKind,
  BundleMeta,
  ExternalWeights,
  HubCache,
  HubDType,
  HubModel,
  HubOptions,
  HubProgress,
  HubWaitUntilContext,
  R2BucketLike,
  ModelCheckResult,
  ModelInput,
  ModelInspectInfo,
  ModelMetadata,
  OpsetInfo,
  TopKHit,
  ValueInfo,
  ValueKind,
  WasmExports,
  WasmSource,
};

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/** Execution backend selected for an operation or session. */
export type Backend = "native" | "wasm";

/** Shared backend-selection options for helpers and sessions. */
export interface BonnxOptions {
  /** Backend selection. Defaults to `"native"` on Bun (unless `wasm` is given), else `"wasm"`. */
  readonly backend?: "auto" | Backend;
  /** Path to `libbonnx.so` / `libbonnx.dylib` (native backend). */
  readonly libraryPath?: string;
  /** Wasm binary bytes or precompiled `WebAssembly.Module` (Wasm backend). */
  readonly wasm?: WasmSource;
}

/** Options for {@link Embedder.open} and {@link Reranker.open}. */
export interface OpenOptions extends BonnxOptions {
  /** Override max token sequence length (`0` preserves bundle default or `512`). */
  readonly maxLength?: number;
}

function isBunRuntime(): boolean {
  return typeof (globalThis as { Bun?: unknown }).Bun !== "undefined";
}

function resolveBackend(opts?: BonnxOptions): Backend {
  const choice = opts?.backend ?? "auto";
  if (choice === "native" || choice === "wasm") return choice;
  if (opts?.wasm !== undefined && opts?.libraryPath === undefined) return "wasm";
  return isBunRuntime() ? "native" : "wasm";
}

async function requireWasmRuntime(opts?: BonnxOptions): Promise<Bonnx> {
  if (!opts?.wasm) {
    throw new Error('bonnx: Wasm backend requires { wasm: bytesOrModule } or import from "@ponraaj/bonnx-sdk/wasm"');
  }
  return Bonnx.load(opts.wasm);
}

// ---------------------------------------------------------------------------
// Native (`bun:ffi`) binding loader
// ---------------------------------------------------------------------------

type FfiPtr = FFIPointer;
type FfiBuffer = Uint8Array | Uint32Array | Int32Array | BigInt64Array | Float32Array;

interface NativeSymbols {
  bonnx_version(): number;
  bonnx_op_count(): number;
  bonnx_inspect_json(model: FfiPtr, modelLen: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_check_json(model: FfiPtr, modelLen: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_bundle_meta_json(bundle: FfiPtr, bundleLen: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_tokenize_ids(
    tok: FfiPtr, tokLen: bigint,
    text: FfiPtr, textLen: bigint,
    maxLen: number,
    outIds: FfiPtr, outIdsLen: bigint,
  ): bigint;
  bonnx_decode_ids(
    tok: FfiPtr, tokLen: bigint,
    ids: FfiPtr, idsLen: bigint,
    skipSpecial: number,
    out: FfiPtr, outLen: bigint,
  ): bigint;
  bonnx_embedder_open(model: FfiPtr, modelLen: bigint, tok: FfiPtr, tokLen: bigint, maxLen: number): bigint;
  bonnx_embedder_open_bundle(bundle: FfiPtr, bundleLen: bigint, maxLen: number): bigint;
  bonnx_embedder_open_external(
    model: FfiPtr, modelLen: bigint,
    extName: FfiPtr, extNameLen: bigint,
    ext: FfiPtr, extLen: bigint,
    tok: FfiPtr, tokLen: bigint,
    maxLen: number,
  ): bigint;
  bonnx_embedder_dim(handle: bigint): bigint;
  bonnx_embedder_embed_f32(handle: bigint, text: FfiPtr, textLen: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_embedder_embed_batch_f32(
    handle: bigint,
    blob: FfiPtr, blobLen: bigint,
    lengths: FfiPtr, lengthsLen: bigint,
    out: FfiPtr, outLen: bigint,
  ): bigint;
  bonnx_embedder_embed_and_search_f32(
    handle: bigint,
    query: FfiPtr, queryLen: bigint,
    corpus: FfiPtr, corpusLen: bigint,
    k: number,
    outIdx: FfiPtr, outIdxLen: bigint,
    outScores: FfiPtr, outScoresLen: bigint,
  ): bigint;
  bonnx_embedder_free(handle: bigint): number;
  bonnx_reranker_open(model: FfiPtr, modelLen: bigint, tok: FfiPtr, tokLen: bigint, maxLen: number): bigint;
  bonnx_reranker_open_bundle(bundle: FfiPtr, bundleLen: bigint, maxLen: number): bigint;
  bonnx_reranker_open_external(
    model: FfiPtr, modelLen: bigint,
    extName: FfiPtr, extNameLen: bigint,
    ext: FfiPtr, extLen: bigint,
    tok: FfiPtr, tokLen: bigint,
    maxLen: number,
  ): bigint;
  bonnx_reranker_score_batch_f32(
    handle: bigint,
    query: FfiPtr, queryLen: bigint,
    docsBlob: FfiPtr, docsLen: bigint,
    lengths: FfiPtr, lengthsLen: bigint,
    out: FfiPtr, outLen: bigint,
  ): bigint;
  bonnx_reranker_free(handle: bigint): number;
  bonnx_cosine_topk_f32(
    query: FfiPtr, queryLen: bigint,
    corpus: FfiPtr, corpusLen: bigint,
    dim: number, k: number,
    outIdx: FfiPtr, outIdxLen: bigint,
    outScores: FfiPtr, outScoresLen: bigint,
  ): bigint;
  bonnx_session_open(model: FfiPtr, modelLen: bigint): bigint;
  bonnx_session_open_bundle(bundle: FfiPtr, bundleLen: bigint): bigint;
  bonnx_session_open_external(
    model: FfiPtr, modelLen: bigint,
    extName: FfiPtr, extNameLen: bigint,
    ext: FfiPtr, extLen: bigint,
  ): bigint;
  bonnx_session_open_external_pack(model: FfiPtr, modelLen: bigint, pack: FfiPtr, packLen: bigint): bigint;
  bonnx_session_set_options(handle: bigint, optsJson: FfiPtr, optsLen: bigint): bigint;
  bonnx_session_metadata_json(handle: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_session_inputs_json(handle: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_session_outputs_json(handle: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_session_run(handle: bigint, req: FfiPtr, reqLen: bigint): bigint;
  bonnx_session_run_outputs(handle: bigint, req: FfiPtr, reqLen: bigint, names: FfiPtr, namesLen: bigint): bigint;
  bonnx_session_run_values(handle: bigint, req: FfiPtr, reqLen: bigint): bigint;
  bonnx_session_read_output(handle: bigint, out: FfiPtr, outLen: bigint): bigint;
  bonnx_session_free(handle: bigint): number;
}

interface NativeRuntime {
  readonly symbols: NativeSymbols;
  readonly ptr: (buf: FfiBuffer) => FfiPtr;
}

const nativeCache = new Map<string, NativeRuntime>();

async function loadNative(libraryPath?: string): Promise<NativeRuntime> {
  const candidates = libraryPath
    ? [libraryPath]
    : [
        new URL("../../libbonnx.so", import.meta.url).pathname,
        new URL("../../../libbonnx.so", import.meta.url).pathname,
      ];
  for (const c of candidates) {
    const hit = nativeCache.get(c);
    if (hit) return hit;
  }
  const { dlopen, FFIType, ptr } = await import("bun:ffi");
  const bindings = {
    bonnx_version: { args: [], returns: FFIType.u32 },
    bonnx_op_count: { args: [], returns: FFIType.u32 },
    bonnx_inspect_json: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_check_json: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_bundle_meta_json: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_tokenize_ids: {
      args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr, FFIType.u64],
      returns: FFIType.i64,
    },
    bonnx_decode_ids: {
      args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32, FFIType.ptr, FFIType.u64],
      returns: FFIType.i64,
    },
    bonnx_embedder_open: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32], returns: FFIType.u64 },
    bonnx_embedder_open_bundle: { args: [FFIType.ptr, FFIType.u64, FFIType.u32], returns: FFIType.u64 },
    bonnx_embedder_open_external: {
      args: [
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.u32,
      ],
      returns: FFIType.u64,
    },
    bonnx_embedder_dim: { args: [FFIType.u64], returns: FFIType.i64 },
    bonnx_embedder_embed_f32: { args: [FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_embedder_embed_batch_f32: {
      args: [FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
      returns: FFIType.i64,
    },
    bonnx_embedder_embed_and_search_f32: {
      args: [
        FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.u32,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
      ],
      returns: FFIType.i64,
    },
    bonnx_embedder_free: { args: [FFIType.u64], returns: FFIType.i32 },
    bonnx_reranker_open: { args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.u32], returns: FFIType.u64 },
    bonnx_reranker_open_bundle: { args: [FFIType.ptr, FFIType.u64, FFIType.u32], returns: FFIType.u64 },
    bonnx_reranker_open_external: {
      args: [
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.u32,
      ],
      returns: FFIType.u64,
    },
    bonnx_reranker_score_batch_f32: {
      args: [
        FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
      ],
      returns: FFIType.i64,
    },
    bonnx_reranker_free: { args: [FFIType.u64], returns: FFIType.i32 },
    bonnx_cosine_topk_f32: {
      args: [
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
        FFIType.u32, FFIType.u32,
        FFIType.ptr, FFIType.u64,
        FFIType.ptr, FFIType.u64,
      ],
      returns: FFIType.i64,
    },
    bonnx_session_open: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.u64 },
    bonnx_session_open_bundle: { args: [FFIType.ptr, FFIType.u64], returns: FFIType.u64 },
    bonnx_session_open_external: {
      args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
      returns: FFIType.u64,
    },
    bonnx_session_open_external_pack: {
      args: [FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
      returns: FFIType.u64,
    },
    bonnx_session_set_options: {
      args: [FFIType.u64, FFIType.ptr, FFIType.u64],
      returns: FFIType.i64,
    },
    bonnx_session_metadata_json: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_inputs_json: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_outputs_json: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_run: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_run_outputs: {
      args: [FFIType.u64, FFIType.ptr, FFIType.u64, FFIType.ptr, FFIType.u64],
      returns: FFIType.i64,
    },
    bonnx_session_run_values: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_read_output: { args: [FFIType.u64, FFIType.ptr, FFIType.u64], returns: FFIType.i64 },
    bonnx_session_free: { args: [FFIType.u64], returns: FFIType.i32 },
  };
  let lib: ReturnType<typeof dlopen<typeof bindings>> | undefined;
  let resolvedPath = candidates[0];
  let lastErr: unknown;
  for (const c of candidates) {
    try {
      lib = dlopen(c, bindings);
      resolvedPath = c;
      break;
    } catch (err) {
      lastErr = err;
    }
  }
  if (!lib) throw lastErr;
  const entry: NativeRuntime = {
    symbols: lib.symbols as unknown as NativeSymbols,
    ptr,
  };
  nativeCache.set(resolvedPath, entry);
  return entry;
}

function callNativeJson<T>(
  rt: NativeRuntime,
  fn: (ip: FfiPtr, il: bigint, op: FfiPtr, ol: bigint) => bigint,
  payload: Uint8Array,
  context: string,
): T {
  let cap = 16384;
  while (true) {
    const out = new Uint8Array(cap);
    const rc = Number(fn(rt.ptr(payload), BigInt(payload.byteLength), rt.ptr(out), BigInt(cap)));
    if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 8 * 1024 * 1024) {
      cap *= 2;
      continue;
    }
    if (rc < 0) throw new BonnxError(rc, context);
    return JSON.parse(textDecoder.decode(out.subarray(0, rc))) as T;
  }
}

// ---------------------------------------------------------------------------
// Unified `Embedder`
// ---------------------------------------------------------------------------

/**
 * Reusable embedding session over either native (`bun:ffi`) or zero-import Wasm.
 * Call {@link close} (or use `using`) to release the underlying `std.hot` handle.
 */
export class Embedder {
  /** Embedding vector dimension reported by the session. */
  readonly dim: number;
  /** Active backend (`"native"` or `"wasm"`). */
  readonly backend: Backend;
  #native: { rt: NativeRuntime; handle: bigint } | undefined;
  #wasm: WasmEmbedder | undefined;
  #closed = false;

  private constructor(
    backend: Backend,
    dim: number,
    native?: { rt: NativeRuntime; handle: bigint },
    wasm?: WasmEmbedder,
  ) {
    this.backend = backend;
    this.dim = dim;
    this.#native = native;
    this.#wasm = wasm;
  }

  /** Options combining {@link OpenOptions} and {@link HubOptions}. */
  static async fromHub(
    repoId: string,
    opts: OpenOptions & HubOptions = {},
  ): Promise<Embedder> {
    const hf = await loadFromHub(repoId, opts);
    if (hf.isBundle) return Embedder.open(hf.model, opts);
    if (!hf.tokenizer) {
      throw new HubError("repository does not contain tokenizer.json (required for Embedder)", repoId);
    }
    return Embedder.open(
      { model: hf.model, tokenizer: hf.tokenizer, ...(hf.external ? { external: hf.external } : {}) },
      opts,
    );
  }

  /**
   * Open a reusable embedding session from a `.bonnx` bundle or `{ model, tokenizer, external? }`.
   *
   * Auto-selects native on Bun (unless `opts.wasm` is passed) and Wasm everywhere else.
   *
   * @throws {BonnxError} If the model, bundle, or tokenizer fails to load.
   */
  static async open(input: ModelInput, opts: OpenOptions = {}): Promise<Embedder> {
    if (resolveBackend(opts) === "wasm") {
      const bx = await requireWasmRuntime(opts);
      const inner = bx.embedder(input, opts.maxLength ?? 0);
      return new Embedder("wasm", inner.dim, undefined, inner);
    }
    const rt = await loadNative(opts.libraryPath);
    const maxLen = opts.maxLength ?? 0;
    let h: bigint;
    if (input instanceof Uint8Array) {
      h = rt.symbols.bonnx_embedder_open_bundle(rt.ptr(input), BigInt(input.byteLength), maxLen);
    } else if (input.external) {
      const nameBytes = textEncoder.encode(input.external.name);
      h = rt.symbols.bonnx_embedder_open_external(
        rt.ptr(input.model), BigInt(input.model.byteLength),
        rt.ptr(nameBytes), BigInt(nameBytes.byteLength),
        rt.ptr(input.external.data), BigInt(input.external.data.byteLength),
        rt.ptr(input.tokenizer), BigInt(input.tokenizer.byteLength),
        maxLen,
      );
    } else {
      h = rt.symbols.bonnx_embedder_open(
        rt.ptr(input.model), BigInt(input.model.byteLength),
        rt.ptr(input.tokenizer), BigInt(input.tokenizer.byteLength),
        maxLen,
      );
    }
    if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "Embedder.open");
    const dim = Number(rt.symbols.bonnx_embedder_dim(h));
    return new Embedder("native", dim, { rt, handle: h });
  }

  /**
   * Compute the embedding vector for a single UTF-8 string.
   *
   * @returns Detached `Float32Array` of length `dim`.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  embed(text: string): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    if (this.#wasm) return this.#wasm.embed(text);
    const { rt, handle } = this.#native!;
    const outCap = this.dim > 0 ? this.dim : 4096;
    const raw = textEncoder.encode(text);
    const out = new Float32Array(outCap);
    const rc = Number(rt.symbols.bonnx_embedder_embed_f32(
      handle, rt.ptr(raw), BigInt(raw.byteLength), rt.ptr(out), BigInt(outCap),
    ));
    if (rc < 0) throw new BonnxError(rc, "embed");
    return rc === out.length ? out : out.subarray(0, rc);
  }

  /**
   * Compute embeddings for a batch of UTF-8 strings in one ABI call.
   *
   * @returns Flat row-major `Float32Array` of length `texts.length * dim`.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  embedBatch(texts: readonly string[]): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    if (this.#wasm) return this.#wasm.embedBatch(texts);
    if (texts.length === 0) return new Float32Array(0);
    const { rt, handle } = this.#native!;
    const d = this.dim > 0 ? this.dim : 4096;
    const outCap = texts.length * d;
    const { blob, lengths } = packTexts(texts);
    const out = new Float32Array(outCap);
    const rc = Number(rt.symbols.bonnx_embedder_embed_batch_f32(
      handle,
      rt.ptr(blob), BigInt(blob.byteLength),
      rt.ptr(lengths), BigInt(lengths.length),
      rt.ptr(out), BigInt(outCap),
    ));
    if (rc < 0) throw new BonnxError(rc, "embedBatch");
    return rc === out.length ? out : out.subarray(0, rc);
  }

  /**
   * Embed `query` and rank row-major `corpus` (`[nDocs * dim]`) by SIMD cosine
   * similarity behind a single ABI boundary crossing.
   *
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  search(query: string, corpus: Float32Array, k: number): TopKHit[] {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    if (this.#wasm) return this.#wasm.search(query, corpus, k);
    const { rt, handle } = this.#native!;
    const nDocs = this.dim > 0 ? Math.floor(corpus.length / this.dim) : 0;
    const want = Math.max(1, Math.min(k, nDocs || k));
    const qRaw = textEncoder.encode(query);
    const outIdx = new Uint32Array(want);
    const outScores = new Float32Array(want);
    const rc = Number(rt.symbols.bonnx_embedder_embed_and_search_f32(
      handle,
      rt.ptr(qRaw), BigInt(qRaw.byteLength),
      rt.ptr(corpus), BigInt(corpus.length),
      want,
      rt.ptr(outIdx), BigInt(outIdx.length),
      rt.ptr(outScores), BigInt(outScores.length),
    ));
    if (rc < 0) throw new BonnxError(rc, "search");
    const hits: TopKHit[] = [];
    for (let i = 0; i < rc; i++) hits.push({ index: outIdx[i], score: outScores[i] });
    return hits;
  }

  /** Release the underlying session handle. Safe to call multiple times. */
  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    if (this.#wasm) this.#wasm.close();
    else if (this.#native) this.#native.rt.symbols.bonnx_embedder_free(this.#native.handle);
  }

  /** Alias for {@link close} supporting explicit resource management (`using`). */
  [Symbol.dispose](): void {
    this.close();
  }
}

// ---------------------------------------------------------------------------
// Unified `Reranker`
// ---------------------------------------------------------------------------

/**
 * Reusable cross-encoder reranker over either native (`bun:ffi`) or zero-import Wasm.
 * Call {@link close} (or use `using`) to release the underlying `std.hot` handle.
 */
export class Reranker {
  /** Active backend (`"native"` or `"wasm"`). */
  readonly backend: Backend;
  #native: { rt: NativeRuntime; handle: bigint } | undefined;
  #wasm: WasmReranker | undefined;
  #closed = false;

  private constructor(
    backend: Backend,
    native?: { rt: NativeRuntime; handle: bigint },
    wasm?: WasmReranker,
  ) {
    this.backend = backend;
    this.#native = native;
    this.#wasm = wasm;
  }

  /**
   * Download a cross-encoder reranker directly from Hugging Face Hub and open a session.
   */
  static async fromHub(
    repoId: string,
    opts: OpenOptions & HubOptions = {},
  ): Promise<Reranker> {
    const hf = await loadFromHub(repoId, opts);
    if (hf.isBundle) return Reranker.open(hf.model, opts);
    if (!hf.tokenizer) {
      throw new HubError("repository does not contain tokenizer.json (required for Reranker)", repoId);
    }
    return Reranker.open(
      { model: hf.model, tokenizer: hf.tokenizer, ...(hf.external ? { external: hf.external } : {}) },
      opts,
    );
  }

  /**
   * Open a reusable reranker session from a `.bonnx` bundle or `{ model, tokenizer, external? }`.
   *
   * Auto-selects native on Bun (unless `opts.wasm` is passed) and Wasm everywhere else.
   *
   * @throws {BonnxError} If the model, bundle, or tokenizer fails to load.
   */
  static async open(input: ModelInput, opts: OpenOptions = {}): Promise<Reranker> {
    if (resolveBackend(opts) === "wasm") {
      const bx = await requireWasmRuntime(opts);
      return new Reranker("wasm", undefined, bx.reranker(input, opts.maxLength ?? 0));
    }
    const rt = await loadNative(opts.libraryPath);
    const maxLen = opts.maxLength ?? 0;
    let h: bigint;
    if (input instanceof Uint8Array) {
      h = rt.symbols.bonnx_reranker_open_bundle(rt.ptr(input), BigInt(input.byteLength), maxLen);
    } else if (input.external) {
      const nameBytes = textEncoder.encode(input.external.name);
      h = rt.symbols.bonnx_reranker_open_external(
        rt.ptr(input.model), BigInt(input.model.byteLength),
        rt.ptr(nameBytes), BigInt(nameBytes.byteLength),
        rt.ptr(input.external.data), BigInt(input.external.data.byteLength),
        rt.ptr(input.tokenizer), BigInt(input.tokenizer.byteLength),
        maxLen,
      );
    } else {
      h = rt.symbols.bonnx_reranker_open(
        rt.ptr(input.model), BigInt(input.model.byteLength),
        rt.ptr(input.tokenizer), BigInt(input.tokenizer.byteLength),
        maxLen,
      );
    }
    if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "Reranker.open");
    return new Reranker("native", { rt, handle: h });
  }

  /**
   * Score a single `(query, doc)` pair.
   *
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  score(query: string, doc: string): number {
    return this.scoreBatch(query, [doc])[0];
  }

  /**
   * Score multiple candidate documents against `query` in one ABI call.
   *
   * @returns `Float32Array` with one relevance score per document in input order.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  scoreBatch(query: string, docs: readonly string[]): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "reranker is closed");
    if (this.#wasm) return this.#wasm.scoreBatch(query, docs);
    if (docs.length === 0) return new Float32Array(0);
    const { rt, handle } = this.#native!;
    const qBytes = textEncoder.encode(query);
    const { blob, lengths } = packTexts(docs);
    const out = new Float32Array(docs.length);
    const rc = Number(rt.symbols.bonnx_reranker_score_batch_f32(
      handle,
      rt.ptr(qBytes), BigInt(qBytes.byteLength),
      rt.ptr(blob), BigInt(blob.byteLength),
      rt.ptr(lengths), BigInt(lengths.length),
      rt.ptr(out), BigInt(out.length),
    ));
    if (rc < 0) throw new BonnxError(rc, "scoreBatch");
    return out;
  }

  /** Release the underlying reranker handle. Safe to call multiple times. */
  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    if (this.#wasm) this.#wasm.close();
    else if (this.#native) this.#native.rt.symbols.bonnx_reranker_free(this.#native.handle);
  }

  /** Alias for {@link close} supporting explicit resource management (`using`). */
  [Symbol.dispose](): void {
    this.close();
  }
}

// ---------------------------------------------------------------------------
// Top-level utility helpers
// ---------------------------------------------------------------------------

/** Return packed ABI version (`(major << 16) | (minor << 8) | patch`). */
export async function version(opts?: BonnxOptions): Promise<number> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).version;
  return (await loadNative(opts?.libraryPath)).symbols.bonnx_version() >>> 0;
}

/** Return the total number of implemented ONNX v1.24 operator schemas. */
export async function opCount(opts?: BonnxOptions): Promise<number> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).opCount;
  return (await loadNative(opts?.libraryPath)).symbols.bonnx_op_count() >>> 0;
}

/**
 * Decode an in-memory ONNX model (plain, `.gz`, or `.zst`) and return its metadata summary.
 *
 * @throws {BonnxError} On malformed model bytes.
 */
export async function inspect(model: Uint8Array, opts?: BonnxOptions): Promise<ModelInspectInfo> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).inspect(model);
  const rt = await loadNative(opts?.libraryPath);
  return callNativeJson<ModelInspectInfo>(rt, rt.symbols.bonnx_inspect_json, model, "inspect");
}

/**
 * Validate an in-memory ONNX model or `.bonnx` bundle against IR/opset
 * compatibility, graph I/O, initializer data integrity, control-flow subgraphs,
 * operator coverage, and bundle snapshot/tokenizer integrity.
 *
 * @throws {BonnxError} On malformed model or bundle bytes.
 */
export async function check(model: Uint8Array, opts?: BonnxOptions): Promise<ModelCheckResult> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).check(model);
  const rt = await loadNative(opts?.libraryPath);
  return callNativeJson<ModelCheckResult>(rt, rt.symbols.bonnx_check_json, model, "check");
}

/**
 * Read the uncompressed metadata JSON section (`kind = 1`) from a `.bonnx` bundle in O(1).
 *
 * @throws {BonnxError} On invalid bundle magic, version, or metadata JSON.
 */
export async function meta(bundle: Uint8Array, opts?: BonnxOptions): Promise<BundleMeta> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).meta(bundle);
  const rt = await loadNative(opts?.libraryPath);
  return callNativeJson<BundleMeta>(rt, rt.symbols.bonnx_bundle_meta_json, bundle, "meta");
}

/**
 * Tokenize UTF-8 `text` using a HuggingFace `tokenizer.json` payload.
 *
 * @throws {BonnxError} On invalid UTF-8, tokenizer JSON, or buffer overflow.
 */
export async function tokenize(
  tokenizer: Uint8Array,
  text: string,
  opts?: OpenOptions,
): Promise<number[]> {
  const maxLength = opts?.maxLength ?? 512;
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).tokenize(tokenizer, text, maxLength);
  const rt = await loadNative(opts?.libraryPath);
  const raw = textEncoder.encode(text);
  const cap = Math.max(maxLength, 512);
  const out = new BigInt64Array(cap);
  const rc = Number(rt.symbols.bonnx_tokenize_ids(
    rt.ptr(tokenizer), BigInt(tokenizer.byteLength),
    rt.ptr(raw), BigInt(raw.byteLength),
    maxLength,
    rt.ptr(out), BigInt(cap),
  ));
  if (rc < 0) throw new BonnxError(rc, "tokenize");
  const ids: number[] = new Array(rc);
  for (let i = 0; i < rc; i++) ids[i] = Number(out[i]);
  return ids;
}

/**
 * Decode integer token IDs back to UTF-8 text using a HuggingFace `tokenizer.json`
 * (supports WordPiece, byte-level BPE, and Unigram tokenizers).
 *
 * @throws {BonnxError} On invalid UTF-8, tokenizer JSON, or buffer overflow.
 */
export async function decode(
  tokenizer: Uint8Array,
  ids: readonly number[] | BigInt64Array,
  opts?: BonnxOptions & { readonly skipSpecial?: boolean },
): Promise<string> {
  const skipSpecial = opts?.skipSpecial ?? true;
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).decode(tokenizer, ids, skipSpecial);
  const rt = await loadNative(opts?.libraryPath);
  const idBuf = ids instanceof BigInt64Array ? ids : BigInt64Array.from(ids, (v) => BigInt(v));
  let cap = Math.max(256, idBuf.length * 16);
  while (true) {
    const out = new Uint8Array(cap);
    const rc = Number(rt.symbols.bonnx_decode_ids(
      rt.ptr(tokenizer), BigInt(tokenizer.byteLength),
      rt.ptr(idBuf), BigInt(idBuf.length),
      skipSpecial ? 1 : 0,
      rt.ptr(out), BigInt(cap),
    ));
    if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 8 * 1024 * 1024) {
      cap *= 2;
      continue;
    }
    if (rc < 0) throw new BonnxError(rc, "decode");
    return textDecoder.decode(out.subarray(0, rc));
  }
}

/**
 * Rank rows of a flat row-major `corpus` (`[nDocs * dim]`) by SIMD cosine similarity.
 *
 * @throws {BonnxError} On invalid shapes or runtime error.
 */
export async function topK(
  query: Float32Array,
  corpus: Float32Array,
  dim: number,
  k: number,
  opts?: BonnxOptions,
): Promise<TopKHit[]> {
  if (resolveBackend(opts) === "wasm") return (await requireWasmRuntime(opts)).topK(query, corpus, dim, k);
  const rt = await loadNative(opts?.libraryPath);
  const nDocs = Math.floor(corpus.length / dim);
  const want = Math.min(k, nDocs);
  const outIdx = new Uint32Array(Math.max(1, want));
  const outScores = new Float32Array(Math.max(1, want));
  const rc = Number(rt.symbols.bonnx_cosine_topk_f32(
    rt.ptr(query), BigInt(query.length),
    rt.ptr(corpus), BigInt(corpus.length),
    dim, want,
    rt.ptr(outIdx), BigInt(outIdx.length),
    rt.ptr(outScores), BigInt(outScores.length),
  ));
  if (rc < 0) throw new BonnxError(rc, "topK");
  const hits: TopKHit[] = [];
  for (let i = 0; i < rc; i++) hits.push({ index: outIdx[i], score: outScores[i] });
  return hits;
}

export {
  DTYPE_CODES,
  Tensor,
  decodeTensorPack,
  decodeValuePack,
  encodeExternalPack,
  encodeNameList,
  encodeTensorPack,
  encodeValuePack,
  normalizeExternalWeights,
  type BonnxValue,
  type ExternalWeightsInput,
  type RawModelInput,
  type RunOptions,
  type SessionOptions,
  type TensorArray,
  type TensorDType,
  type TensorData,
  type TensorInfo,
  type TensorInput,
} from "./wasm.ts";
import {
  Tensor as _Tensor,
  decodeTensorPack as _decodePack,
  decodeValuePack as _decodeValuePack,
  encodeExternalPack as _encodeExternalPack,
  encodeNameList as _encodeNameList,
  encodeTensorPack as _encodePack,
  encodeValuePack as _encodeValuePack,
  normalizeExternalWeights as _normalizeExternalWeights,
  type BonnxValue as _BonnxValue,
  type RawModelInput as _RawModelInput,
  type RunOptions as _RunOptions,
  type Session as _WasmSession,
  type SessionOptions as _SessionOptions,
  type TensorDType as _TensorDType,
  type TensorInfo as _TensorInfo,
  type TensorInput as _TensorInput,
} from "./wasm.ts";

function readNativeHandleJson(
  rt: NativeRuntime,
  handle: bigint,
  fn: (h: bigint, op: FfiPtr, ol: bigint) => bigint,
  label: string,
): _TensorInfo[] {
  let cap = 4096;
  while (true) {
    const out = new Uint8Array(cap);
    const rc = Number(fn(handle, rt.ptr(out), BigInt(cap)));
    if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 4 * 1024 * 1024) {
      cap *= 2;
      continue;
    }
    if (rc < 0) throw new BonnxError(rc, label);
    const parsed = JSON.parse(new TextDecoder().decode(out.subarray(0, rc))) as Record<string, unknown>[];
    return parsed.map((raw) => ({
      name: String(raw.name ?? ""),
      dtype: typeof raw.dtype === "string" ? (raw.dtype as _TensorDType) : "unknown",
      onnxDtype: typeof raw.onnx_dtype === "number" ? raw.onnx_dtype : typeof raw.dtype === "number" ? raw.dtype : 0,
      shape: Array.isArray(raw.shape) ? raw.shape.map((d) => Number(d)) : [],
      ...(typeof raw.kind === "string" ? { kind: raw.kind as ValueKind } : {}),
      ...(Array.isArray(raw.dim_params) ? { dimParams: raw.dim_params.map((p) => String(p)) } : {}),
      ...(typeof raw.unknown_rank === "boolean" ? { unknownRank: raw.unknown_rank } : {}),
      ...(typeof raw.doc_string === "string" && raw.doc_string.length > 0 ? { docString: raw.doc_string } : {}),
    }));
  }
}

function readNativeModelMetadata(rt: NativeRuntime, handle: bigint): ModelMetadata {
  let cap = 4096;
  while (true) {
    const out = new Uint8Array(cap);
    const rc = Number(rt.symbols.bonnx_session_metadata_json(handle, rt.ptr(out), BigInt(cap)));
    if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 4 * 1024 * 1024) {
      cap *= 2;
      continue;
    }
    if (rc < 0) throw new BonnxError(rc, "metadata");
    const raw = JSON.parse(new TextDecoder().decode(out.subarray(0, rc))) as Record<string, unknown>;
    const opsets: OpsetInfo[] = Array.isArray(raw.opsets)
      ? raw.opsets.map((o) => {
          const entry = o as Record<string, unknown>;
          return { domain: String(entry.domain ?? "ai.onnx"), version: Number(entry.version ?? 0) };
        })
      : [];
    const metadata: Record<string, string> = {};
    if (Array.isArray(raw.metadata)) {
      for (const entry of raw.metadata) {
        const e = entry as Record<string, unknown>;
        metadata[String(e.key ?? "")] = String(e.value ?? "");
      }
    }
    return {
      irVersion: Number(raw.ir_version ?? 0),
      producerName: String(raw.producer_name ?? ""),
      producerVersion: String(raw.producer_version ?? ""),
      domain: String(raw.domain ?? ""),
      modelVersion: Number(raw.model_version ?? 0),
      docString: String(raw.doc_string ?? ""),
      graphName: String(raw.graph_name ?? ""),
      opsets,
      metadata,
    };
  }
}

/**
 * Generic session capable of running ANY supported ONNX model (vision, audio,
 * generative, tabular/ML, embedders, rerankers) on native Bun or Wasm.
 */
export class Session {
  readonly backend: Backend;
  readonly inputs: readonly _TensorInfo[];
  readonly outputs: readonly _TensorInfo[];
  readonly metadata: ModelMetadata;
  #native?: { rt: NativeRuntime; handle: bigint };
  #wasm?: _WasmSession;
  #closed = false;

  private constructor(
    backend: Backend,
    inputs: readonly _TensorInfo[],
    outputs: readonly _TensorInfo[],
    metadata: ModelMetadata,
    native?: { rt: NativeRuntime; handle: bigint },
    wasm?: _WasmSession,
  ) {
    this.backend = backend;
    this.inputs = inputs;
    this.outputs = outputs;
    this.metadata = metadata;
    this.#native = native;
    this.#wasm = wasm;
  }

  /**
   * Download any ONNX or `.bonnx` model directly from Hugging Face Hub and open a generic session.
   */
  static async fromHub(
    repoId: string,
    opts: BonnxOptions & _SessionOptions & HubOptions = {},
  ): Promise<Session> {
    const hf = await loadFromHub(repoId, { includeTokenizer: false, ...opts });
    if (hf.isBundle) return Session.open(hf.model, opts);
    return Session.open(
      hf.external ? { model: hf.model, external: hf.external } : hf.model,
      opts,
    );
  }

  static async open(input: _RawModelInput, opts: BonnxOptions & _SessionOptions = {}): Promise<Session> {
    if (resolveBackend(opts) === "wasm") {
      const bx = await requireWasmRuntime(opts);
      const inner = bx.open(input);
      return new Session("wasm", inner.inputs, inner.outputs, inner.metadata, undefined, inner);
    }
    const rt = await loadNative(opts.libraryPath);
    let h: bigint;
    if (input instanceof Uint8Array) {
      const isBundle = input.length >= 4 && input[0] === 0x42 && input[1] === 0x4f && input[2] === 0x4e && input[3] === 0x58;
      h = isBundle
        ? rt.symbols.bonnx_session_open_bundle(rt.ptr(input), BigInt(input.byteLength))
        : rt.symbols.bonnx_session_open(rt.ptr(input), BigInt(input.byteLength));
    } else if (input.external) {
      const blobs = _normalizeExternalWeights(input.external);
      if (blobs.length > 1) {
        const pack = _encodeExternalPack(blobs);
        h = rt.symbols.bonnx_session_open_external_pack(
          rt.ptr(input.model), BigInt(input.model.byteLength),
          rt.ptr(pack), BigInt(pack.byteLength),
        );
      } else if (blobs.length === 1) {
        const nb = textEncoder.encode(blobs[0].name);
        h = rt.symbols.bonnx_session_open_external(
          rt.ptr(input.model), BigInt(input.model.byteLength),
          rt.ptr(nb), BigInt(nb.byteLength),
          rt.ptr(blobs[0].data), BigInt(blobs[0].data.byteLength),
        );
      } else {
        h = rt.symbols.bonnx_session_open(rt.ptr(input.model), BigInt(input.model.byteLength));
      }
    } else {
      h = rt.symbols.bonnx_session_open(rt.ptr(input.model), BigInt(input.model.byteLength));
    }
    if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "Session.open");
    if (opts.executionMode !== undefined) {
      const cfg = textEncoder.encode(JSON.stringify({ parallel: opts.executionMode === "parallel" }));
      const rc = Number(rt.symbols.bonnx_session_set_options(h, rt.ptr(cfg), BigInt(cfg.byteLength)));
      if (rc < 0) {
        rt.symbols.bonnx_session_free(h);
        throw new BonnxError(rc, "Session.open(set_options)");
      }
    }
    const inputs = readNativeHandleJson(rt, h, rt.symbols.bonnx_session_inputs_json, "inputs");
    const outputs = readNativeHandleJson(rt, h, rt.symbols.bonnx_session_outputs_json, "outputs");
    const metadata = readNativeModelMetadata(rt, h);
    return new Session("native", inputs, outputs, metadata, { rt, handle: h });
  }

  /** Declared graph input names in model order. */
  get inputNames(): readonly string[] {
    return this.inputs.map((info) => info.name);
  }

  /** Declared graph output names in model order. */
  get outputNames(): readonly string[] {
    return this.outputs.map((info) => info.name);
  }

  /** Look up a declared graph input by exact name. */
  input(name: string): _TensorInfo | undefined {
    return this.inputs.find((info) => info.name === name);
  }

  /** Look up a declared graph output by exact name. */
  output(name: string): _TensorInfo | undefined {
    return this.outputs.find((info) => info.name === name);
  }

  run(inputs: Readonly<Record<string, _TensorInput>>, opts?: _RunOptions): Record<string, _Tensor> {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "session is closed");
    if (this.#wasm) return this.#wasm.run(inputs, opts);
    const { rt, handle } = this.#native!;
    const req = _encodePack(inputs);
    let outLen: number;
    if (opts?.outputs && opts.outputs.length > 0) {
      const names = _encodeNameList(opts.outputs);
      outLen = Number(rt.symbols.bonnx_session_run_outputs(handle, rt.ptr(req), BigInt(req.byteLength), rt.ptr(names), BigInt(names.byteLength)));
    } else {
      outLen = Number(rt.symbols.bonnx_session_run(handle, rt.ptr(req), BigInt(req.byteLength)));
    }
    if (outLen < 0) throw new BonnxError(outLen, "run");
    const out = new Uint8Array(Math.max(1, outLen));
    const rc = Number(rt.symbols.bonnx_session_read_output(handle, rt.ptr(out), BigInt(outLen)));
    if (rc < 0) throw new BonnxError(rc, "read_output");
    return _decodePack(out.subarray(0, rc));
  }

  runValues(inputs: Readonly<Record<string, _BonnxValue>>): Record<string, _BonnxValue> {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "session is closed");
    if (this.#wasm) return this.#wasm.runValues(inputs);
    const { rt, handle } = this.#native!;
    const req = _encodeValuePack(inputs);
    const outLen = Number(rt.symbols.bonnx_session_run_values(handle, rt.ptr(req), BigInt(req.byteLength)));
    if (outLen < 0) throw new BonnxError(outLen, "run_values");
    const out = new Uint8Array(Math.max(1, outLen));
    const rc = Number(rt.symbols.bonnx_session_read_output(handle, rt.ptr(out), BigInt(outLen)));
    if (rc < 0) throw new BonnxError(rc, "read_output");
    return _decodeValuePack(out.subarray(0, rc));
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    if (this.#wasm) this.#wasm.close();
    else this.#native!.rt.symbols.bonnx_session_free(this.#native!.handle);
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

// ---------------------------------------------------------------------------
// Pre-configured runtime client (`createBonnx`)
// ---------------------------------------------------------------------------

/** Reusable client bound to default backend and session options. */
export interface BonnxClient {
  version(): Promise<number>;
  opCount(): Promise<number>;
  inspect(model: Uint8Array): Promise<ModelInspectInfo>;
  check(model: Uint8Array): Promise<ModelCheckResult>;
  meta(bundle: Uint8Array): Promise<BundleMeta>;
  tokenize(tokenizer: Uint8Array, text: string, opts?: OpenOptions): Promise<number[]>;
  decode(
    tokenizer: Uint8Array,
    ids: readonly number[] | BigInt64Array,
    opts?: BonnxOptions & { readonly skipSpecial?: boolean },
  ): Promise<string>;
  topK(query: Float32Array, corpus: Float32Array, dim: number, k: number): Promise<TopKHit[]>;
  openSession(input: _RawModelInput, opts?: BonnxOptions & _SessionOptions): Promise<Session>;
  openSessionFromHub(repoId: string, opts?: BonnxOptions & _SessionOptions & HubOptions): Promise<Session>;
  openEmbedder(input: ModelInput, opts?: OpenOptions): Promise<Embedder>;
  openEmbedderFromHub(repoId: string, opts?: OpenOptions & HubOptions): Promise<Embedder>;
  openReranker(input: ModelInput, opts?: OpenOptions): Promise<Reranker>;
  openRerankerFromHub(repoId: string, opts?: OpenOptions & HubOptions): Promise<Reranker>;
}

/**
 * Create a lightweight client with default backend and session options so callers
 * do not repeat `{ backend, libraryPath, wasm, executionMode }` on every call.
 *
 * @example
 * ```ts
 * import { createBonnx, Tensor } from "@ponraaj/bonnx-sdk";
 *
 * const bx = createBonnx({ executionMode: "parallel" });
 * using sess = await bx.openSession(modelBytes);
 * const out = sess.run({ x: Tensor.f32([1, 2, 3, 4], [1, 4]) });
 * ```
 */
export function createBonnx(defaults: BonnxOptions & _SessionOptions = {}): BonnxClient {
  const merge = <T extends BonnxOptions>(overrides?: T): BonnxOptions & _SessionOptions & T =>
    ({ ...defaults, ...overrides }) as BonnxOptions & _SessionOptions & T;

  return {
    version: () => version(defaults),
    opCount: () => opCount(defaults),
    inspect: (model) => inspect(model, defaults),
    check: (model) => check(model, defaults),
    meta: (bundle) => meta(bundle, defaults),
    tokenize: (tokenizer, text, opts) => tokenize(tokenizer, text, merge(opts)),
    decode: (tokenizer, ids, opts) => decode(tokenizer, ids, merge(opts)),
    topK: (query, corpus, dim, k) => topK(query, corpus, dim, k, defaults),
    openSession: (input, opts) => Session.open(input, merge(opts)),
    openSessionFromHub: (repoId, opts) => Session.fromHub(repoId, merge(opts)),
    openEmbedder: (input, opts) => Embedder.open(input, merge(opts)),
    openEmbedderFromHub: (repoId, opts) => Embedder.fromHub(repoId, merge(opts)),
    openReranker: (input, opts) => Reranker.open(input, merge(opts)),
    openRerankerFromHub: (repoId, opts) => Reranker.fromHub(repoId, merge(opts)),
  };
}
