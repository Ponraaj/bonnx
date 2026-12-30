/**
 * Zero-dependency, Web-Standard WebAssembly SDK for `bonnx`.
 *
 * Works identically in Cloudflare Workers (Free & Paid), Browser Web Workers,
 * Service Workers, Deno Deploy, Bun, and Node.js — zero `bun:ffi`, zero `fs`,
 * zero WASI, and zero `SharedArrayBuffer` / COOP / COEP headers required.
 *
 * @example
 * ```ts
 * import { Bonnx } from "@ponraaj/bonnx-sdk/wasm";
 *
 * const wasm = await fetch("/bonnx.wasm").then((r) => r.arrayBuffer());
 * const bx = await Bonnx.load(wasm);
 * const meta = bx.meta(bundleBytes);
 *
 * using emb = bx.embedder(bundleBytes);
 * const hits = emb.search("hello", corpus, 5);
 * ```
 *
 * @module @ponraaj/bonnx-sdk/wasm
 */

const textEncoder = new TextEncoder();
const textDecoder = new TextDecoder();

/**
 * Named ABI error codes returned as negative integers by `bonnx_lib`.
 */
export const ERROR_CODES = {
  /** Malformed UTF-8 or JSON input (`-1`). */
  BAD_TEXT: -1,
  /** Caller-provided output buffer is too small (`-2`). */
  BUF_TOO_SMALL: -2,
  /** Malformed ONNX protobuf, compressed payload, or `.bonnx` bundle (`-3`). */
  BAD_MODEL: -3,
  /** Unsupported ONNX operator or tensor dtype (`-4`). */
  UNSUPPORTED: -4,
  /** Runtime execution or tensor shape/dtype error (`-5`). */
  RUNTIME: -5,
  /** Tokenizer JSON parse or encoding error (`-6`). */
  TOKENIZER: -6,
  /** Expected output tensor is missing from the graph (`-7`). */
  MISSING_OUTPUT: -7,
  /** Invalid, stale, or already-freed `std.hot` session handle (`-8`). */
  BAD_HANDLE: -8,
} as const;

/** Literal union of known negative `bonnx_lib` error codes. */
export type BonnxErrorCode = (typeof ERROR_CODES)[keyof typeof ERROR_CODES];

/** Human-readable description for every {@link BonnxErrorCode}. */
export const ERROR_MESSAGES: Readonly<Record<BonnxErrorCode, string>> = {
  [-1]: "malformed UTF-8 or JSON input",
  [-2]: "output buffer too small",
  [-3]: "malformed ONNX protobuf or .bonnx bundle",
  [-4]: "unsupported operator or dtype",
  [-5]: "runtime or tensor error",
  [-6]: "tokenizer error",
  [-7]: "missing expected output tensor",
  [-8]: "invalid, stale, or already-freed handle",
};

/**
 * Type guard checking whether a numeric return value is a known {@link BonnxErrorCode}.
 *
 * @param code - Numeric value returned by an ABI call.
 * @returns `true` if `code` is in {@link ERROR_MESSAGES}.
 */
export function isBonnxErrorCode(code: number): code is BonnxErrorCode {
  return Object.prototype.hasOwnProperty.call(ERROR_MESSAGES, code);
}

/**
 * Error thrown when any `bonnx` ABI function returns a negative error code or
 * refuses a call on a closed handle.
 */
export class BonnxError extends Error {
  /** Negative ABI error code (`-1` to `-8`, or an unknown future code). */
  readonly code: BonnxErrorCode | (number & {});

  /**
   * @param code - Negative ABI return code.
   * @param context - Optional operation name prepended to the message.
   */
  constructor(code: BonnxErrorCode | (number & {}), context?: string) {
    const detail = isBonnxErrorCode(code) ? ERROR_MESSAGES[code] : `error code ${code}`;
    super(context ? `bonnx: ${context}: ${detail} (${code})` : `bonnx: ${detail} (${code})`);
    this.name = "BonnxError";
    this.code = code;
  }
}

/** Model kind stored inside a `.bonnx` bundle's metadata JSON. */
export type BundleKind = "embed" | "rerank" | (string & {});

/** Metadata JSON header stored uncompressed in `.bonnx` section `kind = 1`. */
export interface BundleMeta {
  /** Human-readable model name. */
  readonly name: string;
  /** Model task kind (`"embed"` or `"rerank"`). */
  readonly kind: BundleKind;
  /** Default maximum token sequence length. */
  readonly max_length: number;
  /** Whether embeddings are L2-normalized. */
  readonly normalize: boolean;
  /** Name of the primary output tensor in the ONNX graph. */
  readonly output_name: string;
  /** Output embedding vector dimension (`0` for rerankers). */
  readonly dim: number;
}

/** ONNX opset domain/version entry returned by {@link ModelInspectInfo}. */
export interface OpsetInfo {
  /** Opset domain name (`"ai.onnx"` for the default empty domain). */
  readonly domain: string;
  /** Opset integer version. */
  readonly version: number;
}

/** Structural summary returned by `bonnx_inspect_json`. */
export interface ModelInspectInfo {
  /** Encoded model byte length. */
  readonly bytes: number;
  /** ONNX IR version integer. */
  readonly ir_version: number;
  /** Exporting framework name. */
  readonly producer_name: string;
  /** Exporting framework version string. */
  readonly producer_version: string;
  /** Declared opset imports. */
  readonly opsets: readonly OpsetInfo[];
  /** Number of graph nodes. */
  readonly nodes: number;
  /** Number of initializer tensors. */
  readonly initializers: number;
  /** Number of `value_info` entries. */
  readonly value_info: number;
  /** Number of model-local `FunctionProto` definitions. */
  readonly functions: number;
}

/** Validation report returned by `bonnx_check_json`. */
export interface ModelCheckResult {
  /** `true` when the graph is structurally valid and fully covered. */
  readonly ok: boolean;
  /** Total graph nodes inspected. */
  readonly node_count: number;
  /** Nodes matched to an implemented operator. */
  readonly implemented_nodes: number;
  /** Known ONNX nodes without runtime implementation. */
  readonly unsupported_nodes: number;
  /** Nodes whose operator name is not in the registry. */
  readonly unknown_nodes: number;
  /** Validation errors blocking execution. */
  readonly errors: readonly string[];
  /** Non-fatal validation warnings. */
  readonly warnings: readonly string[];
}

/** Single ranked result from cosine similarity top-K search. */
export interface TopKHit {
  /** Zero-based row index in the flat row-major `corpus` array. */
  readonly index: number;
  /** Cosine similarity score (higher is more similar). */
  readonly score: number;
}

/** External weight blob paired with an ONNX graph that references it. */
export interface ExternalWeights {
  /** Filename referenced by the graph's `external_data` entries. */
  readonly name: string;
  /** Raw bytes of the external weight blob. */
  readonly data: Uint8Array;
}

/**
 * Model source accepted by `embedder()` / `reranker()` / `open()`:
 * either a self-contained `.bonnx` bundle, or separate ONNX model and `tokenizer.json` bytes
 * (with optional external weight blob).
 */
export type ModelInput =
  | Uint8Array
  | {
      /** Raw ONNX model bytes (plain, `.gz`, or `.zst`). */
      readonly model: Uint8Array;
      /** Raw UTF-8 bytes of `tokenizer.json`. */
      readonly tokenizer: Uint8Array;
      /** Optional external weight blob referenced by `model`. */
      readonly external?: ExternalWeights;
    };

/**
 * Accepted input types for loading a zero-import `bonnx` WebAssembly module.
 * Passing a `Response`, `URL`, or URL string uses `WebAssembly.instantiateStreaming`
 * when supported so browsers compile Wasm concurrently while downloading.
 */
export type WasmSource = BufferSource | WebAssembly.Module | Response | URL | string;

/** Typed raw export table for `bonnx.wasm` / `bonnx.wasm`. */
export interface WasmExports {
  readonly memory: WebAssembly.Memory;
  readonly __wasm_call_ctors?: () => void;
  blood_alloc(size: number, align: number): number;
  blood_free(ptr: number, size: number): void;
  bonnx_version(): number;
  bonnx_op_count(): number;
  bonnx_bundle_meta_json?(bp: number, bl: number, op: number, ol: number): bigint;
  bonnx_inspect_json?(mp: number, ml: number, op: number, ol: number): bigint;
  bonnx_check_json?(mp: number, ml: number, op: number, ol: number): bigint;
  bonnx_tokenize_ids?(tp: number, tl: number, xp: number, xl: number, maxLen: number, op: number, ol: number): bigint;
  bonnx_decode_ids?(tp: number, tl: number, ip: number, il: number, skipSpecial: number, op: number, ol: number): bigint;
  bonnx_cosine_topk_f32?(
    qp: number, ql: number,
    cp: number, cl: number,
    dim: number, k: number,
    ip: number, il: number,
    sp: number, sl: number,
  ): bigint;
  bonnx_embedder_open?(mp: number, ml: number, tp: number, tl: number, maxLen: number): bigint;
  bonnx_embedder_open_bundle?(bp: number, bl: number, maxLen: number): bigint;
  bonnx_embedder_open_external?(
    mp: number, ml: number,
    ep: number, el: number,
    xp: number, xl: number,
    tp: number, tl: number,
    maxLen: number,
  ): bigint;
  bonnx_embedder_dim?(h: bigint): bigint;
  bonnx_embedder_embed_f32?(h: bigint, xp: number, xl: number, op: number, ol: number): bigint;
  bonnx_embedder_embed_batch_f32?(
    h: bigint,
    bp: number, bl: number,
    lp: number, ll: number,
    op: number, ol: number,
  ): bigint;
  bonnx_embedder_embed_and_search_f32?(
    h: bigint,
    qp: number, ql: number,
    cp: number, cl: number,
    k: number,
    ip: number, il: number,
    sp: number, sl: number,
  ): bigint;
  bonnx_embedder_free?(h: bigint): number;
  bonnx_reranker_open?(mp: number, ml: number, tp: number, tl: number, maxLen: number): bigint;
  bonnx_reranker_open_bundle?(bp: number, bl: number, maxLen: number): bigint;
  bonnx_reranker_open_external?(
    mp: number, ml: number,
    ep: number, el: number,
    xp: number, xl: number,
    tp: number, tl: number,
    maxLen: number,
  ): bigint;
  bonnx_reranker_score_batch_f32?(
    h: bigint,
    qp: number, ql: number,
    dp: number, dl: number,
    lp: number, ll: number,
    op: number, ol: number,
  ): bigint;
  bonnx_reranker_free?(h: bigint): number;
  bonnx_session_open?(mp: number, ml: number): bigint;
  bonnx_session_open_bundle?(bp: number, bl: number): bigint;
  bonnx_session_open_external?(mp: number, ml: number, ep: number, el: number, xp: number, xl: number): bigint;
  bonnx_session_open_external_pack?(mp: number, ml: number, pp: number, pl: number): bigint;
  bonnx_session_set_options?(h: bigint, op: number, ol: number): bigint;
  bonnx_session_metadata_json?(h: bigint, op: number, ol: number): bigint;
  bonnx_session_inputs_json?(h: bigint, op: number, ol: number): bigint;
  bonnx_session_outputs_json?(h: bigint, op: number, ol: number): bigint;
  bonnx_session_run?(h: bigint, rp: number, rl: number): bigint;
  bonnx_session_run_outputs?(h: bigint, rp: number, rl: number, np: number, nl: number): bigint;
  bonnx_session_run_values?(h: bigint, rp: number, rl: number): bigint;
  bonnx_session_read_output?(h: bigint, op: number, ol: number): bigint;
  bonnx_session_free?(h: bigint): number;
}

/** ONNX element dtype codes supported by the generic binary tensor-pack ABI. */
export const DTYPE_CODES = {
  f32: 1,
  u8: 2,
  i8: 3,
  u16: 4,
  i16: 5,
  i32: 6,
  i64: 7,
  string: 8,
  bool: 9,
  f16: 10,
  f64: 11,
  u32: 12,
  u64: 13,
  complex64: 14,
  complex128: 15,
  bf16: 16,
  f8e4m3fn: 17,
  f8e4m3fnuz: 18,
  f8e5m2: 19,
  f8e5m2fnuz: 20,
  u4: 21,
  i4: 22,
  f4e2m1: 23,
  f8e8m0: 24,
  u2: 25,
  i2: 26,
  f6e2m3: 27,
  f6e3m2: 28,
} as const;

export type TensorDType = keyof typeof DTYPE_CODES;

export type TensorArray =
  | Float32Array
  | Float64Array
  | BigInt64Array
  | BigUint64Array
  | Int32Array
  | Uint32Array
  | Int16Array
  | Uint16Array
  | Int8Array
  | Uint8Array;

export type TensorData = TensorArray | readonly string[];

/** First-class dense row-major tensor passed to or returned from {@link Session.run}. */
export class Tensor {
  readonly dtype: TensorDType;
  readonly shape: readonly number[];
  readonly data: TensorData;

  constructor(data: TensorData, shape: readonly number[], dtype?: TensorDType) {
    this.data = data;
    this.shape = shape;
    this.dtype = dtype ?? inferDType(data);
  }

  /** Total element count (`product(shape)`). */
  get size(): number {
    let n = 1;
    for (const d of this.shape) n *= d;
    return n;
  }

  /** Backing byte length for numeric/bool tensors (`0` for string tensors). */
  get byteLength(): number {
    return Array.isArray(this.data) ? 0 : (this.data as TensorArray).byteLength;
  }

  static f32(data: Float32Array | readonly number[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof Float32Array ? data : Float32Array.from(data), shape, "f32");
  }
  static f64(data: Float64Array | readonly number[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof Float64Array ? data : Float64Array.from(data), shape, "f64");
  }
  static i64(data: BigInt64Array | readonly (bigint | number)[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof BigInt64Array ? data : BigInt64Array.from(data, (v) => BigInt(v)), shape, "i64");
  }
  static i32(data: Int32Array | readonly number[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof Int32Array ? data : Int32Array.from(data), shape, "i32");
  }
  static u8(data: Uint8Array | readonly number[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof Uint8Array ? data : Uint8Array.from(data), shape, "u8");
  }
  static i8(data: Int8Array | readonly number[], shape: readonly number[]): Tensor {
    return new Tensor(data instanceof Int8Array ? data : Int8Array.from(data), shape, "i8");
  }
  static bool(data: Uint8Array | readonly boolean[], shape: readonly number[]): Tensor {
    return new Tensor(
      data instanceof Uint8Array ? data : Uint8Array.from(data, (v) => (v ? 1 : 0)),
      shape,
      "bool",
    );
  }
  static f16(data: Uint16Array, shape: readonly number[]): Tensor {
    return new Tensor(data, shape, "f16");
  }
  static bf16(data: Uint16Array, shape: readonly number[]): Tensor {
    return new Tensor(data, shape, "bf16");
  }
  static string(data: readonly string[], shape: readonly number[]): Tensor {
    return new Tensor(data, shape, "string");
  }
  /**
   * Allocate a zero-initialized tensor for any supported ONNX dtype and shape.
   * Useful for empty KV-cache tensors (for example `[1, heads, 0, headDim]`) and preallocation.
   */
  static empty(dtype: TensorDType, shape: readonly number[]): Tensor {
    let size = 1;
    for (const d of shape) {
      if (!Number.isInteger(d) || d < 0) {
        throw new RangeError(`Tensor.empty: invalid dimension ${d}`);
      }
      size *= d;
    }
    let data: TensorData;
    switch (dtype) {
      case "string":
        data = new Array<string>(size).fill("");
        break;
      case "complex64":
        data = new Float32Array(size * 2);
        break;
      case "complex128":
        data = new Float64Array(size * 2);
        break;
      case "f32":
        data = new Float32Array(size);
        break;
      case "f64":
        data = new Float64Array(size);
        break;
      case "i64":
        data = new BigInt64Array(size);
        break;
      case "u64":
        data = new BigUint64Array(size);
        break;
      case "i32":
        data = new Int32Array(size);
        break;
      case "u32":
        data = new Uint32Array(size);
        break;
      case "i16":
        data = new Int16Array(size);
        break;
      case "u16":
      case "f16":
      case "bf16":
        data = new Uint16Array(size);
        break;
      case "i8":
      case "i4":
      case "i2":
        data = new Int8Array(size);
        break;
      default:
        data = new Uint8Array(size);
        break;
    }
    return new Tensor(data, [...shape], dtype);
  }
  static from(input: TensorInput): Tensor {
    return input instanceof Tensor ? input : new Tensor(input.data, input.shape, input.dtype);
  }
}

/** Input tensor accepted by {@link Session.run}; `dtype` is inferred from data when omitted. */
export interface TensorInput {
  readonly dtype?: TensorDType;
  readonly shape: readonly number[];
  readonly data: TensorData;
}

function inferDType(data: TensorData): TensorDType {
  if (Array.isArray(data)) return "string";
  if (data instanceof Float32Array) return "f32";
  if (data instanceof Float64Array) return "f64";
  if (data instanceof BigInt64Array) return "i64";
  if (data instanceof BigUint64Array) return "u64";
  if (data instanceof Int32Array) return "i32";
  if (data instanceof Uint32Array) return "u32";
  if (data instanceof Int16Array) return "i16";
  if (data instanceof Uint16Array) return "u16";
  if (data instanceof Int8Array) return "i8";
  return "u8";
}

/** ONNX `TypeProto` value category reported by `ValueInfo`. */
export type ValueKind =
  | "tensor"
  | "sequence"
  | "map"
  | "optional"
  | "sparse_tensor"
  | "opaque"
  | "unknown";

/** Declared graph input or output metadata following ONNX `ValueInfoProto` (`-1` marks a dynamic dimension). */
export interface TensorInfo {
  readonly name: string;
  readonly dtype: TensorDType | "unknown";
  readonly onnxDtype: number;
  readonly shape: readonly number[];
  /** ONNX `TypeProto` kind (`"tensor"`, `"sequence"`, `"map"`, `"optional"`, `"sparse_tensor"`, `"opaque"`). */
  readonly kind?: ValueKind;
  /** Symbolic dimension names per axis (`""` for static or anonymous dimensions). */
  readonly dimParams?: readonly string[];
  /** True when the model omits rank information for this tensor. */
  readonly unknownRank?: boolean;
  /** Optional ONNX `doc_string` attached to the `ValueInfoProto`. */
  readonly docString?: string;
}

/** ONNX-spec alias for {@link TensorInfo}. */
export type ValueInfo = TensorInfo;

/** ONNX `ModelProto` metadata exposed on an open {@link Session}. */
export interface ModelMetadata {
  readonly irVersion: number;
  readonly producerName: string;
  readonly producerVersion: string;
  readonly domain: string;
  readonly modelVersion: number;
  readonly docString: string;
  readonly graphName: string;
  readonly opsets: readonly OpsetInfo[];
  readonly metadata: Readonly<Record<string, string>>;
}

/** Options controlling session execution mode. */
export interface SessionOptions {
  /** `"parallel"` (default on native) or `"sequential"` (single-threaded / deterministic). */
  readonly executionMode?: "parallel" | "sequential";
}

/** Per-call inference options for {@link Session.run}. */
export interface RunOptions {
  /** Optional subset of output tensor names to return (omitted = all declared outputs). */
  readonly outputs?: readonly string[];
  /** Optional cancellation signal (used by Web Worker RPC). */
  readonly signal?: AbortSignal;
}

/** External weight shard(s) accepted by {@link Bonnx.open} / `Session.open`. */
export type ExternalWeightsInput =
  | ExternalWeights
  | readonly ExternalWeights[]
  | Readonly<Record<string, Uint8Array>>;

/** Input source accepted by {@link Bonnx.open} / `Session.open`. */
export type RawModelInput =
  | Uint8Array
  | { readonly model: Uint8Array; readonly external?: ExternalWeightsInput };

const CODE_TO_DTYPE = Object.fromEntries(
  Object.entries(DTYPE_CODES).map(([k, v]) => [v, k as TensorDType]),
) as Record<number, TensorDType>;

export function normalizeExternalWeights(input?: ExternalWeightsInput): ExternalWeights[] {
  if (!input) return [];
  if (Array.isArray(input)) return [...input];
  if (typeof (input as ExternalWeights).name === "string" && (input as ExternalWeights).data instanceof Uint8Array) {
    return [input as ExternalWeights];
  }
  return Object.entries(input as Readonly<Record<string, Uint8Array>>).map(([name, data]) => ({ name, data }));
}

/** Encode multiple external `.onnx_data` shards into one ABI pack buffer. */
export function encodeExternalPack(blobs: ExternalWeightsInput): Uint8Array {
  const list = normalizeExternalWeights(blobs);
  const encNames = list.map((b) => textEncoder.encode(b.name));
  let total = 4;
  for (let i = 0; i < list.length; i++) {
    total += 4 + encNames[i].byteLength + 8 + list[i].data.byteLength;
  }
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, list.length, true);
  let pos = 4;
  for (let i = 0; i < list.length; i++) {
    const nb = encNames[i];
    const data = list[i].data;
    view.setUint32(pos, nb.byteLength, true); pos += 4;
    out.set(nb, pos); pos += nb.byteLength;
    view.setBigUint64(pos, BigInt(data.byteLength), true); pos += 8;
    out.set(data, pos); pos += data.byteLength;
  }
  return out;
}

/** Encode a list of UTF-8 tensor names into the `bonnx_session_run_outputs` wire format. */
export function encodeNameList(names?: readonly string[]): Uint8Array {
  if (!names || names.length === 0) return new Uint8Array(0);
  const enc = names.map((s) => textEncoder.encode(s));
  let total = 4;
  for (const b of enc) total += 4 + b.byteLength;
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, enc.length, true);
  let pos = 4;
  for (const b of enc) {
    view.setUint32(pos, b.byteLength, true); pos += 4;
    out.set(b, pos); pos += b.byteLength;
  }
  return out;
}

function normalizeTensorInfo(raw: Record<string, unknown>): TensorInfo {
  const rawDtype = raw.dtype;
  const rawCode = typeof raw.onnx_dtype === "number"
    ? raw.onnx_dtype
    : typeof rawDtype === "number"
      ? rawDtype
      : 0;
  const dtype: TensorDType | "unknown" =
    typeof rawDtype === "string" && rawDtype in DTYPE_CODES
      ? (rawDtype as TensorDType)
      : (CODE_TO_DTYPE[rawCode] ?? "unknown");
  const info: TensorInfo = {
    name: String(raw.name ?? ""),
    dtype,
    onnxDtype: rawCode,
    shape: Array.isArray(raw.shape) ? raw.shape.map((d) => Number(d)) : [],
    ...(typeof raw.kind === "string" ? { kind: raw.kind as ValueKind } : {}),
    ...(Array.isArray(raw.dim_params) ? { dimParams: raw.dim_params.map((p) => String(p)) } : {}),
    ...(typeof raw.unknown_rank === "boolean" ? { unknownRank: raw.unknown_rank } : {}),
    ...(typeof raw.doc_string === "string" && raw.doc_string.length > 0 ? { docString: raw.doc_string } : {}),
  };
  return info;
}

function normalizeModelMetadata(raw: Record<string, unknown>): ModelMetadata {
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

/** Tagged value supporting dense tensors, string tensors, sequences, optionals, and maps. */
export type BonnxValue =
  | Tensor
  | { readonly kind: "tensor"; readonly value: Tensor }
  | { readonly kind: "strings"; readonly shape: readonly number[]; readonly data: readonly Uint8Array[] }
  | { readonly kind: "sequence"; readonly items: readonly BonnxValue[] }
  | { readonly kind: "optional"; readonly value: BonnxValue | null }
  | { readonly kind: "map"; readonly entries: readonly (readonly [BonnxValue, BonnxValue])[] };

function encodeTensorBodyParts(t: TensorInput): { dtype: TensorDType; payload: Uint8Array } {
  const dtype = t.dtype ?? inferDType(t.data);
  if (dtype === "string") {
    const strs = t.data as readonly string[];
    const enc = strs.map((s) => textEncoder.encode(s));
    let sLen = 0;
    for (const b of enc) sLen += 4 + b.byteLength;
    const payload = new Uint8Array(sLen);
    const sv = new DataView(payload.buffer);
    let sp = 0;
    for (const b of enc) {
      sv.setUint32(sp, b.byteLength, true); sp += 4;
      payload.set(b, sp); sp += b.byteLength;
    }
    return { dtype, payload };
  }
  const arr = t.data as TensorArray;
  return { dtype, payload: new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength) };
}

function writeTensorBody(out: Uint8Array, view: DataView, pos: number, t: TensorInput, dtype: TensorDType, raw: Uint8Array): number {
  view.setInt32(pos, DTYPE_CODES[dtype], true); pos += 4;
  view.setUint32(pos, t.shape.length, true); pos += 4;
  for (const d of t.shape) { view.setBigUint64(pos, BigInt(d), true); pos += 8; }
  view.setBigUint64(pos, BigInt(raw.byteLength), true); pos += 8;
  out.set(raw, pos); pos += raw.byteLength;
  return pos;
}

function readTensorBody(bytes: Uint8Array, view: DataView, pos: number): { tensor: Tensor; pos: number } {
  const code = view.getInt32(pos, true); pos += 4;
  const rank = view.getUint32(pos, true); pos += 4;
  const shape: number[] = new Array(rank);
  for (let r = 0; r < rank; r++) { shape[r] = Number(view.getBigUint64(pos, true)); pos += 8; }
  const byteLen = Number(view.getBigUint64(pos, true)); pos += 8;
  const copy = bytes.slice(pos, pos + byteLen); pos += byteLen;
  const dtype = CODE_TO_DTYPE[code];
  if (!dtype) throw new BonnxError(ERROR_CODES.UNSUPPORTED, `unsupported output dtype code ${code}`);
  let data: TensorData;
  if (dtype === "string") {
    const sv = new DataView(copy.buffer, copy.byteOffset, copy.byteLength);
    const strs: string[] = [];
    let sp = 0;
    while (sp < copy.byteLength) {
      const sl = sv.getUint32(sp, true); sp += 4;
      strs.push(textDecoder.decode(copy.subarray(sp, sp + sl))); sp += sl;
    }
    data = strs;
  } else if (dtype === "f32" || dtype === "complex64") data = new Float32Array(copy.buffer);
  else if (dtype === "f64" || dtype === "complex128") data = new Float64Array(copy.buffer);
  else if (dtype === "i64") data = new BigInt64Array(copy.buffer);
  else if (dtype === "u64") data = new BigUint64Array(copy.buffer);
  else if (dtype === "i32") data = new Int32Array(copy.buffer);
  else if (dtype === "u32") data = new Uint32Array(copy.buffer);
  else if (dtype === "i16") data = new Int16Array(copy.buffer);
  else if (dtype === "u16" || dtype === "f16" || dtype === "bf16") data = new Uint16Array(copy.buffer);
  else if (dtype === "i8" || dtype === "i4" || dtype === "i2") data = new Int8Array(copy.buffer);
  else data = copy;
  return { tensor: new Tensor(data, shape, dtype), pos };
}

/** Encode a named tensor map into the little-endian `bonnx_session_run` wire format. */
export function encodeTensorPack(tensors: Readonly<Record<string, TensorInput>>): Uint8Array {
  const entries = Object.entries(tensors);
  const encodedNames = entries.map(([k]) => textEncoder.encode(k));
  const encoded = entries.map(([, t]) => encodeTensorBodyParts(t));
  let total = 4;
  for (let i = 0; i < entries.length; i++) {
    total += 4 + encodedNames[i].byteLength + 8 + entries[i][1].shape.length * 8 + 8 + encoded[i].payload.byteLength;
  }
  const out = new Uint8Array(total);
  const view = new DataView(out.buffer);
  view.setUint32(0, entries.length, true);
  let pos = 4;
  for (let i = 0; i < entries.length; i++) {
    const nb = encodedNames[i];
    view.setUint32(pos, nb.byteLength, true); pos += 4;
    out.set(nb, pos); pos += nb.byteLength;
    pos = writeTensorBody(out, view, pos, entries[i][1], encoded[i].dtype, encoded[i].payload);
  }
  return out;
}

/** Decode a little-endian tensor-pack buffer returned by `bonnx_session_read_output`. */
export function decodeTensorPack(bytes: Uint8Array): Record<string, Tensor> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = view.getUint32(0, true);
  let pos = 4;
  const out: Record<string, Tensor> = {};
  for (let i = 0; i < count; i++) {
    const nameLen = view.getUint32(pos, true); pos += 4;
    const name = textDecoder.decode(bytes.subarray(pos, pos + nameLen)); pos += nameLen;
    const res = readTensorBody(bytes, view, pos);
    pos = res.pos;
    out[name] = res.tensor;
  }
  return out;
}

function encodeValueRecordBytes(v: BonnxValue, chunks: Uint8Array[]): void {
  if (v instanceof Tensor) {
    const { dtype, payload } = encodeTensorBodyParts(v);
    const hdr = new Uint8Array(1 + 8 + v.shape.length * 8 + 8);
    const hv = new DataView(hdr.buffer);
    hdr[0] = 0;
    hv.setInt32(1, DTYPE_CODES[dtype], true);
    hv.setUint32(5, v.shape.length, true);
    let p = 9;
    for (const d of v.shape) { hv.setBigUint64(p, BigInt(d), true); p += 8; }
    hv.setBigUint64(p, BigInt(payload.byteLength), true);
    chunks.push(hdr, payload);
    return;
  }
  if (v.kind === "tensor") {
    encodeValueRecordBytes(v.value, chunks);
    return;
  }
  if (v.kind === "strings") {
    let payloadLen = 0;
    for (const item of v.data) payloadLen += 4 + item.byteLength;
    const hdr = new Uint8Array(1 + 4 + v.shape.length * 8 + 8);
    const hv = new DataView(hdr.buffer);
    hdr[0] = 1;
    hv.setUint32(1, v.shape.length, true);
    let p = 5;
    for (const d of v.shape) { hv.setBigUint64(p, BigInt(d), true); p += 8; }
    hv.setBigUint64(p, BigInt(payloadLen), true);
    chunks.push(hdr);
    const body = new Uint8Array(payloadLen);
    const bv = new DataView(body.buffer);
    let bp = 0;
    for (const item of v.data) {
      bv.setUint32(bp, item.byteLength, true); bp += 4;
      body.set(item, bp); bp += item.byteLength;
    }
    chunks.push(body);
    return;
  }
  if (v.kind === "sequence") {
    const hdr = new Uint8Array(5);
    hdr[0] = 2;
    new DataView(hdr.buffer).setUint32(1, v.items.length, true);
    chunks.push(hdr);
    for (const item of v.items) encodeValueRecordBytes(item, chunks);
    return;
  }
  if (v.kind === "optional") {
    if (v.value === null) {
      chunks.push(new Uint8Array([3, 0]));
    } else {
      chunks.push(new Uint8Array([3, 1]));
      encodeValueRecordBytes(v.value, chunks);
    }
    return;
  }
  const hdr = new Uint8Array(5);
  hdr[0] = 4;
  new DataView(hdr.buffer).setUint32(1, v.entries.length, true);
  chunks.push(hdr);
  for (const [k, val] of v.entries) {
    encodeValueRecordBytes(k, chunks);
    encodeValueRecordBytes(val, chunks);
  }
}

/** Encode a named `BonnxValue` map into the recursive `bonnx_session_run_values` wire format. */
export function encodeValuePack(values: Readonly<Record<string, BonnxValue>>): Uint8Array {
  const entries = Object.entries(values);
  const chunks: Uint8Array[] = [];
  const head = new Uint8Array(4);
  new DataView(head.buffer).setUint32(0, entries.length, true);
  chunks.push(head);
  for (const [name, val] of entries) {
    const nb = textEncoder.encode(name);
    const nh = new Uint8Array(4);
    new DataView(nh.buffer).setUint32(0, nb.byteLength, true);
    chunks.push(nh, nb);
    encodeValueRecordBytes(val, chunks);
  }
  let total = 0;
  for (const c of chunks) total += c.byteLength;
  const out = new Uint8Array(total);
  let pos = 0;
  for (const c of chunks) { out.set(c, pos); pos += c.byteLength; }
  return out;
}

function decodeValueRecord(bytes: Uint8Array, view: DataView, pos: number, depth: number): { value: BonnxValue; pos: number } {
  if (depth > 32) throw new BonnxError(ERROR_CODES.RUNTIME, "value pack nesting exceeds max depth");
  const tag = bytes[pos++];
  if (tag === 0) {
    const res = readTensorBody(bytes, view, pos);
    return { value: res.tensor, pos: res.pos };
  }
  if (tag === 1) {
    const rank = view.getUint32(pos, true); pos += 4;
    const shape: number[] = new Array(rank);
    for (let r = 0; r < rank; r++) { shape[r] = Number(view.getBigUint64(pos, true)); pos += 8; }
    const byteLen = Number(view.getBigUint64(pos, true)); pos += 8;
    const end = pos + byteLen;
    const data: Uint8Array[] = [];
    while (pos < end) {
      const sl = view.getUint32(pos, true); pos += 4;
      data.push(bytes.slice(pos, pos + sl)); pos += sl;
    }
    return { value: { kind: "strings", shape, data }, pos };
  }
  if (tag === 2) {
    const len = view.getUint32(pos, true); pos += 4;
    const items: BonnxValue[] = new Array(len);
    for (let i = 0; i < len; i++) {
      const r = decodeValueRecord(bytes, view, pos, depth + 1);
      items[i] = r.value; pos = r.pos;
    }
    return { value: { kind: "sequence", items }, pos };
  }
  if (tag === 3) {
    const present = bytes[pos++];
    if (present === 0) return { value: { kind: "optional", value: null }, pos };
    const r = decodeValueRecord(bytes, view, pos, depth + 1);
    return { value: { kind: "optional", value: r.value }, pos: r.pos };
  }
  if (tag === 4) {
    const len = view.getUint32(pos, true); pos += 4;
    const entries: [BonnxValue, BonnxValue][] = new Array(len);
    for (let i = 0; i < len; i++) {
      const kr = decodeValueRecord(bytes, view, pos, depth + 1);
      const vr = decodeValueRecord(bytes, view, kr.pos, depth + 1);
      entries[i] = [kr.value, vr.value]; pos = vr.pos;
    }
    return { value: { kind: "map", entries }, pos };
  }
  throw new BonnxError(ERROR_CODES.RUNTIME, `unknown value pack tag ${tag}`);
}

/** Decode a recursive `value_pack` buffer returned by `bonnx_session_run_values`. */
export function decodeValuePack(bytes: Uint8Array): Record<string, BonnxValue> {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const count = view.getUint32(0, true);
  let pos = 4;
  const out: Record<string, BonnxValue> = {};
  for (let i = 0; i < count; i++) {
    const nameLen = view.getUint32(pos, true); pos += 4;
    const name = textDecoder.decode(bytes.subarray(pos, pos + nameLen)); pos += nameLen;
    const res = decodeValueRecord(bytes, view, pos, 0);
    pos = res.pos;
    out[name] = res.value;
  }
  return out;
}

/**
 * Instantiate a zero-import `bonnx` WebAssembly module from bytes, a precompiled
 * `WebAssembly.Module`, a `Response`, or a URL (using streaming compilation when
 * available). Calls `__wasm_call_ctors` when present.
 *
 * @param source - Wasm binary bytes, `WebAssembly.Module`, `Response`, or URL.
 * @returns Typed module exports sharing one linear memory.
 */
export async function instantiateBonnxWasm(source: WasmSource): Promise<WasmExports> {
  let instance: WebAssembly.Instance;
  if (source instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(source, {});
  } else if (typeof source === "string" || source instanceof URL || source instanceof Response) {
    const response = source instanceof Response ? source : await fetch(source);
    if (!response.ok) {
      throw new Error(`bonnx wasm: failed to fetch module (HTTP ${response.status})`);
    }
    const contentType = response.headers.get("content-type") ?? "";
    if (
      typeof WebAssembly.instantiateStreaming === "function" &&
      contentType.includes("application/wasm")
    ) {
      const result = await WebAssembly.instantiateStreaming(response, {});
      instance = result.instance;
    } else {
      const bytes = await response.arrayBuffer();
      const result = (await WebAssembly.instantiate(bytes, {})) as
        | WebAssembly.WebAssemblyInstantiatedSource
        | WebAssembly.Instance;
      instance = "instance" in result ? result.instance : result;
    }
  } else {
    const result = (await WebAssembly.instantiate(source, {})) as
      | WebAssembly.WebAssemblyInstantiatedSource
      | WebAssembly.Instance;
    instance = "instance" in result ? result.instance : result;
  }
  const exports = instance.exports as unknown as WasmExports;
  exports.__wasm_call_ctors?.();
  return exports;
}

const retiredExports = new WeakSet<WasmExports>();

function safeFree(e: WasmExports, ptr: number, size: number): void {
  if (retiredExports.has(e)) return;
  try {
    e.blood_free(ptr, size);
  } catch {
    // Blood 0.0.27 retires wasm32 instances after a trap; never mask the original error.
    retiredExports.add(e);
  }
}

/** @internal Allocate Wasm memory and copy `data` into it. */
export function allocAndCopy(e: WasmExports, data: Uint8Array): number {
  if (retiredExports.has(e)) {
    throw new Error("bonnx wasm: instance is retired after a trap; recreate it with Bonnx.load()");
  }
  const size = Math.max(1, data.byteLength);
  let p: number;
  try {
    p = e.blood_alloc(size, 16) >>> 0;
  } catch (err) {
    retiredExports.add(e);
    throw err;
  }
  if (!p) throw new Error(`bonnx wasm: blood_alloc(${size}) failed`);
  if (data.byteLength > 0) new Uint8Array(e.memory.buffer, p, data.byteLength).set(data);
  return p;
}

/** @internal Pack UTF-8 strings into a contiguous byte blob plus byte lengths. */
export function packTexts(texts: readonly string[]): { blob: Uint8Array; lengths: Uint32Array } {
  const encoded = texts.map((t) => textEncoder.encode(t));
  let total = 0;
  const lengths = new Uint32Array(encoded.length);
  for (let i = 0; i < encoded.length; i++) {
    lengths[i] = encoded[i].byteLength;
    total += encoded[i].byteLength;
  }
  const blob = new Uint8Array(total);
  let off = 0;
  for (const chunk of encoded) {
    blob.set(chunk, off);
    off += chunk.byteLength;
  }
  return { blob, lengths };
}

function requireExport<K extends keyof WasmExports>(e: WasmExports, name: K): NonNullable<WasmExports[K]> {
  const fn = e[name];
  if (!fn) throw new Error(`bonnx wasm: export '${String(name)}' is not present in this module`);
  return fn as NonNullable<WasmExports[K]>;
}

function callJsonExport<T>(
  e: WasmExports,
  fn: (ip: number, il: number, op: number, ol: number) => bigint,
  payload: Uint8Array,
  context: string,
): T {
  const pi = allocAndCopy(e, payload);
  let cap = 16384;
  try {
    while (true) {
      const po = e.blood_alloc(cap, 16) >>> 0;
      if (!po) throw new Error(`bonnx wasm: blood_alloc(${cap}) failed`);
      try {
        const rc = Number(fn(pi, payload.byteLength, po, cap));
        if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 8 * 1024 * 1024) {
          cap *= 2;
          continue;
        }
        if (rc < 0) throw new BonnxError(rc, context);
        return JSON.parse(textDecoder.decode(new Uint8Array(e.memory.buffer, po, rc))) as T;
      } finally {
        safeFree(e, po, cap);
      }
    }
  } finally {
    safeFree(e, pi, Math.max(1, payload.byteLength));
  }
}

/**
 * Zero-import WebAssembly runtime sharing one linear memory across calls.
 */
export class Bonnx {
  /** Raw typed Wasm export table. */
  readonly exports: WasmExports;

  /** True after a Wasm trap retired this instance (Blood 0.0.27+); recreate with `Bonnx.load()`. */
  get retired(): boolean {
    return retiredExports.has(this.exports);
  }

  private constructor(exports: WasmExports) {
    this.exports = exports;
  }

  /**
   * Load and initialize a `bonnx` WebAssembly module.
   *
   * @param source - Wasm binary bytes or precompiled `WebAssembly.Module`.
   * @returns Initialized runtime instance.
   */
  static async load(source: WasmSource): Promise<Bonnx> {
    return new Bonnx(await instantiateBonnxWasm(source));
  }

  /** Packed ABI version (`(major << 16) | (minor << 8) | patch`). */
  get version(): number {
    return this.exports.bonnx_version() >>> 0;
  }

  /** Total number of ONNX v1.24 operator schemas implemented. */
  get opCount(): number {
    return this.exports.bonnx_op_count() >>> 0;
  }

  /** Current size of the Wasm linear memory in bytes. */
  get memoryBytes(): number {
    return this.exports.memory.buffer.byteLength;
  }

  /**
   * Decode an in-memory ONNX model (plain, `.gz`, or `.zst`) and return its metadata summary.
   *
   * @throws {BonnxError} On malformed model bytes.
   */
  inspect(model: Uint8Array): ModelInspectInfo {
    const fn = requireExport(this.exports, "bonnx_inspect_json");
    return callJsonExport<ModelInspectInfo>(this.exports, fn, model, "inspect");
  }

  /**
   * Decode and validate an in-memory ONNX model or `.bonnx` bundle against
   * IR/opset compatibility, graph I/O, initializer data integrity, control-flow
   * subgraphs, operator coverage, and bundle snapshot/tokenizer integrity.
   *
   * @throws {BonnxError} On malformed model or bundle bytes.
   */
  check(model: Uint8Array): ModelCheckResult {
    const fn = requireExport(this.exports, "bonnx_check_json");
    return callJsonExport<ModelCheckResult>(this.exports, fn, model, "check");
  }

  /**
   * Read the uncompressed metadata JSON section (`kind = 1`) from a `.bonnx` bundle in O(1).
   *
   * @throws {BonnxError} On invalid bundle magic, version, or metadata JSON.
   */
  meta(bundle: Uint8Array): BundleMeta {
    const fn = requireExport(this.exports, "bonnx_bundle_meta_json");
    return callJsonExport<BundleMeta>(this.exports, fn, bundle, "meta");
  }

  /**
   * Tokenize UTF-8 `text` using a HuggingFace `tokenizer.json` payload.
   *
   * @param tokenizer - Raw UTF-8 bytes of `tokenizer.json`.
   * @param text - Input text to tokenize.
   * @param maxLength - Maximum token sequence length (`0` uses default `512`).
   * @returns Array of integer token IDs.
   * @throws {BonnxError} On invalid UTF-8, tokenizer JSON, or buffer overflow.
   */
  tokenize(tokenizer: Uint8Array, text: string, maxLength = 512): number[] {
    const fn = requireExport(this.exports, "bonnx_tokenize_ids");
    const e = this.exports;
    const raw = textEncoder.encode(text);
    const cap = Math.max(maxLength, 512);
    const pt = allocAndCopy(e, tokenizer);
    const px = allocAndCopy(e, raw);
    const po = e.blood_alloc(cap * 8, 16) >>> 0;
    try {
      const rc = Number(fn(pt, tokenizer.byteLength, px, raw.byteLength, maxLength, po, cap));
      if (rc < 0) throw new BonnxError(rc, "tokenize");
      const view = new BigInt64Array(e.memory.buffer, po, rc);
      const out: number[] = new Array(rc);
      for (let i = 0; i < rc; i++) out[i] = Number(view[i]);
      return out;
    } finally {
      safeFree(e, po, cap * 8);
      safeFree(e, px, Math.max(1, raw.byteLength));
      safeFree(e, pt, Math.max(1, tokenizer.byteLength));
    }
  }

  /**
   * Decode integer token IDs back to UTF-8 text using a HuggingFace `tokenizer.json`
   * (supports WordPiece, byte-level BPE, and Unigram tokenizers).
   *
   * @throws {BonnxError} On invalid UTF-8, tokenizer JSON, or buffer overflow.
   */
  decode(tokenizer: Uint8Array, ids: readonly number[] | BigInt64Array, skipSpecial = true): string {
    const fn = requireExport(this.exports, "bonnx_decode_ids");
    const e = this.exports;
    const idBuf = ids instanceof BigInt64Array ? ids : BigInt64Array.from(ids, (v) => BigInt(v));
    const pt = allocAndCopy(e, tokenizer);
    const pi = allocAndCopy(e, new Uint8Array(idBuf.buffer, idBuf.byteOffset, idBuf.byteLength));
    let cap = Math.max(256, idBuf.length * 16);
    try {
      while (true) {
        const po = e.blood_alloc(cap, 16) >>> 0;
        if (!po) throw new Error(`bonnx wasm: blood_alloc(${cap}) failed`);
        try {
          const rc = Number(fn(pt, tokenizer.byteLength, pi, idBuf.length, skipSpecial ? 1 : 0, po, cap));
          if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 8 * 1024 * 1024) {
            cap *= 2;
            continue;
          }
          if (rc < 0) throw new BonnxError(rc, "decode");
          return textDecoder.decode(new Uint8Array(e.memory.buffer, po, rc));
        } finally {
          safeFree(e, po, cap);
        }
      }
    } finally {
      safeFree(e, pi, Math.max(1, idBuf.byteLength));
      safeFree(e, pt, Math.max(1, tokenizer.byteLength));
    }
  }

  /**
   * Rank rows of a flat row-major `corpus` (`[nDocs * dim]`) by SIMD cosine similarity.
   *
   * @param query - Query embedding vector of length `dim`.
   * @param corpus - Flat row-major matrix of length `nDocs * dim`.
   * @param dim - Vector dimension.
   * @param k - Maximum number of top results to return.
   * @returns Top-K hits sorted by descending similarity.
   * @throws {BonnxError} On invalid shapes or runtime error.
   */
  topK(query: Float32Array, corpus: Float32Array, dim: number, k: number): TopKHit[] {
    const fn = requireExport(this.exports, "bonnx_cosine_topk_f32");
    const e = this.exports;
    const nDocs = Math.floor(corpus.length / dim);
    const want = Math.min(k, nDocs);
    const pq = allocAndCopy(e, new Uint8Array(query.buffer, query.byteOffset, query.byteLength));
    const pc = allocAndCopy(e, new Uint8Array(corpus.buffer, corpus.byteOffset, corpus.byteLength));
    const pi = e.blood_alloc(Math.max(1, want) * 4, 16) >>> 0;
    const ps = e.blood_alloc(Math.max(1, want) * 4, 16) >>> 0;
    try {
      const rc = Number(fn(pq, query.length, pc, corpus.length, dim, want, pi, Math.max(1, want), ps, Math.max(1, want)));
      if (rc < 0) throw new BonnxError(rc, "topK");
      const idxs = new Uint32Array(e.memory.buffer, pi, rc);
      const scores = new Float32Array(e.memory.buffer, ps, rc);
      const hits: TopKHit[] = [];
      for (let i = 0; i < rc; i++) hits.push({ index: idxs[i], score: scores[i] });
      return hits;
    } finally {
      safeFree(e, ps, Math.max(1, want) * 4);
      safeFree(e, pi, Math.max(1, want) * 4);
      safeFree(e, pc, Math.max(1, corpus.byteLength));
      safeFree(e, pq, Math.max(1, query.byteLength));
    }
  }

  /**
   * Open a reusable embedding session from a `.bonnx` bundle or `{ model, tokenizer, external? }`.
   *
   * @param input - Self-contained `.bonnx` bytes, or `{ model, tokenizer, external? }`.
   * @param maxLength - Optional max token sequence length (`0` preserves bundle default or `512`).
   * @throws {BonnxError} If the model, bundle, or tokenizer fails to load.
   */
  embedder(input: ModelInput, maxLength = 0): Embedder {
    const dimFn = requireExport(this.exports, "bonnx_embedder_dim");
    const e = this.exports;
    if (input instanceof Uint8Array) {
      const fn = requireExport(e, "bonnx_embedder_open_bundle");
      const pb = allocAndCopy(e, input);
      try {
        const h = fn(pb, input.byteLength, maxLength);
        if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "embedder");
        return new Embedder(e, h, Number(dimFn(h)));
      } finally {
        safeFree(e, pb, Math.max(1, input.byteLength));
      }
    }
    const pm = allocAndCopy(e, input.model);
    const pt = allocAndCopy(e, input.tokenizer);
    try {
      let h: bigint;
      if (input.external) {
        const fn = requireExport(e, "bonnx_embedder_open_external");
        const nameBytes = textEncoder.encode(input.external.name);
        const pn = allocAndCopy(e, nameBytes);
        const px = allocAndCopy(e, input.external.data);
        try {
          h = fn(pm, input.model.byteLength, pn, nameBytes.byteLength, px, input.external.data.byteLength, pt, input.tokenizer.byteLength, maxLength);
        } finally {
          safeFree(e, px, Math.max(1, input.external.data.byteLength));
          safeFree(e, pn, Math.max(1, nameBytes.byteLength));
        }
      } else {
        const fn = requireExport(e, "bonnx_embedder_open");
        h = fn(pm, input.model.byteLength, pt, input.tokenizer.byteLength, maxLength);
      }
      if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "embedder");
      return new Embedder(e, h, Number(dimFn(h)));
    } finally {
      safeFree(e, pt, Math.max(1, input.tokenizer.byteLength));
      safeFree(e, pm, Math.max(1, input.model.byteLength));
    }
  }

  /**
   * Open a reusable cross-encoder reranker session from a `.bonnx` bundle or `{ model, tokenizer }`.
   *
   * @param input - Self-contained `.bonnx` bytes, or `{ model, tokenizer }`.
   * @param maxLength - Optional max token sequence length (`0` preserves bundle default or `512`).
   * @throws {BonnxError} If the model, bundle, or tokenizer fails to load.
   */
  reranker(input: ModelInput, maxLength = 0): Reranker {
    const e = this.exports;
    if (input instanceof Uint8Array) {
      const fn = requireExport(e, "bonnx_reranker_open_bundle");
      const pb = allocAndCopy(e, input);
      try {
        const h = fn(pb, input.byteLength, maxLength);
        if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "reranker");
        return new Reranker(e, h);
      } finally {
        safeFree(e, pb, Math.max(1, input.byteLength));
      }
    }
    const pm = allocAndCopy(e, input.model);
    const pt = allocAndCopy(e, input.tokenizer);
    try {
      let h: bigint;
      if (input.external) {
        const fn = requireExport(e, "bonnx_reranker_open_external");
        const nameBytes = textEncoder.encode(input.external.name);
        const pn = allocAndCopy(e, nameBytes);
        const px = allocAndCopy(e, input.external.data);
        try {
          h = fn(pm, input.model.byteLength, pn, nameBytes.byteLength, px, input.external.data.byteLength, pt, input.tokenizer.byteLength, maxLength);
        } finally {
          safeFree(e, px, Math.max(1, input.external.data.byteLength));
          safeFree(e, pn, Math.max(1, nameBytes.byteLength));
        }
      } else {
        const fn = requireExport(e, "bonnx_reranker_open");
        h = fn(pm, input.model.byteLength, pt, input.tokenizer.byteLength, maxLength);
      }
      if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "reranker");
      return new Reranker(e, h);
    } finally {
      safeFree(e, pt, Math.max(1, input.tokenizer.byteLength));
      safeFree(e, pm, Math.max(1, input.model.byteLength));
    }
  }

  /**
   * Open ANY ONNX model (vision, audio, generative, tabular/ML, embedder, reranker)
   * for generic named-tensor inference.
   */
  open(input: RawModelInput): Session {
    const e = this.exports;
    let h: bigint;
    if (input instanceof Uint8Array) {
      const openFn = input.length >= 4 && input[0] === 0x42 && input[1] === 0x4f && input[2] === 0x4e && input[3] === 0x58
        ? requireExport(e, "bonnx_session_open_bundle")
        : requireExport(e, "bonnx_session_open");
      const pb = allocAndCopy(e, input);
      try {
        h = openFn(pb, input.byteLength);
      } finally {
        safeFree(e, pb, Math.max(1, input.byteLength));
      }
    } else if (input.external) {
      const blobs = normalizeExternalWeights(input.external);
      if (blobs.length > 1 || (blobs.length === 1 && e.bonnx_session_open_external_pack)) {
        const fn = requireExport(e, "bonnx_session_open_external_pack");
        const pack = encodeExternalPack(blobs);
        const pm = allocAndCopy(e, input.model);
        const pp = allocAndCopy(e, pack);
        try {
          h = fn(pm, input.model.byteLength, pp, pack.byteLength);
        } finally {
          safeFree(e, pp, Math.max(1, pack.byteLength));
          safeFree(e, pm, Math.max(1, input.model.byteLength));
        }
      } else if (blobs.length === 1) {
        const fn = requireExport(e, "bonnx_session_open_external");
        const nb = textEncoder.encode(blobs[0].name);
        const pm = allocAndCopy(e, input.model);
        const pn = allocAndCopy(e, nb);
        const px = allocAndCopy(e, blobs[0].data);
        try {
          h = fn(pm, input.model.byteLength, pn, nb.byteLength, px, blobs[0].data.byteLength);
        } finally {
          safeFree(e, px, Math.max(1, blobs[0].data.byteLength));
          safeFree(e, pn, Math.max(1, nb.byteLength));
          safeFree(e, pm, Math.max(1, input.model.byteLength));
        }
      } else {
        const fn = requireExport(e, "bonnx_session_open");
        const pm = allocAndCopy(e, input.model);
        try {
          h = fn(pm, input.model.byteLength);
        } finally {
          safeFree(e, pm, Math.max(1, input.model.byteLength));
        }
      }
    } else {
      const fn = requireExport(e, "bonnx_session_open");
      const pm = allocAndCopy(e, input.model);
      try {
        h = fn(pm, input.model.byteLength);
      } finally {
        safeFree(e, pm, Math.max(1, input.model.byteLength));
      }
    }
    if (h === 0n) throw new BonnxError(ERROR_CODES.BAD_MODEL, "open");
    return new Session(e, h);
  }
}

function readHandleRawJson<T>(
  e: WasmExports,
  handle: bigint,
  fn: (h: bigint, op: number, ol: number) => bigint,
  label: string,
): T {
  let cap = 4096;
  while (true) {
    const po = e.blood_alloc(cap, 1) >>> 0;
    try {
      const rc = Number(fn(handle, po, cap));
      if (rc === ERROR_CODES.BUF_TOO_SMALL && cap < 4 * 1024 * 1024) {
        cap *= 2;
        continue;
      }
      if (rc < 0) throw new BonnxError(rc, label);
      return JSON.parse(textDecoder.decode(new Uint8Array(e.memory.buffer, po, rc))) as T;
    } finally {
      safeFree(e, po, cap);
    }
  }
}

function readHandleJson(
  e: WasmExports,
  handle: bigint,
  fn: (h: bigint, op: number, ol: number) => bigint,
  label: string,
): TensorInfo[] {
  return readHandleRawJson<Record<string, unknown>[]>(e, handle, fn, label).map(normalizeTensorInfo);
}

/** Generic pure-Wasm session capable of running ANY supported ONNX model. */
export class Session {
  readonly inputs: readonly TensorInfo[];
  readonly outputs: readonly TensorInfo[];
  readonly metadata: ModelMetadata;
  #e: WasmExports;
  #handle: bigint;
  #closed = false;

  constructor(exports: WasmExports, handle: bigint) {
    this.#e = exports;
    this.#handle = handle;
    this.inputs = readHandleJson(exports, handle, requireExport(exports, "bonnx_session_inputs_json"), "inputs");
    this.outputs = readHandleJson(exports, handle, requireExport(exports, "bonnx_session_outputs_json"), "outputs");
    this.metadata = exports.bonnx_session_metadata_json
      ? normalizeModelMetadata(readHandleRawJson<Record<string, unknown>>(exports, handle, exports.bonnx_session_metadata_json, "metadata"))
      : normalizeModelMetadata({});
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
  input(name: string): TensorInfo | undefined {
    return this.inputs.find((info) => info.name === name);
  }

  /** Look up a declared graph output by exact name. */
  output(name: string): TensorInfo | undefined {
    return this.outputs.find((info) => info.name === name);
  }

  /** Run the model on arbitrary named dense tensors and return requested (or all) output tensors. */
  run(inputs: Readonly<Record<string, TensorInput>>, opts?: RunOptions): Record<string, Tensor> {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "session is closed");
    const readFn = requireExport(this.#e, "bonnx_session_read_output");
    const req = encodeTensorPack(inputs);
    const pr = allocAndCopy(this.#e, req);
    try {
      let outLen: number;
      if (opts?.outputs && opts.outputs.length > 0 && this.#e.bonnx_session_run_outputs) {
        const names = encodeNameList(opts.outputs);
        const pn = allocAndCopy(this.#e, names);
        try {
          outLen = Number(this.#e.bonnx_session_run_outputs(this.#handle, pr, req.byteLength, pn, names.byteLength));
        } finally {
          safeFree(this.#e, pn, Math.max(1, names.byteLength));
        }
      } else {
        const runFn = requireExport(this.#e, "bonnx_session_run");
        outLen = Number(runFn(this.#handle, pr, req.byteLength));
      }
      if (outLen < 0) throw new BonnxError(outLen, "run");
      const po = this.#e.blood_alloc(Math.max(1, outLen), 1) >>> 0;
      try {
        const rc = Number(readFn(this.#handle, po, outLen));
        if (rc < 0) throw new BonnxError(rc, "read_output");
        const all = decodeTensorPack(new Uint8Array(this.#e.memory.buffer, po, rc));
        if (opts?.outputs && opts.outputs.length > 0 && !this.#e.bonnx_session_run_outputs) {
          const filtered: Record<string, Tensor> = {};
          for (const k of opts.outputs) {
            if (!(k in all)) throw new BonnxError(ERROR_CODES.MISSING_OUTPUT, `missing output '${k}'`);
            filtered[k] = all[k];
          }
          return filtered;
        }
        return all;
      } finally {
        safeFree(this.#e, po, Math.max(1, outLen));
      }
    } finally {
      safeFree(this.#e, pr, Math.max(1, req.byteLength));
    }
  }

  /** Run the model on tagged ONNX values (tensors, strings, sequences, optionals, maps). */
  runValues(inputs: Readonly<Record<string, BonnxValue>>): Record<string, BonnxValue> {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "session is closed");
    const runFn = requireExport(this.#e, "bonnx_session_run_values");
    const readFn = requireExport(this.#e, "bonnx_session_read_output");
    const req = encodeValuePack(inputs);
    const pr = allocAndCopy(this.#e, req);
    try {
      const outLen = Number(runFn(this.#handle, pr, req.byteLength));
      if (outLen < 0) throw new BonnxError(outLen, "run_values");
      const po = this.#e.blood_alloc(Math.max(1, outLen), 1) >>> 0;
      try {
        const rc = Number(readFn(this.#handle, po, outLen));
        if (rc < 0) throw new BonnxError(rc, "read_output");
        return decodeValuePack(new Uint8Array(this.#e.memory.buffer, po, rc));
      } finally {
        safeFree(this.#e, po, Math.max(1, outLen));
      }
    } finally {
      safeFree(this.#e, pr, Math.max(1, req.byteLength));
    }
  }

  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#e.bonnx_session_free?.(this.#handle);
  }

  [Symbol.dispose](): void {
    this.close();
  }
}

/**
 * Reusable pure-Wasm embedding session backed by a generation-tagged `std.hot` handle.
 * Call {@link close} (or use `using`) to release memory deterministically.
 */
export class Embedder {
  /** Embedding vector dimension reported by the session. */
  readonly dim: number;
  #e: WasmExports;
  #handle: bigint;
  #closed = false;

  constructor(exports: WasmExports, handle: bigint, dim: number) {
    this.#e = exports;
    this.#handle = handle;
    this.dim = dim;
  }

  /**
   * Compute the embedding vector for a single UTF-8 string.
   *
   * @param text - Input text to embed.
   * @returns Detached `Float32Array` of length `dim`.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  embed(text: string): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    const fn = requireExport(this.#e, "bonnx_embedder_embed_f32");
    const cap = this.dim > 0 ? this.dim : 4096;
    const raw = textEncoder.encode(text);
    const px = allocAndCopy(this.#e, raw);
    const po = this.#e.blood_alloc(cap * 4, 16) >>> 0;
    try {
      const rc = Number(fn(this.#handle, px, raw.byteLength, po, cap));
      if (rc < 0) throw new BonnxError(rc, "embed");
      return new Float32Array(this.#e.memory.buffer.slice(po, po + rc * 4));
    } finally {
      safeFree(this.#e, po, cap * 4);
      safeFree(this.#e, px, Math.max(1, raw.byteLength));
    }
  }

  /**
   * Compute embeddings for a batch of UTF-8 strings in one Wasm call.
   *
   * @param texts - Input strings to embed.
   * @returns Flat row-major `Float32Array` of length `texts.length * dim`.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  embedBatch(texts: readonly string[]): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    if (texts.length === 0) return new Float32Array(0);
    const fn = requireExport(this.#e, "bonnx_embedder_embed_batch_f32");
    const d = this.dim > 0 ? this.dim : 4096;
    const cap = texts.length * d;
    const { blob, lengths } = packTexts(texts);
    const pb = allocAndCopy(this.#e, blob);
    const pl = allocAndCopy(this.#e, new Uint8Array(lengths.buffer, lengths.byteOffset, lengths.byteLength));
    const po = this.#e.blood_alloc(cap * 4, 16) >>> 0;
    try {
      const rc = Number(fn(this.#handle, pb, blob.byteLength, pl, lengths.length, po, cap));
      if (rc < 0) throw new BonnxError(rc, "embedBatch");
      return new Float32Array(this.#e.memory.buffer.slice(po, po + rc * 4));
    } finally {
      safeFree(this.#e, po, cap * 4);
      safeFree(this.#e, pl, Math.max(1, lengths.byteLength));
      safeFree(this.#e, pb, Math.max(1, blob.byteLength));
    }
  }

  /**
   * Embed `query` and rank row-major `corpus` (`[nDocs * dim]`) by SIMD cosine
   * similarity in a single Wasm boundary crossing.
   *
   * @param query - Query text to embed and compare against `corpus`.
   * @param corpus - Flat row-major matrix of document embeddings (`nDocs * dim`).
   * @param k - Maximum number of top results to return.
   * @returns Ranked hits sorted by descending cosine similarity.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  search(query: string, corpus: Float32Array, k: number): TopKHit[] {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "embedder is closed");
    const fn = requireExport(this.#e, "bonnx_embedder_embed_and_search_f32");
    const nDocs = this.dim > 0 ? Math.floor(corpus.length / this.dim) : 0;
    const want = Math.max(1, Math.min(k, nDocs || k));
    const qRaw = textEncoder.encode(query);
    const pq = allocAndCopy(this.#e, qRaw);
    const pc = allocAndCopy(this.#e, new Uint8Array(corpus.buffer, corpus.byteOffset, corpus.byteLength));
    const pi = this.#e.blood_alloc(want * 4, 16) >>> 0;
    const ps = this.#e.blood_alloc(want * 4, 16) >>> 0;
    try {
      const rc = Number(fn(this.#handle, pq, qRaw.byteLength, pc, corpus.length, want, pi, want, ps, want));
      if (rc < 0) throw new BonnxError(rc, "search");
      const idxs = new Uint32Array(this.#e.memory.buffer, pi, rc);
      const scores = new Float32Array(this.#e.memory.buffer, ps, rc);
      const hits: TopKHit[] = [];
      for (let i = 0; i < rc; i++) hits.push({ index: idxs[i], score: scores[i] });
      return hits;
    } finally {
      safeFree(this.#e, ps, want * 4);
      safeFree(this.#e, pi, want * 4);
      safeFree(this.#e, pc, Math.max(1, corpus.byteLength));
      safeFree(this.#e, pq, Math.max(1, qRaw.byteLength));
    }
  }

  /** Release the underlying session handle. Safe to call multiple times. */
  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#e.bonnx_embedder_free?.(this.#handle);
  }

  /** Alias for {@link close} supporting explicit resource management (`using`). */
  [Symbol.dispose](): void {
    this.close();
  }
}

/**
 * Reusable pure-Wasm cross-encoder reranker backed by a generation-tagged `std.hot` handle.
 * Call {@link close} (or use `using`) to release memory deterministically.
 */
export class Reranker {
  #e: WasmExports;
  #handle: bigint;
  #closed = false;

  constructor(exports: WasmExports, handle: bigint) {
    this.#e = exports;
    this.#handle = handle;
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
   * Score multiple candidate documents against `query` in one Wasm call.
   *
   * @returns `Float32Array` with one relevance score per document in input order.
   * @throws {BonnxError} With code `-8` if closed, or negative ABI code on failure.
   */
  scoreBatch(query: string, docs: readonly string[]): Float32Array {
    if (this.#closed) throw new BonnxError(ERROR_CODES.BAD_HANDLE, "reranker is closed");
    if (docs.length === 0) return new Float32Array(0);
    const fn = requireExport(this.#e, "bonnx_reranker_score_batch_f32");
    const qBytes = textEncoder.encode(query);
    const { blob, lengths } = packTexts(docs);
    const pq = allocAndCopy(this.#e, qBytes);
    const pd = allocAndCopy(this.#e, blob);
    const pl = allocAndCopy(this.#e, new Uint8Array(lengths.buffer, lengths.byteOffset, lengths.byteLength));
    const po = this.#e.blood_alloc(docs.length * 4, 16) >>> 0;
    try {
      const rc = Number(fn(this.#handle, pq, qBytes.byteLength, pd, blob.byteLength, pl, lengths.length, po, docs.length));
      if (rc < 0) throw new BonnxError(rc, "scoreBatch");
      return new Float32Array(this.#e.memory.buffer.slice(po, po + rc * 4));
    } finally {
      safeFree(this.#e, po, docs.length * 4);
      safeFree(this.#e, pl, Math.max(1, lengths.byteLength));
      safeFree(this.#e, pd, Math.max(1, blob.byteLength));
      safeFree(this.#e, pq, Math.max(1, qBytes.byteLength));
    }
  }

  /** Release the underlying reranker handle. Safe to call multiple times. */
  close(): void {
    if (this.#closed) return;
    this.#closed = true;
    this.#e.bonnx_reranker_free?.(this.#handle);
  }

  /** Alias for {@link close} supporting explicit resource management (`using`). */
  [Symbol.dispose](): void {
    this.close();
  }
}
