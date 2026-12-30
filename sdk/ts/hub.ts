/**
 * Zero-dependency, Web-Standard Hugging Face Hub loader for `bonnx`.
 *
 * Uses only Web Standard APIs (`fetch`, `Response`, `Headers`, `AbortSignal`,
 * `ReadableStream`, `Cache`) — zero `node:*`, zero `bun:*`, and zero global
 * mutable state. Works identically in Cloudflare Workers (`workerd`), browsers,
 * Deno, Bun, and Node.js.
 *
 * @example
 * ```ts
 * import { loadFromHub, hfR2Cache } from "@ponraaj/bonnx-sdk/hub";
 * import { Bonnx } from "@ponraaj/bonnx-sdk/wasm";
 *
 * // Cloudflare Workers with persistent R2 cache
 * const model = await loadFromHub("Xenova/all-MiniLM-L6-v2", {
 *   dtype: "q8",
 *   cache: hfR2Cache(env.MODEL_BUCKET),
 * });
 * const bx = await Bonnx.load(wasmModule);
 * using emb = bx.embedder(model);
 * ```
 *
 * @module @ponraaj/bonnx-sdk/hub
 */

import type { ExternalWeights } from "./wasm.ts";

/** Default Hugging Face Hub origin. */
export const DEFAULT_HF_ENDPOINT = "https://huggingface.co";

/** Preferred quantization/precision variant when selecting an ONNX file. */
export type HubDType = "auto" | "q8" | "int8" | "uint8" | "q4" | "q4f16" | "bnb4" | "fp16" | "fp32";

/** Download progress event emitted by {@link loadFromHub}. */
export interface HubProgress {
  /** Repository-relative file path currently downloading. */
  readonly file: string;
  /** Bytes received so far for this file. */
  readonly loaded: number;
  /** Total byte length from `Content-Length`, or `null` when unknown. */
  readonly total: number | null;
}

/**
 * Minimal cache contract matching the Web Standard `Cache` API subset.
 * Use {@link hfCacheApi}, {@link hfR2Cache}, or {@link hfMemoryCache},
 * or pass any custom implementation (e.g. filesystem or IndexedDB).
 */
export interface HubCache {
  match(key: string): Promise<Response | undefined>;
  put(key: string, response: Response): Promise<void>;
}

/** Minimal Cloudflare Workers `ExecutionContext` shape for non-blocking cache writes. */
export interface HubWaitUntilContext {
  waitUntil(promise: Promise<unknown>): void;
}

/** Minimal Cloudflare R2 bucket binding shape (avoids hard `@cloudflare/workers-types` dep). */
export interface R2BucketLike {
  get(key: string): Promise<{ arrayBuffer(): Promise<ArrayBuffer>; httpEtag?: string } | null>;
  put(
    key: string,
    value: ArrayBuffer | Uint8Array,
    options?: { readonly httpMetadata?: { readonly contentType?: string } },
  ): Promise<unknown>;
}

/** Options controlling Hugging Face Hub resolution, auth, caching, and fetch. */
export interface HubOptions {
  /** Branch, tag, or commit SHA (defaults to `"main"`). */
  readonly revision?: string;
  /** Quantization/precision preference (defaults to `"auto"`, preferring int8/q8). */
  readonly dtype?: HubDType;
  /** Explicit repo-relative ONNX or `.bonnx` file path (bypasses auto-selection). */
  readonly modelFile?: string;
  /** Subfolder holding ONNX files (auto-checks `onnx/` and repo root when omitted). */
  readonly subfolder?: string;
  /** Prefer a `.bonnx` bundle if the repo publishes one (defaults to `true`). */
  readonly preferBundle?: boolean;
  /** Fetch `tokenizer.json` alongside the model (defaults to `true`). */
  readonly includeTokenizer?: boolean;
  /** Explicit repo-relative tokenizer path (defaults to `"tokenizer.json"`). */
  readonly tokenizerFile?: string;
  /** Hugging Face access token for private or gated repositories (`Authorization: Bearer ...`). */
  readonly token?: string;
  /** Custom Hugging Face Hub origin or mirror (defaults to `https://huggingface.co`). */
  readonly endpoint?: string;
  /** Additional HTTP headers forwarded to Hub requests. */
  readonly headers?: Readonly<Record<string, string>>;
  /** Optional `AbortSignal` for timeouts or cancellation. */
  readonly signal?: AbortSignal;
  /** Custom `fetch` implementation (proxies, AI Gateway, tests). */
  readonly fetch?: typeof globalThis.fetch;
  /** Optional cache adapter ({@link hfCacheApi}, {@link hfR2Cache}, {@link hfMemoryCache}). */
  readonly cache?: HubCache;
  /** Progress callback invoked while streaming file bytes. */
  readonly onProgress?: (event: HubProgress) => void;
}

/** Files downloaded and resolved from a Hugging Face model repository. */
export interface HubModel {
  /** Repository identifier (`"owner/name"`). */
  readonly repoId: string;
  /** Resolved revision name or commit SHA. */
  readonly revision: string;
  /** True when loaded from a single self-contained `.bonnx` bundle. */
  readonly isBundle: boolean;
  /** Raw bytes of the `.onnx` graph or `.bonnx` bundle. */
  readonly model: Uint8Array;
  /** Raw UTF-8 bytes of `tokenizer.json` when present and requested. */
  readonly tokenizer?: Uint8Array;
  /** External weight blob (`*.onnx_data`) when referenced alongside `model`. */
  readonly external?: ExternalWeights;
  /** Exact repository-relative paths resolved for this load. */
  readonly files: {
    readonly model: string;
    readonly tokenizer?: string;
    readonly external?: string;
  };
  /** True when every fetched file was served from {@link HubOptions.cache}. */
  readonly cacheHit: boolean;
}

/** Error thrown when resolving or downloading a model from Hugging Face Hub fails. */
export class HubError extends Error {
  /** HTTP status code when the failure originated from an HTTP response. */
  readonly status: number | undefined;
  /** Repository identifier involved in the failure. */
  readonly repoId: string;

  constructor(message: string, repoId: string, status?: number) {
    super(`bonnx hub (${repoId}): ${message}`);
    this.name = "HubError";
    this.repoId = repoId;
    this.status = status;
  }
}

const DTYPE_CANDIDATES: Readonly<Record<HubDType, readonly string[]>> = {
  auto: [
    "model_quantized.onnx",
    "model_int8.onnx",
    "model_uint8.onnx",
    "model_q4f16.onnx",
    "model_q4.onnx",
    "model_fp16.onnx",
    "model.onnx",
  ],
  q8: ["model_quantized.onnx", "model_int8.onnx", "model_uint8.onnx"],
  int8: ["model_int8.onnx", "model_quantized.onnx"],
  uint8: ["model_uint8.onnx", "model_quantized.onnx"],
  q4: ["model_q4.onnx", "model_q4f16.onnx"],
  q4f16: ["model_q4f16.onnx", "model_q4.onnx"],
  bnb4: ["model_bnb4.onnx"],
  fp16: ["model_fp16.onnx"],
  fp32: ["model.onnx"],
};

function encodeRepoPath(path: string): string {
  return path.split("/").map(encodeURIComponent).join("/");
}

function buildHeaders(options: HubOptions): Headers {
  const headers = new Headers(options.headers);
  if (options.token && !headers.has("authorization")) {
    headers.set("authorization", `Bearer ${options.token}`);
  }
  return headers;
}

function normalizeEndpoint(endpoint?: string): string {
  return (endpoint ?? DEFAULT_HF_ENDPOINT).replace(/\/+$/, "");
}

function dirnamePosix(path: string): string {
  const idx = path.lastIndexOf("/");
  return idx === -1 ? "" : path.slice(0, idx);
}

function basenamePosix(path: string): string {
  const idx = path.lastIndexOf("/");
  return idx === -1 ? path : path.slice(idx + 1);
}

/**
 * Lazy-open a named browser/edge Cache API bucket for persistent client-side
 * model caching across page reloads (requires HTTPS or `localhost`).
 */
export function hfBrowserCache(cacheName = "bonnx-models"): HubCache {
  let opened: Promise<Cache> | undefined;
  const getCache = (): Promise<Cache> => {
    if (!opened) opened = caches.open(cacheName);
    return opened;
  };
  return {
    async match(key: string): Promise<Response | undefined> {
      return (await (await getCache()).match(key)) ?? undefined;
    },
    async put(key: string, response: Response): Promise<void> {
      await (await getCache()).put(key, response);
    },
  };
}

/**
 * Wrap a Web Standard `Cache` (`caches.default`, `await caches.open("bonnx-hf")`,
 * or browser Cache API) for {@link HubOptions.cache}.
 *
 * Pass Cloudflare Workers' `ctx` to defer cache writes via `ctx.waitUntil()`.
 * Note: per Cloudflare docs, `caches.default` is per-PoP and unavailable on `*.workers.dev`;
 * prefer {@link hfR2Cache} for production Workers deployments.
 */
export function hfCacheApi(cache: Cache, ctx?: HubWaitUntilContext): HubCache {
  return {
    async match(key: string): Promise<Response | undefined> {
      return (await cache.match(key)) ?? undefined;
    },
    async put(key: string, response: Response): Promise<void> {
      const write = cache.put(key, response);
      if (ctx) ctx.waitUntil(write);
      else await write;
    },
  };
}

/**
 * Wrap a Cloudflare R2 bucket binding for persistent, zero-egress model caching
 * across PoPs in Cloudflare Workers.
 */
export function hfR2Cache(bucket: R2BucketLike, prefix = "hf/"): HubCache {
  const toKey = (url: string): string => {
    const clean = url.replace(/^https?:\/\//, "").replace(/[^a-zA-Z0-9._\-/]/g, "_");
    return `${prefix}${clean}`;
  };
  return {
    async match(url: string): Promise<Response | undefined> {
      const obj = await bucket.get(toKey(url));
      if (!obj) return undefined;
      return new Response(await obj.arrayBuffer(), {
        status: 200,
        headers: obj.httpEtag ? { etag: obj.httpEtag } : undefined,
      });
    },
    async put(url: string, response: Response): Promise<void> {
      const bytes = new Uint8Array(await response.arrayBuffer());
      const contentType = response.headers.get("content-type") ?? "application/octet-stream";
      await bucket.put(toKey(url), bytes, { httpMetadata: { contentType } });
    },
  };
}

/**
 * Simple bounded in-memory cache suitable for tests, CLI scripts, or short-lived runs.
 * Avoid sharing mutable caches across unrelated users in multi-tenant isolates.
 */
export function hfMemoryCache(): HubCache {
  const store = new Map<string, { body: Uint8Array; contentType: string }>();
  return {
    async match(key: string): Promise<Response | undefined> {
      const hit = store.get(key);
      if (!hit) return undefined;
      return new Response(hit.body.slice(), {
        status: 200,
        headers: { "content-type": hit.contentType },
      });
    },
    async put(key: string, response: Response): Promise<void> {
      const body = new Uint8Array(await response.arrayBuffer());
      const contentType = response.headers.get("content-type") ?? "application/octet-stream";
      store.set(key, { body, contentType });
    },
  };
}

/**
 * Query the Hugging Face Hub REST API and return repository file names and resolved commit SHA.
 */
export async function listHubFiles(
  repoId: string,
  options: HubOptions = {},
): Promise<{ readonly sha: string; readonly files: readonly string[] }> {
  const endpoint = normalizeEndpoint(options.endpoint);
  const revision = options.revision ?? "main";
  const url = `${endpoint}/api/models/${encodeRepoPath(repoId)}/revision/${encodeURIComponent(revision)}`;
  const doFetch = options.fetch ?? globalThis.fetch;

  const res = await doFetch(url, {
    headers: buildHeaders(options),
    signal: options.signal,
  });
  if (!res.ok) {
    throw new HubError(
      `failed to list repository files (HTTP ${res.status} for ${url})`,
      repoId,
      res.status,
    );
  }
  const json = (await res.json()) as {
    sha?: string;
    siblings?: readonly { rfilename?: string }[];
  };
  const files: string[] = [];
  for (const s of json.siblings ?? []) {
    if (typeof s.rfilename === "string") files.push(s.rfilename);
  }
  return {
    sha: typeof json.sha === "string" && json.sha.length > 0 ? json.sha : revision,
    files,
  };
}

/**
 * Choose the best ONNX or `.bonnx` file path from a Hugging Face repo file listing.
 */
export function selectOnnxFile(
  repoFiles: readonly string[],
  options: Pick<HubOptions, "modelFile" | "dtype" | "subfolder" | "preferBundle"> = {},
): { readonly path: string; readonly isBundle: boolean } {
  const set = new Set(repoFiles);

  if (options.modelFile) {
    if (!set.has(options.modelFile) && repoFiles.length > 0) {
      throw new HubError(`requested file '${options.modelFile}' not found in repository`, "select");
    }
    return { path: options.modelFile, isBundle: options.modelFile.endsWith(".bonnx") };
  }

  if (options.preferBundle !== false) {
    const bundle = repoFiles.find((f) => f.endsWith(".bonnx"));
    if (bundle) return { path: bundle, isBundle: true };
  }

  const dtype: HubDType = options.dtype ?? "auto";
  const names = DTYPE_CANDIDATES[dtype];
  const prefixes = options.subfolder
    ? [options.subfolder.replace(/^\/+|\/+$/g, "") + "/"]
    : ["onnx/", ""];

  for (const prefix of prefixes) {
    for (const name of names) {
      const candidate = `${prefix}${name}`;
      if (set.has(candidate)) return { path: candidate, isBundle: false };
    }
  }

  // Fall back to any .onnx file inside preferred prefix, then anywhere in repo
  for (const prefix of prefixes) {
    const anyMatch = repoFiles.find((f) => f.startsWith(prefix) && f.endsWith(".onnx"));
    if (anyMatch) return { path: anyMatch, isBundle: false };
  }
  const anywhere = repoFiles.find((f) => f.endsWith(".onnx"));
  if (anywhere) return { path: anywhere, isBundle: false };

  throw new HubError(
    `no matching .onnx or .bonnx file found (dtype='${dtype}')`,
    "select",
  );
}

async function readResponseWithProgress(
  res: Response,
  file: string,
  onProgress?: (event: HubProgress) => void,
): Promise<Uint8Array> {
  if (!onProgress || !res.body) {
    const bytes = new Uint8Array(await res.arrayBuffer());
    onProgress?.({ file, loaded: bytes.byteLength, total: bytes.byteLength });
    return bytes;
  }
  const totalHeader = res.headers.get("content-length");
  const total = totalHeader ? Number(totalHeader) : null;
  const reader = res.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    onProgress({ file, loaded, total: total && Number.isFinite(total) ? total : null });
  }
  const out = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

async function fetchHubFile(
  repoId: string,
  revision: string,
  file: string,
  options: HubOptions,
): Promise<{ readonly bytes: Uint8Array; readonly cacheHit: boolean }> {
  const endpoint = normalizeEndpoint(options.endpoint);
  const url = `${endpoint}/${encodeRepoPath(repoId)}/resolve/${encodeURIComponent(revision)}/${encodeRepoPath(file)}`;

  if (options.cache) {
    const hit = await options.cache.match(url);
    if (hit) {
      const bytes = await readResponseWithProgress(hit, file, options.onProgress);
      return { bytes, cacheHit: true };
    }
  }

  const doFetch = options.fetch ?? globalThis.fetch;
  const res = await doFetch(url, {
    headers: buildHeaders(options),
    redirect: "follow",
    signal: options.signal,
  });
  if (!res.ok) {
    throw new HubError(
      `failed to download '${file}' (HTTP ${res.status})`,
      repoId,
      res.status,
    );
  }

  const bytes = await readResponseWithProgress(res, file, options.onProgress);
  if (options.cache) {
    const contentType = res.headers.get("content-type") ?? "application/octet-stream";
    await options.cache.put(
      url,
      new Response(bytes.slice(), {
        status: 200,
        headers: {
          "content-type": contentType,
          "cache-control": "public, max-age=31536000, immutable",
        },
      }),
    );
  }
  return { bytes, cacheHit: false };
}

/**
 * Resolve and download an ONNX or `.bonnx` model (plus `tokenizer.json` and
 * optional external `.onnx_data` weights) from Hugging Face Hub.
 *
 * The returned {@link HubModel} can be passed straight into `Embedder.open`,
 * `Reranker.open`, `Session.open`, `bx.embedder`, `bx.reranker`, or `bx.open`.
 */
export async function loadFromHub(
  repoId: string,
  options: HubOptions = {},
): Promise<HubModel> {
  if (!repoId || !repoId.includes("/")) {
    throw new HubError(`expected 'owner/repo' identifier, got '${repoId}'`, repoId);
  }

  const revision = options.revision ?? "main";
  const listing = await listHubFiles(repoId, { ...options, revision });
  const fileSet = new Set(listing.files);

  const selected = selectOnnxFile(listing.files, options);
  const modelRes = await fetchHubFile(repoId, listing.sha, selected.path, options);
  let allCached = modelRes.cacheHit;

  // Detect external weights sidecar (e.g., onnx/model.onnx_data or onnx/model_quantized.onnx_data)
  let externalFile: string | undefined;
  if (!selected.isBundle) {
    const exactData = `${selected.path}_data`;
    const dir = dirnamePosix(selected.path);
    const genericData = dir ? `${dir}/model.onnx_data` : "model.onnx_data";
    if (fileSet.has(exactData)) externalFile = exactData;
    else if (selected.path.endsWith("model.onnx") && fileSet.has(genericData)) externalFile = genericData;
  }

  const extPromise = externalFile
    ? fetchHubFile(repoId, listing.sha, externalFile, options)
    : Promise.resolve(undefined);

  // Detect tokenizer.json unless disabled or loading a self-contained .bonnx bundle
  let tokenizerFile: string | undefined;
  if (!selected.isBundle && options.includeTokenizer !== false) {
    const want = options.tokenizerFile ?? "tokenizer.json";
    if (fileSet.has(want)) tokenizerFile = want;
  }
  const tokPromise = tokenizerFile
    ? fetchHubFile(repoId, listing.sha, tokenizerFile, options)
    : Promise.resolve(undefined);

  const [extRes, tokRes] = await Promise.all([extPromise, tokPromise]);
  if (extRes) allCached = allCached && extRes.cacheHit;
  if (tokRes) allCached = allCached && tokRes.cacheHit;

  return {
    repoId,
    revision: listing.sha,
    isBundle: selected.isBundle,
    model: modelRes.bytes,
    ...(tokRes ? { tokenizer: tokRes.bytes } : {}),
    ...(extRes && externalFile ? { external: { name: basenamePosix(externalFile), data: extRes.bytes } } : {}),
    files: {
      model: selected.path,
      ...(tokenizerFile ? { tokenizer: tokenizerFile } : {}),
      ...(externalFile ? { external: externalFile } : {}),
    },
    cacheHit: allCached,
  };
}
