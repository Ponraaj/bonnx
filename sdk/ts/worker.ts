/**
 * Zero-dependency Web Worker RPC bridge for off-main-thread `bonnx` inference.
 *
 * Keeps browser UIs at 60 FPS during model downloads, tokenization, and ONNX
 * inference — zero `SharedArrayBuffer`, zero COOP/COEP headers, zero manual
 * `postMessage` plumbing, and automatic zero-copy `Transferable` buffers.
 *
 * @example
 * ```ts
 * // bonnx.worker.ts
 * import { exposeBonnxWorker } from "@ponraaj/bonnx-sdk/worker";
 * exposeBonnxWorker("/bonnx.wasm");
 *
 * // main.ts
 * import { createBonnxWorker } from "@ponraaj/bonnx-sdk/worker";
 * import { Tensor } from "@ponraaj/bonnx-sdk/wasm";
 * const worker = createBonnxWorker(new Worker(new URL("./bonnx.worker.ts", import.meta.url), { type: "module" }));
 * const sess = await worker.openSession(modelBytes);
 * const out = await sess.run({ x: Tensor.f32([1, 2, 3, 4], [1, 4]) });
 * ```
 *
 * @module @ponraaj/bonnx-sdk/worker
 */

import { hfBrowserCache, loadFromHub, type HubOptions } from "./hub.ts";
import {
  Bonnx,
  BonnxError,
  Tensor,
  type BonnxValue,
  type Embedder,
  type ModelInput,
  type ModelMetadata,
  type RawModelInput,
  type Reranker,
  type RunOptions,
  type Session,
  type TensorData,
  type TensorDType,
  type TensorInfo,
  type TensorInput,
  type TopKHit,
  type WasmSource,
} from "./wasm.ts";

/** Minimal `Worker` / `DedicatedWorkerGlobalScope` transport interface. */
export interface WorkerEndpoint {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  removeEventListener(type: "message", listener: (event: MessageEvent<unknown>) => void): void;
  terminate?(): void;
}

type WorkerMethod =
  | "openEmbedder"
  | "openEmbedderFromHub"
  | "openReranker"
  | "openRerankerFromHub"
  | "openSession"
  | "openSessionFromHub"
  | "embed"
  | "embedBatch"
  | "search"
  | "score"
  | "scoreBatch"
  | "tokenize"
  | "decode"
  | "run"
  | "runValues"
  | "close";

interface RpcRequest {
  readonly __bonnx: 1;
  readonly id: number;
  readonly method: WorkerMethod;
  readonly params: Record<string, unknown>;
}

interface RpcResponse {
  readonly __bonnx: 1;
  readonly id: number;
  readonly ok: boolean;
  readonly result?: unknown;
  readonly error?: { readonly name: string; readonly message: string; readonly code?: number };
}

function isRpcRequest(msg: unknown): msg is RpcRequest {
  return typeof msg === "object" && msg !== null && (msg as { __bonnx?: unknown }).__bonnx === 1 && "method" in msg;
}

function isRpcResponse(msg: unknown): msg is RpcResponse {
  return typeof msg === "object" && msg !== null && (msg as { __bonnx?: unknown }).__bonnx === 1 && "ok" in msg;
}

function collectTransferables(value: unknown, out: Transferable[] = []): Transferable[] {
  if (value instanceof ArrayBuffer) {
    out.push(value);
  } else if (ArrayBuffer.isView(value)) {
    const buf = value.buffer;
    if (buf instanceof ArrayBuffer && !out.includes(buf)) out.push(buf);
  } else if (Array.isArray(value)) {
    for (const item of value) collectTransferables(item, out);
  } else if (value && typeof value === "object") {
    for (const v of Object.values(value)) collectTransferables(v, out);
  }
  return out;
}

function serializeHubOptions(opts?: HubOptions): Omit<HubOptions, "cache" | "fetch" | "signal" | "onProgress"> & { cacheName?: string } {
  if (!opts) return { cacheName: "bonnx-models" };
  return {
    ...(opts.revision !== undefined ? { revision: opts.revision } : {}),
    ...(opts.dtype !== undefined ? { dtype: opts.dtype } : {}),
    ...(opts.modelFile !== undefined ? { modelFile: opts.modelFile } : {}),
    ...(opts.subfolder !== undefined ? { subfolder: opts.subfolder } : {}),
    ...(opts.preferBundle !== undefined ? { preferBundle: opts.preferBundle } : {}),
    ...(opts.includeTokenizer !== undefined ? { includeTokenizer: opts.includeTokenizer } : {}),
    ...(opts.tokenizerFile !== undefined ? { tokenizerFile: opts.tokenizerFile } : {}),
    ...(opts.token !== undefined ? { token: opts.token } : {}),
    ...(opts.endpoint !== undefined ? { endpoint: opts.endpoint } : {}),
    ...(opts.headers !== undefined ? { headers: opts.headers } : {}),
    cacheName: "bonnx-models",
  };
}

/**
 * Install the `bonnx` RPC handler inside a Web Worker.
 * Runs all downloads, tokenization, Wasm instantiation, and inference off the main thread.
 */
export function exposeBonnxWorker(
  wasmSource: WasmSource,
  scope: WorkerEndpoint = globalThis as unknown as WorkerEndpoint,
): () => void {
  let runtimePromise: Promise<Bonnx> | undefined;
  let nextHandle = 1;
  const embedders = new Map<number, Embedder>();
  const rerankers = new Map<number, Reranker>();
  const sessions = new Map<number, Session>();

  const getRuntime = (): Promise<Bonnx> => {
    if (!runtimePromise) runtimePromise = Bonnx.load(wasmSource);
    return runtimePromise;
  };

  const handler = async (event: MessageEvent<unknown>): Promise<void> => {
    if (!isRpcRequest(event.data)) return;
    const { id, method, params } = event.data;
    try {
      const bx = await getRuntime();
      let result: unknown;
      const transfer: Transferable[] = [];

      switch (method) {
        case "openEmbedder": {
          const emb = bx.embedder(params.input as ModelInput, (params.maxLength as number | undefined) ?? 0);
          const handle = nextHandle++;
          embedders.set(handle, emb);
          result = { handle, dim: emb.dim };
          break;
        }
        case "openEmbedderFromHub": {
          const hubOpts = (params.hub as Record<string, unknown> | undefined) ?? {};
          const cacheName = typeof hubOpts.cacheName === "string" ? hubOpts.cacheName : "bonnx-models";
          const hf = await loadFromHub(params.repoId as string, {
            ...(hubOpts as HubOptions),
            ...(typeof caches !== "undefined" ? { cache: hfBrowserCache(cacheName) } : {}),
          });
          if (!hf.isBundle && !hf.tokenizer) {
            throw new Error(`repository '${params.repoId as string}' does not contain tokenizer.json`);
          }
          const input: ModelInput = hf.isBundle
            ? hf.model
            : { model: hf.model, tokenizer: hf.tokenizer!, ...(hf.external ? { external: hf.external } : {}) };
          const emb = bx.embedder(input, (params.maxLength as number | undefined) ?? 0);
          const handle = nextHandle++;
          embedders.set(handle, emb);
          result = { handle, dim: emb.dim, revision: hf.revision, cacheHit: hf.cacheHit };
          break;
        }
        case "openReranker": {
          const rr = bx.reranker(params.input as ModelInput, (params.maxLength as number | undefined) ?? 0);
          const handle = nextHandle++;
          rerankers.set(handle, rr);
          result = { handle };
          break;
        }
        case "openRerankerFromHub": {
          const hubOpts = (params.hub as Record<string, unknown> | undefined) ?? {};
          const cacheName = typeof hubOpts.cacheName === "string" ? hubOpts.cacheName : "bonnx-models";
          const hf = await loadFromHub(params.repoId as string, {
            ...(hubOpts as HubOptions),
            ...(typeof caches !== "undefined" ? { cache: hfBrowserCache(cacheName) } : {}),
          });
          if (!hf.isBundle && !hf.tokenizer) {
            throw new Error(`repository '${params.repoId as string}' does not contain tokenizer.json`);
          }
          const input: ModelInput = hf.isBundle
            ? hf.model
            : { model: hf.model, tokenizer: hf.tokenizer!, ...(hf.external ? { external: hf.external } : {}) };
          const rr = bx.reranker(input, (params.maxLength as number | undefined) ?? 0);
          const handle = nextHandle++;
          rerankers.set(handle, rr);
          result = { handle, revision: hf.revision, cacheHit: hf.cacheHit };
          break;
        }
        case "openSession": {
          const s = bx.open(params.input as RawModelInput);
          const handle = nextHandle++;
          sessions.set(handle, s);
          result = { handle, inputs: s.inputs, outputs: s.outputs, metadata: s.metadata };
          break;
        }
        case "openSessionFromHub": {
          const hubOpts = (params.hub as Record<string, unknown> | undefined) ?? {};
          const cacheName = typeof hubOpts.cacheName === "string" ? hubOpts.cacheName : "bonnx-models";
          const hf = await loadFromHub(params.repoId as string, {
            ...(hubOpts as HubOptions),
            includeTokenizer: false,
            ...(typeof caches !== "undefined" ? { cache: hfBrowserCache(cacheName) } : {}),
          });
          const s = bx.open(hf.isBundle ? hf.model : hf.external ? { model: hf.model, external: hf.external } : hf.model);
          const handle = nextHandle++;
          sessions.set(handle, s);
          result = {
            handle,
            inputs: s.inputs,
            outputs: s.outputs,
            metadata: s.metadata,
            revision: hf.revision,
            cacheHit: hf.cacheHit,
          };
          break;
        }
        case "embed": {
          const emb = embedders.get(params.handle as number);
          if (!emb) throw new BonnxError(-8, "embedder is closed");
          const vec = emb.embed(params.text as string);
          collectTransferables(vec, transfer);
          result = vec;
          break;
        }
        case "embedBatch": {
          const emb = embedders.get(params.handle as number);
          if (!emb) throw new BonnxError(-8, "embedder is closed");
          const vec = emb.embedBatch(params.texts as readonly string[]);
          collectTransferables(vec, transfer);
          result = vec;
          break;
        }
        case "search": {
          const emb = embedders.get(params.handle as number);
          if (!emb) throw new BonnxError(-8, "embedder is closed");
          result = emb.search(params.query as string, params.corpus as Float32Array, params.k as number);
          break;
        }
        case "score": {
          const rr = rerankers.get(params.handle as number);
          if (!rr) throw new BonnxError(-8, "reranker is closed");
          result = rr.score(params.query as string, params.doc as string);
          break;
        }
        case "scoreBatch": {
          const rr = rerankers.get(params.handle as number);
          if (!rr) throw new BonnxError(-8, "reranker is closed");
          const scores = rr.scoreBatch(params.query as string, params.docs as readonly string[]);
          collectTransferables(scores, transfer);
          result = scores;
          break;
        }
        case "tokenize": {
          result = bx.tokenize(params.tokenizer as Uint8Array, params.text as string, (params.maxLength as number | undefined) ?? 512);
          break;
        }
        case "decode": {
          result = bx.decode(
            params.tokenizer as Uint8Array,
            params.ids as readonly number[] | BigInt64Array,
            (params.skipSpecial as boolean | undefined) ?? true,
          );
          break;
        }
        case "run": {
          const s = sessions.get(params.handle as number);
          if (!s) throw new BonnxError(-8, "session is closed");
          const outputs = s.run(
            params.inputs as Readonly<Record<string, TensorInput>>,
            params.outputs ? { outputs: params.outputs as readonly string[] } : undefined,
          );
          collectTransferables(outputs, transfer);
          result = outputs;
          break;
        }
        case "runValues": {
          const s = sessions.get(params.handle as number);
          if (!s) throw new BonnxError(-8, "session is closed");
          const rawInputs = params.inputs as Readonly<Record<string, unknown>>;
          const inputs: Record<string, BonnxValue> = {};
          for (const [k, v] of Object.entries(rawInputs)) inputs[k] = rehydrateValue(v);
          const outputs = s.runValues(inputs);
          collectTransferables(outputs, transfer);
          result = outputs;
          break;
        }
        case "close": {
          const handle = params.handle as number;
          const kind = params.kind as "embed" | "rerank" | "session";
          if (kind === "embed") {
            embedders.get(handle)?.close();
            embedders.delete(handle);
          } else if (kind === "rerank") {
            rerankers.get(handle)?.close();
            rerankers.delete(handle);
          } else {
            sessions.get(handle)?.close();
            sessions.delete(handle);
          }
          result = null;
          break;
        }
      }

      const reply: RpcResponse = { __bonnx: 1, id, ok: true, result };
      scope.postMessage(reply, transfer);
    } catch (err) {
      const code = err instanceof BonnxError ? err.code : undefined;
      const reply: RpcResponse = {
        __bonnx: 1,
        id,
        ok: false,
        error: {
          name: err instanceof Error ? err.name : "Error",
          message: err instanceof Error ? err.message : String(err),
          ...(code !== undefined ? { code } : {}),
        },
      };
      scope.postMessage(reply);
    }
  };

  scope.addEventListener("message", handler);
  return () => scope.removeEventListener("message", handler);
}

/** Off-main-thread embedding handle returned by {@link BonnxWorkerClient}. */
export interface WorkerEmbedder {
  readonly dim: number;
  embed(text: string, signal?: AbortSignal): Promise<Float32Array>;
  embedBatch(texts: readonly string[], signal?: AbortSignal): Promise<Float32Array>;
  search(query: string, corpus: Float32Array, k: number, signal?: AbortSignal): Promise<TopKHit[]>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

/** Off-main-thread reranker handle returned by {@link BonnxWorkerClient}. */
export interface WorkerReranker {
  score(query: string, doc: string, signal?: AbortSignal): Promise<number>;
  scoreBatch(query: string, docs: readonly string[], signal?: AbortSignal): Promise<Float32Array>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

/** Off-main-thread generic ONNX session handle returned by {@link BonnxWorkerClient}. */
export interface WorkerSession {
  readonly inputs: readonly TensorInfo[];
  readonly outputs: readonly TensorInfo[];
  readonly metadata: ModelMetadata;
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  input(name: string): TensorInfo | undefined;
  output(name: string): TensorInfo | undefined;
  run(inputs: Readonly<Record<string, TensorInput>>, opts?: RunOptions): Promise<Record<string, Tensor>>;
  runValues(inputs: Readonly<Record<string, BonnxValue>>, signal?: AbortSignal): Promise<Record<string, BonnxValue>>;
  close(): Promise<void>;
  [Symbol.asyncDispose](): Promise<void>;
}

function cloneTensorForTransfer(
  value: TensorInput,
  transfer: Transferable[],
): { dtype?: TensorDType; shape: readonly number[]; data: TensorData } {
  if (Array.isArray(value.data)) {
    return { dtype: value.dtype ?? "string", shape: [...value.shape], data: [...value.data] };
  }
  const copy = (value.data as Exclude<TensorData, readonly string[]>).slice();
  if (copy.buffer instanceof ArrayBuffer) transfer.push(copy.buffer);
  return { ...(value.dtype ? { dtype: value.dtype } : {}), shape: [...value.shape], data: copy };
}

function cloneValueForTransfer(value: BonnxValue, transfer: Transferable[]): unknown {
  if (value instanceof Tensor) {
    return cloneTensorForTransfer(value, transfer);
  }
  if (value.kind === "tensor") {
    return { kind: "tensor", value: cloneTensorForTransfer(value.value, transfer) };
  }
  if (value.kind === "strings") {
    const data = value.data.map((item) => {
      const copy = item.slice();
      if (copy.buffer instanceof ArrayBuffer) transfer.push(copy.buffer);
      return copy;
    });
    return { kind: "strings", shape: [...value.shape], data };
  }
  if (value.kind === "sequence") {
    return { kind: "sequence", items: value.items.map((item) => cloneValueForTransfer(item, transfer)) };
  }
  if (value.kind === "optional") {
    return { kind: "optional", value: value.value === null ? null : cloneValueForTransfer(value.value, transfer) };
  }
  return {
    kind: "map",
    entries: value.entries.map(([k, v]) => [cloneValueForTransfer(k, transfer), cloneValueForTransfer(v, transfer)]),
  };
}

function rehydrateValue(raw: unknown): BonnxValue {
  if (raw instanceof Tensor) return raw;
  const obj = raw as Record<string, unknown>;
  if ("kind" in obj) {
    switch (obj.kind) {
      case "tensor":
        return { kind: "tensor", value: rehydrateValue(obj.value) as Tensor };
      case "strings":
        return {
          kind: "strings",
          shape: obj.shape as readonly number[],
          data: obj.data as readonly Uint8Array[],
        };
      case "sequence":
        return { kind: "sequence", items: (obj.items as unknown[]).map(rehydrateValue) };
      case "optional":
        return { kind: "optional", value: obj.value === null ? null : rehydrateValue(obj.value) };
      case "map":
        return {
          kind: "map",
          entries: (obj.entries as [unknown, unknown][]).map(([k, v]) => [rehydrateValue(k), rehydrateValue(v)] as const),
        };
    }
  }
  return new Tensor(obj.data as TensorData, obj.shape as readonly number[], obj.dtype as TensorDType);
}

/** Typed main-thread client talking to a worker initialized with {@link exposeBonnxWorker}. */
export interface BonnxWorkerClient {
  openEmbedder(input: ModelInput, maxLength?: number, signal?: AbortSignal): Promise<WorkerEmbedder>;
  openEmbedderFromHub(repoId: string, opts?: HubOptions & { readonly maxLength?: number }): Promise<WorkerEmbedder>;
  openReranker(input: ModelInput, maxLength?: number, signal?: AbortSignal): Promise<WorkerReranker>;
  openRerankerFromHub(repoId: string, opts?: HubOptions & { readonly maxLength?: number }): Promise<WorkerReranker>;
  openSession(input: RawModelInput, signal?: AbortSignal): Promise<WorkerSession>;
  openSessionFromHub(repoId: string, opts?: HubOptions): Promise<WorkerSession>;
  tokenize(tokenizer: Uint8Array, text: string, maxLength?: number, signal?: AbortSignal): Promise<number[]>;
  decode(tokenizer: Uint8Array, ids: readonly number[] | BigInt64Array, skipSpecial?: boolean, signal?: AbortSignal): Promise<string>;
  terminate(): void;
  [Symbol.dispose](): void;
}

/**
 * Create a typed main-thread client for an off-main-thread `bonnx` Web Worker.
 */
export function createBonnxWorker(worker: WorkerEndpoint): BonnxWorkerClient {
  let nextId = 1;
  const pending = new Map<number, { resolve: (v: unknown) => void; reject: (e: Error) => void }>();

  const onMessage = (event: MessageEvent<unknown>): void => {
    if (!isRpcResponse(event.data)) return;
    const msg = event.data;
    const waiter = pending.get(msg.id);
    if (!waiter) return;
    pending.delete(msg.id);
    if (msg.ok) {
      waiter.resolve(msg.result);
    } else if (msg.error?.code !== undefined) {
      waiter.reject(new BonnxError(msg.error.code, msg.error.message));
    } else {
      const err = new Error(msg.error?.message ?? "bonnx worker error");
      if (msg.error?.name) err.name = msg.error.name;
      waiter.reject(err);
    }
  };
  worker.addEventListener("message", onMessage);

  const call = <T>(
    method: WorkerMethod,
    params: Record<string, unknown>,
    transfer: Transferable[] = [],
    signal?: AbortSignal,
  ): Promise<T> => {
    if (signal?.aborted) {
      return Promise.reject(new Error("bonnx worker request aborted"));
    }
    const id = nextId++;
    return new Promise<T>((resolve, reject) => {
      const onAbort = (): void => {
        pending.delete(id);
        reject(new Error("bonnx worker request aborted"));
      };
      if (signal) signal.addEventListener("abort", onAbort, { once: true });
      pending.set(id, {
        resolve: (v) => {
          signal?.removeEventListener("abort", onAbort);
          resolve(v as T);
        },
        reject: (e) => {
          signal?.removeEventListener("abort", onAbort);
          reject(e);
        },
      });
      const req: RpcRequest = { __bonnx: 1, id, method, params };
      worker.postMessage(req, transfer);
    });
  };

  const makeEmbedder = (handle: number, dim: number): WorkerEmbedder => {
    const close = (): Promise<void> => call<void>("close", { handle, kind: "embed" });
    return {
      dim,
      embed: (text, signal) => call<Float32Array>("embed", { handle, text }, [], signal),
      embedBatch: (texts, signal) => call<Float32Array>("embedBatch", { handle, texts }, [], signal),
      search: (query, corpus, k, signal) => {
        const copy = corpus.slice();
        return call<TopKHit[]>("search", { handle, query, corpus: copy, k }, [copy.buffer], signal);
      },
      close,
      [Symbol.asyncDispose]: close,
    };
  };

  const makeReranker = (handle: number): WorkerReranker => {
    const close = (): Promise<void> => call<void>("close", { handle, kind: "rerank" });
    return {
      score: (query, doc, signal) => call<number>("score", { handle, query, doc }, [], signal),
      scoreBatch: (query, docs, signal) => call<Float32Array>("scoreBatch", { handle, query, docs }, [], signal),
      close,
      [Symbol.asyncDispose]: close,
    };
  };

  const makeSession = (
    handle: number,
    inputs: readonly TensorInfo[],
    outputs: readonly TensorInfo[],
    metadata: ModelMetadata,
  ): WorkerSession => {
    const close = (): Promise<void> => call<void>("close", { handle, kind: "session" });
    return {
      inputs,
      outputs,
      metadata,
      get inputNames(): readonly string[] {
        return inputs.map((info) => info.name);
      },
      get outputNames(): readonly string[] {
        return outputs.map((info) => info.name);
      },
      input: (name) => inputs.find((info) => info.name === name),
      output: (name) => outputs.find((info) => info.name === name),
      run: async (feeds, opts) => {
        const transfer: Transferable[] = [];
        const cloned: Record<string, TensorInput> = {};
        for (const [k, v] of Object.entries(feeds)) {
          cloned[k] = cloneTensorForTransfer(v, transfer);
        }
        const raw = await call<Record<string, { dtype: TensorDType; shape: readonly number[]; data: TensorData }>>(
          "run",
          { handle, inputs: cloned, ...(opts?.outputs ? { outputs: opts.outputs } : {}) },
          transfer,
          opts?.signal,
        );
        const out: Record<string, Tensor> = {};
        for (const [k, t] of Object.entries(raw)) out[k] = new Tensor(t.data, t.shape, t.dtype);
        return out;
      },
      runValues: async (feeds, signal) => {
        const transfer: Transferable[] = [];
        const cloned: Record<string, unknown> = {};
        for (const [k, v] of Object.entries(feeds)) {
          cloned[k] = cloneValueForTransfer(v, transfer);
        }
        const raw = await call<Record<string, unknown>>("runValues", { handle, inputs: cloned }, transfer, signal);
        const out: Record<string, BonnxValue> = {};
        for (const [k, v] of Object.entries(raw)) out[k] = rehydrateValue(v);
        return out;
      },
      close,
      [Symbol.asyncDispose]: close,
    };
  };

  const terminate = (): void => {
    worker.removeEventListener("message", onMessage);
    for (const waiter of pending.values()) waiter.reject(new Error("bonnx worker terminated"));
    pending.clear();
    worker.terminate?.();
  };

  return {
    async openEmbedder(input, maxLength = 0, signal) {
      const res = await call<{ handle: number; dim: number }>(
        "openEmbedder",
        { input, maxLength },
        [],
        signal,
      );
      return makeEmbedder(res.handle, res.dim);
    },
    async openEmbedderFromHub(repoId, opts) {
      const res = await call<{ handle: number; dim: number }>(
        "openEmbedderFromHub",
        { repoId, hub: serializeHubOptions(opts), maxLength: opts?.maxLength ?? 0 },
        [],
        opts?.signal,
      );
      return makeEmbedder(res.handle, res.dim);
    },
    async openReranker(input, maxLength = 0, signal) {
      const res = await call<{ handle: number }>(
        "openReranker",
        { input, maxLength },
        [],
        signal,
      );
      return makeReranker(res.handle);
    },
    async openRerankerFromHub(repoId, opts) {
      const res = await call<{ handle: number }>(
        "openRerankerFromHub",
        { repoId, hub: serializeHubOptions(opts), maxLength: opts?.maxLength ?? 0 },
        [],
        opts?.signal,
      );
      return makeReranker(res.handle);
    },
    async openSession(input, signal) {
      const res = await call<{
        handle: number;
        inputs: readonly TensorInfo[];
        outputs: readonly TensorInfo[];
        metadata: ModelMetadata;
      }>("openSession", { input }, [], signal);
      return makeSession(res.handle, res.inputs, res.outputs, res.metadata);
    },
    async openSessionFromHub(repoId, opts) {
      const res = await call<{
        handle: number;
        inputs: readonly TensorInfo[];
        outputs: readonly TensorInfo[];
        metadata: ModelMetadata;
      }>(
        "openSessionFromHub",
        { repoId, hub: serializeHubOptions(opts) },
        [],
        opts?.signal,
      );
      return makeSession(res.handle, res.inputs, res.outputs, res.metadata);
    },
    tokenize(tokenizer, text, maxLength = 512, signal) {
      return call<number[]>("tokenize", { tokenizer, text, maxLength }, [], signal);
    },
    decode(tokenizer, ids, skipSpecial = true, signal) {
      return call<string>("decode", { tokenizer, ids, skipSpecial }, [], signal);
    },
    terminate,
    [Symbol.dispose]: terminate,
  };
}
