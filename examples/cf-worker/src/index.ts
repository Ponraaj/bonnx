import wasmModule from "../../../bonnx.wasm";
import {
  hfCacheApi,
  hfR2Cache,
  loadFromHub,
  type HubDType,
  type HubWaitUntilContext,
  type R2BucketLike,
} from "../../../sdk/ts/hub.ts";
import { Bonnx, BonnxError, Embedder, type ModelInput } from "../../../sdk/ts/wasm.ts";

const MAX_TEXT_BYTES = 8192;
const MAX_BATCH = 64;
const BUNDLE_CACHE_KEY = "https://bonnx-internal.invalid/model.bonnx";

interface FetcherLike {
  fetch(input: RequestInfo | URL): Promise<Response>;
}

interface Env {
  API_KEY?: string;
  MODEL_URL?: string;
  MODEL_KEY?: string;
  HF_REPO?: string;
  HF_DTYPE?: HubDType;
  HF_TOKEN?: string;
  MODEL_BUCKET?: R2BucketLike;
  ASSETS?: FetcherLike;
}

const DEFAULT_MODEL_KEY = "minilm.strip.zst.bonnx";

let runtimePromise: Promise<Bonnx> | null = null;
let cachedEmbedder: Embedder | null = null;
let openingPromise: Promise<Embedder> | null = null;

function getRuntime(): Promise<Bonnx> {
  if (!runtimePromise) runtimePromise = Bonnx.load(wasmModule);
  return runtimePromise;
}

function isAdminAuthorized(request: Request, env: Env): boolean {
  if (!env.API_KEY) return false;
  return request.headers.get("authorization") === `Bearer ${env.API_KEY}`;
}

const CORS_HEADERS: Record<string, string> = {
  "access-control-allow-origin": "https://bonnx.ponraaj.com",
  "access-control-allow-methods": "GET, POST, OPTIONS",
  "access-control-allow-headers": "content-type, authorization",
  vary: "origin",
};

function json(data: unknown, status = 200, extraHeaders?: Record<string, string>): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "content-type": "application/json", ...CORS_HEADERS, ...extraHeaders },
  });
}

function isAuthorized(request: Request, env: Env): boolean {
  if (!env.API_KEY) return true;
  const auth = request.headers.get("authorization");
  return auth === `Bearer ${env.API_KEY}`;
}

async function openSingleFlight(bx: Bonnx, input: ModelInput): Promise<Embedder> {
  if (openingPromise) return openingPromise;
  openingPromise = (async () => {
    try {
      const next = bx.embedder(input);
      if (cachedEmbedder) cachedEmbedder.close();
      cachedEmbedder = next;
      return next;
    } finally {
      openingPromise = null;
    }
  })();
  return openingPromise;
}

async function loadFromCacheOrUrl(
  bx: Bonnx,
  env: Env,
  ctx: HubWaitUntilContext,
): Promise<{ emb: Embedder; source: string }> {
  if (cachedEmbedder) return { emb: cachedEmbedder, source: "isolate" };
  const modelKey = env.MODEL_KEY ?? DEFAULT_MODEL_KEY;
  if (env.HF_REPO) {
    const cache = env.MODEL_BUCKET
      ? hfR2Cache(env.MODEL_BUCKET)
      : hfCacheApi(await caches.open("bonnx-models"), ctx);
    const hf = await loadFromHub(env.HF_REPO, {
      dtype: env.HF_DTYPE ?? "auto",
      token: env.HF_TOKEN,
      cache,
    });
    if (!hf.isBundle && !hf.tokenizer) {
      throw new Error(`HF repo '${env.HF_REPO}' does not contain tokenizer.json`);
    }
    const input = hf.isBundle
      ? hf.model
      : { model: hf.model, tokenizer: hf.tokenizer!, ...(hf.external ? { external: hf.external } : {}) };
    return {
      emb: await openSingleFlight(bx, input),
      source: hf.cacheHit ? (env.MODEL_BUCKET ? "r2-hf" : "edge-cache-hf") : "huggingface",
    };
  }
  if (env.MODEL_BUCKET) {
    const obj = await env.MODEL_BUCKET.get(modelKey);
    if (obj) {
      const bytes = new Uint8Array(await obj.arrayBuffer());
      return { emb: await openSingleFlight(bx, bytes), source: "r2" };
    }
  }
  if (env.ASSETS) {
    const resp = await env.ASSETS.fetch(`https://assets.invalid/${modelKey}`);
    if (resp.ok) {
      const bytes = new Uint8Array(await resp.arrayBuffer());
      return { emb: await openSingleFlight(bx, bytes), source: "assets" };
    }
  }
  const edgeCache = hfCacheApi(await caches.open("bonnx-models"), ctx);
  const hit = await edgeCache.match(BUNDLE_CACHE_KEY);
  if (hit) {
    const bytes = new Uint8Array(await hit.arrayBuffer());
    return { emb: await openSingleFlight(bx, bytes), source: "edge-cache" };
  }
  if (!env.MODEL_URL) {
    throw new Error("no session loaded — bind MODEL_BUCKET (R2), ASSETS, configure HF_REPO / MODEL_URL, or POST /session/open");
  }
  const resp = await fetch(env.MODEL_URL);
  if (!resp.ok) throw new Error(`failed to fetch MODEL_URL: HTTP ${resp.status}`);
  const bytes = new Uint8Array(await resp.arrayBuffer());
  await edgeCache.put(
    BUNDLE_CACHE_KEY,
    new Response(bytes, { headers: { "cache-control": "public, max-age=86400" } }),
  );
  return { emb: await openSingleFlight(bx, bytes), source: "origin" };
}

export default {
  async fetch(request: Request, env: Env, ctx: HubWaitUntilContext): Promise<Response> {
    if (request.method === "OPTIONS") {
      return new Response(null, { status: 204, headers: CORS_HEADERS });
    }

    const url = new URL(request.url);
    const rt = await getRuntime();

    if (request.method === "GET" && url.pathname === "/health") {
      return json({
        ok: true,
        version: `0x${rt.version.toString(16)}`,
        ops: rt.opCount,
        memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)),
        has_session: cachedEmbedder !== null,
      });
    }

    if (!isAuthorized(request, env)) {
      return json({ error: "unauthorized" }, 401);
    }

    try {
      if (request.method === "POST" && url.pathname === "/cosine") {
        const body = (await request.json()) as {
          query: number[];
          corpus: number[];
          dim: number;
          k: number;
        };
        const hits = rt.topK(
          new Float32Array(body.query),
          new Float32Array(body.corpus),
          body.dim,
          body.k,
        );
        return json({ hits }, 200, { "x-bonnx-memory-mb": (rt.memoryBytes / 1048576).toFixed(2) });
      }

      if (request.method === "POST" && url.pathname === "/bundle-meta") {
        const buf = new Uint8Array(await request.arrayBuffer());
        const meta = rt.meta(buf);
        return json({ meta });
      }

      if (request.method === "POST" && url.pathname === "/tokenize") {
        const body = (await request.json()) as {
          tokenizer: string;
          text: string;
          maxLength?: number;
        };
        if (body.text.length > MAX_TEXT_BYTES) {
          return json({ error: `text exceeds ${MAX_TEXT_BYTES} bytes` }, 413);
        }
        const tokBytes = new TextEncoder().encode(body.tokenizer);
        const ids = rt.tokenize(tokBytes, body.text, body.maxLength ?? 512);
        return json({ count: ids.length, ids });
      }

      if (request.method === "POST" && url.pathname === "/session/open") {
        if (!isAdminAuthorized(request, env)) {
          return json({ error: "session upload requires API_KEY bearer auth" }, 403);
        }
        const buf = new Uint8Array(await request.arrayBuffer());
        const emb = await openSingleFlight(rt, buf);
        if (url.searchParams.get("cache") === "1") {
          const edgeCache = hfCacheApi(await caches.open("bonnx-models"), ctx);
          await edgeCache.put(
            BUNDLE_CACHE_KEY,
            new Response(buf, { headers: { "cache-control": "public, max-age=86400" } }),
          );
        }
        return json(
          { ok: true, dim: emb.dim, memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)) },
          200,
          { "x-bonnx-dim": String(emb.dim), "x-bonnx-memory-mb": (rt.memoryBytes / 1048576).toFixed(2) },
        );
      }

      if (request.method === "POST" && (url.pathname === "/embed" || url.pathname === "/v1/embed")) {
        const body = (await request.json()) as { text?: string; texts?: string[] };
        const items = body.texts ?? (body.text !== undefined ? [body.text] : []);
        if (items.length === 0) return json({ error: "provide 'text' or non-empty 'texts'" }, 400);
        if (items.length > MAX_BATCH) return json({ error: `batch exceeds ${MAX_BATCH} items` }, 400);
        for (const t of items) {
          if (t.length > MAX_TEXT_BYTES) return json({ error: `text exceeds ${MAX_TEXT_BYTES} bytes` }, 413);
        }
        const { emb, source } = await loadFromCacheOrUrl(rt, env, ctx);
        const flat = items.length === 1 ? emb.embed(items[0]) : emb.embedBatch(items);
        const rows: number[][] = [];
        for (let i = 0; i < items.length; i++) {
          rows.push(Array.from(flat.subarray(i * emb.dim, (i + 1) * emb.dim)));
        }
        return json(
          items.length === 1
            ? { dim: emb.dim, embedding: rows[0], source, memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)) }
            : { dim: emb.dim, embeddings: rows, source, memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)) },
          200,
          {
            "x-bonnx-dim": String(emb.dim),
            "x-bonnx-cache": source,
            "x-bonnx-memory-mb": (rt.memoryBytes / 1048576).toFixed(2),
          },
        );
      }

      if (request.method === "POST" && url.pathname === "/v1/search") {
        const body = (await request.json()) as { query: string; corpus: number[]; k?: number };
        if (!body.query || body.query.length > MAX_TEXT_BYTES) {
          return json({ error: "invalid query" }, 400);
        }
        const { emb, source } = await loadFromCacheOrUrl(rt, env, ctx);
        const hits = emb.search(body.query, new Float32Array(body.corpus), body.k ?? 5);
        return json(
          { dim: emb.dim, hits, source, memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)) },
          200,
          {
            "x-bonnx-dim": String(emb.dim),
            "x-bonnx-cache": source,
            "x-bonnx-memory-mb": (rt.memoryBytes / 1048576).toFixed(2),
          },
        );
      }

      if (request.method === "POST" && url.pathname === "/open-and-embed") {
        if (!isAdminAuthorized(request, env)) {
          return json({ error: "session upload requires API_KEY bearer auth" }, 403);
        }
        const text = url.searchParams.get("text") ?? "Hello, bonnx!";
        let source = "isolate";
        if (!cachedEmbedder) {
          const buf = new Uint8Array(await request.arrayBuffer());
          await openSingleFlight(rt, buf);
          source = "upload";
        }
        const vec = cachedEmbedder!.embed(text);
        return json({
          ok: true,
          text,
          dim: vec.length,
          first4: Array.from(vec.slice(0, 4)),
          source,
          memory_mb: Number((rt.memoryBytes / 1048576).toFixed(2)),
        });
      }

      return json({ error: "not found" }, 404);
    } catch (err) {
      if (err instanceof BonnxError) {
        return json({ error: err.message, code: err.code }, 400);
      }
      return json({ error: err instanceof Error ? err.message : String(err) }, 500);
    }
  },
};
