import { createFileRoute } from '@tanstack/react-router';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
import * as React from 'react';
import { baseOptions } from '@/lib/layout.shared';
import { apiUrl, siteUrl } from '@/lib/shared';

export const Route = createFileRoute('/playground')({
  head: () => ({
    meta: [
      { title: 'Playground | bonnx' },
      {
        name: 'description',
        content: 'Run live semantic search and embeddings using bonnx zero-import WebAssembly on Cloudflare Workers Free tier.',
      },
      { property: 'og:title', content: 'bonnx Playground' },
      { property: 'og:description', content: 'Run live semantic search and embeddings on Cloudflare Workers Free tier.' },
      { property: 'og:url', content: `${siteUrl}/playground` },
      { property: 'og:image', content: `${siteUrl}/og-playground.png` },
      { name: 'twitter:image', content: `${siteUrl}/og-playground.png` },
    ],
    links: [{ rel: 'canonical', href: `${siteUrl}/playground` }],
  }),
  component: Playground,
});

type Mode = 'search' | 'embed' | 'health';

interface HealthResp {
  ok: boolean;
  version: string;
  ops: number;
  memory_mb: number;
  has_session: boolean;
}

interface SearchHit {
  index: number;
  score: number;
}

const DEFAULT_CORPUS = [
  'Pure-Blood ONNX runtime compiled to zero-import WebAssembly.',
  'Paris is the capital and most populous city of France.',
  'Dynamic int8 quantization shrinks MiniLM weights by nearly 4x.',
  'Cloudflare Workers Static Assets serves bundles up to 25 MiB free.',
  'Sourdough bread ferments slowly using wild yeast and flour.',
].join('\n');

const DEFAULT_QUERY = 'run neural embeddings on edge workers';
const DEFAULT_EMBED_TEXT = 'Hello, bonnx!\nPure-Blood ONNX runtime on Cloudflare Workers.';

function l2Norm(vec: number[]): number {
  let sum = 0;
  for (const x of vec) sum += x * x;
  return Math.sqrt(sum);
}

function Playground() {
  const [mode, setMode] = React.useState<Mode>('search');
  const [query, setQuery] = React.useState(DEFAULT_QUERY);
  const [corpusText, setCorpusText] = React.useState(DEFAULT_CORPUS);
  const [embedInput, setEmbedInput] = React.useState(DEFAULT_EMBED_TEXT);
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);
  const [latencyMs, setLatencyMs] = React.useState<number | null>(null);
  const [meta, setMeta] = React.useState<{ source?: string; memory_mb?: number; dim?: number } | null>(null);
  const [searchResults, setSearchResults] = React.useState<{ text: string; score: number }[] | null>(null);
  const [embedResults, setEmbedResults] = React.useState<number[][] | null>(null);
  const [health, setHealth] = React.useState<HealthResp | null>(null);
  const [copied, setCopied] = React.useState(false);

  async function runHealth() {
    setLoading(true);
    setError(null);
    const t0 = performance.now();
    try {
      const resp = await fetch(`${apiUrl}/health`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as HealthResp;
      setLatencyMs(performance.now() - t0);
      setHealth(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  async function runSearch() {
    const docs = corpusText
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (!query.trim()) {
      setError('Enter a search query.');
      return;
    }
    if (docs.length === 0) {
      setError('Enter at least one corpus line.');
      return;
    }
    if (docs.length > 32) {
      setError('Keep the demo corpus to 32 lines or fewer.');
      return;
    }
    setLoading(true);
    setError(null);
    setSearchResults(null);
    const t0 = performance.now();
    try {
      const embedResp = await fetch(`${apiUrl}/v1/embed`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ texts: docs }),
      });
      if (!embedResp.ok) throw new Error(`Embed failed: HTTP ${embedResp.status}`);
      const embedData = (await embedResp.json()) as {
        dim: number;
        embedding?: number[];
        embeddings?: number[][];
        source?: string;
        memory_mb?: number;
      };
      const vectors = embedData.embeddings ?? (embedData.embedding ? [embedData.embedding] : []);
      const flat: number[] = [];
      for (const row of vectors) {
        for (const v of row) flat.push(v);
      }

      const searchResp = await fetch(`${apiUrl}/v1/search`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          query: query.trim(),
          corpus: flat,
          k: Math.min(docs.length, 10),
        }),
      });
      if (!searchResp.ok) throw new Error(`Search failed: HTTP ${searchResp.status}`);
      const searchData = (await searchResp.json()) as {
        dim: number;
        hits: SearchHit[];
        source?: string;
        memory_mb?: number;
      };
      setLatencyMs(performance.now() - t0);
      setMeta({ dim: searchData.dim, source: searchData.source, memory_mb: searchData.memory_mb });
      setSearchResults(
        searchData.hits.map((h) => ({
          text: docs[h.index] ?? `#${h.index}`,
          score: h.score,
        })),
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  async function runEmbed() {
    const lines = embedInput
      .split('\n')
      .map((s) => s.trim())
      .filter(Boolean);
    if (lines.length === 0) {
      setError('Enter at least one line of text.');
      return;
    }
    if (lines.length > 16) {
      setError('Keep the demo batch to 16 lines or fewer.');
      return;
    }
    setLoading(true);
    setError(null);
    setEmbedResults(null);
    const t0 = performance.now();
    try {
      const resp = await fetch(`${apiUrl}/v1/embed`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify(lines.length === 1 ? { text: lines[0] } : { texts: lines }),
      });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = (await resp.json()) as {
        dim: number;
        embedding?: number[];
        embeddings?: number[][];
        source?: string;
        memory_mb?: number;
      };
      setLatencyMs(performance.now() - t0);
      setMeta({ dim: data.dim, source: data.source, memory_mb: data.memory_mb });
      setEmbedResults(data.embeddings ?? (data.embedding ? [data.embedding] : []));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  async function copyEmbeddings() {
    if (!embedResults) return;
    await navigator.clipboard.writeText(JSON.stringify(embedResults));
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  return (
    <HomeLayout {...baseOptions()}>
      <main className="flex-1 mx-auto w-full max-w-4xl px-6 py-12 space-y-8">
        <header className="space-y-2 border-b border-fd-border pb-6">
          <p className="font-mono text-xs text-fd-muted-foreground">
            Live endpoint · {apiUrl}
          </p>
          <h1 className="text-3xl font-semibold tracking-tight">Playground</h1>
          <p className="text-sm text-fd-muted-foreground max-w-2xl">
            Runs <code className="font-mono text-xs">all-MiniLM-L6-v2</code> (stripped int8 <code className="font-mono text-xs">.bonnx</code> bundle) inside zero-import{' '}
            <code className="font-mono text-xs">bonnx_embed.wasm</code> on the Cloudflare Workers Free plan. The first cold request
            loads the 20.2 MB bundle from Static Assets; warm requests stay in isolate memory.
          </p>
        </header>

        {/* Mode tabs */}
        <div className="inline-flex border border-fd-border">
          {([
            ['search', 'Semantic Search'],
            ['embed', 'Embed'],
            ['health', 'Health'],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => {
                setMode(key);
                setError(null);
              }}
              className={`h-10 px-4 text-sm font-medium transition-colors cursor-pointer ${
                mode === key
                  ? 'bg-fd-primary text-fd-primary-foreground'
                  : 'bg-fd-background text-fd-muted-foreground hover:text-fd-foreground hover:bg-fd-accent'
              }`}
            >
              {label}
            </button>
          ))}
        </div>

        {/* Forms */}
        {mode === 'search' && (
          <div className="space-y-4">
            <label className="block space-y-1.5">
              <span className="font-mono text-xs text-fd-muted-foreground">Query</span>
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                className="w-full h-11 border border-fd-border bg-fd-background px-3 text-sm focus:outline-none focus:border-fd-primary"
              />
            </label>
            <label className="block space-y-1.5">
              <span className="font-mono text-xs text-fd-muted-foreground">Corpus (one document per line, max 32)</span>
              <textarea
                rows={6}
                value={corpusText}
                onChange={(e) => setCorpusText(e.target.value)}
                className="w-full border border-fd-border bg-fd-background p-3 font-mono text-xs leading-relaxed focus:outline-none focus:border-fd-primary"
              />
            </label>
            <button
              type="button"
              disabled={loading}
              onClick={runSearch}
              className="inline-flex h-11 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground disabled:opacity-50 cursor-pointer"
            >
              {loading ? 'Running…' : 'Run search'}
            </button>
          </div>
        )}

        {mode === 'embed' && (
          <div className="space-y-4">
            <label className="block space-y-1.5">
              <span className="font-mono text-xs text-fd-muted-foreground">Texts (one per line, max 16)</span>
              <textarea
                rows={5}
                value={embedInput}
                onChange={(e) => setEmbedInput(e.target.value)}
                className="w-full border border-fd-border bg-fd-background p-3 font-mono text-xs leading-relaxed focus:outline-none focus:border-fd-primary"
              />
            </label>
            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                disabled={loading}
                onClick={runEmbed}
                className="inline-flex h-11 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground disabled:opacity-50 cursor-pointer"
              >
                {loading ? 'Embedding…' : 'Generate embeddings'}
              </button>
              {embedResults && (
                <button
                  type="button"
                  onClick={copyEmbeddings}
                  className="inline-flex h-11 items-center justify-center border border-fd-border px-4 text-sm hover:bg-fd-accent cursor-pointer"
                >
                  {copied ? 'Copied JSON' : 'Copy JSON'}
                </button>
              )}
            </div>
          </div>
        )}

        {mode === 'health' && (
          <div className="space-y-4">
            <button
              type="button"
              disabled={loading}
              onClick={runHealth}
              className="inline-flex h-11 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground disabled:opacity-50 cursor-pointer"
            >
              {loading ? 'Checking…' : 'Check /health'}
            </button>
          </div>
        )}

        {/* Error */}
        {error && (
          <div className="border border-red-500/40 bg-red-500/5 p-4 font-mono text-xs text-red-600 dark:text-red-400">
            {error}
          </div>
        )}

        {/* Telemetry strip */}
        {(latencyMs !== null || meta) && !error && (
          <div className="flex flex-wrap gap-6 border border-fd-border bg-fd-muted/30 px-4 py-3 font-mono text-xs tabular-nums">
            {latencyMs !== null && <span>RTT: <strong>{latencyMs.toFixed(1)} ms</strong></span>}
            {meta?.dim !== undefined && <span>dim: <strong>{meta.dim}</strong></span>}
            {meta?.source && <span>cache: <strong>{meta.source}</strong></span>}
            {meta?.memory_mb !== undefined && <span>isolate: <strong>{meta.memory_mb.toFixed(2)} MB</strong></span>}
          </div>
        )}

        {/* Results */}
        {mode === 'search' && searchResults && (
          <div className="border border-fd-border divide-y divide-fd-border">
            {searchResults.map((hit, idx) => {
              const pct = Math.max(0, Math.min(100, hit.score * 100));
              return (
                <div key={`${idx}-${hit.text}`} className="p-4 space-y-2">
                  <div className="flex items-start justify-between gap-4">
                    <span className="text-sm">{hit.text}</span>
                    <span className="font-mono text-xs font-medium tabular-nums shrink-0">
                      {hit.score.toFixed(4)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full bg-fd-muted overflow-hidden">
                    <div className="h-full bg-fd-primary" style={{ width: `${pct}%` }} />
                  </div>
                </div>
              );
            })}
          </div>
        )}

        {mode === 'embed' && embedResults && (
          <div className="border border-fd-border divide-y divide-fd-border">
            {embedResults.map((vec, i) => (
              <div key={i} className="p-4 space-y-2">
                <div className="flex items-center justify-between font-mono text-xs text-fd-muted-foreground tabular-nums">
                  <span>vector[{i}] · len={vec.length}</span>
                  <span>L2={l2Norm(vec).toFixed(6)}</span>
                </div>
                <pre className="overflow-x-auto font-mono text-xs text-fd-foreground">
                  [{vec.slice(0, 12).map((x) => x.toFixed(6)).join(', ')}{vec.length > 12 ? ', …' : ''}]
                </pre>
              </div>
            ))}
          </div>
        )}

        {mode === 'health' && health && (
          <pre className="border border-fd-border bg-fd-card p-4 font-mono text-xs overflow-x-auto">
            {JSON.stringify(health, null, 2)}
          </pre>
        )}
      </main>
    </HomeLayout>
  );
}
