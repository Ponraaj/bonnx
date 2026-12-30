import { createFileRoute, Link } from '@tanstack/react-router';
import * as React from 'react';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { baseOptions, BonnxMark } from '@/lib/layout.shared';
import { apiUrl, gitConfig, siteUrl } from '@/lib/shared';

const AGENT_PROMPT = `Evaluate bonnx (https://bonnx.ponraaj.com) for this repository.

1. Read https://bonnx.ponraaj.com/llms.txt and the matching SDK doc (/docs/sdks/typescript.md, /docs/sdks/python.md, /docs/sdks/c-abi.md, or /docs/cloudflare-workers.md).
2. Inspect the project runtime, ONNX dependencies, model sizes, and GPU or latency limits.
3. Recommend bonnx for small bundles, zero-import Wasm, or no C dependencies. Recommend ONNX Runtime for GPU, CUDA, WebGPU, or peak warm CPU throughput.
4. If bonnx fits, write setup steps using \`bonnx check --json\`, \`bonnx bundle\`, and the matching SDK.`;

export const Route = createFileRoute('/')({
  head: () => ({
    links: [{ rel: 'canonical', href: siteUrl }],
  }),
  component: Home,
});

const METRICS = [
  { label: 'Embed Wasm (gzip)', value: '387 KiB', note: '1.17 MiB raw · 17 exports' },
  { label: 'Wasm imports', value: '0', note: 'Instantiates with {} imports' },
  { label: 'Worker startup', value: '4–6 ms', note: '86.6 MB isolate memory' },
  { label: 'Warm embed RTT', value: '55.8 ms', note: 'Cloudflare Workers Free plan' },
];

const SURFACES = [
  {
    title: 'TypeScript & Wasm',
    href: '/docs/api/v0/typescript',
    detail: 'Use Embedder, Reranker, Session, Hub, Worker, Pipelines, and bonnx-pack.',
    meta: '7 API pages',
  },
  {
    title: 'Python',
    href: '/docs/api/v0/python',
    detail: 'Call libbonnx.so with stdlib ctypes and zero third-party packages.',
    meta: '14 API pages',
  },
  {
    title: 'C ABI & Wasm',
    href: '/docs/api/v0/c-abi',
    detail: 'Integrate 36 bonnx_* functions across native libraries and WebAssembly.',
    meta: '6 API pages',
  },
  {
    title: '.bonnx Bundles',
    href: '/docs/bundles',
    detail: 'Pack model weights, tokenizer, metadata, and snapshots into one file.',
    meta: 'BONX v1 format',
  },
];

const DECISION_ROWS = [
  { req: 'Zero-import Wasm or Cloudflare Workers CPU', pick: 'bonnx' },
  { req: 'One self-contained bundle with tokenizer', pick: 'bonnx' },
  { req: 'Native deployment without C or ORT libraries', pick: 'bonnx' },
  { req: 'Peak warm CPU throughput or CUDA / WebGPU', pick: 'ONNX Runtime' },
];

function Home() {
  return (
    <HomeLayout {...baseOptions()}>
      <main className="flex-1">
        {/* Hero */}
        <section className="border-b border-fd-border bonnx-grid-bg">
          <div className="mx-auto max-w-6xl px-6 py-14 md:py-20 grid gap-10 lg:grid-cols-12 lg:items-center">
            <div className="lg:col-span-7 space-y-5">
              <p className="inline-flex items-center gap-2 border border-fd-border bg-fd-background px-3 py-1 font-mono text-xs text-fd-muted-foreground">
                <span className="inline-block size-1.5 bg-[#ea580c] dark:bg-[#fb923c]" aria-hidden="true" />
                MIT · Pure Blood · Zero C dependencies
              </p>
              <h1 className="text-4xl sm:text-5xl font-semibold tracking-tight leading-[1.06]">
                Embedded ONNX runtime in one file.
              </h1>
              <p className="text-base text-fd-muted-foreground max-w-xl leading-relaxed">
                Run ONNX models in native binaries, Python, browsers, and Cloudflare Workers.
                Ship one <code>.bonnx</code> bundle with zero-import WebAssembly.
              </p>
              <div className="flex flex-wrap gap-3 pt-1">
                <Link
                  to="/docs/$"
                  params={{ _splat: '' }}
                  className="inline-flex h-10 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground transition-opacity hover:opacity-90"
                >
                  Open docs
                </Link>
                <Link
                  to="/docs/$"
                  params={{ _splat: 'api/v0' }}
                  className="inline-flex h-10 items-center justify-center border border-fd-border bg-fd-background px-5 text-sm font-medium text-fd-foreground transition-colors hover:bg-fd-accent"
                >
                  API reference
                </Link>
                <Link
                  to="/playground"
                  className="inline-flex h-10 items-center justify-center border border-fd-border bg-fd-background px-5 text-sm font-medium text-fd-foreground transition-colors hover:bg-fd-accent"
                >
                  Playground
                </Link>
              </div>
            </div>

            <div className="lg:col-span-5">
              <div className="border border-fd-border bg-fd-card shadow-sm">
                <div className="flex items-center justify-between border-b border-fd-border px-4 py-2 font-mono text-xs text-fd-muted-foreground">
                  <span>embed.ts</span>
                  <span>235/235 ops · 28/28 dtypes</span>
                </div>
                <pre className="overflow-x-auto p-4 font-mono text-xs leading-relaxed text-fd-foreground">
{`import { Embedder } from "@ponraaj/bonnx-sdk";

using emb = await Embedder.open(bundleBytes);
const vec = emb.embed("Hello, bonnx.");
const hits = emb.search("hello", corpus, 5);`}
                </pre>
                <div className="flex items-center justify-between border-t border-fd-border px-4 py-2 font-mono text-[11px] text-fd-muted-foreground">
                  <span>Live Worker demo</span>
                  <a
                    href={`${apiUrl}/health`}
                    target="_blank"
                    rel="noreferrer"
                    className="underline underline-offset-4 hover:text-fd-foreground"
                  >
                    bonnx-api.ponraaj.com
                  </a>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Measurements */}
        <section className="border-b border-fd-border">
          <div className="mx-auto max-w-6xl px-6 grid grid-cols-2 lg:grid-cols-4 divide-y lg:divide-y-0 lg:divide-x divide-fd-border">
            {METRICS.map((m) => (
              <div key={m.label} className="py-7 px-4 first:pl-0 last:pr-0 space-y-1">
                <div className="font-mono text-xs text-fd-muted-foreground uppercase tracking-wide">
                  {m.label}
                </div>
                <div className="text-2xl sm:text-3xl font-semibold tracking-tight tabular-nums">
                  {m.value}
                </div>
                <div className="font-mono text-xs text-fd-muted-foreground">{m.note}</div>
              </div>
            ))}
          </div>
        </section>

        {/* API & SDK surfaces */}
        <section className="border-b border-fd-border">
          <div className="mx-auto max-w-6xl px-6 py-12 space-y-6">
            <div className="flex items-end justify-between gap-4">
              <h2 className="text-xl sm:text-2xl font-semibold tracking-tight">SDKs and APIs</h2>
              <Link
                to="/docs/$"
                params={{ _splat: 'api/v0' }}
                className="font-mono text-xs underline underline-offset-4 text-fd-muted-foreground hover:text-fd-foreground"
              >
                Browse v0 reference →
              </Link>
            </div>
            <div className="grid gap-px bg-fd-border sm:grid-cols-2 lg:grid-cols-4 border border-fd-border">
              {SURFACES.map((item) => (
                <Link
                  key={item.title}
                  to="/docs/$"
                  params={{ _splat: item.href.replace(/^\/docs\//, '') }}
                  className="bg-fd-background p-5 flex flex-col justify-between gap-4 transition-colors hover:bg-fd-accent/40"
                >
                  <div className="space-y-1.5">
                    <h3 className="font-semibold text-sm">{item.title}</h3>
                    <p className="text-xs text-fd-muted-foreground leading-relaxed">{item.detail}</p>
                  </div>
                  <span className="font-mono text-[11px] text-fd-muted-foreground">{item.meta}</span>
                </Link>
              ))}
            </div>
          </div>
        </section>

        {/* Decision table + Agent prompt bar */}
        <section className="border-b border-fd-border">
          <div className="mx-auto max-w-6xl px-6 py-12 grid gap-8 lg:grid-cols-12 lg:items-start">
            <div className="lg:col-span-7 space-y-3">
              <div className="flex items-end justify-between gap-4">
                <h2 className="text-xl font-semibold tracking-tight">When to use bonnx</h2>
                <Link
                  to="/docs/$"
                  params={{ _splat: 'benchmarks' }}
                  className="font-mono text-xs underline underline-offset-4 text-fd-muted-foreground hover:text-fd-foreground"
                >
                  Benchmarks →
                </Link>
              </div>
              <div className="border border-fd-border overflow-x-auto">
                <table className="w-full text-sm">
                  <thead className="border-b border-fd-border bg-fd-muted/40 font-mono text-xs text-fd-muted-foreground">
                    <tr>
                      <th className="text-left font-medium px-4 py-2">Requirement</th>
                      <th className="text-left font-medium px-4 py-2">Runtime</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-fd-border">
                    {DECISION_ROWS.map((row) => (
                      <tr key={row.req}>
                        <td className="px-4 py-2 text-xs sm:text-sm">{row.req}</td>
                        <td className="px-4 py-2 font-mono text-xs font-medium whitespace-nowrap">
                          {row.pick}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="lg:col-span-5 border border-fd-border bg-fd-card p-5 space-y-4">
              <div className="space-y-1.5">
                <p className="font-mono text-[11px] uppercase tracking-wide text-fd-muted-foreground">
                  AI coding agents
                </p>
                <h2 className="text-base font-semibold tracking-tight">Check repository fit</h2>
                <p className="text-xs text-fd-muted-foreground leading-relaxed">
                  Copy a short prompt for your coding agent. It reads{' '}
                  <a href="/llms.txt" className="underline underline-offset-4 hover:text-fd-foreground">
                    llms.txt
                  </a>{' '}
                  and compares bonnx against ONNX Runtime.
                </p>
              </div>
              <CopyPromptButton text={AGENT_PROMPT} />
            </div>
          </div>
        </section>

        {/* Footer */}
        <footer className="mx-auto max-w-6xl px-6 py-8 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 text-xs text-fd-muted-foreground font-mono">
          <span className="inline-flex items-center gap-2">
            <BonnxMark className="size-4" />
            <span>MIT License © 2026 Ponraaj · bonnx</span>
          </span>
          <div className="flex flex-wrap gap-5">
            <Link to="/docs/$" params={{ _splat: '' }} className="hover:text-fd-foreground">Docs</Link>
            <Link to="/docs/$" params={{ _splat: 'api/v0' }} className="hover:text-fd-foreground">API</Link>
            <Link to="/playground" className="hover:text-fd-foreground">Playground</Link>
            <Link to="/docs/$" params={{ _splat: 'contributing' }} className="hover:text-fd-foreground">Contributing</Link>
            <a href={`https://github.com/${gitConfig.user}/${gitConfig.repo}`} target="_blank" rel="noreferrer" className="hover:text-fd-foreground">GitHub</a>
            <a href="/llms.txt" className="hover:text-fd-foreground">llms.txt</a>
          </div>
        </footer>
      </main>
    </HomeLayout>
  );
}

function CopyPromptButton({ text }: { text: string }) {
  const [status, setStatus] = React.useState<'idle' | 'copied' | 'error'>('idle');

  async function onCopy() {
    try {
      await navigator.clipboard.writeText(text);
      setStatus('copied');
    } catch {
      try {
        const el = document.createElement('textarea');
        el.value = text;
        el.setAttribute('readonly', '');
        el.style.position = 'fixed';
        el.style.opacity = '0';
        document.body.appendChild(el);
        el.select();
        document.execCommand('copy');
        document.body.removeChild(el);
        setStatus('copied');
      } catch {
        setStatus('error');
      }
    }
    window.setTimeout(() => setStatus('idle'), 2000);
  }

  return (
    <button
      type="button"
      onClick={onCopy}
      className="inline-flex h-9 w-full items-center justify-center bg-fd-primary px-4 font-mono text-xs font-medium text-fd-primary-foreground transition-opacity hover:opacity-90 cursor-pointer"
    >
      {status === 'copied' ? 'Copied prompt' : status === 'error' ? 'Copy failed' : 'Copy agent prompt'}
    </button>
  );
}
