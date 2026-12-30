import { createFileRoute } from '@tanstack/react-router';
import { HomeLayout } from 'fumadocs-ui/layouts/home';
import * as React from 'react';
import {
  buildDemoModels,
  defaultFeedForInfo,
  formatShape,
  makeTensorFromSpec,
  type DemoModelId,
} from '@/lib/demo-onnx';
import { baseOptions } from '@/lib/layout.shared';
import { apiUrl, siteUrl } from '@/lib/shared';
import {
  computeLogMelSpectrogram,
  decodeWav,
  encodeWav,
  resampleAudio,
} from '../../../../sdk/ts/pipelines';
import {
  Bonnx,
  type ModelMetadata,
  type Tensor,
  type TensorDType,
  type TensorInfo,
} from '../../../../sdk/ts/wasm';

export const Route = createFileRoute('/playground')({
  head: () => ({
    meta: [
      { title: 'Playground | bonnx' },
      {
        name: 'description',
        content: 'Fast interactive playground for bonnx WebAssembly ONNX sessions, audio log-Mel extraction, and live Cloudflare Workers embeddings.',
      },
      { property: 'og:title', content: 'bonnx Playground' },
      { property: 'og:description', content: 'Fast ONNX sessions, audio log-Mel extraction, and live edge semantic search.' },
      { property: 'og:url', content: `${siteUrl}/playground` },
      { property: 'og:image', content: `${siteUrl}/og-playground.png` },
      { name: 'twitter:image', content: `${siteUrl}/og-playground.png` },
    ],
    links: [{ rel: 'canonical', href: `${siteUrl}/playground` }],
  }),
  component: Playground,
});

type Mode = 'session' | 'audio' | 'search' | 'embed' | 'health';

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

interface SessionSnapshot {
  sourceLabel: string;
  opCount: number;
  version: string;
  retired: boolean;
  metadata: ModelMetadata;
  inputs: readonly TensorInfo[];
  outputs: readonly TensorInfo[];
  instMs: number;
  openMs: number;
}

interface SessionRunOutput {
  runMs: number;
  outputs: { name: string; dtype: string; shape: readonly number[]; preview: string }[];
}

interface AudioResult {
  wavUrl: string;
  wavBytes: number;
  sampleRate: number;
  durationSec: number;
  nMels: number;
  nFrames: number;
  peakBin: number;
  melMs: number;
  features: Float32Array;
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

function previewTensor(t: Tensor): string {
  if (Array.isArray(t.data)) {
    const slice = t.data.slice(0, 8);
    return `[${slice.map((s) => JSON.stringify(s)).join(', ')}${t.data.length > 8 ? ', …' : ''}]`;
  }
  const arr = t.data as ArrayLike<number | bigint>;
  const items: string[] = [];
  const lim = Math.min(arr.length, 16);
  for (let i = 0; i < lim; i++) {
    const v = arr[i];
    items.push(typeof v === 'bigint' ? `${v}n` : Number.isInteger(v) ? String(v) : v.toFixed(4));
  }
  return `[${items.join(', ')}${arr.length > lim ? ', …' : ''}]`;
}

function Playground() {
  const [mode, setMode] = React.useState<Mode>('session');
  const [loading, setLoading] = React.useState(false);
  const [error, setError] = React.useState<string | null>(null);

  // Worker tabs state
  const [query, setQuery] = React.useState(DEFAULT_QUERY);
  const [corpusText, setCorpusText] = React.useState(DEFAULT_CORPUS);
  const [embedInput, setEmbedInput] = React.useState(DEFAULT_EMBED_TEXT);
  const [latencyMs, setLatencyMs] = React.useState<number | null>(null);
  const [meta, setMeta] = React.useState<{ source?: string; memory_mb?: number; dim?: number } | null>(null);
  const [searchResults, setSearchResults] = React.useState<{ text: string; score: number }[] | null>(null);
  const [embedResults, setEmbedResults] = React.useState<number[][] | null>(null);
  const [health, setHealth] = React.useState<HealthResp | null>(null);
  const [copied, setCopied] = React.useState(false);

  // Browser Wasm Session tab state
  const demoModels = React.useMemo(() => buildDemoModels(), []);
  const [selectedDemo, setSelectedDemo] = React.useState<DemoModelId>('add');
  const [modelBytes, setModelBytes] = React.useState<Uint8Array | null>(null);
  const [modelLabel, setModelLabel] = React.useState<string>('Add [1, 4]');
  const [feedsJson, setFeedsJson] = React.useState<string>(() => JSON.stringify(buildDemoModels()[0].defaultFeeds, null, 2));
  const [sessionSnap, setSessionSnap] = React.useState<SessionSnapshot | null>(null);
  const [sessionOut, setSessionOut] = React.useState<SessionRunOutput | null>(null);
  const wasmRef = React.useRef<{ bx: Bonnx; instMs: number } | null>(null);

  // Audio Log-Mel tab state
  const [toneHz, setToneHz] = React.useState<number>(440);
  const [padWhisper, setPadWhisper] = React.useState<boolean>(false);
  const [audioResult, setAudioResult] = React.useState<AudioResult | null>(null);
  const canvasRef = React.useRef<HTMLCanvasElement | null>(null);

  React.useEffect(() => {
    return () => {
      if (audioResult?.wavUrl) URL.revokeObjectURL(audioResult.wavUrl);
    };
  }, [audioResult?.wavUrl]);

  React.useEffect(() => {
    if (!audioResult || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const { nMels, nFrames, features } = audioResult;
    const drawFrames = Math.min(nFrames, 600);
    canvas.width = drawFrames;
    canvas.height = nMels;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const img = ctx.createImageData(drawFrames, nMels);
    let min = Infinity;
    let max = -Infinity;
    for (let m = 0; m < nMels; m++) {
      for (let f = 0; f < drawFrames; f++) {
        const v = features[m * nFrames + f];
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    const span = Math.max(1e-6, max - min);
    for (let m = 0; m < nMels; m++) {
      const y = nMels - 1 - m;
      for (let f = 0; f < drawFrames; f++) {
        const norm = (features[m * nFrames + f] - min) / span;
        const idx = (y * drawFrames + f) * 4;
        img.data[idx] = Math.round(18 + norm * 237);
        img.data[idx + 1] = Math.round(24 + Math.pow(norm, 1.4) * 180);
        img.data[idx + 2] = Math.round(48 + (1 - Math.abs(norm - 0.5) * 2) * 120);
        img.data[idx + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }, [audioResult]);

  async function ensureWasm(): Promise<{ bx: Bonnx; instMs: number }> {
    if (wasmRef.current && !wasmRef.current.bx.retired) return wasmRef.current;
    const t0 = performance.now();
    const resp = await fetch('/bonnx.wasm');
    if (!resp.ok) throw new Error(`Failed to fetch /bonnx.wasm (HTTP ${resp.status})`);
    const bx = await Bonnx.load(resp);
    const entry = { bx, instMs: performance.now() - t0 };
    wasmRef.current = entry;
    return entry;
  }

  async function runSession(bytesOverride?: Uint8Array, labelOverride?: string, feedsOverride?: string) {
    setLoading(true);
    setError(null);
    setSessionOut(null);
    try {
      const activeBytes = bytesOverride ?? modelBytes ?? demoModels.find((d) => d.id === selectedDemo)!.bytes;
      const activeLabel = labelOverride ?? modelLabel;
      const activeFeedsText = feedsOverride ?? feedsJson;

      const { bx, instMs } = await ensureWasm();
      const tOpen0 = performance.now();
      const sess = bx.open(activeBytes);
      const openMs = performance.now() - tOpen0;

      try {
        setSessionSnap({
          sourceLabel: activeLabel,
          opCount: bx.opCount,
          version: `0x${bx.version.toString(16)}`,
          retired: bx.retired,
          metadata: sess.metadata,
          inputs: sess.inputs,
          outputs: sess.outputs,
          instMs,
          openMs,
        });

        let parsed: Record<string, { dtype: TensorDType; shape: number[]; data: (number | string | boolean)[] }>;
        try {
          parsed = JSON.parse(activeFeedsText) as typeof parsed;
        } catch {
          throw new Error('Input JSON is invalid.');
        }
        const feeds: Record<string, Tensor> = {};
        for (const [k, v] of Object.entries(parsed)) {
          feeds[k] = makeTensorFromSpec(v);
        }

        const tRun0 = performance.now();
        const result = sess.run(feeds);
        const runMs = performance.now() - tRun0;

        setSessionOut({
          runMs,
          outputs: Object.entries(result).map(([name, t]) => ({
            name,
            dtype: t.dtype,
            shape: t.shape,
            preview: previewTensor(t),
          })),
        });
      } finally {
        sess.close();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      if (wasmRef.current?.bx.retired) {
        setSessionSnap((prev) => (prev ? { ...prev, retired: true } : prev));
      }
    } finally {
      setLoading(false);
    }
  }

  function selectDemo(id: DemoModelId) {
    const spec = demoModels.find((d) => d.id === id)!;
    setSelectedDemo(id);
    setModelBytes(spec.bytes);
    setModelLabel(spec.label);
    const json = JSON.stringify(spec.defaultFeeds, null, 2);
    setFeedsJson(json);
    setSessionOut(null);
    setError(null);
    void runSession(spec.bytes, spec.label, json);
  }

  async function onUploadModel(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    setSessionOut(null);
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      setModelBytes(bytes);
      setModelLabel(file.name);
      const { bx, instMs } = await ensureWasm();
      const tOpen0 = performance.now();
      const sess = bx.open(bytes);
      const openMs = performance.now() - tOpen0;
      try {
        const autoFeeds: Record<string, { dtype: TensorDType; shape: number[]; data: number[] }> = {};
        for (const info of sess.inputs) autoFeeds[info.name] = defaultFeedForInfo(info);
        const json = JSON.stringify(autoFeeds, null, 2);
        setFeedsJson(json);
        setSessionSnap({
          sourceLabel: file.name,
          opCount: bx.opCount,
          version: `0x${bx.version.toString(16)}`,
          retired: bx.retired,
          metadata: sess.metadata,
          inputs: sess.inputs,
          outputs: sess.outputs,
          instMs,
          openMs,
        });
      } finally {
        sess.close();
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
      event.target.value = '';
    }
  }

  function processAudioBytes(wavBytes: Uint8Array) {
    setError(null);
    try {
      const decoded = decodeWav(wavBytes, true);
      const pcm16k = resampleAudio(decoded.samples, decoded.sampleRate, 16000);
      const t0 = performance.now();
      const mel = computeLogMelSpectrogram(pcm16k, padWhisper ? { padToSamples: 480000 } : undefined);
      const melMs = performance.now() - t0;

      let peakBin = 0;
      let peakAvg = -Infinity;
      for (let m = 0; m < mel.nMels; m++) {
        let sum = 0;
        const base = m * mel.nFrames;
        for (let f = 0; f < mel.nFrames; f++) sum += mel.features[base + f];
        const avg = sum / Math.max(1, mel.nFrames);
        if (avg > peakAvg) {
          peakAvg = avg;
          peakBin = m;
        }
      }

      if (audioResult?.wavUrl) URL.revokeObjectURL(audioResult.wavUrl);
      const blobCopy = new Uint8Array(wavBytes.byteLength);
      blobCopy.set(wavBytes);
      setAudioResult({
        wavUrl: URL.createObjectURL(new Blob([blobCopy.buffer], { type: 'audio/wav' })),
        wavBytes: wavBytes.byteLength,
        sampleRate: decoded.sampleRate,
        durationSec: decoded.samples.length / decoded.sampleRate,
        nMels: mel.nMels,
        nFrames: mel.nFrames,
        peakBin,
        melMs,
        features: mel.features,
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  }

  function generateTone() {
    const sampleRate = 16000;
    const pcm = new Float32Array(sampleRate);
    for (let i = 0; i < pcm.length; i++) {
      const env = Math.min(1, i / 800, (pcm.length - i) / 800);
      pcm[i] = Math.sin((2 * Math.PI * toneHz * i) / sampleRate) * 0.5 * env;
    }
    processAudioBytes(encodeWav(pcm, sampleRate));
  }

  async function onUploadWav(event: React.ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file) return;
    processAudioBytes(new Uint8Array(await file.arrayBuffer()));
    event.target.value = '';
  }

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
    const docs = corpusText.split('\n').map((s) => s.trim()).filter(Boolean);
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
      };
      const vectors = embedData.embeddings ?? (embedData.embedding ? [embedData.embedding] : []);
      const flat: number[] = [];
      for (const row of vectors) {
        for (const v of row) flat.push(v);
      }

      const searchResp = await fetch(`${apiUrl}/v1/search`, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({ query: query.trim(), corpus: flat, k: Math.min(docs.length, 10) }),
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
      setSearchResults(searchData.hits.map((h) => ({ text: docs[h.index] ?? `#${h.index}`, score: h.score })));
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  async function runEmbed() {
    const lines = embedInput.split('\n').map((s) => s.trim()).filter(Boolean);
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

  const isWorkerTab = mode === 'search' || mode === 'embed' || mode === 'health';

  return (
    <HomeLayout {...baseOptions()}>
      <main className="flex-1 mx-auto w-full max-w-4xl px-6 py-12 space-y-8">
        <header className="space-y-2 border-b border-fd-border pb-6">
          <p className="font-mono text-xs text-fd-muted-foreground">
            {isWorkerTab ? `Live Cloudflare Worker · ${apiUrl}` : 'Local browser Wasm · /bonnx.wasm (v0.1.0, 0 imports, 235 ops)'}
          </p>
          <h1 className="text-3xl font-semibold tracking-tight">Playground</h1>
          <p className="text-sm text-fd-muted-foreground max-w-2xl">
            Fast interactive demos for <code className="font-mono text-xs">bonnx.wasm</code> sessions, Whisper-compatible log-Mel audio preprocessing, and live semantic search on Cloudflare Workers.
          </p>
          <p className="text-xs text-fd-muted-foreground">
            For larger models (Kokoro-82M TTS, Whisper STT, LLM streaming, and Web Worker RPC), see{' '}
            <a
              href="https://github.com/Ponraaj/bonnx/tree/main/examples"
              className="underline underline-offset-4 hover:text-fd-foreground"
            >
              examples/
            </a>{' '}
            in the repository.
          </p>
        </header>

        {/* Mode tabs */}
        <div className="flex flex-wrap border border-fd-border w-fit">
          {([
            ['session', 'ONNX Session'],
            ['audio', 'Audio (Log-Mel)'],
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

        {/* Local ONNX Session tab */}
        {mode === 'session' && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-2">
              {demoModels.map((d) => (
                <button
                  key={d.id}
                  type="button"
                  disabled={loading}
                  onClick={() => selectDemo(d.id)}
                  className={`h-9 border px-3 text-xs font-mono cursor-pointer transition-colors ${
                    selectedDemo === d.id && modelLabel === d.label
                      ? 'border-fd-primary bg-fd-accent text-fd-foreground'
                      : 'border-fd-border text-fd-muted-foreground hover:text-fd-foreground'
                  }`}
                >
                  {d.label}
                </button>
              ))}
              <label className="inline-flex h-9 items-center border border-dashed border-fd-border px-3 text-xs font-mono text-fd-muted-foreground hover:text-fd-foreground hover:border-fd-primary cursor-pointer">
                Upload .onnx / .bonnx
                <input type="file" accept=".onnx,.gz,.zst,.bonnx" onChange={onUploadModel} className="hidden" />
              </label>
            </div>

            <label className="block space-y-1.5">
              <span className="font-mono text-xs text-fd-muted-foreground">
                Input tensors JSON ({modelLabel}) — empty data allocates Tensor.empty()
              </span>
              <textarea
                rows={8}
                value={feedsJson}
                onChange={(e) => setFeedsJson(e.target.value)}
                className="w-full border border-fd-border bg-fd-background p-3 font-mono text-xs leading-relaxed focus:outline-none focus:border-fd-primary"
              />
            </label>

            <button
              type="button"
              disabled={loading}
              onClick={() => void runSession()}
              className="inline-flex h-11 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground disabled:opacity-50 cursor-pointer"
            >
              {loading ? 'Running in Wasm…' : 'Run session in browser'}
            </button>

            {sessionSnap && (
              <div className="space-y-4">
                <div className="flex flex-wrap gap-6 border border-fd-border bg-fd-muted/30 px-4 py-3 font-mono text-xs tabular-nums">
                  <span>abi: <strong>{sessionSnap.version}</strong></span>
                  <span>ops: <strong>{sessionSnap.opCount}</strong></span>
                  <span>wasm load: <strong>{sessionSnap.instMs.toFixed(1)} ms</strong></span>
                  <span>open: <strong>{sessionSnap.openMs.toFixed(1)} ms</strong></span>
                  {sessionOut && <span>run: <strong>{sessionOut.runMs.toFixed(2)} ms</strong></span>}
                  <span>retired: <strong>{String(sessionSnap.retired)}</strong></span>
                </div>

                <div className="border border-fd-border p-4 space-y-3">
                  <h2 className="font-mono text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">
                    ModelMetadata
                  </h2>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono text-xs">
                    <div>IR: <strong>{sessionSnap.metadata.irVersion}</strong></div>
                    <div>Producer: <strong>{sessionSnap.metadata.producerName || '—'}</strong></div>
                    <div>Graph: <strong>{sessionSnap.metadata.graphName || '—'}</strong></div>
                    <div>Domain: <strong>{sessionSnap.metadata.domain || 'ai.onnx'}</strong></div>
                    <div>Version: <strong>{sessionSnap.metadata.modelVersion}</strong></div>
                    <div>
                      Opsets: <strong>{sessionSnap.metadata.opsets.map((o) => `${o.domain || 'ai.onnx'}:${o.version}`).join(', ') || '—'}</strong>
                    </div>
                  </div>
                  {Object.keys(sessionSnap.metadata.metadata).length > 0 && (
                    <div className="pt-2 border-t border-fd-border font-mono text-xs text-fd-muted-foreground">
                      metadata_props: {Object.entries(sessionSnap.metadata.metadata).map(([k, v]) => `${k}=${v}`).join(' · ')}
                    </div>
                  )}
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                  <div className="border border-fd-border p-4 space-y-2">
                    <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">
                      Inputs ({sessionSnap.inputs.length})
                    </h3>
                    {sessionSnap.inputs.map((info) => (
                      <div key={info.name} className="font-mono text-xs space-y-0.5 border-t border-fd-border pt-2 first:border-t-0 first:pt-0">
                        <div><strong>{info.name}</strong> · {info.kind ?? 'tensor'} · {info.dtype} {formatShape(info)}</div>
                        {info.docString && <div className="text-fd-muted-foreground">{info.docString}</div>}
                      </div>
                    ))}
                  </div>
                  <div className="border border-fd-border p-4 space-y-2">
                    <h3 className="font-mono text-xs font-semibold uppercase tracking-wide text-fd-muted-foreground">
                      Outputs ({sessionSnap.outputs.length})
                    </h3>
                    {sessionSnap.outputs.map((info) => (
                      <div key={info.name} className="font-mono text-xs space-y-0.5 border-t border-fd-border pt-2 first:border-t-0 first:pt-0">
                        <div><strong>{info.name}</strong> · {info.kind ?? 'tensor'} · {info.dtype} {formatShape(info)}</div>
                        {info.docString && <div className="text-fd-muted-foreground">{info.docString}</div>}
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {sessionOut && (
              <div className="border border-fd-border divide-y divide-fd-border">
                {sessionOut.outputs.map((out) => (
                  <div key={out.name} className="p-4 space-y-1 font-mono text-xs">
                    <div className="text-fd-muted-foreground">
                      <strong className="text-fd-foreground">{out.name}</strong> · {out.dtype} [{out.shape.join(', ')}]
                    </div>
                    <pre className="overflow-x-auto text-fd-foreground">{out.preview}</pre>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Audio WAV / Log-Mel tab */}
        {mode === 'audio' && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-3">
              <label className="inline-flex items-center gap-2 font-mono text-xs text-fd-muted-foreground">
                Tone (Hz)
                <select
                  value={toneHz}
                  onChange={(e) => setToneHz(Number(e.target.value))}
                  className="h-9 border border-fd-border bg-fd-background px-2 text-fd-foreground"
                >
                  <option value={220}>220</option>
                  <option value={440}>440</option>
                  <option value={880}>880</option>
                  <option value={1760}>1760</option>
                </select>
              </label>
              <label className="inline-flex items-center gap-2 font-mono text-xs text-fd-muted-foreground cursor-pointer">
                <input
                  type="checkbox"
                  checked={padWhisper}
                  onChange={(e) => setPadWhisper(e.target.checked)}
                />
                Pad to 30 s Whisper window
              </label>
            </div>

            <div className="flex flex-wrap gap-3">
              <button
                type="button"
                onClick={generateTone}
                className="inline-flex h-11 items-center justify-center bg-fd-primary px-5 text-sm font-medium text-fd-primary-foreground cursor-pointer"
              >
                Generate WAV &amp; Log-Mel
              </button>
              <label className="inline-flex h-11 items-center border border-fd-border px-4 text-sm hover:bg-fd-accent cursor-pointer">
                Upload .wav
                <input type="file" accept=".wav,audio/wav" onChange={onUploadWav} className="hidden" />
              </label>
            </div>

            {audioResult && (
              <div className="space-y-4">
                <div className="flex flex-wrap gap-6 border border-fd-border bg-fd-muted/30 px-4 py-3 font-mono text-xs tabular-nums">
                  <span>shape: <strong>[1, {audioResult.nMels}, {audioResult.nFrames}]</strong></span>
                  <span>compute: <strong>{audioResult.melMs.toFixed(1)} ms</strong></span>
                  <span>peak bin: <strong>{audioResult.peakBin}</strong></span>
                  <span>duration: <strong>{audioResult.durationSec.toFixed(2)} s</strong></span>
                  <span>wav: <strong>{(audioResult.wavBytes / 1024).toFixed(1)} KiB</strong></span>
                </div>
                <div className="flex flex-wrap items-center gap-4">
                  <audio controls src={audioResult.wavUrl} className="h-10" />
                  <a
                    href={audioResult.wavUrl}
                    download={`bonnx-${toneHz}hz.wav`}
                    className="inline-flex h-9 items-center border border-fd-border px-3 text-xs font-mono hover:bg-fd-accent"
                  >
                    Download WAV
                  </a>
                </div>
                <div className="border border-fd-border p-3 space-y-2">
                  <div className="font-mono text-xs text-fd-muted-foreground">
                    Log-Mel spectrogram (Slaney 80-bin, 16 kHz, showing first {Math.min(audioResult.nFrames, 600)} frames)
                  </div>
                  <canvas
                    ref={canvasRef}
                    className="w-full h-40 border border-fd-border"
                    style={{ imageRendering: 'pixelated' }}
                  />
                </div>
              </div>
            )}
          </div>
        )}

        {/* CF Worker tabs */}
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

        {/* Worker telemetry strip */}
        {isWorkerTab && (latencyMs !== null || meta) && !error && (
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
