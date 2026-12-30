export function BonnxFormatVisual() {
  const headerFields = [
    { range: '0..4', name: 'magic', value: '"BONX"', bytes: '42 4F 4E 58', span: 'sm:col-span-3' },
    { range: '4..8', name: 'version', value: '1u32', bytes: 'u32 LE', span: 'sm:col-span-2' },
    { range: '8..12', name: 'flags', value: 'bitmask', bytes: 'u32 LE (bits 0–3)', span: 'sm:col-span-4' },
    { range: '12..16', name: 'section_count', value: '3 or 4', bytes: 'u32 LE', span: 'sm:col-span-3' },
  ];

  const flags = [
    { bit: 'bit 0', hex: '0x1', label: 'model zstd' },
    { bit: 'bit 1', hex: '0x2', label: 'tokenizer zstd' },
    { bit: 'bit 2', hex: '0x4', label: 'snapshot zstd' },
    { bit: 'bit 3', hex: '0x8', label: 'model pre-folded' },
  ];

  const sections = [
    {
      kind: 'kind = 1',
      title: 'Metadata JSON',
      tag: 'UTF-8 · always uncompressed',
      accent: true,
      detail: 'name, kind, max_length, normalize, output_name, dim',
      note: 'O(1) peek — never decompresses weights',
    },
    {
      kind: 'kind = 2',
      title: 'ONNX model',
      tag: 'optional zstd · pre-folded',
      accent: false,
      detail: 'Graph & remaining initializers; MatMulInteger RHS weights marked bonnx_snapshot="1" and cleared when stripped.',
      note: 'Flag bits 0 & 3',
    },
    {
      kind: 'kind = 3',
      title: 'Tokenizer JSON',
      tag: 'optional zstd',
      accent: false,
      detail: 'HuggingFace tokenizer.json embedded verbatim (WordPiece, byte-level BPE, or Unigram).',
      note: 'Flag bit 1',
    },
    {
      kind: 'kind = 4',
      title: 'PackedI8 snapshot',
      tag: 'optional · optional zstd',
      accent: false,
      detail: 'Pre-transposed int8 matrices + precomputed sum_b column sums for direct SIMD MatMulInteger dispatch.',
      note: 'Flag bit 2 (omitted with --no-snapshot)',
    },
  ];

  const sizeBars = [
    { label: 'Unstripped raw', mb: 34.4, pct: 100, note: '34.4 MB · open 60.3 ms native / 164.6 ms Wasm', highlight: false },
    { label: 'Stripped raw', mb: 23.8, pct: 69.2, note: '23.8 MB (−30.9%) · open 50.8 ms / 120.8 ms', highlight: false },
    { label: 'Stripped + zstd', mb: 20.2, pct: 58.7, note: '20.2 MB (−34.5% vs unstripped zstd) · fits CF 25 MiB cap', highlight: true },
  ];

  // 25 MiB (~26.2 MB) relative to 34.4 MB max bar
  const cfLimitPct = (26.2144 / 34.4) * 100;

  return (
    <div className="not-prose my-6 space-y-6">
      {/* 1. 16-byte Header */}
      <div className="border border-fd-border bg-fd-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fd-border px-4 py-2.5 font-mono text-xs">
          <span className="font-semibold text-fd-foreground">1 · File Header (16 bytes, little-endian)</span>
          <span className="text-fd-muted-foreground">packages/onnx/bundle.blood</span>
        </div>
        <div className="p-4 space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 font-mono">
            {headerFields.map((f) => (
              <div
                key={f.name}
                className={`${f.span} border border-fd-border bg-fd-background p-3 flex flex-col gap-1`}
              >
                <span className="text-[10px] text-fd-muted-foreground tabular-nums">[{f.range}]</span>
                <span className="text-xs font-semibold text-fd-foreground">{f.name}</span>
                <span className="text-xs text-fd-foreground">{f.value}</span>
                <span className="text-[10px] text-fd-muted-foreground">{f.bytes}</span>
              </div>
            ))}
          </div>
          <div className="flex flex-wrap items-center gap-2 pt-1 font-mono text-[11px]">
            <span className="text-fd-muted-foreground mr-1">flags bits:</span>
            {flags.map((fl) => (
              <span
                key={fl.bit}
                className="inline-flex items-center gap-1.5 border border-fd-border bg-fd-background px-2 py-1 text-fd-foreground"
              >
                <span className="text-fd-muted-foreground">{fl.bit} ({fl.hex})</span>
                <span>{fl.label}</span>
              </span>
            ))}
          </div>
        </div>
      </div>

      {/* 2. TLV Section Stream */}
      <div className="border border-fd-border bg-fd-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-fd-border px-4 py-2.5 font-mono text-xs">
          <span className="font-semibold text-fd-foreground">2 · Section Stream (TLV framing)</span>
          <span className="text-fd-muted-foreground">each: kind (u32) + len (u64) + payload ([u8; len])</span>
        </div>
        <div className="p-4 grid gap-3 md:grid-cols-2">
          {sections.map((s) => (
            <div
              key={s.kind}
              className={`border p-3.5 flex flex-col justify-between gap-3 ${
                s.accent ? 'border-fd-primary bg-fd-background' : 'border-fd-border bg-fd-background'
              }`}
            >
              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                  <span
                    className={
                      s.accent
                        ? 'bg-fd-primary text-fd-primary-foreground px-1.5 py-0.5 font-semibold'
                        : 'border border-fd-border px-1.5 py-0.5 text-fd-foreground'
                    }
                  >
                    {s.kind}
                  </span>
                  <span className="text-fd-muted-foreground">{s.tag}</span>
                </div>
                <div className="text-sm font-semibold text-fd-foreground">{s.title}</div>
                <p className="text-xs text-fd-muted-foreground leading-relaxed">{s.detail}</p>
              </div>
              <div className="border-t border-fd-border pt-2 font-mono text-[10px] text-fd-muted-foreground">
                {s.note}
              </div>
            </div>
          ))}
        </div>

        {/* Snapshot entry breakdown */}
        <div className="border-t border-fd-border px-4 py-3.5 bg-fd-muted/20 space-y-2">
          <div className="font-mono text-[11px] text-fd-muted-foreground">
            Inside <strong className="text-fd-foreground">kind = 4 (PackedI8 snapshot)</strong> — <code>count: u32</code> followed by per-weight entries:
          </div>
          <div className="flex flex-wrap gap-1.5 font-mono text-[11px]">
            {[
              ['name_len', 'u32'],
              ['name', 'utf8'],
              ['k', 'u64'],
              ['n', 'u64'],
              ['data', 'i8[k × n] transposed'],
              ['sum_b', 'i32[n] col sums'],
            ].map(([field, type]) => (
              <div key={field} className="border border-fd-border bg-fd-background px-2.5 py-1.5 flex items-center gap-1.5">
                <span className="font-semibold text-fd-foreground">{field}</span>
                <span className="text-fd-muted-foreground text-[10px]">{type}</span>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* 3. Weight Deduplication & Size Bars */}
      <div className="grid gap-4 lg:grid-cols-12">
        <div className="lg:col-span-5 border border-fd-border bg-fd-card p-4 space-y-3">
          <div className="font-mono text-xs font-semibold text-fd-foreground">
            3 · Duplicate raw-weight stripping
          </div>
          <div className="space-y-2 font-mono text-xs">
            <div className="border border-fd-border bg-fd-background px-3 py-2">
              <div className="text-fd-foreground">Raw [K, N] i8 initializer</div>
              <div className="text-[10px] text-fd-muted-foreground">used only as MatMulInteger RHS</div>
            </div>
            <div className="text-center text-fd-muted-foreground text-xs leading-none">↓ pack once at bundle time</div>
            <div className="border border-fd-border bg-fd-background px-3 py-2">
              <div className="text-fd-foreground">Stored in kind = 4 (PackedI8)</div>
              <div className="text-[10px] text-fd-muted-foreground">transposed + sum_b precomputed</div>
            </div>
            <div className="text-center text-fd-muted-foreground text-xs leading-none">↓ clear duplicate payload</div>
            <div className="border border-fd-primary bg-fd-primary text-fd-primary-foreground px-3 py-2">
              <div className="font-semibold">kind = 2 payload emptied</div>
              <div className="text-[10px] opacity-85">tagged bonnx_snapshot = &quot;1&quot;</div>
            </div>
          </div>
        </div>

        <div className="lg:col-span-7 border border-fd-border bg-fd-card p-4 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-xs">
            <span className="font-semibold text-fd-foreground">all-MiniLM-L6-v2 bundle size (quantized)</span>
            <span className="text-fd-muted-foreground">dashed line = CF Static Assets 25 MiB cap</span>
          </div>
          <div className="relative space-y-4 pt-1">
            <div
              className="hidden sm:block pointer-events-none absolute top-0 bottom-0 border-r border-dashed border-fd-muted-foreground/60 z-10"
              style={{ left: `${cfLimitPct.toFixed(1)}%` }}
              aria-hidden="true"
            >
              <span className="absolute -top-4 right-1 font-mono text-[9px] text-fd-muted-foreground whitespace-nowrap">
                25 MiB
              </span>
            </div>
            {sizeBars.map((bar) => (
              <div key={bar.label} className="space-y-1.5">
                <div className="flex items-baseline justify-between gap-2 text-xs">
                  <span className="font-medium text-fd-foreground">{bar.label}</span>
                  <span className="font-mono text-[11px] text-fd-muted-foreground tabular-nums">{bar.note}</span>
                </div>
                <div className="h-5 w-full bg-fd-muted/50 border border-fd-border overflow-hidden">
                  <div
                    className={`h-full flex items-center justify-end pr-2 font-mono text-[10px] tabular-nums ${
                      bar.highlight
                        ? 'bg-[#ea580c] dark:bg-[#fb923c] text-white dark:text-[#0a0a0a] font-semibold'
                        : 'bg-fd-foreground/20 text-fd-foreground'
                    }`}
                    style={{ width: `${bar.pct}%` }}
                  >
                    {bar.mb.toFixed(1)} MB
                  </div>
                </div>
              </div>
            ))}
          </div>
          <p className="font-mono text-[10px] text-fd-muted-foreground pt-1">
            Measured on all-MiniLM-L6-v2 quantized. Native open time drops 60.3 ms → 50.8 ms; Wasm drops 164.6 ms → 120.8 ms.
          </p>
        </div>
      </div>
    </div>
  );
}
