#!/usr/bin/env node
/**
 * Generate live, major-versioned Fumadocs 17 API reference docs directly from
 * codebase sources into `content/docs/api/v<major>/`:
 *
 *   - TypeScript SDK: sdk/ts/*.ts -> typescript/{index,wasm,main,hub,worker,pipelines,pack}.mdx
 *     (live fumadocs-typescript <auto-type-table> for classes & interfaces, plus
 *     TypeScript 7 checker for functions & untruncated type aliases)
 *   - Python SDK:     sdk/python/src/bonnx/__init__.py -> python/
 *     (official fumadocs-python@2.0.0 via Griffe `fumapy-generate` + convert()/write())
 *   - C ABI & Wasm:   bonnx.h + packages/lib/lib.blood docstrings + bonnx*.wasm -> c-abi/
 *     ({index,metadata,embeddings,rerankers,sessions,wasm-exports}.mdx)
 *
 * Versioning policy:
 *   - API reference folders are keyed by MAJOR version only (e.g. `0.1.0` -> `v0`,
 *     `0.2.0` -> updates `v0`, `1.0.0` -> creates `v1` while preserving `v0`).
 *   - Each `v<major>/meta.json` sets `"root": "version"`, so Fumadocs UI renders
 *     a native version dropdown switcher across all major releases.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';
import { convert, write as writePythonDocs } from 'fumadocs-python';
import { createProject } from 'fumadocs-typescript';

const docsRoot = resolve(dirname(fileURLToPath(import.meta.url)), '..');
const repoRoot = resolve(docsRoot, '../..');

function readJson(p) {
  return JSON.parse(readFileSync(p, 'utf8'));
}

function readTomlVersion(p) {
  const txt = readFileSync(p, 'utf8');
  const m = txt.match(/^version\s*=\s*"([^"]+)"/m);
  return m ? m[1] : '0.0.0';
}

function toMajorFolder(ver) {
  const clean = String(ver).trim().replace(/^v/, '');
  const major = clean.split('.')[0];
  if (!/^\d+$/.test(major)) {
    throw new Error(`Invalid version "${ver}" — expected semver or major version (e.g. 0.1.0 or v1)`);
  }
  return `v${major}`;
}

const tsPkg = readJson(join(repoRoot, 'sdk/ts/package.json'));
const cliPkg = readJson(join(repoRoot, 'apps/cli/package.json'));
const pyVersion = readTomlVersion(join(repoRoot, 'sdk/python/pyproject.toml'));

const args = process.argv.slice(2);
const snapshotIdx = args.indexOf('--snapshot');
const rawVersion = snapshotIdx >= 0 ? args[snapshotIdx + 1] : cliPkg.version;
if (!rawVersion) {
  throw new Error('Missing value for --snapshot <major-version>');
}
const majorFolder = toMajorFolder(rawVersion);

const apiRoot = join(docsRoot, 'content/docs/api');
const outDir = join(apiRoot, majorFolder);
mkdirSync(outDir, { recursive: true });

function cleanText(s) {
  return String(s ?? '')
    .replace(/\s+/g, ' ')
    .trim();
}

function slugId(prefix, name) {
  return `${prefix}-${String(name)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '-')
    .replace(/^-|-$/g, '')}`;
}

function stripLeadingComment(code) {
  return code
    .replace(/^\s*\/\*[\s\S]*?\*\/\s*/, '')
    .replace(/^\s*\/\/.*\n/gm, '')
    .trim();
}

function jsxStr(s) {
  return `{${JSON.stringify(String(s ?? ''))}}`;
}

function escapeMdxText(s) {
  return String(s ?? '').replace(/\{/g, '\\{').replace(/\}/g, '\\}').replace(/</g, '\\<').replace(/>/g, '\\>');
}

function splitSignature(sig) {
  const clean = sig.replace(/Uint8Array<ArrayBufferLike>/g, 'Uint8Array');
  let depth = 0;
  let angle = 0;
  let closeIdx = -1;
  for (let i = 0; i < clean.length; i++) {
    const ch = clean[i];
    if (ch === '<') angle++;
    else if (ch === '>') angle = Math.max(0, angle - 1);
    else if (angle === 0) {
      if (ch === '(') depth++;
      else if (ch === ')') {
        depth--;
        if (depth === 0) {
          closeIdx = i;
          break;
        }
      }
    }
  }
  if (closeIdx < 0) return { signature: clean, paramsInner: '', returns: '' };
  const openIdx = clean.indexOf('(');
  const paramsInner = openIdx >= 0 ? clean.slice(openIdx + 1, closeIdx).trim() : '';
  const after = clean.slice(closeIdx + 1).trim();
  const returns = after.startsWith(':') ? after.slice(1).trim() : '';
  return { signature: clean, paramsInner, returns };
}

function splitTopLevelCommas(inner) {
  if (!inner) return [];
  const parts = [];
  let cur = '';
  let pd = 0;
  let pa = 0;
  let pb = 0;
  for (const c of inner) {
    if (c === '<') pa++;
    else if (c === '>') pa = Math.max(0, pa - 1);
    else if (c === '{') pb++;
    else if (c === '}') pb = Math.max(0, pb - 1);
    else if (c === '(') pd++;
    else if (c === ')') pd = Math.max(0, pd - 1);
    if (c === ',' && pa === 0 && pb === 0 && pd === 0) {
      parts.push(cur.trim());
      cur = '';
    } else {
      cur += c;
    }
  }
  if (cur.trim()) parts.push(cur.trim());
  return parts;
}

function splitParamTypes(paramsInner) {
  const map = {};
  for (const p of splitTopLevelCommas(paramsInner)) {
    const m = p.match(/^(\.\.\.)?([a-zA-Z_$][\w$]*)\??\s*:\s*([\s\S]+)$/);
    if (m) map[m[2]] = m[3].trim();
  }
  return map;
}

function formatTsFunctionCode(name, signature) {
  const { paramsInner, returns } = splitSignature(signature);
  const parts = splitTopLevelCommas(paramsInner);
  const headerPrefix = signature.startsWith('<') ? signature.slice(0, signature.indexOf('(')) : '';
  const single = `export function ${name}${headerPrefix}(${parts.join(', ')})${returns ? `: ${returns}` : ''};`;
  if (single.length <= 82 || parts.length <= 1) return single;
  return [
    `export function ${name}${headerPrefix}(`,
    ...parts.map((p) => `  ${p},`),
    `)${returns ? `: ${returns}` : ''};`,
  ].join('\n');
}

function formatCPrototype(ret, name, rawParams) {
  if (!rawParams || rawParams === 'void') return `${ret} ${name}(void);`;
  const parts = rawParams.split(',').map(cleanText);
  const single = `${ret} ${name}(${parts.join(', ')});`;
  if (single.length <= 80 || parts.length <= 1) return single;
  return [`${ret} ${name}(`, ...parts.map((p, i) => `  ${p}${i < parts.length - 1 ? ',' : ''}`), ');'].join('\n');
}

function compareMajorDesc(a, b) {
  const na = Number.parseInt(a.replace(/^v/, ''), 10) || 0;
  const nb = Number.parseInt(b.replace(/^v/, ''), 10) || 0;
  return nb - na;
}

function inspectWasm(filePath) {
  if (!existsSync(filePath)) return null;
  const buf = readFileSync(filePath);
  const mod = new WebAssembly.Module(buf);
  return {
    rawBytes: buf.byteLength,
    gzipBytes: gzipSync(buf, { level: 9 }).byteLength,
    imports: WebAssembly.Module.imports(mod),
    exports: WebAssembly.Module.exports(mod),
  };
}

const fullWasm = inspectWasm(join(repoRoot, 'bonnx.wasm'));
const embedWasm = inspectWasm(join(repoRoot, 'bonnx_embed.wasm'));

// ---------------------------------------------------------------------------
// 1. TypeScript SDK — multi-page `typescript/` (official fumadocs-typescript)
// ---------------------------------------------------------------------------
const tsOutDir = join(outDir, 'typescript');
rmSync(tsOutDir, { recursive: true, force: true });
mkdirSync(tsOutDir, { recursive: true });

const tsModules = [
  {
    file: 'sdk/ts/wasm.ts',
    slug: 'wasm',
    title: 'Wasm (@ponraaj/bonnx-sdk/wasm)',
    pkg: '@ponraaj/bonnx-sdk/wasm',
    desc: 'Web-Standard Wasm runtime, Tensor, Session, Embedder, Reranker, and binary wire codecs.',
  },
  {
    file: 'sdk/ts/bonnx.ts',
    slug: 'main',
    title: 'Core (@ponraaj/bonnx-sdk)',
    pkg: '@ponraaj/bonnx-sdk',
    desc: 'Unified SDK that selects native bun:ffi on Bun or WebAssembly elsewhere.',
  },
  {
    file: 'sdk/ts/hub.ts',
    slug: 'hub',
    title: 'Hub (@ponraaj/bonnx-sdk/hub)',
    pkg: '@ponraaj/bonnx-sdk/hub',
    desc: 'Hugging Face Hub loader and Cache API, R2, browser, and memory cache adapters.',
  },
  {
    file: 'sdk/ts/worker.ts',
    slug: 'worker',
    title: 'Worker (@ponraaj/bonnx-sdk/worker)',
    pkg: '@ponraaj/bonnx-sdk/worker',
    desc: 'Typed off-main-thread Web Worker RPC client and worker host.',
  },
  {
    file: 'sdk/ts/pipelines.ts',
    slug: 'pipelines',
    title: 'Pipelines (@ponraaj/bonnx-sdk/pipelines)',
    pkg: '@ponraaj/bonnx-sdk/pipelines',
    desc: 'Zero-dependency generation, WAV/log-Mel audio, and classification helpers.',
  },
  {
    file: 'sdk/ts/pack.ts',
    slug: 'pack',
    title: 'Pack (@ponraaj/bonnx-sdk/pack)',
    pkg: '@ponraaj/bonnx-sdk/pack',
    desc: 'Build-time bonnx-pack Wasm optimizer powered by in-process wasmshake@0.10.4.',
  },
];

const KIND_FUNCTION = 263;
const KIND_CLASS = 264;
const KIND_INTERFACE = 265;
const KIND_TYPE_ALIAS = 266;

const project = await createProject({
  tsconfigPath: resolve(repoRoot, 'sdk/ts/tsconfig.json'),
});

const tsSummaryRows = [];
try {
  for (const mod of tsModules) {
    const abs = join(repoRoot, mod.file);
    const src = readFileSync(abs, 'utf8');
    const relPath = relative(tsOutDir, abs);
    const loaded = project.getSourceFile(abs);
    if (!loaded) throw new Error(`Failed to load ${abs} into TypeScript project`);
    const { checker } = loaded.project;
    const modSym = checker.getSymbolAtLocation(loaded.sourceFile);
    if (!modSym) continue;

    const classes = [];
    const interfaces = [];
    const fns = [];
    const aliases = [];
    const seen = new Set();

    for (const sym of checker.getExportsOfModule(modSym)) {
      const name = sym.name;
      if (name === 'default' || seen.has(name)) continue;
      const decl = sym.declarations?.[0]?.resolve(loaded.project);
      if (!decl) continue;
      const declFile = decl.getSourceFile?.()?.fileName;
      if (declFile && resolve(declFile) !== resolve(abs)) continue;

      seen.add(name);
      const doc = cleanText(checker.getDocumentationCommentOfSymbol(sym));

      if (decl.kind === KIND_CLASS) {
        classes.push({ name, doc });
      } else if (decl.kind === KIND_INTERFACE) {
        interfaces.push({ name, doc });
      } else if (decl.kind === KIND_FUNCTION) {
        const type = checker.getTypeAtLocation(decl);
        const sigs = checker.getSignaturesOfType(type, 0);
        const sigStr = sigs.length > 0 ? checker.signatureToString(sigs[0]) : '() => unknown';
        const { signature, paramsInner, returns } = splitSignature(sigStr);
        const paramTypes = splitParamTypes(paramsInner);
        const params =
          sigs.length > 0
            ? sigs[0].getParameters().map((p) => ({
                name: p.name,
                type: paramTypes[p.name] ?? '',
                doc: cleanText(checker.getDocumentationCommentOfSymbol(p)),
              }))
            : [];
        fns.push({ name, doc, signature, returns, params });
      } else if (decl.kind === KIND_TYPE_ALIAS) {
        const rawDecl = stripLeadingComment(src.slice(decl.pos, decl.end));
        const cleaned = rawDecl.endsWith(';') ? rawDecl : `${rawDecl};`;
        aliases.push({ name, doc, code: cleaned });
      }
    }

    tsSummaryRows.push({
      ...mod,
      classCount: classes.length,
      interfaceCount: interfaces.length,
      fnCount: fns.length,
      aliasCount: aliases.length,
    });

    const parts = [
      '---',
      `title: ${JSON.stringify(mod.title)}`,
      `description: ${JSON.stringify(mod.desc)}`,
      '---',
      '',
      `<Callout type="info">`,
      `\`${mod.pkg}\` · \`@ponraaj/bonnx-sdk\` **v${tsPkg.version}**`,
      `</Callout>`,
    ];

    if (classes.length > 0) {
      parts.push('', '## Classes');
      for (const cls of classes) {
        parts.push('', `### \`${cls.name}\` [#${slugId('cls', cls.name)}]`);
        if (cls.doc) parts.push('', escapeMdxText(cls.doc));
        parts.push('', `<auto-type-table path=${JSON.stringify(relPath)} name=${JSON.stringify(cls.name)} />`);
      }
    }

    if (interfaces.length > 0) {
      parts.push('', '## Interfaces');
      for (const iface of interfaces) {
        parts.push('', `### \`${iface.name}\` [#${slugId('iface', iface.name)}]`);
        if (iface.doc) parts.push('', escapeMdxText(iface.doc));
        parts.push('', `<auto-type-table path=${JSON.stringify(relPath)} name=${JSON.stringify(iface.name)} />`);
      }
    }

    if (fns.length > 0) {
      parts.push('', '## Functions');
      for (const fn of fns) {
        parts.push('', `### \`${fn.name}\` [#${slugId('fn', fn.name)}]`);
        parts.push('', `<ApiFunction name=${JSON.stringify(fn.name)} badge="func">`);
        parts.push('', '```ts');
        parts.push(formatTsFunctionCode(fn.name, fn.signature));
        parts.push('```');
        if (fn.doc) parts.push('', escapeMdxText(fn.doc));
        if (fn.params.length > 0) {
          parts.push('', '<div>');
          for (const p of fn.params) {
            if (p.doc) {
              parts.push(`<ApiParam name=${JSON.stringify(p.name)} type=${jsxStr(p.type)}>${escapeMdxText(p.doc)}</ApiParam>`);
            } else {
              parts.push(`<ApiParam name=${JSON.stringify(p.name)} type=${jsxStr(p.type)} />`);
            }
          }
          parts.push('</div>');
        }
        if (fn.returns) {
          parts.push('', `<ApiReturn type=${jsxStr(fn.returns)} />`);
        }
        parts.push('</ApiFunction>');
      }
    }

    if (aliases.length > 0) {
      parts.push('', '## Type aliases');
      for (const a of aliases) {
        parts.push('', `### \`${a.name}\` [#${slugId('type', a.name)}]`);
        if (a.doc) parts.push('', escapeMdxText(a.doc));
        parts.push('', '```ts', a.code, '```');
      }
    }

    writeFileSync(join(tsOutDir, `${mod.slug}.mdx`), `${parts.join('\n')}\n`);
  }
} finally {
  project.close();
}

writeFileSync(
  join(tsOutDir, 'index.mdx'),
  `---
title: TypeScript API Reference
description: API reference for @ponraaj/bonnx-sdk v${tsPkg.version}.
---

\`@ponraaj/bonnx-sdk\` **v${tsPkg.version}** (${majorFolder}).

## Entry points

| Entry point | Classes | Interfaces | Functions | Types |
| --- | --- | --- | --- | --- |
${tsSummaryRows
  .map(
    (r) =>
      `| [\`${r.pkg}\`](/docs/api/${majorFolder}/typescript/${r.slug}) | ${r.classCount} | ${r.interfaceCount} | ${r.fnCount} | ${r.aliasCount} |`,
  )
  .join('\n')}

<Cards>
${tsSummaryRows
  .map(
    (r) =>
      `  <Card title=${JSON.stringify(r.pkg)} href="/docs/api/${majorFolder}/typescript/${r.slug}" description=${JSON.stringify(r.desc)} />`,
  )
  .join('\n')}
</Cards>
`,
);

writeFileSync(
  join(tsOutDir, 'meta.json'),
  `${JSON.stringify(
    {
      title: `TypeScript (${majorFolder})`,
      defaultOpen: true,
      pagesIndex: 'index',
      pages: tsModules.map((m) => m.slug),
    },
    null,
    2,
  )}\n`,
);

// ---------------------------------------------------------------------------
// 2. Python SDK — multi-page `python/` (official fumadocs-python@2.0.0 + Griffe)
// ---------------------------------------------------------------------------
const pyCacheDir = join(docsRoot, '.cache/fumadocs-python');
const pyOutDir = join(outDir, 'python');
mkdirSync(pyCacheDir, { recursive: true });
rmSync(pyOutDir, { recursive: true, force: true });
mkdirSync(pyOutDir, { recursive: true });

execFileSync(
  'uv',
  [
    'run',
    '--with',
    join(docsRoot, 'node_modules/fumadocs-python'),
    '--with-editable',
    join(repoRoot, 'sdk/python'),
    'fumapy-generate',
    'bonnx',
    '--dir',
    pyCacheDir,
    '--docstring-style',
    'google',
  ],
  { cwd: docsRoot, stdio: 'inherit' },
);

const pyMod = readJson(join(pyCacheDir, 'bonnx.json'));
for (const key of Object.keys(pyMod.classes ?? {})) {
  if (key.startsWith('_')) delete pyMod.classes[key];
}

const pyFiles = convert(pyMod, {
  baseUrl: `/docs/api/${majorFolder}/python`,
  groupBy: 'none',
});

const pyIndex = pyFiles.find((f) => f.path === 'index.mdx');
if (pyIndex) {
  pyIndex.title = 'Python API Reference';
  pyIndex.content = `<Callout type="info">\n\`bonnx\` **v${pyVersion}** (${majorFolder}).\n</Callout>\n\n${pyIndex.content}`;
}

await writePythonDocs(pyFiles, pyOutDir);

const pyClassPages = pyFiles
  .filter((f) => f.path !== 'index.mdx')
  .map((f) => f.path.replace(/\.mdx$/, ''))
  .sort();

writeFileSync(
  join(pyOutDir, 'meta.json'),
  `${JSON.stringify(
    {
      title: `Python (${majorFolder})`,
      defaultOpen: true,
      pagesIndex: 'index',
      pages: pyClassPages,
    },
    null,
    2,
  )}\n`,
);

// ---------------------------------------------------------------------------
// 3. C ABI & Wasm — multi-page `c-abi/` (bonnx.h + lib.blood docs + *.wasm)
// ---------------------------------------------------------------------------
const cOutDir = join(outDir, 'c-abi');
rmSync(cOutDir, { recursive: true, force: true });
mkdirSync(cOutDir, { recursive: true });

// Extract real `///` doc comments from packages/lib/lib.blood for every @export("bonnx_*")
const bloodDocs = new Map();
const libBloodPath = join(repoRoot, 'packages/lib/lib.blood');
if (existsSync(libBloodPath)) {
  const bLines = readFileSync(libBloodPath, 'utf8').split(/\r?\n/);
  for (let i = 0; i < bLines.length; i++) {
    const m = bLines[i].match(/@export\("([^"]+)"\)/);
    if (!m) continue;
    const docs = [];
    let j = i - 1;
    while (j >= 0 && bLines[j].trim().startsWith('///')) {
      docs.unshift(bLines[j].trim().slice(3).trim());
      j--;
    }
    if (docs.length > 0) bloodDocs.set(m[1], cleanText(docs.join(' ')));
  }
}

const headerSrc = readFileSync(join(repoRoot, 'bonnx.h'), 'utf8');
const cDecls = [];
for (const m of headerSrc.matchAll(/^extern\s+(.+?)\s+(bonnx_\w+)\(([^)]*)\);$/gm)) {
  const ret = cleanText(m[1]);
  const name = m[2];
  const rawParams = cleanText(m[3]);
  const params =
    rawParams === 'void' || rawParams === ''
      ? []
      : rawParams.split(',').map((p) => {
          const s = cleanText(p);
          const pm = s.match(/^(.*?)(\w+)$/);
          return pm ? { name: pm[2], type: cleanText(pm[1]) } : { name: s, type: '' };
        });
  cDecls.push({
    name,
    ret,
    rawParams,
    params,
    doc: bloodDocs.get(name) ?? '',
  });
}

const cGroupDefs = [
  {
    slug: 'sessions',
    title: 'Generic ONNX Sessions',
    desc: 'Open and run any supported ONNX model with metadata, ValueInfo, tensor_pack, and container value_pack ABIs.',
    match: (n) => n.startsWith('bonnx_session_'),
  },
  {
    slug: 'metadata',
    title: 'Metadata, Tokenizers & Search',
    desc: 'Version queries, ONNX inspect/check, bundle metadata, tokenize/decode, and SIMD cosine top-K.',
    match: (n) =>
      !n.startsWith('bonnx_session_') &&
      !n.startsWith('bonnx_embedder_') &&
      n !== 'bonnx_embed_f32' &&
      !n.startsWith('bonnx_rerank'),
  },
  {
    slug: 'embeddings',
    title: 'Embedding Adapters',
    desc: 'Optional WordPiece/BPE/Unigram embedding helpers and one-shot embedding calls.',
    match: (n) => n.startsWith('bonnx_embedder_') || n === 'bonnx_embed_f32',
  },
  {
    slug: 'rerankers',
    title: 'Reranker Adapters',
    desc: 'Optional cross-encoder query/document scoring helpers and one-shot reranking calls.',
    match: (n) => n.startsWith('bonnx_rerank'),
  },
];

const cSummaryRows = [];
for (const group of cGroupDefs) {
  const items = cDecls.filter((d) => group.match(d.name));
  cSummaryRows.push({ ...group, count: items.length });

  const parts = [
    '---',
    `title: ${JSON.stringify(group.title)}`,
    `description: ${JSON.stringify(group.desc)}`,
    '---',
    '',
    `<Callout type="info">`,
    `**${items.length}** exported C functions (\`bonnx.h\`, **v${cliPkg.version}**).`,
    `</Callout>`,
  ];

  for (const d of items) {
    parts.push('', `## \`${d.name}\` [#${slugId('c', d.name)}]`);
    parts.push('', `<ApiFunction name=${JSON.stringify(d.name)} badge="export" label="extern C">`);
    parts.push('', '```c');
    parts.push(formatCPrototype(d.ret, d.name, d.rawParams));
    parts.push('```');
    if (d.doc) parts.push('', escapeMdxText(d.doc));
    if (d.params.length > 0) {
      parts.push('', '<div>');
      for (const p of d.params) {
        parts.push(`<ApiParam name=${JSON.stringify(p.name)} type=${JSON.stringify(p.type)} />`);
      }
      parts.push('</div>');
    }
    parts.push('', `<ApiReturn type=${JSON.stringify(d.ret)} />`);
    parts.push('</ApiFunction>');
  }

  writeFileSync(join(cOutDir, `${group.slug}.mdx`), `${parts.join('\n')}\n`);
}

// Live Wasm export comparison matrix (bonnx.wasm vs bonnx_embed.wasm)
const fullExports = new Map((fullWasm?.exports ?? []).map((e) => [e.name, e.kind]));
const embedExports = new Map((embedWasm?.exports ?? []).map((e) => [e.name, e.kind]));
const allExportNames = [...new Set([...fullExports.keys(), ...embedExports.keys()])].sort();

const wasmMatrixRows = allExportNames.map((name) => {
  const kind = fullExports.get(name) ?? embedExports.get(name) ?? 'function';
  const inFull = fullExports.has(name) ? 'Yes' : '—';
  const inEmbed = embedExports.has(name) ? 'Yes' : '—';
  return `| \`${name}\` | \`${kind}\` | ${inFull} | ${inEmbed} |`;
});

writeFileSync(
  join(cOutDir, 'wasm-exports.mdx'),
  `---
title: WebAssembly Exports
description: Export matrix for bonnx.wasm and bonnx_embed.wasm (0 imports).
---

| Module | Raw size | Gzip size | Imports | Exports |
| --- | --- | --- | --- | --- |
| \`bonnx.wasm\` | ${fullWasm ? `${(fullWasm.rawBytes / 1024).toFixed(1)} KiB` : '—'} | ${fullWasm ? `${(fullWasm.gzipBytes / 1024).toFixed(1)} KiB` : '—'} | ${fullWasm ? fullWasm.imports.length : '—'} | ${fullWasm ? fullWasm.exports.length : '—'} |
| \`bonnx_embed.wasm\` | ${embedWasm ? `${(embedWasm.rawBytes / 1024).toFixed(1)} KiB` : '—'} | ${embedWasm ? `${(embedWasm.gzipBytes / 1024).toFixed(1)} KiB` : '—'} | ${embedWasm ? embedWasm.imports.length : '—'} | ${embedWasm ? embedWasm.exports.length : '—'} |

## Export matrix

| Export name | Kind | \`bonnx.wasm\` | \`bonnx_embed.wasm\` |
| --- | --- | --- | --- |
${wasmMatrixRows.join('\n')}
`,
);

writeFileSync(
  join(cOutDir, 'index.mdx'),
  `---
title: C ABI & Wasm Reference
description: All ${cDecls.length} bonnx_* C functions and WebAssembly export tables.
---

\`bonnx.h\` **v${cliPkg.version}** · \`bonnx.wasm\` (${fullWasm?.exports.length ?? 0} exports) · \`bonnx_embed.wasm\` (${embedWasm?.exports.length ?? 0} exports).

## Return codes

| Code | Meaning |
| --- | --- |
| \`-1\` | Malformed UTF-8 or JSON input |
| \`-2\` | Output buffer too small |
| \`-3\` | Malformed ONNX protobuf or \`.bonnx\` bundle |
| \`-4\` | Unsupported operator or dtype |
| \`-5\` | Runtime or tensor error |
| \`-6\` | Tokenizer error |
| \`-7\` | Missing expected output tensor |
| \`-8\` | Invalid, stale, or already-freed handle |

## Sections

<Cards>
${cSummaryRows
  .map(
    (g) =>
      `  <Card title=${JSON.stringify(`${g.title} (${g.count})`)} href="/docs/api/${majorFolder}/c-abi/${g.slug}" description=${JSON.stringify(g.desc)} />`,
  )
  .join('\n')}
  <Card title="WebAssembly Exports" href="/docs/api/${majorFolder}/c-abi/wasm-exports" description="Compare every export of bonnx.wasm and bonnx_embed.wasm (0 imports)." />
</Cards>
`,
);

writeFileSync(
  join(cOutDir, 'meta.json'),
  `${JSON.stringify(
    {
      title: `C ABI (${majorFolder})`,
      defaultOpen: true,
      pagesIndex: 'index',
      pages: [...cGroupDefs.map((g) => g.slug), 'wasm-exports'],
    },
    null,
    2,
  )}\n`,
);

// Remove legacy single-file pages if present
rmSync(join(outDir, 'typescript-api.mdx'), { force: true });
rmSync(join(outDir, 'python-api.mdx'), { force: true });
rmSync(join(outDir, 'c-abi-api.mdx'), { force: true });

// ---------------------------------------------------------------------------
// 4. Major-version root metadata (`root: "version"`) + api/meta.json
// ---------------------------------------------------------------------------
writeFileSync(
  join(outDir, 'meta.json'),
  `${JSON.stringify(
    {
      title: majorFolder,
      description: `bonnx ${majorFolder}.x API reference`,
      root: 'version',
      pagesIndex: 'index',
      pages: ['typescript', 'python', 'c-abi'],
    },
    null,
    2,
  )}\n`,
);

writeFileSync(
  join(outDir, 'index.mdx'),
  `---
title: API Reference (${majorFolder})
description: TypeScript, Python, and C ABI reference for bonnx ${majorFolder}.x.
---

| Surface | Version |
| --- | --- |
| TypeScript & Wasm | \`@ponraaj/bonnx-sdk\` **v${tsPkg.version}** |
| Python | \`bonnx\` **v${pyVersion}** |
| C ABI & Wasm | **v${cliPkg.version}** (${cDecls.length} C functions) |

<Cards>
  <Card title="TypeScript API" href="/docs/api/${majorFolder}/typescript" description="Classes, interfaces, functions, and types for all 6 entry points." />
  <Card title="Python API" href="/docs/api/${majorFolder}/python" description="Classes, functions, types, and error codes for Python bonnx." />
  <Card title="C ABI & Wasm" href="/docs/api/${majorFolder}/c-abi" description="All ${cDecls.length} C exports, return codes, and WebAssembly export matrix." />
</Cards>
`,
);

// List ONLY major version directories (`v0`, `v1`, `v2`, ...), newest first
const allMajorVersions = readdirSync(apiRoot, { withFileTypes: true })
  .filter((d) => d.isDirectory() && /^v\d+$/.test(d.name))
  .map((d) => d.name)
  .sort(compareMajorDesc);

writeFileSync(
  join(apiRoot, 'meta.json'),
  `${JSON.stringify(
    {
      title: 'API Reference',
      description: 'Major-versioned API reference (v0, v1, ...)',
      root: true,
      pages: allMajorVersions,
    },
    null,
    2,
  )}\n`,
);

console.log(
  `Generated API refs -> ${outDir} (major versions: [${allMajorVersions.join(', ')}]; ts ${tsModules.length + 1} pages, py ${pyFiles.length} pages, c ${cDecls.length} funcs [${cGroupDefs.length + 2} pages])`,
);
