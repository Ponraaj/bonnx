import fs from 'node:fs/promises';
import path from 'node:path';
import React from 'react';
import { ImageResponse } from 'takumi-js/response';
import { generate } from 'fumadocs-ui/og/takumi';

const outDir = path.resolve(import.meta.dirname, '..', 'public');
const h = React.createElement;

function brandMark(size, radius = Math.round(size * 0.1875)) {
  const pad = Math.round(size * 0.1875);
  const gap = Math.max(1, Math.round(size * 0.09375));
  const cell = (size - pad * 2 - gap) / 2;
  const r = Math.max(0, Math.round(cell * 0.14));
  return h(
    'svg',
    { width: size, height: size, viewBox: `0 0 ${size} ${size}`, xmlns: 'http://www.w3.org/2000/svg' },
    h('rect', { width: size, height: size, rx: radius, fill: '#0a0a0a' }),
    h('rect', { x: pad, y: pad, width: cell, height: cell, rx: r, fill: '#fafafa' }),
    h('rect', { x: pad + cell + gap, y: pad, width: cell, height: cell, rx: r, fill: '#fb923c' }),
    h('rect', { x: pad, y: pad + cell + gap, width: cell, height: cell, rx: r, fill: '#fafafa', opacity: '0.45' }),
    h('rect', { x: pad + cell + gap, y: pad + cell + gap, width: cell, height: cell, rx: r, fill: '#fafafa' }),
  );
}

async function writePng(filename, element, width, height) {
  const resp = new ImageResponse(element, { width, height, format: 'png' });
  const buf = Buffer.from(await resp.arrayBuffer());
  await fs.writeFile(path.join(outDir, filename), buf);
  console.log(`wrote ${filename} (${buf.byteLength} B)`);
  return buf;
}

function buildIco(pngEntries) {
  const header = Buffer.alloc(6);
  header.writeUInt16LE(0, 0);
  header.writeUInt16LE(1, 2);
  header.writeUInt16LE(pngEntries.length, 4);

  const dirs = [];
  let offset = 6 + 16 * pngEntries.length;
  for (const { size, data } of pngEntries) {
    const entry = Buffer.alloc(16);
    entry.writeUInt8(size >= 256 ? 0 : size, 0);
    entry.writeUInt8(size >= 256 ? 0 : size, 1);
    entry.writeUInt8(0, 2);
    entry.writeUInt8(0, 3);
    entry.writeUInt16LE(1, 4);
    entry.writeUInt16LE(32, 6);
    entry.writeUInt32LE(data.byteLength, 8);
    entry.writeUInt32LE(offset, 12);
    dirs.push(entry);
    offset += data.byteLength;
  }
  return Buffer.concat([header, ...dirs, ...pngEntries.map((e) => e.data)]);
}

await fs.mkdir(outDir, { recursive: true });

const png16 = await writePng('favicon-16x16.png', brandMark(16, 3), 16, 16);
const png32 = await writePng('favicon-32x32.png', brandMark(32, 6), 32, 32);
const ico = buildIco([
  { size: 16, data: png16 },
  { size: 32, data: png32 },
]);
await fs.writeFile(path.join(outDir, 'favicon.ico'), ico);
console.log(`wrote favicon.ico (${ico.byteLength} B)`);

await writePng('apple-touch-icon.png', brandMark(180, 0), 180, 180);
await writePng('icon-192.png', brandMark(192, 32), 192, 192);
await writePng('icon-512.png', brandMark(512, 88), 512, 512);

// Home OG image using Fumadocs' own generate() helper from fumadocs-ui/og/takumi
await writePng(
  'og.png',
  generate({
    title: 'bonnx',
    description: 'Pure-Blood embedded ONNX runtime. 579 KB gz Wasm, 0 imports.',
    site: 'bonnx.ponraaj.com',
    primaryColor: 'rgba(234, 88, 12, 0.45)',
    primaryTextColor: '#fb923c',
    icon: brandMark(64, 12),
  }),
  1200,
  630,
);

// Playground OG image using Fumadocs' own generate() helper
await writePng(
  'og-playground.png',
  generate({
    title: 'bonnx Playground',
    description: 'Run live semantic search and embeddings on Cloudflare Workers Free tier.',
    site: 'bonnx.ponraaj.com',
    primaryColor: 'rgba(234, 88, 12, 0.45)',
    primaryTextColor: '#fb923c',
    icon: brandMark(64, 12),
  }),
  1200,
  630,
);
