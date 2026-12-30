import { defineConfig } from 'cf/config';

export default defineConfig({
  worker: {
    name: 'bonnx-docs',
    compatibilityDate: '2026-12-01',
    domains: ['bonnx.ponraaj.com'],
  },
});
