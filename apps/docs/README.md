# bonnx docs & playground

Documentation site and playground for [bonnx.ponraaj.com](https://bonnx.ponraaj.com).
Built with Fumadocs 17, `fumadocs-typescript` (`remarkAutoTypeTable`), and TanStack Start (SPA + prerender).

## Commands

```sh
npm install
npm run generate:api                       # regenerate API references from source
npm run generate:api -- --snapshot 0.1.0   # freeze versioned API pages under content/docs/versions/0.1.0/
npm run dev                                # run generate:api and start local dev server
npm run types:check                        # run TypeScript checks
npm run build                              # run generate:api, build, and prerender into .output/public
npm run deploy                             # deploy .output/public to Cloudflare Workers
```

## Automatic API references

`scripts/generate-api-refs.mjs` runs before every `dev` and `build`:

- **TypeScript (`typescript-api.mdx`):** Emits `<auto-type-table>` tags for every exported interface in `sdk/ts/*.ts` and compiles them live via `fumadocs-typescript` (`source.config.ts`). Type aliases render concisely in `<TypeTable>`.
- **Python (`python-api.mdx`):** Parses `sdk/python/src/bonnx/__init__.py` with Python stdlib `ast` (`__all__`, classes, methods, functions, type hints, defaults, and Google-style docstrings).
- **C ABI (`c-abi-api.mdx`):** Parses `bonnx.h` and reads export count and sizes from `bonnx.wasm`.
- **Versions:** Stamps each page with the live version from `sdk/ts/package.json`, `sdk/python/pyproject.toml`, and `apps/cli/package.json`.

Brand icons and Open Graph images are generated with `node scripts/generate-assets.mjs`.
