# @ponraaj/bonnx

Prebuilt native CLI for [bonnx](https://bonnx.ponraaj.com), a pure-Blood ONNX runtime.

## Install

```sh
npm install -g @ponraaj/bonnx
# or run without installing
npx @ponraaj/bonnx version
bunx @ponraaj/bonnx version
```

Platform binaries (`linux-x64`, `linux-arm64`, `darwin-arm64`) are installed automatically via `optionalDependencies`. `postinstall` verifies the exact version and links `bin/bonnx-native`.

For the TypeScript / Web-Standard Wasm SDK, install [`@ponraaj/bonnx-sdk`](https://www.npmjs.com/package/@ponraaj/bonnx-sdk).

## Usage

```sh
bonnx inspect model.onnx
bonnx embed all-MiniLM-L6-v2 "Hello, world!"
bonnx bundle --kind embed --compress all-MiniLM-L6-v2 minilm.bonnx
```

Set `BONNX_BINARY=/path/to/bonnx` to override binary resolution, or `BONNX_SKIP_POSTINSTALL=1` to skip postinstall verification.

## License

[MIT](https://github.com/Ponraaj/bonnx/blob/main/LICENSE) © 2026 Ponraaj
