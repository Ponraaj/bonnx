# Security Policy

## Supported versions

`bonnx` is currently pre-1.0 (`0.1.x`). Security fixes are applied to the
latest release and `main`.

## Reporting a vulnerability

Please do **not** open public GitHub issues for suspected security issues.
Report them privately through GitHub Security Advisories on the repository
once published, or contact the maintainer directly via GitHub (`@Ponraaj`).

Include a minimal reproduction (input file or command), expected vs actual
behavior, and `blood --version`.

## Known caveats

- **Blood TLS / cryptography:** Blood's standard crypto and TLS stacks are
  unaudited and not intended for production HTTPS. Terminate TLS in front of
  `bonnx` (e.g., Cloudflare, Caddy, or nginx) rather than inside Blood.
- **Untrusted model files:** `bonnx` validates protobuf bounds and decompresses
  `.bonnx` / `.zst` payloads with explicit size caps, but treat untrusted model
  artifacts carefully and enforce request size/batch limits at your service edge.
- **Public HTTP demos:** when deploying `examples/cf-worker` publicly, set
  `API_KEY` or disable upload/session-replacement routes (`/session/open`,
  `/open-and-embed`) so anonymous callers cannot overwrite or exhaust the
  isolate's model session.
