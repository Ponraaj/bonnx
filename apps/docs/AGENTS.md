# Fumadocs

This site is built with [Fumadocs](https://fumadocs.dev) on TanStack Start. The APIs and conventions of Fumadocs may differ from your training data, so check its docs for the task at hand:

- Writing pages: https://fumadocs.dev/docs/tanstack-start/markdown.md
- Organizing pages and folders: https://fumadocs.dev/docs/tanstack-start/page-conventions.md
- Customizing the UI: https://fumadocs.dev/docs/tanstack-start/guides/customize-ui.md
- Changing the theme and colors: https://fumadocs.dev/docs/ui/theme.md
- Upgrading Fumadocs: https://fumadocs.dev/docs/tanstack-start/upgrade.md
- Other tasks: https://fumadocs.dev/llms.txt lists every docs page.

## Playground scope

Keep `/playground` fast and lightweight (no multi-megabyte model downloads on page interaction). Point users to runnable examples under `../../examples/` (`cf-worker/`, `browser-worker/`, `tts-kokoro.ts`, `stt-whisper.ts`, `llm-stream.ts`, `python-session.py`) for specific model scenarios.
