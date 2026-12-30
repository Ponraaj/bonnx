/**
 * Streaming causal LLM / SLM inference with KV cache (`Xenova/llama2.c-stories15M`).
 *
 * Run with Bun:
 *   bun run examples/llm-stream.ts "Once upon a time"
 */
import { decode, Session, tokenize } from "@ponraaj/bonnx-sdk";
import { generateStream } from "@ponraaj/bonnx-sdk/pipelines";

const prompt = process.argv[2] ?? "Once upon a time, a little robot";
const BASE = "https://huggingface.co/Xenova/llama2.c-stories15M/resolve/main";
const [modelBytes, tokBytes] = await Promise.all([
  fetch(`${BASE}/onnx/decoder_model_merged_quantized.onnx`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
  fetch(`${BASE}/tokenizer.json`).then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)),
]);

const promptIds = await tokenize(tokBytes, prompt);
using llm = await Session.open(modelBytes, { executionMode: "parallel" });

process.stdout.write(prompt);
for await (const id of generateStream(llm, {
  promptIds,
  maxNewTokens: 48,
  temperature: 0,
  eosTokenIds: [2],
})) {
  process.stdout.write(await decode(tokBytes, [id]));
}
process.stdout.write("\n");
