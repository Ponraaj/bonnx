import { Tensor } from "@ponraaj/bonnx-sdk/wasm";
import { createBonnxWorker } from "@ponraaj/bonnx-sdk/worker";

const worker = createBonnxWorker(
  new Worker(new URL("./bonnx.worker.ts", import.meta.url), { type: "module" }),
);

// Off-main-thread embedding model cached in browser Cache API
await using emb = await worker.openEmbedderFromHub("Xenova/all-MiniLM-L6-v2", { dtype: "q8" });
const vec = await emb.embed("Runs off the main thread.");
console.log("embedding dim:", vec.length);

// Generic ONNX session inside the same Worker
await using sess = await worker.openSession(await fetch("/model.onnx").then((r) => r.arrayBuffer()).then((b) => new Uint8Array(b)));
console.log(sess.metadata.producerName, sess.inputNames, sess.outputNames);
const out = await sess.run({ x: Tensor.f32([1, 2, 3, 4], [1, 4]) });
console.log(out);
