import { exposeBonnxWorker } from "@ponraaj/bonnx-sdk/worker";

// Serves streaming-compiled zero-import Wasm off the main thread.
exposeBonnxWorker("/bonnx.wasm");
