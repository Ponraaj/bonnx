import { bindings, defineConfig } from "cf/config";

export default defineConfig({
	worker: {
		name: "bonnx-worker",
		compatibilityDate: "2026-12-01",
		entrypoint: "src/index.ts",
		domains: ["bonnx-api.ponraaj.com"],
		observability: {
			enabled: true,
			headSamplingRate: 1,
		},
		env: {
			ASSETS: bindings.assets(),
		},
	},
});
