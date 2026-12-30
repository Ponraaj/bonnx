#!/usr/bin/env node
/**
 * Release publish for bonnx — mirrors dimple's scripts/release/publish.ts.
 *
 * Order:
 *   1. Platform packages (@ponraaj/bonnx-linux-x64, -linux-arm64, -darwin-arm64)
 *   2. SDK package (@ponraaj/bonnx-sdk)
 *   3. CLI launcher package (@ponraaj/bonnx)
 *
 * Auth is GitHub OIDC trusted publishing (`id-token: write`); no long-lived
 * npm token is read. Skips versions already on the registry.
 */
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const TAG = process.env["NPM_TAG"] ?? "latest";
const PROVENANCE = process.env["NPM_CONFIG_PROVENANCE"] !== "false";
const DRY_RUN = process.argv.includes("--dry-run");

const PLATFORMS = [
  { suffix: "linux-x64", name: "@ponraaj/bonnx-linux-x64", lib: "libbonnx.so" },
  { suffix: "linux-arm64", name: "@ponraaj/bonnx-linux-arm64", lib: "libbonnx.so" },
  { suffix: "darwin-arm64", name: "@ponraaj/bonnx-darwin-arm64", lib: "libbonnx.dylib" },
];

const PACKAGES = [
  ...PLATFORMS.map((p) => ({ dir: `packages/executables/${p.suffix}`, name: p.name })),
  { dir: "sdk/ts", name: "@ponraaj/bonnx-sdk" },
  { dir: "apps/cli", name: "@ponraaj/bonnx" },
];

const run = (cmd, args, cwd) =>
  execFileSync(cmd, args, { cwd, encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });

const readManifest = (dir) =>
  JSON.parse(readFileSync(join(ROOT, dir, "package.json"), "utf8"));

const published = (name, version) => {
  try {
    run("npm", ["view", `${name}@${version}`, "version"], ROOT);
    return true;
  } catch {
    return false;
  }
};

const assertVersions = () => {
  const cli = readManifest("apps/cli");
  const sdk = readManifest("sdk/ts");
  const expected = cli.version;
  if (sdk.version !== expected) {
    throw new Error(`version mismatch: @ponraaj/bonnx=${expected} vs @ponraaj/bonnx-sdk=${sdk.version}`);
  }
  for (const p of PLATFORMS) {
    const manifest = readManifest(`packages/executables/${p.suffix}`);
    if (manifest.version !== expected) {
      throw new Error(`version mismatch: @ponraaj/bonnx=${expected} vs ${p.name}=${manifest.version}`);
    }
    const pinned = cli.optionalDependencies?.[p.name];
    if (pinned !== expected) {
      throw new Error(`optionalDependency mismatch: ${p.name} pinned to ${pinned}, expected ${expected}`);
    }
  }
  const pyToml = readFileSync(join(ROOT, "sdk/python/pyproject.toml"), "utf8");
  const pyVersion = pyToml.match(/^version\s*=\s*"([^"]+)"/m)?.[1];
  if (pyVersion !== expected) {
    throw new Error(`version mismatch: @ponraaj/bonnx=${expected} vs sdk/python/pyproject.toml=${pyVersion}`);
  }
  const bloodCli = readFileSync(join(ROOT, "packages/cli/main.blood"), "utf8");
  const bloodVersion = bloodCli.match(/^pub const VERSION:\s*str\s*=\s*"([^"]+)"/m)?.[1];
  if (bloodVersion !== expected) {
    throw new Error(`version mismatch: @ponraaj/bonnx=${expected} vs packages/cli/main.blood=${bloodVersion}`);
  }
  console.log(`ok: all packages locked at version ${expected}`);
};

const assertSdkBuilt = () => {
  const required = ["bonnx.js", "bonnx.d.ts", "wasm.js", "hub.js", "worker.js", "pipelines.js"];
  for (const file of required) {
    const full = join(ROOT, "sdk/ts/dist", file);
    if (!existsSync(full)) {
      throw new Error(
        `missing built SDK artifact: ${full}\nRun: tsc -p sdk/ts/tsconfig.build.json`,
      );
    }
  }
  console.log("ok: sdk/ts/dist built");
};

const assertPlatformBinaries = () => {
  for (const p of PLATFORMS) {
    const base = join(ROOT, "packages/executables", p.suffix);
    const required = [
      join(base, "bin", "bonnx"),
      join(base, "lib", p.lib),
      join(base, "include", "bonnx.h"),
    ];
    for (const file of required) {
      if (!existsSync(file)) {
        throw new Error(
          `missing staged artifact for ${p.name}: ${file}\n` +
            `Run: sh scripts/package.sh --stage-npm`,
        );
      }
    }
  }
  console.log("ok: all platform binaries staged");
};

const oidcExchange = (endpoint, token, command) =>
  fetch(endpoint, {
    method: "POST",
    headers: {
      authorization: `Bearer ${token}`,
      "npm-auth-type": "web",
      "npm-command": command,
    },
  });

const checkTrustedPublishers = async () => {
  const requestUrl = process.env["ACTIONS_ID_TOKEN_REQUEST_URL"];
  const requestToken = process.env["ACTIONS_ID_TOKEN_REQUEST_TOKEN"];
  if (!requestUrl || !requestToken) {
    console.log("trusted-publisher preflight: skipped outside GitHub Actions");
    return;
  }

  const url = new URL(requestUrl);
  url.searchParams.set("audience", "npm:registry.npmjs.org");
  const idResp = await fetch(url, { headers: { authorization: `Bearer ${requestToken}` } });
  if (!idResp.ok) {
    throw new Error(`trusted-publisher preflight: OIDC request returned ${idResp.status}`);
  }
  const { value: token } = await idResp.json();
  const failures = [];

  for (const { name } of PACKAGES) {
    const endpoint = `https://registry.npmjs.org/-/npm/v1/oidc/token/exchange/package/${name.replace("/", "%2f")}`;
    const pub = await oidcExchange(endpoint, token, "publish");
    if (!pub.ok) {
      failures.push(`${name}: no matching trusted publisher (HTTP ${pub.status})`);
      continue;
    }
    const dt = await oidcExchange(endpoint, token, "dist-tag");
    if (!dt.ok) {
      failures.push(`${name}: publish allowed, dist-tag missing (HTTP ${dt.status})`);
      continue;
    }
    console.log(`trusted publisher: ${name} (publish + dist-tag)`);
  }

  if (failures.length > 0) {
    throw new Error(`trusted-publisher preflight failed:\n  ${failures.join("\n  ")}`);
  }
};

const publishOne = ({ dir, name }) => {
  const manifest = readManifest(dir);
  if (!DRY_RUN && published(name, manifest.version)) {
    console.log(`skip ${name}@${manifest.version} (already published)`);
    return;
  }

  const tmp = mkdtempSync(join(tmpdir(), "bonnx-publish-"));
  try {
    const packed = run("npm", ["pack", "--ignore-scripts", "--pack-destination", tmp], join(ROOT, dir)).trim();
    const tarball = join(tmp, packed.split("\n").pop().trim());
    if (!existsSync(tarball)) {
      throw new Error(`expected tarball at ${tarball}`);
    }
    if (DRY_RUN) {
      console.log(`dry-run ok: ${name}@${manifest.version} (${tarball})`);
      return;
    }
    const args = ["publish", tarball, "--access", "public", "--tag", TAG];
    if (PROVENANCE) args.push("--provenance");
    run("npm", args, ROOT);
    console.log(`New tag: ${name}@${manifest.version}`);
  } finally {
    rmSync(tmp, { recursive: true, force: true });
  }
};

assertVersions();
if (!DRY_RUN) {
  await checkTrustedPublishers();
  assertPlatformBinaries();
  assertSdkBuilt();
}
for (const pkg of PACKAGES) publishOne(pkg);
