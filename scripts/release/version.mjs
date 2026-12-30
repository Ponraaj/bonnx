#!/usr/bin/env node
/**
 * Check or atomically bump the release version across every bonnx manifest:
 *   - apps/cli/package.json (+ optionalDependencies)
 *   - sdk/ts/package.json
 *   - packages/executables/<platform>/package.json
 *   - sdk/python/pyproject.toml
 *   - packages/cli/main.blood (pub const VERSION)
 *
 * Usage:
 *   node scripts/release/version.mjs --check [expected-version]
 *   node scripts/release/version.mjs <new-semver>
 */
import { readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..", "..");
const SEMVER_RE = /^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?$/;
const PLATFORMS = ["linux-x64", "linux-arm64", "darwin-arm64"];

const args = process.argv.slice(2);
const checkOnly = args[0] === "--check";
const targetArg = (checkOnly ? args[1] : args[0])?.replace(/^v/, "");

if (!checkOnly && !targetArg) {
  console.error("usage: node scripts/release/version.mjs (--check [version] | <new-semver>)");
  process.exit(1);
}
if (targetArg && !SEMVER_RE.test(targetArg)) {
  console.error(`invalid semver version: "${targetArg}"`);
  process.exit(1);
}

const readJson = (rel) => JSON.parse(readFileSync(join(ROOT, rel), "utf8"));
const writeJson = (rel, obj) => writeFileSync(join(ROOT, rel), `${JSON.stringify(obj, null, 2)}\n`);

const cliPath = "apps/cli/package.json";
const sdkPath = "sdk/ts/package.json";
const pyPath = "sdk/python/pyproject.toml";
const bloodCliPath = "packages/cli/main.blood";

const cli = readJson(cliPath);
const sdk = readJson(sdkPath);
const platformManifests = PLATFORMS.map((p) => ({
  name: `@ponraaj/bonnx-${p}`,
  path: `packages/executables/${p}/package.json`,
  json: readJson(`packages/executables/${p}/package.json`),
}));
const pyRaw = readFileSync(join(ROOT, pyPath), "utf8");
const pyMatch = pyRaw.match(/^version\s*=\s*"([^"]+)"/m);
const bloodRaw = readFileSync(join(ROOT, bloodCliPath), "utf8");
const bloodMatch = bloodRaw.match(/^pub const VERSION:\s*str\s*=\s*"([^"]+)"/m);

if (!pyMatch) throw new Error(`could not find version in ${pyPath}`);
if (!bloodMatch) throw new Error(`could not find pub const VERSION in ${bloodCliPath}`);

if (checkOnly) {
  const expected = targetArg ?? cli.version;
  const errors = [];
  if (cli.version !== expected) errors.push(`${cliPath}: ${cli.version} != ${expected}`);
  if (sdk.version !== expected) errors.push(`${sdkPath}: ${sdk.version} != ${expected}`);
  for (const pm of platformManifests) {
    if (pm.json.version !== expected) errors.push(`${pm.path}: ${pm.json.version} != ${expected}`);
    const pinned = cli.optionalDependencies?.[pm.name];
    if (pinned !== expected) errors.push(`${cliPath} optionalDependencies.${pm.name}: ${pinned} != ${expected}`);
  }
  if (pyMatch[1] !== expected) errors.push(`${pyPath}: ${pyMatch[1]} != ${expected}`);
  if (bloodMatch[1] !== expected) errors.push(`${bloodCliPath}: ${bloodMatch[1]} != ${expected}`);
  if (errors.length > 0) {
    console.error(`version mismatch (expected ${expected}):\n  ${errors.join("\n  ")}`);
    process.exit(1);
  }
  console.log(`ok: all manifests locked at version ${expected}`);
  process.exit(0);
}

const next = targetArg;
cli.version = next;
cli.optionalDependencies = cli.optionalDependencies ?? {};
for (const pm of platformManifests) {
  pm.json.version = next;
  cli.optionalDependencies[pm.name] = next;
  writeJson(pm.path, pm.json);
}
sdk.version = next;
writeJson(cliPath, cli);
writeJson(sdkPath, sdk);
writeFileSync(join(ROOT, pyPath), pyRaw.replace(/^version\s*=\s*"[^"]+"/m, `version = "${next}"`));
writeFileSync(
  join(ROOT, bloodCliPath),
  bloodRaw.replace(/^pub const VERSION:\s*str\s*=\s*"[^"]+"/m, `pub const VERSION: str = "${next}"`),
);
console.log(`ok: bumped all manifests to ${next}`);
console.log("next steps: update CHANGELOG.md, rebuild native/wasm if changed, commit, and tag v" + next);
