#!/usr/bin/env node
/**
 * Platform binary installer for @ponraaj/bonnx — same pattern as @ponraaj/dimple.
 *
 * Verifies the matching `@ponraaj/bonnx-<platform>` optional dependency matches
 * the exact version, hard-links its binary into `bin/bonnx-native`, and confirms
 * `bonnx version` succeeds. Missing or stale packages are fetched at the exact
 * version into a temporary prefix. A failed postinstall never fails `npm install`.
 */
import childProcess from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const directory = path.dirname(fileURLToPath(import.meta.url));
const require = createRequire(import.meta.url);
const manifest = JSON.parse(fs.readFileSync(path.join(directory, "package.json"), "utf8"));
const dependencies = manifest.optionalDependencies ?? {};
const nativePath = path.join(directory, "bin", "bonnx-native");

const isMusl = () => {
  if (process.platform !== "linux") return false;
  try {
    if (fs.existsSync("/etc/alpine-release")) return true;
    const result = childProcess.spawnSync("ldd", ["--version"], { encoding: "utf8" });
    return `${result.stdout ?? ""}${result.stderr ?? ""}`.toLowerCase().includes("musl");
  } catch {
    return false;
  }
};

/** Select the matching platform package, or undefined when unsupported. */
export const selectTarget = (input = { platform: process.platform, arch: process.arch, musl: isMusl() }) => {
  const { platform: osName, arch: cpu, musl } = input;
  if (osName === "darwin" && cpu === "arm64")
    return { package: "@ponraaj/bonnx-darwin-arm64", binary: "bin/bonnx" };
  if (osName === "linux" && cpu === "x64" && !musl)
    return { package: "@ponraaj/bonnx-linux-x64", binary: "bin/bonnx" };
  if (osName === "linux" && cpu === "arm64" && !musl)
    return { package: "@ponraaj/bonnx-linux-arm64", binary: "bin/bonnx" };
  return undefined;
};

const target = selectTarget();
const expectedVersion = target === undefined ? undefined : dependencies[target.package];
const warn = (message) => console.warn(`bonnx: ${message}`);

const verify = (binary) => {
  const result = childProcess.spawnSync(binary, ["version"], {
    encoding: "utf8",
    timeout: 5000,
    windowsHide: true,
  });
  return result.status === 0 && (result.stdout ?? "").trim() === `bonnx ${expectedVersion}`;
};

const linkBinary = (source) => {
  if (!fs.existsSync(source)) throw new Error(`binary not found at ${source}`);
  fs.mkdirSync(path.dirname(nativePath), { recursive: true });
  fs.rmSync(nativePath, { force: true });
  try {
    fs.linkSync(source, nativePath);
  } catch {
    fs.copyFileSync(source, nativePath);
  }
  fs.chmodSync(nativePath, 0o755);
};

const installedBinary = (name) => {
  if (expectedVersion === undefined) throw new Error(`${name} has no declared version`);
  const packagePath = require.resolve(`${name}/package.json`);
  const installed = JSON.parse(fs.readFileSync(packagePath, "utf8"));
  if (installed.version !== expectedVersion)
    throw new Error(`${name} is ${installed.version}, expected ${expectedVersion}`);
  return path.join(path.dirname(packagePath), target.binary);
};

const fetchAndLink = (name) => {
  const temporary = fs.mkdtempSync(path.join(os.tmpdir(), "bonnx-postinstall-"));
  try {
    const result = childProcess.spawnSync(
      "npm",
      [
        "install",
        "--ignore-scripts",
        "--no-save",
        "--loglevel=error",
        "--prefix",
        temporary,
        `${name}@${expectedVersion}`,
      ],
      { stdio: "inherit", windowsHide: true },
    );
    if (result.status !== 0) return false;
    linkBinary(path.join(temporary, "node_modules", name, target.binary));
    return true;
  } finally {
    fs.rmSync(temporary, { recursive: true, force: true });
  }
};

const skippedByOptionalFlag =
  (process.env["npm_config_omit"] ?? "").split(",").includes("optional") ||
  process.env["npm_config_optional"] === "false";

const install = () => {
  if (target === undefined || expectedVersion === undefined) {
    warn(`no prebuilt binary is published for ${process.platform}-${process.arch}.`);
    return;
  }

  let ok = false;
  try {
    linkBinary(installedBinary(target.package));
    ok = verify(nativePath);
  } catch {
    ok = false;
  }

  if (!ok) {
    warn(`could not use installed ${target.package}@${expectedVersion}; fetching it.`);
    try {
      if (fetchAndLink(target.package)) ok = verify(nativePath);
    } catch {
      ok = false;
    }
  }

  if (!ok) {
    fs.rmSync(nativePath, { force: true });
    warn(`could not install or verify ${target.package}@${expectedVersion}.`);
  }
};

const invokedDirectly =
  process.argv[1] !== undefined && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);

if (invokedDirectly) {
  if (process.env["BONNX_SKIP_POSTINSTALL"] === "1" || skippedByOptionalFlag) {
    warn("skipping prebuilt binary verification.");
  } else {
    install();
  }
}
