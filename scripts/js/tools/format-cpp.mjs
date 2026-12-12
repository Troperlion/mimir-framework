/* SPDX-License-Identifier: GPL-2.0-only */
import { execFileSync } from "node:child_process";
import { lstat, readFile, writeFile } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as prettier from "prettier";

const root = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../../..",
);
const args = process.argv.slice(2);
const write = args.includes("--write");
const check = args.includes("--check");
const requested = args.filter(
  (arg) => !["--write", "--check", "--"].includes(arg),
);
if (write === check || requested.some((arg) => arg.startsWith("-"))) {
  console.error(
    "Usage: node scripts/js/tools/format-cpp.mjs --write|--check [file ...]",
  );
  process.exit(2);
}

const extensions = new Set([
  ".c",
  ".cc",
  ".cpp",
  ".cxx",
  ".h",
  ".hh",
  ".hpp",
  ".hxx",
  ".ipp",
  ".tpp",
  ".inl",
  ".cu",
  ".cuh",
]);
// Query explicit source roots, never walk data, checkpoints or build trees.
const candidates = requested.length
  ? requested.map((name) => path.relative(root, path.resolve(name)))
  : execFileSync(
      "git",
      [
        "ls-files",
        "--cached",
        "--others",
        "--exclude-standard",
        "-z",
        "--",
        "src",
        "Tests",
        "firmware",
        "examples",
        "scripts",
      ],
      { cwd: root, encoding: "utf8" },
    ).split("\0");
let checked = 0;
let changed = 0;
let failures = 0;
for (const name of [...new Set(candidates)].sort()) {
  if (!name || !extensions.has(path.extname(name))) continue;
  const components = name.split(path.sep);
  if (
    components.some((part) =>
      /^(?:build.*|CMakeFiles|node_modules|dataset.*|checkpoint.*|vendor|third_party|_deps)$/.test(
        part,
      ),
    ) ||
    name.startsWith(`examples${path.sep}evolution${path.sep}`)
  )
    continue;
  const filename = path.resolve(root, name);
  if (path.relative(root, filename).startsWith("..") || path.isAbsolute(name)) {
    console.error(`Outside the project: ${name}`);
    failures++;
    continue;
  }
  try {
    if (
      (
        await prettier.getFileInfo(filename, {
          ignorePath: path.join(root, ".prettierignore"),
        })
      ).ignored
    )
      continue;
    let source;
    try {
      const info = await lstat(filename);
      if (info.isSymbolicLink() || !info.isFile()) continue;
      source = await readFile(filename, "utf8");
    } catch (error) {
      if (!requested.length && error.code === "ENOENT") continue; // Moved tracked file.
      throw error;
    }
    const config = await prettier.resolveConfig(filename);
    const formatted = await prettier.format(source, {
      ...config,
      filepath: filename,
    });
    checked++;
    if (source !== formatted) {
      changed++;
      if (write) await writeFile(filename, formatted);
      console.log(`${write ? "Formatted" : "Needs formatting"}: ${name}`);
    }
  } catch (error) {
    failures++;
    console.error(`${name}: ${error.message}`);
  }
}
console.log(
  `Prettier C/C++: ${checked} files checked, ${changed} ${write ? "formatted" : "need formatting"}, ${failures} errors.`,
);
process.exitCode = failures || (!write && changed) ? 1 : 0;
