/* SPDX-License-Identifier: GPL-2.0-only */
// Let Prettier and prettier-vscode use clang-format for C/C++ documents.
const { spawnSync } = require("node:child_process");
const { readdirSync } = require("node:fs");
const { homedir } = require("node:os");
const path = require("node:path");

const root = path.resolve(__dirname, "../../..");
let detectedExecutable;

function executableCandidates(options) {
  const explicit = options.clangFormatExecutable || process.env.CLANG_FORMAT;
  if (explicit) return [explicit];
  if (detectedExecutable) return [detectedExecutable];

  const candidates = ["clang-format"];
  for (let version = 23; version >= 14; version--) {
    candidates.push(`clang-format-${version}`);
  }
  // The Microsoft C/C++ extension already distributes clang-format. Discover
  // it without recording a machine-specific extension path in project settings.
  const extensionRoots = [
    process.env.VSCODE_EXTENSIONS,
    ...[".vscode", ".vscode-oss", ".vscode-insiders", ".vscode-server"].map(
      (directory) => path.join(homedir(), directory, "extensions"),
    ),
  ].filter(Boolean);
  for (const directory of extensionRoots) {
    let entries;
    try {
      entries = readdirSync(directory).filter((entry) =>
        /^ms-vscode\.cpptools-\d/.test(entry),
      );
    } catch (error) {
      if (error.code === "ENOENT" || error.code === "EACCES") continue;
      throw error;
    }
    entries.sort((a, b) => b.localeCompare(a, undefined, { numeric: true }));
    for (const entry of entries) {
      candidates.push(
        path.join(
          directory,
          entry,
          "LLVM",
          "bin",
          process.platform === "win32" ? "clang-format.exe" : "clang-format",
        ),
      );
    }
  }
  return candidates;
}

function formatCpp(text, options) {
  const args = [
    `--style=file:${path.join(root, ".clang-format")}`,
    `--assume-filename=${path.resolve(options.filepath || "document.cpp")}`,
  ];
  for (const executable of executableCandidates(options)) {
    const result = spawnSync(executable, args, {
      input: text,
      encoding: "utf8",
      cwd: root,
      windowsHide: true,
      maxBuffer: 64 * 1024 * 1024,
      timeout: 30000,
    });
    if (result.error?.code === "ENOENT") continue;
    if (result.error || result.status !== 0) {
      throw new Error(
        `C/C++ formatting failed (${executable}): ${
          result.error?.message ||
          result.stderr.trim() ||
          `exit ${result.status}`
        }`,
      );
    }
    if (!options.clangFormatExecutable && !process.env.CLANG_FORMAT) {
      detectedExecutable = executable;
    }
    return result.stdout;
  }
  throw new Error(
    "clang-format is unavailable. Install clang-format or the VS Code C/C++ " +
      "extension, or set CLANG_FORMAT / clangFormatExecutable to its executable.",
  );
}

module.exports = {
  languages: [
    {
      name: "C",
      parsers: ["mimir-cpp"],
      extensions: [".c", ".h"],
      vscodeLanguageIds: ["c"],
    },
    {
      name: "C++",
      parsers: ["mimir-cpp"],
      extensions: [
        ".cc",
        ".cpp",
        ".cxx",
        ".hh",
        ".hpp",
        ".hxx",
        ".ipp",
        ".tpp",
        ".inl",
        ".cu",
        ".cuh",
      ],
      vscodeLanguageIds: ["cpp", "cuda-cpp"],
    },
  ],
  parsers: {
    "mimir-cpp": {
      parse: (text, options) => ({
        text: formatCpp(text, options),
        length: text.length,
      }),
      astFormat: "mimir-cpp-text",
      locStart: () => 0,
      locEnd: (node) => node.length,
    },
  },
  printers: {
    "mimir-cpp-text": { print: (astPath) => astPath.getValue().text },
  },
  options: {
    clangFormatExecutable: {
      type: "path",
      category: "C/C++",
      default: "",
      description:
        "clang-format executable (otherwise CLANG_FORMAT, PATH, then VS Code C/C++).",
    },
  },
};
