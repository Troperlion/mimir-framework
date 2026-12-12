import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
import { createRequire } from "node:module";
import os from "node:os";
import path from "node:path";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { fileURLToPath } from "node:url";

const prettier = await import("prettier");
const { default: plugin } = await import("../tools/prettier-plugin-cpp.cjs");
const require = createRequire(import.meta.url);
const repositoryRoot = fileURLToPath(new URL("../../../", import.meta.url));
const prettierCli = path.join(
  path.dirname(require.resolve("prettier/package.json")),
  "bin",
  "prettier.cjs",
);

// These paths are used only for language/style detection. No source file is
// created, read or changed; every formatter invocation receives synthetic stdin.
function options(extension, overrides = {}) {
  return {
    filepath: path.join(repositoryRoot, `mimir-prettier-synthetic${extension}`),
    parser: "mimir-cpp",
    plugins: [plugin],
    ...overrides,
  };
}

const lua = String.raw`-- Preserve this embedded language verbatim.
  local filename = [[C:\tmp\mimir\model]]
	local text = "  { spaced = true }  "
return {filename=filename,text=text}
`;
const rawLua = `R"mimirLua(${lua})mimirLua"`;
const cpp = [
  "#include <array>",
  "#include <cstddef>",
  "#define TWICE(value) ((value)+(value))",
  "template<typename T,std::size_t N>struct Packet{std::array<T,N> values;T sum()const{T total{};for(const auto&value:values){total+=value;}return total;}};",
  `static constexpr const char*script=${rawLua};`,
  "int main(){Packet<int,3> packet{{1,2,3}};return TWICE(packet.sum())==12?0:1;}",
].join("\n");

const cString = String.raw`"  spaces: { x + y } ; escaped quote: \" ; slash: \\ ; newline: \n  "`;
const c = [
  "#include <stddef.h>",
  "#define ADD(left,right) \\",
  " ((left)+ \\",
  " (right))",
  "#if defined(MIMIR_PRETTIER_ENABLED)",
  "static int calculate(int a,int b){return ADD(a,b);}",
  "#else",
  "static int calculate(int a,int b){return a-b;}",
  "#endif",
  `static const char*message=${cString};`,
  "int main(void){return calculate(1,2)==3?0:1;}",
].join("\n");

function stringLiterals(source) {
  return source.match(/"(?:\\[\s\S]|[^"\\])*"/gu) ?? [];
}

function logicalDefines(source) {
  return source
    .replace(/\\\r?\n/gu, "")
    .split(/\r?\n/u)
    .filter((line) => /^#\s*define\b/u.test(line))
    .map((line) => line.replace(/[ \t]+/gu, ""));
}

function stdinFormat(source, extension) {
  const result = spawnSync(
    process.execPath,
    [
      prettierCli,
      "--config",
      path.join(repositoryRoot, ".prettierrc.json"),
      "--stdin-filepath",
      options(extension).filepath,
    ],
    {
      cwd: repositoryRoot,
      input: source,
      encoding: "utf8",
      timeout: 20_000,
      maxBuffer: 4 * 1024 * 1024,
    },
  );
  assert.ifError(result.error);
  assert.equal(result.signal, null, result.stderr);
  assert.equal(result.status, 0, result.stderr);
  assert.equal(result.stderr, "");
  return result.stdout;
}

test("the plugin registers C/C++ and infers their file extensions", async () => {
  assert.ok(plugin.parsers["mimir-cpp"]);
  for (const language of ["C", "C++"]) {
    assert.ok(
      plugin.languages.some((entry) => entry.name === language),
      language,
    );
  }
  for (const extension of [".c", ".h", ".cpp", ".hpp"]) {
    const info = await prettier.getFileInfo(options(extension).filepath, {
      plugins: [plugin],
    });
    assert.equal(info.inferredParser, "mimir-cpp", extension);
  }
});

test("C++ templates are really formatted and embedded Lua stays byte-for-byte unchanged", async () => {
  const formatted = await prettier.format(cpp, options(".cpp"));
  assert.notEqual(formatted, `${cpp}\n`);
  assert.match(formatted, /template\s*<\s*typename T,\s*std::size_t N\s*>/u);
  assert.match(formatted, /struct Packet\s*\{/u);
  assert.match(formatted, /\n[ \t]+std::array/u);
  assert.ok(
    formatted.includes(rawLua),
    "the raw C++ string and its Lua payload changed",
  );
  assert.match(formatted, /^#define TWICE\(/mu);
  assert.deepEqual(logicalDefines(formatted), logicalDefines(cpp));
  assert.equal(await prettier.format(formatted, options(".cpp")), formatted);
});

test("C preprocessing, multiline macros and escaped string contents survive formatting", async () => {
  const formatted = await prettier.format(c, options(".c"));
  assert.notEqual(formatted, `${c}\n`);
  assert.match(formatted, /int main\(void\)\s*\{/u);
  assert.match(formatted, /calculate\(1, 2\)/u);
  assert.match(formatted, /^#define ADD\(left,\s*right\)/mu);
  assert.match(formatted, /^#if defined\(MIMIR_PRETTIER_ENABLED\)$/mu);
  assert.match(formatted, /^#else$/mu);
  assert.match(formatted, /^#endif$/mu);
  // clang-format may join a short macro onto one line. Compare the logical
  // directive after splicing continuation lines, rather than its line breaks.
  assert.deepEqual(logicalDefines(formatted), logicalDefines(c));
  assert.equal((formatted.match(/static int calculate\(/gu) ?? []).length, 2);
  assert.deepEqual(stringLiterals(formatted), [cString]);
  assert.equal(await prettier.format(formatted, options(".c")), formatted);
});

test("Prettier CLI formats C++ stdin using the project config and filepath inference", () => {
  const formatted = stdinFormat(cpp, ".cpp");
  assert.notEqual(formatted, `${cpp}\n`);
  assert.ok(formatted.includes(rawLua));
  assert.match(formatted, /struct Packet\s*\{/u);
  assert.equal(stdinFormat(formatted, ".cpp"), formatted);
});

test("Prettier CLI formats C stdin while preserving preprocessor branches and literals", () => {
  const formatted = stdinFormat(c, ".c");
  assert.notEqual(formatted, `${c}\n`);
  assert.match(formatted, /^#if defined\(MIMIR_PRETTIER_ENABLED\)$/mu);
  assert.match(formatted, /^#else$/mu);
  assert.match(formatted, /^#endif$/mu);
  assert.deepEqual(stringLiterals(formatted), [cString]);
  assert.equal(stdinFormat(formatted, ".c"), formatted);
});

test("an explicit missing clang-format executable reports an actionable error", async () => {
  const missing = path.join(
    os.tmpdir(),
    `mimir-missing-${randomUUID()}`,
    "clang-format",
  );
  await assert.rejects(
    prettier.format(
      "int main(){return 0;}",
      options(".cpp", { clangFormatExecutable: missing }),
    ),
    (error) => {
      assert.match(error.message, /clang-format|clangFormatExecutable/iu);
      assert.match(
        error.message,
        /ENOENT|not found|introuvable|executable|exécutable/iu,
      );
      return true;
    },
  );
});
