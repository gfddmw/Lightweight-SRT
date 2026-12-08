import { execFileSync } from "node:child_process";
import { writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const designMd = resolve(here, "../DESIGN.md");
const dtcgOut = resolve(here, "../design-tokens.dtcg.json");
const cssOut = resolve(here, "./tokens.css");

function runDesignMd(args) {
  const cmd = process.platform === "win32" ? "npx.cmd" : "npx";
  return execFileSync(cmd, ["--yes", "-p", "@google/design.md", "designmd", ...args], {
    encoding: "utf8",
    shell: process.platform === "win32",
  });
}

// 1. Validate DESIGN.md first (fails fast if errors exist)
const lintOut = runDesignMd(["lint", designMd]);
process.stdout.write(lintOut);

// 2. Write strictly BOM-free UTF-8 DTCG JSON and CSS variables
const dtcg = runDesignMd(["export", "--format", "dtcg", designMd]).replace(/^\uFEFF/, "");
JSON.parse(dtcg); // Verify strict JSON validity
writeFileSync(dtcgOut, dtcg, "utf8");

const css = runDesignMd(["export", "--format", "css-vars", "--prefix", "srt", designMd]).replace(/^\uFEFF/, "");
writeFileSync(cssOut, css, "utf8");

console.log(`Exported BOM-free UTF-8 tokens:\n- ${dtcgOut}\n- ${cssOut}`);
