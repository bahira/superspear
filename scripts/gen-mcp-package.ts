// Generate the shippable spear-mcp package: one bundled ESM file + metadata.
//
// The MCP server needs the SPEAR engine, the whole task registry and the MCP
// SDK; bundling all of it is what makes `npx spear-mcp` work with no install
// decisions for the user. The ledger is copied next to the bundle because the
// server reads it at runtime.
//
// Usage: npx tsx scripts/gen-mcp-package.ts
import { build } from "esbuild";
import { copyFileSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = typeof import.meta.dirname === "string"
  ? import.meta.dirname
  : dirname(fileURLToPath(import.meta.url));
const root = resolve(here, "..");
const outDir = join(root, "packages", "spear-mcp");
const dist = join(outDir, "dist");

async function main(): Promise<void> {
  mkdirSync(dist, { recursive: true });

  await build({
    entryPoints: [join(root, "src", "mcp", "server.ts")],
    bundle: true,
    platform: "node",
    format: "esm",
    target: "node20",
    outfile: join(dist, "server.mjs"),
    legalComments: "none",
    logLevel: "warning",
  });

  const version = JSON.parse(readFileSync(join(root, "package.json"), "utf8")).version as string;
  writeFileSync(
    join(outDir, "package.json"),
    JSON.stringify(
      {
        name: "spear-mcp",
        version,
        description: "SPEAR MCP server: symbolic regression tools for LLM agents over stdio.",
        license: "MIT",
        type: "module",
        bin: { "spear-mcp": "dist/server.mjs" },
        files: ["dist"],
        engines: { node: ">=20" },
        repository: {
          type: "git",
          url: "git+https://github.com/bahira/superspear.git",
          directory: "packages/spear-mcp",
        },
      },
      null,
      2,
    ) + "\n",
  );
  copyFileSync(join(root, "spear-hall-of-fame.json"), join(dist, "spear-hall-of-fame.json"));
  console.log(`spear-mcp ${version} generated in ${outDir}`);
}

main();
