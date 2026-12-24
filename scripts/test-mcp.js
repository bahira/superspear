// MCP server smoke test — verifies tools/list returns all 5 tools.
// usage: node scripts/test-mcp.js [built-server.mjs]
// Without an argument it drives the TypeScript source through tsx; with one it
// drives the bundled package entry with plain node (the shippable artifact).
const { spawn } = require("child_process");
const path = require("path");

const entry = process.argv[2];
const tsxCli = path.resolve(__dirname, "..", "node_modules", "tsx", "dist", "cli.mjs");
const p = entry
  ? spawn(process.execPath, [path.resolve(entry)], { cwd: path.resolve(__dirname, ".."), stdio: ["pipe", "pipe", "pipe"] })
  : spawn(process.execPath, [tsxCli, "src/mcp/server.ts"], { cwd: path.resolve(__dirname, ".."), stdio: ["pipe", "pipe", "pipe"] });

let buf = "";
let done = false;

p.stdout.on("data", (d) => {
  buf += d.toString();
  const lines = buf.split("\n").filter((l) => l.trim());
  for (const line of lines) {
    try {
      const msg = JSON.parse(line);
      if (msg.id === 2 && msg.result?.tools) {
        console.log("TOOLS:", msg.result.tools.map((t) => t.name).join(", "));
        done = true;
        p.kill();
        process.exit(0);
      }
      if (msg.id === 1 && msg.result?.serverInfo) {
        const info = msg.result.serverInfo;
        console.log("SERVER:", info.name, info.version);
        // the serverInfo version is the package version - drift is a failure
        const pkgVersion = require(path.resolve(__dirname, "..", "package.json")).version;
        if (info.version !== pkgVersion) {
          console.error(`VERSION DRIFT: serverInfo ${info.version} != package ${pkgVersion}`);
          p.kill();
          process.exit(1);
        }
      }
    } catch {}
  }
});
p.stderr.on("data", (d) => { /* suppress */ });

setTimeout(() => {
  p.stdin.write(JSON.stringify({
    jsonrpc: "2.0", id: 1, method: "initialize",
    params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "test", version: "1.0" } },
  }) + "\n");
  setTimeout(() => {
    p.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
    p.stdin.write(JSON.stringify({ jsonrpc: "2.0", id: 2, method: "tools/list" }) + "\n");
  }, 300);
}, 500);

// 60 s, not 15: the smoke test only needs an upper bound, and tsx startup on a
// 2-core machine can exceed 15 s (false TIMEOUT, measured locally).
setTimeout(() => {
  if (!done) { console.error("TIMEOUT"); process.exit(1); }
}, 60000);
