// MCP async/progress test: verifies that a long `discover` call streams
// notifications/progress to the client when the request carries a
// progressToken, and that run_benchmark_status answers for an unknown job
// without hanging.
// usage: node scripts/test-mcp-async.js
const { spawn } = require("child_process");
const path = require("path");

const root = path.resolve(__dirname, "..");
const tsxCli = path.join(root, "node_modules", "tsx", "dist", "cli.mjs");
const p = spawn(process.execPath, [tsxCli, "src/mcp/server.ts"], { cwd: root, stdio: ["pipe", "pipe", "pipe"] });

let buf = "";
let progressSeen = 0;
let lastProgress = 0;
let resultSeen = false;
let statusOk = false;
let done = false;

function finish(ok, msg) {
  if (done) return;
  done = true;
  console.log(msg);
  p.kill();
  process.exit(ok ? 0 : 1);
}

p.stdout.on("data", (d) => {
  buf += d.toString();
  const lines = buf.split("\n");
  buf = lines.pop() ?? "";
  for (const line of lines) {
    if (!line.trim()) continue;
    let msg;
    try { msg = JSON.parse(line); } catch { continue; }
    if (msg.method === "notifications/progress") {
      progressSeen++;
      lastProgress = msg.params?.progress ?? 0;
      if (msg.params?.progressToken !== "pt-1") finish(false, `PROGRESS TOKEN MISMATCH: ${JSON.stringify(msg.params)}`);
    }
    if (msg.id === 2) {
      resultSeen = true;
      if (progressSeen === 0) finish(false, "FAIL: discover returned the result without any progress notification");
      // progress must have moved past the first generation
      if (lastProgress < 2) finish(false, `FAIL: progress never advanced (last ${lastProgress})`);
      const text = msg.result.content[0].text;
      if (text.startsWith("Error")) finish(false, `FAIL: discover failed: ${text.slice(0, 200)}`);
      const payload = JSON.parse(text);
      if (!payload.nearest_known_kernel || typeof payload.nearest_known_kernel.id !== "string") {
        finish(false, `FAIL: discover result lacks nearest_known_kernel: ${JSON.stringify(payload).slice(0, 200)}`);
      }
      p.stdin.write(JSON.stringify({
        jsonrpc: "2.0", id: 3, method: "tools/call",
        params: { name: "get_kernel", arguments: { id: "silu" } },
      }) + "\n");
    }
    if (msg.id === 3) {
      const payload = JSON.parse(msg.result.content[0].text);
      if (!Array.isArray(payload.similar_kernels) || payload.similar_kernels.length === 0) {
        finish(false, `FAIL: get_kernel lacks similar_kernels: ${JSON.stringify(payload).slice(0, 200)}`);
      }
      p.stdin.write(JSON.stringify({
        jsonrpc: "2.0", id: 4, method: "tools/call",
        params: { name: "run_benchmark_status", arguments: { jobId: "job_does_not_exist" } },
      }) + "\n");
    }
    if (msg.id === 4) {
      statusOk = Boolean(msg.result?.content?.[0]?.text?.includes("unknown job"));
      if (!statusOk) finish(false, `FAIL: run_benchmark_status on unknown job: ${JSON.stringify(msg.result).slice(0, 200)}`);
      finish(true, `PASS: ${progressSeen} progress notifications (last ${lastProgress}), result delivered, nearest kernel + similar kernels resolved, unknown-job status answered`);
    }
  }
});
p.stderr.on("data", () => {});

setTimeout(() => {
  p.stdin.write(JSON.stringify({
    jsonrpc: "2.0", id: 1, method: "initialize",
    params: { protocolVersion: "2024-11-05", capabilities: {}, clientInfo: { name: "test-async", version: "1.0" } },
  }) + "\n");
  setTimeout(() => {
    p.stdin.write(JSON.stringify({ jsonrpc: "2.0", method: "notifications/initialized" }) + "\n");
    p.stdin.write(JSON.stringify({
      jsonrpc: "2.0", id: 2, method: "tools/call",
      params: {
        name: "discover",
        arguments: { formula: "sin(x)", rows: 40, generations: 20, populationSize: 40 },
        _meta: { progressToken: "pt-1" },
      },
    }) + "\n");
  }, 300);
}, 500);

setTimeout(() => {
  if (!done) {
    console.error(`TIMEOUT (progressSeen=${progressSeen} resultSeen=${resultSeen})`);
    p.kill();
    process.exit(1);
  }
}, 120000);
