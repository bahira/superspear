# spear-mcp

SPEAR's Model Context Protocol server: symbolic regression, discovery and
speed auditing for LLM agents over stdio. Part of
[SPEAR](https://github.com/bahira/superspear); the full tool reference lives in
the [repository README](https://github.com/bahira/superspear#drive-it-from-an-llm-mcp-no-server-to-host).

## Configure

```json
{ "mcpServers": { "spear": { "command": "npx", "args": ["-y", "spear-mcp"] } } }
```

From a clone of the repo, without npm:
`{ "command": "node", "args": ["<repo>/packages/spear-mcp/dist/server.mjs"] }`.

## Headline tools

| Tool | One line |
|---|---|
| `speed_audit` | Audit one kernel's speed in a single call: the full cost profile across 8 deployment domains (energy, WCET critical path, cache working set, throughput/ILP, numerical stability, GPU hierarchy, I/O compression, power/thermal), the nearest hall-of-fame champions with their fast slots, one bottleneck verdict and ordered recommendations (swap champion, use a fast slot, or run discover). Static and deterministic: cost units, never a wall-clock claim. |
| `discover` | Evolve an optimized closed-form replacement for a target expression (ALU/SFU or `memory_bound` Roofline objective, optional `spear-rs` backend, C99 `verifySpeed` reranking). |
| `list_kernels` / `get_kernel` / `evaluate_kernel` | Browse and evaluate the 143 audited hall-of-fame kernels. |

For any project, extract the hot math expression from the code and ask the
agent: *"audit this kernel and make it faster: `<expression>`"*.

## License

MIT.
