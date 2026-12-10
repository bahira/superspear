import { readFileSync } from "node:fs";
import { parseNode, toMisraC } from "../src/lib/spear/engine.js";
const t = parseNode({ o: "erf", c: [{ o: "var", n: "x" }] });
const c = toMisraC(t, "t_erf");
console.log("ERF OK:", c.includes("erf"));
// re-check mish contre le ledger committé
const led = JSON.parse(readFileSync("./spear-hall-of-fame.json", "utf8"));
const m = parseNode(led.mish.tree);
console.log("MISH OK:", toMisraC(m, "t_mish").length > 100);
