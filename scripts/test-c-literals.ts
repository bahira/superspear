// Regression: toC must never emit an invalid float literal such as `1f` (valid is `1.0f`).
// Run: npx tsx scripts/test-c-literals.ts
import { makeNode, toC } from "../src/lib/spear/engine";

const one = makeNode("const", { value: 1 });
const src = toC(makeNode("add", { children: [makeNode("var", { name: "x" }), one] }));
if (/(^|[^\d.eE])\d+f\b/.test(src.replace(/\d+\.\d+f/g, ""))) {
  console.error("invalid float literal in:", src);
  process.exit(1);
}
console.log("ok:", src.split("\n").pop());
