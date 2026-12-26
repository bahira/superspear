// Zero-import WebAssembly SIMD128 (f32x4 v128) binary compiler for SPEAR ASTs.
// Hand-rolled binary encoder (no external toolchain).
// Exports:
//   - `memory`: linear memory (min 16 pages = 1 MiB, growable)
//   - `kernel(in0_ptr: i32, ..., out_ptr: i32, n: i32) -> void`
// Main loop processes 4 f32/iter with v128 instructions + scalar f32 tail for n % 4.
// Supports all algebraic + sqrt ops with ZERO imports and optional proven rail elision.

import { canonicalKey, collectVarNames, simplify, type SpearNode } from "./engine.js";
import { analyzeSafeRails } from "./fast-codegen.js";
import type { RailElisionCert } from "./memory.js";

function u32(v: number): number[] {
  const out: number[] = [];
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x) b |= 0x80;
    out.push(b);
  } while (x);
  return out;
}

function f32Bytes(v: number): number[] {
  const buf = new ArrayBuffer(4);
  new DataView(buf).setFloat32(0, Math.fround(v), true);
  return [...new Uint8Array(buf)];
}

function v128SplatConst(v: number): number[] {
  const f = f32Bytes(v);
  return [0xfd, 0x0c, ...f, ...f, ...f, ...f];
}

function nameBytes(s: string): number[] {
  const b = [...s].map((c) => c.charCodeAt(0) & 0xff);
  return [b.length, ...b];
}

function section(id: number, body: number[]): number[] {
  return [id, ...u32(body.length), ...body];
}

const SUPPORTED_SIMD128 = new Set([
  "var", "const", "add", "sub", "mul", "pdiv", "relu", "abs", "neg", "sq", "cube", "sqrt", "min", "max",
]);

/** Compile a SpearNode (algebraic + sqrt) into a 0-import WASM32 SIMD128 f32x4 module. */
export function toWasmSimd128Bytes(
  node: SpearNode,
  opts: {
    domains?: Record<string, [number, number]>;
    rails?: RailElisionCert;
    varOrder?: string[];
    /** When true, emit a 0-import core-WASM32 scalar-f32 batch module with identical signature (zero 0xfd SIMD opcodes). */
    scalarOnly?: boolean;
  } = {},
): Uint8Array {
  const simp = simplify(node);
  const check = (nd: SpearNode): void => {
    if (!SUPPORTED_SIMD128.has(nd.op)) {
      throw new Error(`toWasmSimd128Bytes: unsupported op "${nd.op}" (0-import SIMD128 supports algebraic + sqrt only)`);
    }
    for (const c of nd.children) check(c);
  };
  check(simp);

  const vars = opts.varOrder && opts.varOrder.length > 0 ? [...opts.varOrder] : [...new Set(collectVarNames(simp))];
  const rails = opts.rails ?? (opts.domains ? analyzeSafeRails([simp], opts.domains) : undefined);

  // Param indices: 0..numVars-1 = in_k ptr, numVars = out ptr, numVars+1 = n
  const numVars = vars.length;
  const outPtrIdx = numVars;
  const nIdx = numVars + 1;
  const iIdx = numVars + 2;
  const simdEndIdx = numVars + 3;
  const byteOffIdx = numVars + 4;

  // Scratch locals allocated sequentially on demand.
  let nextV128 = numVars + 5;
  let v128Count = 0;
  const v128Pool: number[] = [];
  const acquireV128 = (): number => {
    if (v128Pool.length > 0) return v128Pool.pop()!;
    v128Count++;
    return nextV128++;
  };
  const releaseV128 = (idx: number): void => {
    v128Pool.push(idx);
  };

  const emitVec = (nd: SpearNode): number[] => {
    switch (nd.op) {
      case "var": {
        const p = vars.indexOf(nd.name);
        return [0x20, ...u32(p), 0x20, ...u32(byteOffIdx), 0x6a, 0xfd, 0x00, 0x02, 0x00]; // v128.load align=4
      }
      case "const":
        return v128SplatConst(nd.value);
      case "add": return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe4, 0x01];
      case "sub": return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe5, 0x01];
      case "mul": return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe6, 0x01];
      case "min": return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe8, 0x01];
      case "max": return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe9, 0x01];
      case "relu": return [...emitVec(nd.children[0]), ...v128SplatConst(0), 0xfd, 0xe9, 0x01];
      case "abs": return [...emitVec(nd.children[0]), 0xfd, 0xe0, 0x01];
      case "neg": return [...emitVec(nd.children[0]), 0xfd, 0xe1, 0x01];
      case "sqrt": {
        const k = canonicalKey(nd);
        if (rails && rails.safeSqrtKeys.has(k)) {
          return [...emitVec(nd.children[0]), 0xfd, 0xe3, 0x01];
        }
        return [...emitVec(nd.children[0]), 0xfd, 0xe0, 0x01, 0xfd, 0xe3, 0x01];
      }
      case "sq": {
        const t = acquireV128();
        const code = [
          ...emitVec(nd.children[0]),
          0x22, ...u32(t), // local.tee t
          0x20, ...u32(t), // local.get t
          0xfd, 0xe6, 0x01, // f32x4.mul
        ];
        releaseV128(t);
        return code;
      }
      case "cube": {
        const t = acquireV128();
        const code = [
          ...emitVec(nd.children[0]),
          0x22, ...u32(t),
          0x20, ...u32(t),
          0xfd, 0xe6, 0x01,
          0x20, ...u32(t),
          0xfd, 0xe6, 0x01,
        ];
        releaseV128(t);
        return code;
      }
      case "pdiv": {
        const k = canonicalKey(nd);
        if (rails && rails.safePdivKeys.has(k)) {
          return [...emitVec(nd.children[0]), ...emitVec(nd.children[1]), 0xfd, 0xe7, 0x01];
        }
        const tb = acquireV128();
        const code = [
          ...emitVec(nd.children[0]),
          ...emitVec(nd.children[1]),
          0x22, ...u32(tb), // tb = b
          // floorVal = bitselect(-1e-4, +1e-4, tb < 0)
          ...v128SplatConst(-1e-4),
          ...v128SplatConst(1e-4),
          0x20, ...u32(tb),
          ...v128SplatConst(0),
          0xfd, 0x43, // f32x4.lt
          0xfd, 0x52, // v128.bitselect
          // d = bitselect(floorVal, tb, abs(tb) < 1e-4)
          0x20, ...u32(tb),
          0x20, ...u32(tb),
          0xfd, 0xe0, 0x01, // f32x4.abs
          ...v128SplatConst(1e-4),
          0xfd, 0x43, // f32x4.lt
          0xfd, 0x52, // v128.bitselect
          0xfd, 0xe7, 0x01, // f32x4.div
          ...v128SplatConst(-1e4), 0xfd, 0xe9, 0x01, // max(-1e4)
          ...v128SplatConst(1e4), 0xfd, 0xe8, 0x01,  // min(1e4)
        ];
        releaseV128(tb);
        return code;
      }
      default:
        throw new Error(`emitVec: unsupported op ${nd.op}`);
    }
  };

  const scalarOnly = opts.scalarOnly === true;
  // Emit vector body FIRST so v128Count is finalized before allocating f32 locals.
  const vecExpr = scalarOnly ? [] : emitVec(simp);
  let nextF32 = numVars + 5 + v128Count;
  let f32Count = 0;
  const f32Pool: number[] = [];
  const acquireF32 = (): number => {
    if (f32Pool.length > 0) return f32Pool.pop()!;
    f32Count++;
    return nextF32++;
  };
  const releaseF32 = (idx: number): void => {
    f32Pool.push(idx);
  };

  const emitScalar = (nd: SpearNode): number[] => {
    switch (nd.op) {
      case "var": {
        const p = vars.indexOf(nd.name);
        return [0x20, ...u32(p), 0x20, ...u32(byteOffIdx), 0x6a, 0x2a, 0x02, 0x00]; // f32.load
      }
      case "const": return [0x43, ...f32Bytes(nd.value)];
      case "add": return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x92];
      case "sub": return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x93];
      case "mul": return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x94];
      case "min": return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x96];
      case "max": return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x97];
      case "relu": return [...emitScalar(nd.children[0]), 0x43, ...f32Bytes(0), 0x97];
      case "abs": return [...emitScalar(nd.children[0]), 0x8b];
      case "neg": return [...emitScalar(nd.children[0]), 0x8c];
      case "sqrt": {
        const k = canonicalKey(nd);
        if (rails && rails.safeSqrtKeys.has(k)) return [...emitScalar(nd.children[0]), 0x91];
        return [...emitScalar(nd.children[0]), 0x8b, 0x91];
      }
      case "sq": {
        const t = acquireF32();
        const code = [...emitScalar(nd.children[0]), 0x22, ...u32(t), 0x20, ...u32(t), 0x94];
        releaseF32(t);
        return code;
      }
      case "cube": {
        const t = acquireF32();
        const code = [...emitScalar(nd.children[0]), 0x22, ...u32(t), 0x20, ...u32(t), 0x94, 0x20, ...u32(t), 0x94];
        releaseF32(t);
        return code;
      }
      case "pdiv": {
        const k = canonicalKey(nd);
        if (rails && rails.safePdivKeys.has(k)) {
          return [...emitScalar(nd.children[0]), ...emitScalar(nd.children[1]), 0x95];
        }
        const tb = acquireF32();
        const code = [
          ...emitScalar(nd.children[0]),
          ...emitScalar(nd.children[1]),
          0x22, ...u32(tb),
          0x8b, // abs(b)
          0x43, ...f32Bytes(1e-4),
          0x97, // max(abs(b), 1e-4)
          0x20, ...u32(tb),
          0x98, // f32.copysign
          0x95, // f32.div
          0x43, ...f32Bytes(-1e4), 0x97,
          0x43, ...f32Bytes(1e4), 0x96,
        ];
        releaseF32(tb);
        return code;
      }
      default:
        throw new Error(`emitScalar: unsupported op ${nd.op}`);
    }
  };
  const scalarExpr = emitScalar(simp);

  const localDecls: number[][] = [];
  localDecls.push([...u32(3), 0x7f]); // i, simdEnd, byteOff : i32
  if (v128Count > 0) localDecls.push([...u32(v128Count), 0x7b]); // v128
  if (f32Count > 0) localDecls.push([...u32(f32Count), 0x7d]); // f32

  const simdLoop: number[] = scalarOnly
    ? []
    : [
        // simdEnd = n & ~3
        0x20, ...u32(nIdx), 0x41, ...u32(0x7ffffffc), 0x71, 0x21, ...u32(simdEndIdx),
        // SIMD loop: while (i < simdEnd)
        0x02, 0x40, // block
        0x03, 0x40, // loop
        0x20, ...u32(iIdx), 0x20, ...u32(simdEndIdx), 0x4e, // i >= simdEnd (unsigned)
        0x0d, 0x01, // br_if exit
        // byteOff = i << 2
        0x20, ...u32(iIdx), 0x41, 0x02, 0x74, 0x21, ...u32(byteOffIdx),
        // v128.store(out_ptr + byteOff, vecExpr)
        0x20, ...u32(outPtrIdx), 0x20, ...u32(byteOffIdx), 0x6a,
        ...vecExpr,
        0xfd, 0x0b, 0x02, 0x00,
        // i += 4
        0x20, ...u32(iIdx), 0x41, 0x04, 0x6a, 0x21, ...u32(iIdx),
        0x0c, 0x00, // br loop
        0x0b, // end loop
        0x0b, // end block
      ];

  const body: number[] = [
    ...u32(localDecls.length),
    ...localDecls.flat(),
    // i = 0
    0x41, 0x00, 0x21, ...u32(iIdx),
    ...simdLoop,
    // Scalar tail loop: while (i < n)
    0x02, 0x40,
    0x03, 0x40,
    0x20, ...u32(iIdx), 0x20, ...u32(nIdx), 0x4e,
    0x0d, 0x01,
    0x20, ...u32(iIdx), 0x41, 0x02, 0x74, 0x21, ...u32(byteOffIdx),
    0x20, ...u32(outPtrIdx), 0x20, ...u32(byteOffIdx), 0x6a,
    ...scalarExpr,
    0x38, 0x02, 0x00, // f32.store
    0x20, ...u32(iIdx), 0x41, 0x01, 0x6a, 0x21, ...u32(iIdx),
    0x0c, 0x00,
    0x0b,
    0x0b,
    0x0b, // end function
  ];

  // Type section: (i32 * (numVars + 2)) -> void
  const paramTypes = Array(numVars + 2).fill(0x7f);
  const typeSec = section(1, [0x01, 0x60, ...u32(paramTypes.length), ...paramTypes, 0x00]);
  const funcSec = section(3, [0x01, 0x00]);
  // Memory section: 1 memory, min 16 pages (1 MiB)
  const memSec = section(5, [0x01, 0x00, ...u32(16)]);
  // Export section: "memory" + "kernel"
  const exportSec = section(7, [
    0x02,
    ...nameBytes("memory"), 0x02, 0x00,
    ...nameBytes("kernel"), 0x00, 0x00,
  ]);
  const codeSec = section(10, [0x01, ...u32(body.length), ...body]);

  return Uint8Array.from([
    0x00, 0x61, 0x73, 0x6d,
    0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...funcSec,
    ...memSec,
    ...exportSec,
    ...codeSec,
  ]);
}

export interface WasmSimd128Runner {
  memory: WebAssembly.Memory;
  run: (inputs: Float32Array[], out: Float32Array) => void;
  kernelPtr: (...args: number[]) => void;
}

/** Instantiate a 0-import WASM32 SIMD128 module with automatic linear memory sizing. */
export async function instantiateWasmSimd128(bytes: Uint8Array): Promise<WasmSimd128Runner> {
  const { instance } = await WebAssembly.instantiate(bytes as BufferSource, {});
  const memory = instance.exports.memory as WebAssembly.Memory;
  const kernel = instance.exports.kernel as (...args: number[]) => void;
  return {
    memory,
    kernelPtr: kernel,
    run(inputs: Float32Array[], out: Float32Array): void {
      const n = out.length;
      const stride = (n * 4 + 15) & ~15;
      const needed = (inputs.length + 1) * stride;
      if (memory.buffer.byteLength < needed) {
        const extraPages = Math.ceil((needed - memory.buffer.byteLength) / 65536);
        memory.grow(extraPages);
      }
      const view = new Float32Array(memory.buffer);
      const ptrs: number[] = [];
      for (let k = 0; k < inputs.length; k++) {
        const off = k * stride;
        view.set(inputs[k], off >> 2);
        ptrs.push(off);
      }
      const outOff = inputs.length * stride;
      ptrs.push(outOff, n);
      kernel(...ptrs);
      out.set(view.subarray(outOff >> 2, (outOff >> 2) + n));
    },
  };
}
