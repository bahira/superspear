//! Évaluation fidèle aux rails de `engine.ts`.
//!
//! Deux chemins, volontairement identiques sémantiquement :
//! * [`eval_tree`] — récursion directe sur l'arbre (référence, lisible) ;
//! * [`Program`] — compilation postfix + VM, scalaire (`eval`) et vectorielle
//!   (`run_into`) avec un scratch réutilisé, donc zéro allocation par élément.
//!
//! Les bornages ne sont pas décoratifs : les formules découvertes s'appuient
//! dessus (le champion de `gaussian_cdf` exploite le plancher de `pdiv`). Les
//! changer changerait les métriques.

use crate::ir::{arity, Node, Op};

/// Abramowitz & Stegun 7.1.26 — **mêmes constantes et même ordre** que
/// `erf` de `math-utils.ts`, donc même résultat que le moteur TS.
pub fn erf(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let poly = ((((1.061405429 * t + -1.453152027) * t + 1.421413741) * t + -0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Division protégée : dénominateur flooré à ±1e-4 (signe conservé), résultat
/// borné à ±1e4.
#[inline]
pub fn pdiv(a: f64, b: f64) -> f64 {
    let d = if b > -1e-4 && b < 1e-4 {
        if b >= 0.0 {
            1e-4
        } else {
            -1e-4
        }
    } else {
        b
    };
    (a / d).clamp(-1e4, 1e4)
}

/// Application d'un op unaire/binaire. `b` est ignoré pour les unaires.
#[inline]
pub fn apply(op: Op, a: f64, b: f64) -> f64 {
    use Op::*;
    match op {
        Add => a + b,
        Sub => a - b,
        Mul => a * b,
        Pdiv => pdiv(a, b),
        Max => {
            if a > b {
                a
            } else {
                b
            }
        }
        Min => {
            if a < b {
                a
            } else {
                b
            }
        }
        Relu => {
            if a > 0.0 {
                a
            } else {
                0.0
            }
        }
        Abs => a.abs(),
        Neg => -a,
        Sq => a * a,
        Cube => a * a * a,
        Sqrt => a.abs().sqrt(),
        Exp => a.clamp(-50.0, 50.0).exp(),
        Sin => a.sin(),
        Cos => a.cos(),
        Log => a.max(1e-30).ln(),
        Atan => a.atan(),
        Asin => a.clamp(-1.0, 1.0).asin(),
        Tanh => a.tanh(),
        Acos => a.clamp(-1.0, 1.0).acos(),
        Erf => erf(a),
        Var | Const => f64::NAN,
    }
}

/// Évaluation récursive — sert de référence au test de parité VM.
pub fn eval_tree(node: &Node, get: &dyn Fn(&str) -> f64) -> f64 {
    match node.op {
        Op::Var => get(&node.name),
        Op::Const => node.value,
        op => {
            let mut args = [0.0f64; 2];
            for (k, c) in node.children.iter().enumerate().take(2) {
                args[k] = eval_tree(c, get);
            }
            apply(op, args[0], args[1])
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum Instr {
    Push(f64),
    Load(usize),
    Op(Op),
}

/// Un kernel compilé : postfix + table de variables.
#[derive(Debug, Clone)]
pub struct Program {
    code: Vec<Instr>,
    /// Variables dans l'ordre de première apparition ; l'index est le slot.
    pub vars: Vec<String>,
    stack: usize,
}

impl Program {
    pub fn compile(node: &Node) -> Self {
        let mut p = Program { code: Vec::new(), vars: Vec::new(), stack: 0 };
        let mut depth = 0usize;
        p.emit(node, &mut depth);
        p
    }

    fn emit(&mut self, n: &Node, depth: &mut usize) {
        for c in &n.children {
            self.emit(c, depth);
        }
        match n.op {
            Op::Const => self.code.push(Instr::Push(n.value)),
            Op::Var => {
                let slot = match self.vars.iter().position(|v| v == &n.name) {
                    Some(i) => i,
                    None => {
                        self.vars.push(n.name.clone());
                        self.vars.len() - 1
                    }
                };
                self.code.push(Instr::Load(slot));
            }
            op => self.code.push(Instr::Op(op)),
        }
        *depth += 1;
        if *depth > self.stack {
            self.stack = *depth;
        }
    }

    /// Nombre d'instructions.
    pub fn len(&self) -> usize {
        self.code.len()
    }

    pub fn is_empty(&self) -> bool {
        self.code.is_empty()
    }

    /// Profondeur de pile max — borne la taille du scratch.
    pub fn stack_depth(&self) -> usize {
        self.stack
    }

    /// Slot d'une variable, pour associer `--set nom=valeur` aux entrées.
    pub fn slot_of(&self, name: &str) -> Option<usize> {
        self.vars.iter().position(|v| v == name)
    }

    /// Évaluation scalaire. `scope` est indexé par slot.
    #[inline]
    pub fn eval(&self, scope: &[f64]) -> f64 {
        debug_assert!(self.stack <= 64, "arbre plus profond que le scratch scalaire");
        let mut st = [0.0f64; 64];
        let mut top = 0usize;
        for ins in &self.code {
            match *ins {
                Instr::Push(v) => {
                    st[top] = v;
                    top += 1;
                }
                Instr::Load(i) => {
                    st[top] = scope.get(i).copied().unwrap_or(0.0);
                    top += 1;
                }
                Instr::Op(op) => {
                    let ar = arity(op);
                    let a = st[top - ar];
                    let b = if ar == 2 { st[top - 1] } else { a };
                    top -= ar;
                    st[top] = apply(op, a, b);
                    top += 1;
                }
            }
        }
        st[0]
    }

    /// Évaluation vectorielle : `inputs[slot]` doit avoir `out.len()` éléments.
    pub fn run_into(&self, inputs: &[&[f64]], out: &mut [f64]) -> Result<(), String> {
        let n = out.len();
        if inputs.len() != self.vars.len() {
            return Err(format!(
                "kernel attend {} variable(s) [{}], reçu {}",
                self.vars.len(),
                self.vars.join(", "),
                inputs.len()
            ));
        }
        for (i, slice) in inputs.iter().enumerate() {
            if slice.len() != n {
                return Err(format!(
                    "variable #{} ({}) : {} échantillons, attendu {}",
                    i,
                    self.vars.get(i).cloned().unwrap_or_else(|| "?".into()),
                    slice.len(),
                    n
                ));
            }
        }
        let mut start = 0usize;
        #[cfg(target_arch = "x86_64")]
        {
            if n >= 4 && std::is_x86_feature_detected!("avx2") && avx2::supported(&self.code) {
                // SAFETY: AVX2 was just detected at runtime and every op in the
                // program is one the vector path implements bit-exactly.
                start = unsafe { avx2::run_prefix(&self.code, inputs, out, self.stack) };
            }
        }
        self.run_scalar_into(inputs, out, start);
        Ok(())
    }

    /// Scalar VM. `start` lets the AVX2 prefix skip the rows it already wrote.
    fn run_scalar_into(&self, inputs: &[&[f64]], out: &mut [f64], start: usize) {
        let n = out.len();
        let mut st = vec![0.0f64; self.stack.max(1)];
        for row in start..n {
            let mut top = 0usize;
            for ins in &self.code {
                match *ins {
                    Instr::Push(v) => {
                        st[top] = v;
                        top += 1;
                    }
                    Instr::Load(i) => {
                        st[top] = inputs[i][row];
                        top += 1;
                    }
                    Instr::Op(op) => {
                        let ar = arity(op);
                        let a = st[top - ar];
                        let b = if ar == 2 { st[top - 1] } else { a };
                        top -= ar;
                        st[top] = apply(op, a, b);
                        top += 1;
                    }
                }
            }
            out[row] = st[0];
        }
    }

    /// Variante pratique : entrées en slices indexées par slot.
    pub fn run_vec(&self, inputs: &[Vec<f64>]) -> Result<Vec<f64>, String> {
        let n = inputs.first().map(|v| v.len()).unwrap_or(0);
        let mut out = vec![0.0f64; n];
        let borrowed: Vec<&[f64]> = inputs.iter().map(|v| v.as_slice()).collect();
        self.run_into(&borrowed, &mut out)?;
        Ok(out)
    }
}

// ---------------------------------------------------------------- AVX2 lane
/// 4-lane f64 path over the same postfix VM. Every supported op is
/// BIT-EXACT with the scalar `apply` (same IEEE semantics, same NaN rules),
/// so a program either runs fully vectorised or not at all: transcendental
/// ops fall back to the scalar path instead of being approximated.
#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::{Instr, Op};
    use std::arch::x86_64::*;

    /// Ops the vector lane reproduces bit-exactly.
    pub fn supports(op: Op) -> bool {
        use Op::*;
        matches!(op, Add | Sub | Mul | Pdiv | Max | Min | Relu | Abs | Neg | Sq | Cube | Sqrt)
    }

    pub fn supported(code: &[Instr]) -> bool {
        code.iter().all(|ins| match ins {
            Instr::Op(op) => supports(*op),
            _ => true,
        })
    }

    #[inline]
    unsafe fn apply4(op: Op, a: __m256d, b: __m256d) -> __m256d {
        use Op::*;
        let sign = _mm256_set1_pd(-0.0);
        match op {
            Add => _mm256_add_pd(a, b),
            Sub => _mm256_sub_pd(a, b),
            Mul => _mm256_mul_pd(a, b),
            Neg => _mm256_xor_pd(a, sign),
            Abs => _mm256_andnot_pd(sign, a),
            // if a > 0 { a } else { 0 } - MAXPD returns the second operand on NaN
            Relu => _mm256_max_pd(a, _mm256_setzero_pd()),
            Sq => _mm256_mul_pd(a, a),
            Cube => _mm256_mul_pd(_mm256_mul_pd(a, a), a),
            Sqrt => _mm256_sqrt_pd(_mm256_andnot_pd(sign, a)),
            // if a > b { a } else { b } == MAXPD/MINPD, NaN rules included
            Max => _mm256_max_pd(a, b),
            Min => _mm256_min_pd(a, b),
            Pdiv => {
                let lo = _mm256_set1_pd(-1e-4);
                let hi = _mm256_set1_pd(1e-4);
                // d = if b > -1e-4 && b < 1e-4 { if b >= 0 { 1e-4 } else { -1e-4 } } else { b }
                let inside = _mm256_and_pd(
                    _mm256_cmp_pd(b, hi, _CMP_LT_OQ),
                    _mm256_cmp_pd(b, lo, _CMP_GT_OQ),
                );
                let nonneg = _mm256_cmp_pd(b, _mm256_setzero_pd(), _CMP_GE_OQ);
                let mag = _mm256_blendv_pd(lo, hi, nonneg);
                let d = _mm256_blendv_pd(b, mag, inside);
                let q = _mm256_div_pd(a, d);
                // f64::clamp: NaN in -> NaN out; else clamped to [-1e4, 1e4]
                let clamped = _mm256_min_pd(_mm256_max_pd(q, _mm256_set1_pd(-1e4)), _mm256_set1_pd(1e4));
                let nan = _mm256_cmp_pd(q, q, _CMP_UNORD_Q);
                _mm256_blendv_pd(clamped, q, nan)
            }
            _ => unreachable!("op not supported by the AVX2 lane"),
        }
    }

    /// Vectorised prefix: writes `floor(n/4)*4` rows, returns how many.
    ///
    /// # Safety
    /// Caller must have checked `is_x86_feature_detected!("avx2")` and
    /// [`supported`] for this code.
    #[target_feature(enable = "avx2")]
    pub unsafe fn run_prefix(code: &[Instr], inputs: &[&[f64]], out: &mut [f64], stack: usize) -> usize {
        let n = out.len();
        let rows = n / 4 * 4;
        if rows == 0 {
            return 0;
        }
        let mut st = vec![_mm256_setzero_pd(); stack.max(1)];
        let mut row = 0;
        while row < rows {
            let mut top = 0usize;
            for ins in code {
                match *ins {
                    Instr::Push(v) => {
                        st[top] = _mm256_set1_pd(v);
                        top += 1;
                    }
                    Instr::Load(i) => {
                        st[top] = _mm256_loadu_pd(inputs[i].as_ptr().add(row));
                        top += 1;
                    }
                    Instr::Op(op) => {
                        let ar = crate::ir::arity(op);
                        let a = st[top - ar];
                        let b = if ar == 2 { st[top - 1] } else { a };
                        top -= ar;
                        st[top] = apply4(op, a, b);
                        top += 1;
                    }
                }
            }
            _mm256_storeu_pd(out.as_mut_ptr().add(row), st[0]);
            row += 4;
        }
        rows
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::Node;

    /// Deterministic LCG so the gate is reproducible.
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> f64 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn pick<T: Copy>(&mut self, xs: &[T]) -> T {
            xs[(self.next() * xs.len() as f64) as usize % xs.len()]
        }
    }

    const ALGEBRAIC: [Op; 12] = [
        Op::Add, Op::Sub, Op::Mul, Op::Pdiv, Op::Max, Op::Min, Op::Relu, Op::Abs, Op::Neg, Op::Sq, Op::Cube, Op::Sqrt,
    ];

    fn random_tree(rng: &mut Lcg, depth: usize) -> Node {
        if depth == 0 || rng.next() < 0.3 {
            return if rng.next() < 0.7 {
                Node::var(if rng.next() < 0.6 { "x" } else { "y" })
            } else {
                Node::constant((rng.next() - 0.5) * 8.0)
            };
        }
        let op = rng.pick(&ALGEBRAIC);
        let ar = crate::ir::arity(op);
        let children = (0..ar).map(|_| random_tree(rng, depth - 1)).collect();
        Node::new(op, children)
    }

    /// Values that break naive SIMD: NaN, +-inf, +-0, subnormals, extremes.
    const EDGE: [f64; 10] = [
        0.0,
        -0.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        5e-324,
        -5e-324,
        1e-300,
        1e300,
        -1e300,
    ];

    #[test]
    fn avx2_matches_scalar_bit_exact() {
        let mut rng = Lcg(0x5eed);
        for trial in 0..300 {
            let node = random_tree(&mut rng, 4);
            let prog = Program::compile(&node);
            if !prog.code.iter().all(|ins| match ins {
                Instr::Op(op) => avx2::supports(*op),
                _ => true,
            }) {
                continue;
            }
            let n = 1 + trial % 17;
            let mut xs = vec![0.0f64; n];
            let mut ys = vec![0.0f64; n];
            for i in 0..n {
                xs[i] = if i < EDGE.len() { EDGE[i] } else { (rng.next() - 0.5) * 2000.0 };
                ys[i] = if i < EDGE.len() { EDGE[EDGE.len() - 1 - i] } else { (rng.next() - 0.5) * 1e-3 };
            }
            let inputs: Vec<&[f64]> = match prog.vars.len() {
                0 => vec![],
                1 => vec![&xs],
                _ => vec![&xs, &ys],
            };
            let mut scalar = vec![0.0f64; n];
            prog.run_scalar_into(&inputs, &mut scalar, 0);
            let mut fast = vec![0.0f64; n];
            prog.run_into(&inputs, &mut fast).unwrap();
            for i in 0..n {
                assert_eq!(
                    scalar[i].to_bits(),
                    fast[i].to_bits(),
                    "trial {trial} row {i}: scalar {:#x} != simd {:#x}",
                    scalar[i].to_bits(),
                    fast[i].to_bits()
                );
            }
        }
    }

    #[test]
    fn transcendental_programs_stay_scalar() {
        let node = Node::new(Op::Exp, vec![Node::var("x")]);
        let prog = Program::compile(&node);
        assert!(!avx2::supported(&prog.code), "exp must not enter the AVX2 lane (no approximation allowed)");
        let inputs: [&[f64]; 1] = [&[0.0, 1.0, -1.0, 2.0]];
        let mut out = vec![0.0; 4];
        prog.run_into(&inputs, &mut out).unwrap();
        for (i, x) in [0.0f64, 1.0, -1.0, 2.0].iter().enumerate() {
            assert_eq!(out[i], apply(Op::Exp, *x, *x));
        }
    }
}
