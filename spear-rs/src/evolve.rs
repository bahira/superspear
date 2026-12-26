//! Multi-threaded zero-alloc RPN genetic programming engine (`spear evolve`).
//!
//! Zero external crates beyond `serde` / `serde_json`. Uses `std::thread::scope`
//! to run deterministic island evolution with Keijzer affine linear scaling,
//! variance-normalized `-(nmse + 0.05 * nlinf)` fitness, fast NSGA-II
//! selection, constant folding, and coordinate-descent constant refinement.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::eval::{apply, pdiv};
use crate::ir::{arity, is_transcendental, op_cost, Node, Op};

#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EvolveRequest {
    pub variables: Vec<String>,
    #[serde(default = "default_ops")]
    pub ops: Vec<Op>,
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    #[serde(default = "default_pop")]
    pub population_size: usize,
    #[serde(default = "default_gens")]
    pub generations: usize,
    #[serde(default = "default_const_range")]
    pub const_range: [f64; 2],
    #[serde(default = "default_trans_cost")]
    pub transcendental_cost: i64,
    #[serde(default = "default_seed")]
    pub seed: u64,
    /// Column-major input arrays, one slice per variable (`x.len() == variables.len()`).
    pub x: Vec<Vec<f64>>,
    /// Target values (`y.len() == rows`).
    pub y: Vec<f64>,
    #[serde(default)]
    pub threads: usize,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EvolveResponse {
    pub best: Node,
    pub front: Vec<Node>,
    pub best_fitness: f64,
    pub best_mse: f64,
    pub best_r2: f64,
    pub best_cost: i64,
    pub generations_used: usize,
    pub duration_ms: f64,
    pub threads: usize,
}

fn default_ops() -> Vec<Op> {
    vec![
        Op::Add, Op::Sub, Op::Mul, Op::Pdiv, Op::Relu, Op::Abs, Op::Neg,
        Op::Sq, Op::Cube, Op::Sqrt, Op::Max, Op::Min,
        Op::Exp, Op::Sin, Op::Cos, Op::Log, Op::Atan, Op::Asin, Op::Tanh, Op::Acos, Op::Erf,
    ]
}
fn default_max_depth() -> usize { 5 }
fn default_pop() -> usize { 120 }
fn default_gens() -> usize { 60 }
fn default_const_range() -> [f64; 2] { [-5.0, 5.0] }
fn default_trans_cost() -> i64 { 20 }
fn default_seed() -> u64 { 0x5EED_CAFE_BABE_1234 }

// ---------------------------------------------------------------------------
// Fast deterministic PRNG (xorshift64*)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    #[inline]
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn range(&mut self, n: usize) -> usize {
        if n <= 1 { 0 } else { (self.next_u64() as usize) % n }
    }
    #[inline]
    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }
}

// ---------------------------------------------------------------------------
// Zero-alloc vectorized RPN evaluator (column-major stack buffers)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum RpnOp {
    Const(f64),
    Var(usize),
    Fn(Op),
}

struct Scratch {
    stack: Vec<Vec<f64>>,
    const_flag: Vec<bool>,
    const_val: Vec<f64>,
    code: Vec<RpnOp>,
    rows: usize,
}

impl Scratch {
    fn new(rows: usize) -> Self {
        Scratch {
            stack: (0..16).map(|_| vec![0.0; rows]).collect(),
            const_flag: vec![false; 16],
            const_val: vec![0.0; 16],
            code: Vec::with_capacity(64),
            rows,
        }
    }

    #[inline]
    fn ensure_depth(&mut self, d: usize) {
        while self.stack.len() <= d {
            self.stack.push(vec![0.0; self.rows]);
            self.const_flag.push(false);
            self.const_val.push(0.0);
        }
    }

    fn compile(&mut self, node: &Node, vars: &[String]) {
        self.code.clear();
        let mut stack_nodes: Vec<(&Node, bool)> = vec![(node, false)];
        while let Some((nd, visited)) = stack_nodes.pop() {
            if visited || nd.children.is_empty() {
                match nd.op {
                    Op::Const => self.code.push(RpnOp::Const(nd.value)),
                    Op::Var => {
                        let idx = vars.iter().position(|v| v == &nd.name).unwrap_or(0);
                        self.code.push(RpnOp::Var(idx));
                    }
                    op => self.code.push(RpnOp::Fn(op)),
                }
            } else {
                stack_nodes.push((nd, true));
                for c in nd.children.iter().rev() {
                    stack_nodes.push((c, false));
                }
            }
        }
    }

    /// Evaluate compiled program into a slice reference (returns `Err` if non-finite).
    fn eval_into(&mut self, node: &Node, vars: &[String], x: &[Vec<f64>]) -> Option<(f64, bool, usize)> {
        self.compile(node, vars);
        let n = self.rows;
        let mut sp = 0usize;
        // Track whether each stack slot holds a borrowed var column index via `var_ref`
        // (encoded as `usize::MAX` if materialized in `self.stack[slot]`).
        let mut var_slot = [usize::MAX; 32];
        let mut depth_cap = self.stack.len();
        for ci in 0..self.code.len() {
            match self.code[ci] {
                RpnOp::Const(v) => {
                    if sp >= depth_cap {
                        self.ensure_depth(sp + 4);
                        depth_cap = self.stack.len();
                    }
                    self.const_flag[sp] = true;
                    self.const_val[sp] = v;
                    if sp < 32 { var_slot[sp] = usize::MAX; }
                    sp += 1;
                }
                RpnOp::Var(vi) => {
                    if sp >= depth_cap {
                        self.ensure_depth(sp + 4);
                        depth_cap = self.stack.len();
                    }
                    self.const_flag[sp] = false;
                    if sp < 32 {
                        var_slot[sp] = vi;
                    } else {
                        self.stack[sp][..n].copy_from_slice(&x[vi][..n]);
                    }
                    sp += 1;
                }
                RpnOp::Fn(op) => {
                    let ar = arity(op);
                    if ar == 1 {
                        let s = sp - 1;
                        if self.const_flag[s] {
                            let v = apply(op, self.const_val[s], 0.0);
                            if !v.is_finite() { return None; }
                            self.const_val[s] = v;
                        } else {
                            let src_vi = if s < 32 { var_slot[s] } else { usize::MAX };
                            let dst = &mut self.stack[s][..n];
                            if src_vi != usize::MAX {
                                let src = &x[src_vi][..n];
                                apply_unary_slice(op, src, dst);
                                var_slot[s] = usize::MAX;
                            } else {
                                apply_unary_inplace(op, dst);
                            }
                        }
                    } else {
                        let sa = sp - 2;
                        let sb = sp - 1;
                        let ca = self.const_flag[sa];
                        let cb = self.const_flag[sb];
                        if ca && cb {
                            let v = apply(op, self.const_val[sa], self.const_val[sb]);
                            if !v.is_finite() { return None; }
                            self.const_val[sa] = v;
                            self.const_flag[sa] = true;
                            if sa < 32 { var_slot[sa] = usize::MAX; }
                        } else if ca {
                            let cv = self.const_val[sa];
                            let b_vi = if sb < 32 { var_slot[sb] } else { usize::MAX };
                            let (left, right) = self.stack.split_at_mut(sb);
                            let dst = &mut left[sa][..n];
                            if b_vi != usize::MAX {
                                apply_bin_cs(op, cv, &x[b_vi][..n], dst);
                            } else {
                                apply_bin_cs(op, cv, &right[0][..n], dst);
                            }
                            self.const_flag[sa] = false;
                            if sa < 32 { var_slot[sa] = usize::MAX; }
                        } else if cb {
                            let cv = self.const_val[sb];
                            let a_vi = if sa < 32 { var_slot[sa] } else { usize::MAX };
                            let dst = &mut self.stack[sa][..n];
                            if a_vi != usize::MAX {
                                apply_bin_sc(op, &x[a_vi][..n], cv, dst);
                                var_slot[sa] = usize::MAX;
                            } else {
                                apply_bin_sc_inplace(op, dst, cv);
                            }
                            self.const_flag[sa] = false;
                        } else {
                            let a_vi = if sa < 32 { var_slot[sa] } else { usize::MAX };
                            let b_vi = if sb < 32 { var_slot[sb] } else { usize::MAX };
                            let (left, right) = self.stack.split_at_mut(sb);
                            let dst = &mut left[sa][..n];
                            match (a_vi != usize::MAX, b_vi != usize::MAX) {
                                (true, true) => {
                                    apply_bin_ss(op, &x[a_vi][..n], &x[b_vi][..n], dst);
                                    var_slot[sa] = usize::MAX;
                                }
                                (true, false) => {
                                    apply_bin_ss(op, &x[a_vi][..n], &right[0][..n], dst);
                                    var_slot[sa] = usize::MAX;
                                }
                                (false, true) => {
                                    apply_bin_ss_inplace(op, dst, &x[b_vi][..n]);
                                }
                                (false, false) => {
                                    apply_bin_ss_inplace(op, dst, &right[0][..n]);
                                }
                            }
                            self.const_flag[sa] = false;
                        }
                        sp -= 1;
                    }
                }
            }
        }
        if self.const_flag[0] {
            Some((self.const_val[0], true, usize::MAX))
        } else {
            Some((0.0, false, var_slot[0]))
        }
    }
}

#[inline]
fn apply_unary_slice(op: Op, src: &[f64], dst: &mut [f64]) {
    match op {
        Op::Neg => for (d, &a) in dst.iter_mut().zip(src) { *d = -a; },
        Op::Abs => for (d, &a) in dst.iter_mut().zip(src) { *d = a.abs(); },
        Op::Sq => for (d, &a) in dst.iter_mut().zip(src) { *d = a * a; },
        Op::Cube => for (d, &a) in dst.iter_mut().zip(src) { *d = a * a * a; },
        Op::Relu => for (d, &a) in dst.iter_mut().zip(src) { *d = if a > 0.0 { a } else { 0.0 }; },
        Op::Sqrt => for (d, &a) in dst.iter_mut().zip(src) { *d = a.abs().sqrt(); },
        Op::Exp => for (d, &a) in dst.iter_mut().zip(src) { *d = a.clamp(-50.0, 50.0).exp(); },
        Op::Sin => for (d, &a) in dst.iter_mut().zip(src) { *d = a.sin(); },
        Op::Cos => for (d, &a) in dst.iter_mut().zip(src) { *d = a.cos(); },
        Op::Log => for (d, &a) in dst.iter_mut().zip(src) { *d = a.max(1e-30).ln(); },
        Op::Atan => for (d, &a) in dst.iter_mut().zip(src) { *d = a.atan(); },
        Op::Asin => for (d, &a) in dst.iter_mut().zip(src) { *d = a.clamp(-1.0, 1.0).asin(); },
        Op::Tanh => for (d, &a) in dst.iter_mut().zip(src) { *d = a.tanh(); },
        Op::Acos => for (d, &a) in dst.iter_mut().zip(src) { *d = a.clamp(-1.0, 1.0).acos(); },
        Op::Erf => for (d, &a) in dst.iter_mut().zip(src) { *d = crate::eval::erf(a); },
        _ => for (d, &a) in dst.iter_mut().zip(src) { *d = apply(op, a, 0.0); },
    }
}

#[inline]
fn apply_unary_inplace(op: Op, dst: &mut [f64]) {
    match op {
        Op::Neg => for d in dst { *d = -*d; },
        Op::Abs => for d in dst { *d = d.abs(); },
        Op::Sq => for d in dst { let a = *d; *d = a * a; },
        Op::Cube => for d in dst { let a = *d; *d = a * a * a; },
        Op::Relu => for d in dst { if *d <= 0.0 { *d = 0.0; } },
        Op::Sqrt => for d in dst { *d = d.abs().sqrt(); },
        Op::Exp => for d in dst { *d = d.clamp(-50.0, 50.0).exp(); },
        Op::Sin => for d in dst { *d = d.sin(); },
        Op::Cos => for d in dst { *d = d.cos(); },
        Op::Log => for d in dst { *d = d.max(1e-30).ln(); },
        Op::Atan => for d in dst { *d = d.atan(); },
        Op::Asin => for d in dst { *d = d.clamp(-1.0, 1.0).asin(); },
        Op::Tanh => for d in dst { *d = d.tanh(); },
        Op::Acos => for d in dst { *d = d.clamp(-1.0, 1.0).acos(); },
        Op::Erf => for d in dst { *d = crate::eval::erf(*d); },
        _ => for d in dst { *d = apply(op, *d, 0.0); },
    }
}

#[inline]
fn apply_bin_ss(op: Op, a: &[f64], b: &[f64], dst: &mut [f64]) {
    match op {
        Op::Add => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = x + y; },
        Op::Sub => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = x - y; },
        Op::Mul => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = x * y; },
        Op::Pdiv => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = pdiv(x, y); },
        Op::Max => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = if x > y { x } else { y }; },
        Op::Min => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = if x < y { x } else { y }; },
        _ => for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) { *d = apply(op, x, y); },
    }
}

#[inline]
fn apply_bin_ss_inplace(op: Op, dst: &mut [f64], b: &[f64]) {
    match op {
        Op::Add => for (d, &y) in dst.iter_mut().zip(b) { *d += y; },
        Op::Sub => for (d, &y) in dst.iter_mut().zip(b) { *d -= y; },
        Op::Mul => for (d, &y) in dst.iter_mut().zip(b) { *d *= y; },
        Op::Pdiv => for (d, &y) in dst.iter_mut().zip(b) { *d = pdiv(*d, y); },
        Op::Max => for (d, &y) in dst.iter_mut().zip(b) { if y > *d { *d = y; } },
        Op::Min => for (d, &y) in dst.iter_mut().zip(b) { if y < *d { *d = y; } },
        _ => for (d, &y) in dst.iter_mut().zip(b) { *d = apply(op, *d, y); },
    }
}

#[inline]
fn apply_bin_cs(op: Op, c: f64, b: &[f64], dst: &mut [f64]) {
    match op {
        Op::Add => for (d, &y) in dst.iter_mut().zip(b) { *d = c + y; },
        Op::Sub => for (d, &y) in dst.iter_mut().zip(b) { *d = c - y; },
        Op::Mul => for (d, &y) in dst.iter_mut().zip(b) { *d = c * y; },
        Op::Pdiv => for (d, &y) in dst.iter_mut().zip(b) { *d = pdiv(c, y); },
        Op::Max => for (d, &y) in dst.iter_mut().zip(b) { *d = if c > y { c } else { y }; },
        Op::Min => for (d, &y) in dst.iter_mut().zip(b) { *d = if c < y { c } else { y }; },
        _ => for (d, &y) in dst.iter_mut().zip(b) { *d = apply(op, c, y); },
    }
}

#[inline]
fn apply_bin_sc(op: Op, a: &[f64], c: f64, dst: &mut [f64]) {
    match op {
        Op::Add => for (d, &x) in dst.iter_mut().zip(a) { *d = x + c; },
        Op::Sub => for (d, &x) in dst.iter_mut().zip(a) { *d = x - c; },
        Op::Mul => for (d, &x) in dst.iter_mut().zip(a) { *d = x * c; },
        Op::Pdiv => for (d, &x) in dst.iter_mut().zip(a) { *d = pdiv(x, c); },
        Op::Max => for (d, &x) in dst.iter_mut().zip(a) { *d = if x > c { x } else { c }; },
        Op::Min => for (d, &x) in dst.iter_mut().zip(a) { *d = if x < c { x } else { c }; },
        _ => for (d, &x) in dst.iter_mut().zip(a) { *d = apply(op, x, c); },
    }
}

#[inline]
fn apply_bin_sc_inplace(op: Op, dst: &mut [f64], c: f64) {
    match op {
        Op::Add => for d in dst { *d += c; },
        Op::Sub => for d in dst { *d -= c; },
        Op::Mul => for d in dst { *d *= c; },
        Op::Pdiv => for d in dst { *d = pdiv(*d, c); },
        Op::Max => for d in dst { if c > *d { *d = c; } },
        Op::Min => for d in dst { if c < *d { *d = c; } },
        _ => for d in dst { *d = apply(op, *d, c); },
    }
}

// ---------------------------------------------------------------------------
// Tree helpers, simplification, cost
// ---------------------------------------------------------------------------

fn node_size(n: &Node) -> usize {
    1 + n.children.iter().map(node_size).sum::<usize>()
}

fn node_depth(n: &Node) -> usize {
    if n.children.is_empty() { 1 } else { 1 + n.children.iter().map(node_depth).max().unwrap_or(0) }
}

fn node_cost(n: &Node, trans_cost: i64) -> i64 {
    let self_cost = if is_transcendental(n.op) { trans_cost } else { op_cost(n.op) };
    self_cost + n.children.iter().map(|c| node_cost(c, trans_cost)).sum::<i64>()
}

fn simplify(node: &Node) -> Node {
    let children: Vec<Node> = node.children.iter().map(simplify).collect();
    if !children.is_empty() && children.iter().all(|c| c.op == Op::Const) {
        let a = children[0].value;
        let b = children.get(1).map(|c| c.value).unwrap_or(0.0);
        let v = apply(node.op, a, b);
        if v.is_finite() {
            return Node::constant(v);
        }
    }
    match node.op {
        Op::Add => {
            if children[0].op == Op::Const && children[0].value == 0.0 { return children[1].clone(); }
            if children[1].op == Op::Const && children[1].value == 0.0 { return children[0].clone(); }
        }
        Op::Sub => {
            if children[1].op == Op::Const && children[1].value == 0.0 { return children[0].clone(); }
        }
        Op::Mul => {
            if (children[0].op == Op::Const && children[0].value == 0.0)
                || (children[1].op == Op::Const && children[1].value == 0.0)
            {
                return Node::constant(0.0);
            }
            if children[0].op == Op::Const && children[0].value == 1.0 { return children[1].clone(); }
            if children[1].op == Op::Const && children[1].value == 1.0 { return children[0].clone(); }
        }
        Op::Neg => {
            if children[0].op == Op::Neg { return children[0].children[0].clone(); }
        }
        _ => {}
    }
    Node { op: node.op, value: node.value, name: node.name.clone(), children }
}

fn fit_linear_scaling(pred: &[f64], y: &[f64], y_mean: f64) -> (f64, f64) {
    let n = pred.len() as f64;
    let mut p_sum = 0.0;
    for &p in pred { p_sum += p; }
    let p_mean = p_sum / n;
    let mut cov = 0.0;
    let mut var = 0.0;
    for (&p, &t) in pred.iter().zip(y) {
        let dp = p - p_mean;
        cov += dp * (t - y_mean);
        var += dp * dp;
    }
    if var < 1e-30 || !var.is_finite() {
        return (0.0, y_mean);
    }
    let a = cov / var;
    let b = y_mean - a * p_mean;
    (a, b)
}

fn wrap_affine(node: &Node, a: f64, b: f64) -> Node {
    let mut cur = node.clone();
    if (a - 1.0).abs() > 1e-9 {
        cur = Node::new(Op::Mul, vec![cur, Node::constant(a)]);
    }
    if b.abs() > 1e-9 {
        cur = Node::new(Op::Add, vec![cur, Node::constant(b)]);
    }
    simplify(&cur)
}

// ---------------------------------------------------------------------------
// GP operators (ramped half-and-half, crossover, mutation, NSGA-II)
// ---------------------------------------------------------------------------

fn random_tree(rng: &mut Rng, vars: &[String], ops: &[Op], const_range: [f64; 2], max_depth: usize, grow: bool) -> Node {
    if max_depth <= 1 || (grow && rng.f64() < 0.35) {
        if !vars.is_empty() && rng.f64() < 0.65 {
            return Node::var(&vars[rng.range(vars.len())]);
        }
        let v = rng.uniform(const_range[0], const_range[1]);
        return Node::constant((v * 1000.0).round() / 1000.0);
    }
    let op = ops[rng.range(ops.len())];
    let ar = arity(op);
    let children = (0..ar)
        .map(|_| random_tree(rng, vars, ops, const_range, max_depth - 1, grow))
        .collect();
    Node::new(op, children)
}

fn replace_at(root: &Node, target: usize, replacement: &Node, cursor: &mut usize) -> Node {
    let here = *cursor;
    *cursor += 1;
    if here == target {
        return replacement.clone();
    }
    let children = root.children.iter().map(|c| replace_at(c, target, replacement, cursor)).collect();
    Node { op: root.op, value: root.value, name: root.name.clone(), children }
}

fn get_at<'a>(root: &'a Node, target: usize, cursor: &mut usize) -> Option<&'a Node> {
    let here = *cursor;
    *cursor += 1;
    if here == target {
        return Some(root);
    }
    for c in &root.children {
        if let Some(found) = get_at(c, target, cursor) {
            return Some(found);
        }
    }
    None
}

fn crossover(rng: &mut Rng, a: &Node, b: &Node, max_depth: usize) -> Node {
    let sa = node_size(a);
    let sb = node_size(b);
    let ia = rng.range(sa);
    let ib = rng.range(sb);
    let mut c2 = 0;
    let sub = match get_at(b, ib, &mut c2) {
        Some(s) => s,
        None => return a.clone(),
    };
    let mut c1 = 0;
    let child = replace_at(a, ia, sub, &mut c1);
    if node_depth(&child) <= max_depth + 2 && node_size(&child) <= 64 {
        child
    } else {
        a.clone()
    }
}

fn mutate_constants(rng: &mut Rng, node: &Node, scale: f64) -> Node {
    if node.op == Op::Const {
        let delta = (rng.f64() * 2.0 - 1.0) * scale;
        return Node::constant(node.value + delta);
    }
    let children = node.children.iter().map(|c| mutate_constants(rng, c, scale)).collect();
    Node { op: node.op, value: node.value, name: node.name.clone(), children }
}

fn mutate(rng: &mut Rng, node: &Node, vars: &[String], ops: &[Op], const_range: [f64; 2], max_depth: usize) -> Node {
    let r = rng.f64();
    if r < 0.45 {
        return mutate_constants(rng, node, 0.35);
    }
    if r < 0.80 {
        let sz = node_size(node);
        let idx = rng.range(sz);
        let sub = random_tree(rng, vars, ops, const_range, 3, true);
        let mut c = 0;
        let out = replace_at(node, idx, &sub, &mut c);
        if node_depth(&out) <= max_depth + 2 && node_size(&out) <= 64 {
            return out;
        }
        return node.clone();
    }
    // point op mutation
    let sz = node_size(node);
    let idx = rng.range(sz);
    let mut c = 0;
    if let Some(sub) = get_at(node, idx, &mut c) {
        let ar = arity(sub.op);
        if ar > 0 {
            let candidates: Vec<Op> = ops.iter().copied().filter(|&o| arity(o) == ar).collect();
            if !candidates.is_empty() {
                let new_op = candidates[rng.range(candidates.len())];
                let rep = Node::new(new_op, sub.children.clone());
                let mut c2 = 0;
                return replace_at(node, idx, &rep, &mut c2);
            }
        }
    }
    node.clone()
}

#[derive(Clone)]
struct Ind {
    node: Node,
    fitness: f64, // higher is better: -(nmse + 0.05 * nlinf)
    size: f64,
    rank: usize,
    crowd: f64,
}

fn eval_scaled_fitness(
    node: &Node,
    vars: &[String],
    x: &[Vec<f64>],
    y: &[f64],
    y_mean: f64,
    y_var: f64,
    y_std: f64,
    sc: &mut Scratch,
) -> f64 {
    let n = y.len();
    let (cval, is_const, v_idx) = match sc.eval_into(node, vars, x) {
        Some(t) => t,
        None => return -1e9,
    };
    if is_const {
        if !cval.is_finite() { return -1e9; }
        // Constant has variance 0 → normalized MSE = 1.0 + max|y - mean|/std
        let mut li = 0.0f64;
        for &t in y {
            let e = (t - y_mean).abs();
            if e > li { li = e; }
        }
        return -(1.0 + 0.05 * (li / y_std));
    }
    let pred: &[f64] = if v_idx != usize::MAX { &x[v_idx][..n] } else { &sc.stack[0][..n] };
    for &p in pred {
        if !p.is_finite() { return -1e9; }
    }
    let (a, b) = fit_linear_scaling(pred, y, y_mean);
    if !a.is_finite() || !b.is_finite() || a.abs() > 1e6 || b.abs() > 1e6 {
        return -1e9;
    }
    let mut se = 0.0;
    let mut li = 0.0;
    for (&p, &t) in pred.iter().zip(y) {
        let sv = a * p + b;
        if !sv.is_finite() { return -1e9; }
        let e = sv - t;
        se += e * e;
        let ae = e.abs();
        if ae > li { li = ae; }
    }
    let nmse = (se / n as f64) / y_var;
    let nlinf = li / y_std;
    if !nmse.is_finite() || !nlinf.is_finite() { -1e9 } else { -(nmse + 0.05 * nlinf) }
}

fn eval_direct_loss(
    node: &Node,
    vars: &[String],
    x: &[Vec<f64>],
    y: &[f64],
    y_var: f64,
    y_std: f64,
    sc: &mut Scratch,
) -> (f64, f64, f64) {
    let n = y.len();
    let (cval, is_const, v_idx) = match sc.eval_into(node, vars, x) {
        Some(t) => t,
        None => return (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY),
    };
    let mut se = 0.0;
    let mut li = 0.0;
    if is_const {
        if !cval.is_finite() { return (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY); }
        for &t in y {
            let e = cval - t;
            se += e * e;
            let ae = e.abs();
            if ae > li { li = ae; }
        }
    } else {
        let pred: &[f64] = if v_idx != usize::MAX { &x[v_idx][..n] } else { &sc.stack[0][..n] };
        for (&p, &t) in pred.iter().zip(y) {
            if !p.is_finite() { return (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY); }
            let e = p - t;
            se += e * e;
            let ae = e.abs();
            if ae > li { li = ae; }
        }
    }
    let mse = se / n as f64;
    let r2 = 1.0 - mse / y_var;
    let loss = mse / y_var + 0.05 * (li / y_std);
    (loss, mse, r2)
}

fn collect_const_ptrs(node: &mut Node, out: &mut Vec<*mut f64>) {
    if node.op == Op::Const {
        out.push(&mut node.value as *mut f64);
        return;
    }
    for c in &mut node.children {
        collect_const_ptrs(c, out);
    }
}

fn refine_constants(
    node: &Node,
    vars: &[String],
    x: &[Vec<f64>],
    y: &[f64],
    y_var: f64,
    y_std: f64,
    sc: &mut Scratch,
    iters: usize,
) -> (Node, f64, f64, f64) {
    let mut cur = node.clone();
    let (mut best_loss, mut best_mse, mut best_r2) = eval_direct_loss(&cur, vars, x, y, y_var, y_std, sc);
    let n_consts = {
        let mut tmp = cur.clone();
        let mut ptrs = Vec::new();
        collect_const_ptrs(&mut tmp, &mut ptrs);
        ptrs.len()
    };
    if n_consts == 0 {
        return (cur, best_loss, best_mse, best_r2);
    }
    let mut step = 0.25f64;
    for _ in 0..iters {
        let mut improved = false;
        for ci in 0..n_consts {
            let orig = {
                let mut ptrs = Vec::new();
                collect_const_ptrs(&mut cur, &mut ptrs);
                unsafe { *ptrs[ci] }
            };
            let delta = (orig.abs().max(1.0)) * step;
            let mut c_improved = false;
            for dir in [1.0, -1.0] {
                {
                    let mut ptrs = Vec::new();
                    collect_const_ptrs(&mut cur, &mut ptrs);
                    unsafe { *ptrs[ci] = orig + dir * delta; }
                }
                let (l, m, r) = eval_direct_loss(&cur, vars, x, y, y_var, y_std, sc);
                if l < best_loss - 1e-12 {
                    best_loss = l;
                    best_mse = m;
                    best_r2 = r;
                    c_improved = true;
                    improved = true;
                    break;
                }
            }
            if !c_improved {
                let mut ptrs = Vec::new();
                collect_const_ptrs(&mut cur, &mut ptrs);
                unsafe { *ptrs[ci] = orig; }
            }
        }
        if !improved {
            step *= 0.5;
            if step < 1e-5 { break; }
        }
    }
    (cur, best_loss, best_mse, best_r2)
}

fn non_dominated_sort(pop: &mut [Ind]) {
    let n = pop.len();
    let mut dom_count = vec![0usize; n];
    let mut dominates: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut fronts: Vec<Vec<usize>> = vec![Vec::new()];

    for i in 0..n {
        for j in (i + 1)..n {
            let i_dom_j = pop[i].fitness >= pop[j].fitness
                && pop[i].size <= pop[j].size
                && (pop[i].fitness > pop[j].fitness || pop[i].size < pop[j].size);
            let j_dom_i = pop[j].fitness >= pop[i].fitness
                && pop[j].size <= pop[i].size
                && (pop[j].fitness > pop[i].fitness || pop[j].size < pop[i].size);
            if i_dom_j {
                dominates[i].push(j);
                dom_count[j] += 1;
            } else if j_dom_i {
                dominates[j].push(i);
                dom_count[i] += 1;
            }
        }
        if dom_count[i] == 0 {
            pop[i].rank = 0;
            fronts[0].push(i);
        }
    }
    let mut fi = 0;
    while !fronts[fi].is_empty() {
        let mut next = Vec::new();
        for &i in &fronts[fi] {
            for &j in &dominates[i] {
                dom_count[j] -= 1;
                if dom_count[j] == 0 {
                    pop[j].rank = fi + 1;
                    next.push(j);
                }
            }
        }
        fi += 1;
        fronts.push(next);
    }
    // Crowding distance
    for ind in pop.iter_mut() { ind.crowd = 0.0; }
    for front in &fronts {
        if front.len() <= 2 {
            for &i in front { pop[i].crowd = f64::INFINITY; }
            continue;
        }
        let mut order = front.clone();
        order.sort_by(|&a, &b| pop[a].fitness.partial_cmp(&pop[b].fitness).unwrap_or(std::cmp::Ordering::Equal));
        let fmin = pop[order[0]].fitness;
        let fmax = pop[order[order.len() - 1]].fitness;
        pop[order[0]].crowd = f64::INFINITY;
        pop[order[order.len() - 1]].crowd = f64::INFINITY;
        if fmax - fmin > 1e-18 {
            for k in 1..(order.len() - 1) {
                pop[order[k]].crowd += (pop[order[k + 1]].fitness - pop[order[k - 1]].fitness) / (fmax - fmin);
            }
        }
        order.sort_by(|&a, &b| pop[a].size.partial_cmp(&pop[b].size).unwrap_or(std::cmp::Ordering::Equal));
        let smin = pop[order[0]].size;
        let smax = pop[order[order.len() - 1]].size;
        pop[order[0]].crowd = f64::INFINITY;
        pop[order[order.len() - 1]].crowd = f64::INFINITY;
        if smax - smin > 1e-18 {
            for k in 1..(order.len() - 1) {
                pop[order[k]].crowd += (pop[order[k + 1]].size - pop[order[k - 1]].size) / (smax - smin);
            }
        }
    }
}

fn tournament(rng: &mut Rng, pop: &[Ind]) -> usize {
    let a = rng.range(pop.len());
    let b = rng.range(pop.len());
    if pop[a].rank < pop[b].rank
        || (pop[a].rank == pop[b].rank && pop[a].crowd > pop[b].crowd)
    {
        a
    } else {
        b
    }
}

fn canonical_key(n: &Node) -> String {
    match n.op {
        Op::Var => format!("v:{}", n.name),
        Op::Const => format!("c:{:.6}", n.value),
        op => {
            let mut s = format!("{:?}(", op);
            for (i, c) in n.children.iter().enumerate() {
                if i > 0 { s.push(','); }
                s.push_str(&canonical_key(c));
            }
            s.push(')');
            s
        }
    }
}

fn run_island(
    req: &EvolveRequest,
    pop_size: usize,
    y_mean: f64,
    y_var: f64,
    y_std: f64,
    seed: u64,
) -> Vec<Ind> {
    use std::collections::HashSet;
    let mut rng = Rng::new(seed);
    let mut sc = Scratch::new(req.y.len());
    let mut pop: Vec<Ind> = (0..pop_size)
        .map(|i| {
            let depth = 2 + (i % req.max_depth.saturating_sub(1).max(1));
            let node = simplify(&random_tree(&mut rng, &req.variables, &req.ops, req.const_range, depth, i % 2 == 0));
            let fitness = eval_scaled_fitness(&node, &req.variables, &req.x, &req.y, y_mean, y_var, y_std, &mut sc);
            let size = node_size(&node) as f64;
            Ind { node, fitness, size, rank: 0, crowd: 0.0 }
        })
        .collect();
    non_dominated_sort(&mut pop);

    for _gen in 0..req.generations {
        let mut combined = Vec::with_capacity(pop_size * 2);
        let mut seen: HashSet<String> = HashSet::with_capacity(pop_size * 2);
        for ind in pop.iter().cloned() {
            if seen.insert(canonical_key(&ind.node)) {
                combined.push(ind);
            }
        }
        for _ in 0..pop_size {
            let r = rng.f64();
            let raw_child = if r < 0.65 {
                let pa = tournament(&mut rng, &pop);
                let pb = tournament(&mut rng, &pop);
                crossover(&mut rng, &pop[pa].node, &pop[pb].node, req.max_depth)
            } else if r < 0.95 {
                let pa = tournament(&mut rng, &pop);
                mutate(&mut rng, &pop[pa].node, &req.variables, &req.ops, req.const_range, req.max_depth)
            } else {
                random_tree(&mut rng, &req.variables, &req.ops, req.const_range, req.max_depth, true)
            };
            let child = simplify(&raw_child);
            if !seen.insert(canonical_key(&child)) {
                continue;
            }
            let fitness = eval_scaled_fitness(&child, &req.variables, &req.x, &req.y, y_mean, y_var, y_std, &mut sc);
            let size = node_size(&child) as f64;
            combined.push(Ind { node: child, fitness, size, rank: 0, crowd: 0.0 });
        }
        // Maintain population diversity if deduplication pruned clones.
        let mut attempts = 0usize;
        while combined.len() < pop_size && attempts < pop_size * 2 {
            attempts += 1;
            let node = simplify(&random_tree(&mut rng, &req.variables, &req.ops, req.const_range, req.max_depth, true));
            if seen.insert(canonical_key(&node)) {
                let fitness = eval_scaled_fitness(&node, &req.variables, &req.x, &req.y, y_mean, y_var, y_std, &mut sc);
                let size = node_size(&node) as f64;
                combined.push(Ind { node, fitness, size, rank: 0, crowd: 0.0 });
            }
        }
        non_dominated_sort(&mut combined);
        combined.sort_by(|a, b| {
            a.rank.cmp(&b.rank)
                .then_with(|| b.crowd.partial_cmp(&a.crowd).unwrap_or(std::cmp::Ordering::Equal))
                .then_with(|| b.fitness.partial_cmp(&a.fitness).unwrap_or(std::cmp::Ordering::Equal))
        });
        combined.truncate(pop_size);
        pop = combined;
    }

    pop.sort_by(|a, b| {
        a.rank.cmp(&b.rank)
            .then_with(|| b.fitness.partial_cmp(&a.fitness).unwrap_or(std::cmp::Ordering::Equal))
    });
    let mut seen_out = HashSet::new();
    pop.into_iter()
        .filter(|i| i.rank == 0 && seen_out.insert(canonical_key(&i.node)))
        .take(12)
        .collect()
}

pub fn run_evolve(req: &EvolveRequest) -> Result<EvolveResponse, String> {
    use std::collections::HashSet;
    let t0 = Instant::now();
    let rows = req.y.len();
    if rows < 4 {
        return Err("y must contain at least 4 samples".into());
    }
    if req.x.len() != req.variables.len() {
        return Err(format!("x.len() ({}) != variables.len() ({})", req.x.len(), req.variables.len()));
    }
    for (i, col) in req.x.iter().enumerate() {
        if col.len() != rows {
            return Err(format!("x[{}].len() ({}) != y.len() ({})", i, col.len(), rows));
        }
    }
    let y_mean = req.y.iter().sum::<f64>() / rows as f64;
    let y_var = req.y.iter().map(|&t| { let d = t - y_mean; d * d }).sum::<f64>() / rows as f64;
    if y_var < 1e-24 {
        let best = Node::constant(y_mean);
        return Ok(EvolveResponse {
            best: best.clone(),
            front: vec![best],
            best_fitness: 0.0,
            best_mse: 0.0,
            best_r2: 1.0,
            best_cost: 0,
            generations_used: 0,
            duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
            threads: 1,
        });
    }
    let y_std = y_var.sqrt();
    let available = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    let threads = if req.threads > 0 { req.threads.min(16) } else { available.min(8) }.max(1);
    let pop_total = req.population_size.clamp(20, 400);
    let pop_per_island = (pop_total / threads).max(32);

    let mut fronts: Vec<Ind> = Vec::new();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|ti| {
                let seed = req.seed.wrapping_add((ti as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                s.spawn(move || run_island(req, pop_per_island, y_mean, y_var, y_std, seed))
            })
            .collect();
        for h in handles {
            if let Ok(f) = h.join() {
                fronts.extend(f);
            }
        }
    });

    if fronts.is_empty() {
        return Err("no candidates produced".into());
    }
    fronts.sort_by(|a, b| b.fitness.partial_cmp(&a.fitness).unwrap_or(std::cmp::Ordering::Equal));
    let mut seen_fronts = HashSet::new();
    fronts.retain(|ind| seen_fronts.insert(canonical_key(&ind.node)));

    let mut sc = Scratch::new(rows);
    let mut best_node = Node::constant(y_mean);
    let mut best_loss = f64::INFINITY;
    let mut best_mse = f64::INFINITY;
    let mut best_r2 = f64::NEG_INFINITY;
    let mut best_cost = i64::MAX;

    let mut out_front: Vec<Node> = Vec::new();
    let mut seen_out: HashSet<String> = HashSet::new();
    for ind in fronts.iter().take(12) {
        let (cval, is_const, v_idx) = match sc.eval_into(&ind.node, &req.variables, &req.x) {
            Some(t) => t,
            None => continue,
        };
        let wrapped = if is_const {
            Node::constant(cval)
        } else {
            let pred = if v_idx != usize::MAX { &req.x[v_idx][..rows] } else { &sc.stack[0][..rows] };
            let (a, b) = fit_linear_scaling(pred, &req.y, y_mean);
            if !a.is_finite() || !b.is_finite() || a.abs() < 1e-12 {
                Node::constant(y_mean)
            } else {
                wrap_affine(&ind.node, a, b)
            }
        };
        let (ref_node, loss, mse, r2) = refine_constants(&wrapped, &req.variables, &req.x, &req.y, y_var, y_std, &mut sc, 40);
        let ref_node = simplify(&ref_node);
        let c = node_cost(&ref_node, req.transcendental_cost);
        if seen_out.insert(canonical_key(&ref_node)) {
            out_front.push(ref_node.clone());
        }
        if loss < best_loss - 1e-12 || ((loss - best_loss).abs() <= 1e-12 && c < best_cost) {
            best_node = ref_node;
            best_loss = loss;
            best_mse = mse;
            best_r2 = r2;
            best_cost = c;
        }
        if out_front.len() >= 10 {
            break;
        }
    }

    Ok(EvolveResponse {
        best: best_node,
        front: out_front,
        best_fitness: -best_loss,
        best_mse,
        best_r2,
        best_cost,
        generations_used: req.generations,
        duration_ms: t0.elapsed().as_secs_f64() * 1000.0,
        threads,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn evolve_recovers_quadratic_fast() {
        let n = 128usize;
        let x: Vec<f64> = (0..n).map(|i| -3.0 + 6.0 * (i as f64) / ((n - 1) as f64)).collect();
        let y: Vec<f64> = x.iter().map(|&v| 2.0 * v * v - 0.5 * v + 1.0).collect();
        let req = EvolveRequest {
            variables: vec!["x".into()],
            ops: vec![Op::Add, Op::Sub, Op::Mul, Op::Sq, Op::Neg],
            max_depth: 4,
            population_size: 120,
            generations: 40,
            const_range: [-5.0, 5.0],
            transcendental_cost: 20,
            seed: 42,
            x: vec![x],
            y,
            threads: 2,
        };
        let res = run_evolve(&req).expect("evolve ok");
        assert!(res.best_r2 > 0.999, "expected R2 > 0.999, got {}", res.best_r2);
        assert!(res.threads == 2);
        let keys: HashSet<String> = res.front.iter().map(canonical_key).collect();
        assert_eq!(keys.len(), res.front.len(), "front must not contain duplicate formulas");
    }
}
