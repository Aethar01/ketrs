//! Lowering a parsed OpenQASM AST into a [`Circuit`].

use super::ast::{Ex, GateDef, Kind, Modifier, Op, Operand, Stmt, SubParam, Subroutine, Values};
use super::error;
use crate::circuit::Circuit;
use crate::classical::{BinaryOp, Expr};
use crate::error::Error;
use crate::gate::Gate;
use crate::parameter::{Angle, Parameter};
use num_complex::Complex64 as C64;
use std::cell::Cell;
use std::collections::HashMap;
use std::f64::consts::{E, PI, TAU};

pub(super) fn lower(program: &[Stmt]) -> Result<Circuit, Error> {
    Lowering::new(program)?.run(program)
}

/// A register: its first index and size, and whether it was declared as
/// an array (so a bare name means every element).
#[derive(Clone, Copy)]
struct Register {
    start: usize,
    size: usize,
    array: bool,
}

/// What names mean inside a gate body or loop.
#[derive(Clone, Default)]
struct Scope {
    values: HashMap<String, Angle>,
    qubits: HashMap<String, usize>,
    /// Qubit array arguments of a subroutine.
    arrays: HashMap<String, Vec<usize>>,
    /// Inside a block, loop or gate body, where declarations aren't allowed.
    nested: bool,
    /// Inside a loop body, where `break` and `continue` are allowed.
    in_loop: bool,
}

impl Scope {
    fn nested(&self) -> Scope {
        Scope {
            nested: true,
            ..self.clone()
        }
    }
}

/// Resolved gate invocation passed through modifier lowering and gate emission.
#[derive(Clone, Copy)]
struct GateCall<'a> {
    name: &'a str,
    modifiers: &'a [Modifier],
    args: &'a [Angle],
    qubits: &'a [usize],
    line: usize,
}

/// Context for a `for` loop body being unrolled or lowered to `Instruction::For`.
#[derive(Clone, Copy)]
struct ForLoop<'a> {
    var: &'a str,
    body: &'a [Stmt],
    line: usize,
}

impl ForLoop<'_> {
    fn scope_for(&self, scope: &Scope, value: f64) -> Scope {
        let mut inner = Scope {
            in_loop: true,
            ..scope.nested()
        };
        inner
            .values
            .insert(self.var.to_owned(), Angle::Value(value));
        inner
    }
}

fn push_inst(circ: &mut Circuit, inst: crate::Instruction, line: usize) -> Result<(), Error> {
    circ.push_instruction(inst)
        .map(|_| ())
        .map_err(|e| error(line, e.to_string()))
}

struct Lowering {
    n_qubits: usize,
    n_clbits: usize,
    qregs: HashMap<String, Register>,
    cregs: HashMap<String, Register>,
    inputs: HashMap<String, Parameter>,
    n_parameters: usize,
    gates: HashMap<String, GateDef>,
    subroutines: HashMap<String, Subroutine>,
    /// Subroutine or user-gate calls in progress.
    depth: Cell<usize>,
}

impl Lowering {
    /// Lay out every declaration (all at the top level).
    fn new(program: &[Stmt]) -> Result<Self, Error> {
        let mut l = Lowering {
            n_qubits: 0,
            n_clbits: 0,
            qregs: HashMap::new(),
            cregs: HashMap::new(),
            inputs: HashMap::new(),
            n_parameters: 0,
            gates: HashMap::new(),
            subroutines: HashMap::new(),
            depth: Cell::new(0),
        };
        for stmt in program {
            match &stmt.kind {
                Kind::Qubits { name, size } | Kind::Bits { name, size, .. } => {
                    let n = match size {
                        Some(size) => {
                            let v = l.int(size, &Scope::default(), stmt.line)?;
                            if v < 0 {
                                return Err(error(
                                    stmt.line,
                                    format!("register size must be non-negative, got {v}"),
                                ));
                            }
                            v as usize
                        }
                        None => 1,
                    };
                    let quantum = matches!(stmt.kind, Kind::Qubits { .. });
                    let (count, registers) = if quantum {
                        (&mut l.n_qubits, &mut l.qregs)
                    } else {
                        (&mut l.n_clbits, &mut l.cregs)
                    };
                    let register = Register {
                        start: *count,
                        size: n,
                        array: size.is_some(),
                    };
                    if registers.insert(name.clone(), register).is_some() {
                        return Err(error(stmt.line, format!("`{name}` declared twice")));
                    }
                    *count += n;
                }
                Kind::Input { name } => {
                    l.inputs.insert(name.clone(), Parameter(l.n_parameters));
                    l.n_parameters += 1;
                }
                Kind::GateDef(def) => {
                    l.gates.insert(def.name.clone(), def.clone());
                }
                Kind::Def(def) => {
                    l.subroutines.insert(def.name.clone(), def.clone());
                }
                _ => {}
            }
        }
        Ok(l)
    }

    /// A fresh circuit on every qubit and bit, with every parameter, as
    /// control-flow blocks need.
    fn empty(&self) -> Circuit {
        let mut circ = Circuit::with_clbits(self.n_qubits, self.n_clbits);
        circ.parameters(self.n_parameters);
        circ
    }

    fn run(&self, program: &[Stmt]) -> Result<Circuit, Error> {
        let mut circ = self.empty();
        self.statements(&mut circ, program, &Scope::default())?;
        Ok(circ)
    }

    fn statements(&self, circ: &mut Circuit, stmts: &[Stmt], scope: &Scope) -> Result<(), Error> {
        for stmt in stmts {
            self.statement(circ, stmt, scope)?;
        }
        Ok(())
    }

    fn statement(&self, circ: &mut Circuit, stmt: &Stmt, scope: &Scope) -> Result<(), Error> {
        let line = stmt.line;
        match &stmt.kind {
            Kind::Nothing | Kind::Input { .. } | Kind::GateDef(_) | Kind::Def(_) => Ok(()),
            Kind::Qubits { .. } | Kind::Bits { .. } if scope.nested => {
                Err(error(line, "declarations must be at the top level"))
            }
            Kind::Qubits { .. } | Kind::Bits { init: None, .. } => Ok(()),
            Kind::Bits {
                init: Some(init), ..
            } => self.statement(
                circ,
                &Stmt {
                    kind: (**init).clone(),
                    line,
                },
                scope,
            ),
            Kind::Call {
                name,
                modifiers,
                args,
                operands,
            } if self.subroutines.contains_key(name) => {
                if !modifiers.is_empty() || !operands.is_empty() {
                    return Err(error(
                        line,
                        format!("`{name}` is a subroutine: call it as `{name}(…);`"),
                    ));
                }
                self.subroutine(circ, &self.subroutines[name], args, scope, line)
            }
            Kind::Call {
                name,
                modifiers,
                args,
                operands,
            } => {
                let args = args
                    .iter()
                    .map(|a| self.angle(a, scope, line))
                    .collect::<Result<Vec<_>, _>>()?;
                let groups = self.broadcast(operands, scope, line)?;
                for qubits in groups {
                    let call = GateCall {
                        name,
                        modifiers,
                        args: &args,
                        qubits: &qubits,
                        line,
                    };
                    self.call(circ, call, scope)?;
                }
                Ok(())
            }
            Kind::Measure { source, target } => {
                self.lower_measure(circ, source, target.as_ref(), scope, line)
            }
            Kind::Assign { target, value } => self.lower_assign(circ, target, value, scope, line),
            Kind::Reset(operands) => self.lower_reset(circ, operands, scope, line),
            Kind::If {
                condition,
                then,
                otherwise,
            } => self.lower_if(circ, condition, then, otherwise, scope, line),
            Kind::Break | Kind::Continue if !scope.in_loop => {
                Err(error(line, "`break` and `continue` must be inside a loop"))
            }
            Kind::Break => push_inst(circ, crate::Instruction::Break, line),
            Kind::Continue => push_inst(circ, crate::Instruction::Continue, line),
            Kind::While { condition, body } => self.lower_while(circ, condition, body, scope, line),
            Kind::For { var, values, body } => self.lower_for(circ, var, values, body, scope, line),
            Kind::GlobalPhase(phase) => self.lower_global_phase(circ, phase, scope, line),
        }
    }

    fn lower_measure(
        &self,
        circ: &mut Circuit,
        source: &Operand,
        target: Option<&Operand>,
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        let qubits = self.qubits(source, scope, line)?;
        let clbits = match target {
            Some(target) => self.clbits(target, scope, line)?,
            None => return Err(error(line, "a measurement needs a classical target")),
        };
        if qubits.len() != clbits.len() {
            return Err(error(line, "measured registers have different sizes"));
        }
        for (q, c) in qubits.into_iter().zip(clbits) {
            push_inst(
                circ,
                crate::Instruction::Measure { qubit: q, clbit: c },
                line,
            )?;
        }
        Ok(())
    }

    fn lower_assign(
        &self,
        circ: &mut Circuit,
        target: &Operand,
        value: &Ex,
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        let clbit = match self.clbits(target, scope, line)?[..] {
            [clbit] => clbit,
            _ => return Err(error(line, "only single bits can be assigned values")),
        };
        let value = self.condition(value, scope, line)?;
        push_inst(circ, crate::Instruction::Assign { clbit, value }, line)
    }

    fn lower_reset(
        &self,
        circ: &mut Circuit,
        operands: &[Operand],
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        for operand in operands {
            for q in self.qubits(operand, scope, line)? {
                push_inst(circ, crate::Instruction::Reset { qubit: q }, line)?;
            }
        }
        Ok(())
    }

    fn lower_if(
        &self,
        circ: &mut Circuit,
        condition: &Ex,
        then: &[Stmt],
        otherwise: &[Stmt],
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        let condition = self.condition(condition, scope, line)?;
        let mut then_circ = self.empty();
        self.statements(&mut then_circ, then, &scope.nested())?;
        let mut else_circ = self.empty();
        self.statements(&mut else_circ, otherwise, &scope.nested())?;
        push_inst(
            circ,
            crate::Instruction::IfElse {
                condition,
                then: Box::new(then_circ),
                otherwise: Box::new(else_circ),
            },
            line,
        )
    }

    fn lower_while(
        &self,
        circ: &mut Circuit,
        condition: &Ex,
        body: &[Stmt],
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        let condition = self.condition(condition, scope, line)?;
        let mut body_circ = self.empty();
        let inner = Scope {
            in_loop: true,
            ..scope.nested()
        };
        self.statements(&mut body_circ, body, &inner)?;
        push_inst(
            circ,
            crate::Instruction::While {
                condition,
                body: Box::new(body_circ),
            },
            line,
        )
    }

    fn lower_for(
        &self,
        circ: &mut Circuit,
        var: &str,
        values: &Values,
        body: &[Stmt],
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        let lp = ForLoop { var, body, line };
        match values {
            Values::Range(start, step, stop) => {
                self.lower_for_range(circ, lp, (start, step.as_ref(), stop), scope)
            }
            Values::Set(set) => self.lower_for_set(circ, lp, set, scope),
        }
    }

    fn lower_for_range(
        &self,
        circ: &mut Circuit,
        lp: ForLoop<'_>,
        bounds: (&Ex, Option<&Ex>, &Ex),
        scope: &Scope,
    ) -> Result<(), Error> {
        const MAX_UNROLL: u64 = 10_000_000;
        const REPEAT_THRESHOLD: u64 = 32;
        let (start, step_ex, stop) = bounds;
        let (a, b) = (
            self.int(start, scope, lp.line)?,
            self.int(stop, scope, lp.line)?,
        );
        let step = match step_ex {
            Some(s) => self.int(s, scope, lp.line)?,
            None => 1,
        };
        if step == 0 {
            return Err(error(lp.line, "a range step can't be zero"));
        }
        let count: u64 = if step > 0 && a <= b {
            (((b as i128 - a as i128) / (step as i128)) + 1) as u64
        } else if step < 0 && a >= b {
            (((a as i128 - b as i128) / (-(step as i128))) + 1) as u64
        } else {
            0
        };
        if count == 0 {
            return Ok(());
        }
        // Constant-body unitary loops over large ranges stay compressed as
        // `Operation::Repeat` (enabling O(1) QASM round-trips at scale).
        if count > REPEAT_THRESHOLD && !breaks(lp.body) && !stmts_mention(lp.body, lp.var) {
            let mut single = self.empty();
            self.statements(&mut single, lp.body, &lp.scope_for(scope, a as f64))?;
            if single.is_unitary() {
                let rep = single.repeat(count)?;
                circ.extend(&rep)?;
                return Ok(());
            }
        }
        if count > MAX_UNROLL {
            return Err(error(
                lp.line,
                format!("for loop with {count} iterations exceeds unroll limit"),
            ));
        }
        let start_v = a as i128;
        let step_v = step as i128;
        let iter = (0..count).map(|i| (start_v + (i as i128) * step_v) as f64);
        self.emit_for_values(circ, lp, iter, count as usize, scope)
    }

    fn lower_for_set(
        &self,
        circ: &mut Circuit,
        lp: ForLoop<'_>,
        set: &[Ex],
        scope: &Scope,
    ) -> Result<(), Error> {
        let values: Vec<f64> = set
            .iter()
            .map(|e| self.int(e, scope, lp.line).map(|v| v as f64))
            .collect::<Result<_, _>>()?;
        let len = values.len();
        self.emit_for_values(circ, lp, values.into_iter(), len, scope)
    }

    fn emit_for_values(
        &self,
        circ: &mut Circuit,
        lp: ForLoop<'_>,
        values: impl Iterator<Item = f64>,
        hint: usize,
        scope: &Scope,
    ) -> Result<(), Error> {
        if !breaks(lp.body) {
            // Unrolled into the surrounding circuit.
            for v in values {
                self.statements(circ, lp.body, &lp.scope_for(scope, v))?;
            }
            return Ok(());
        }
        let mut passes = Vec::with_capacity(hint);
        for v in values {
            let mut pass = self.empty();
            self.statements(&mut pass, lp.body, &lp.scope_for(scope, v))?;
            passes.push(pass);
        }
        push_inst(circ, crate::Instruction::For { passes }, lp.line)
    }

    fn lower_global_phase(
        &self,
        circ: &mut Circuit,
        phase: &Ex,
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        match self.angle(phase, scope, line)? {
            Angle::Value(v) => {
                let total = circ.global_phase() + v;
                circ.set_global_phase(total);
                Ok(())
            }
            // e^{iφ} = exp(-iθ/2 · I) with θ = -2φ.
            phase => {
                circ.pauli_rotation(-2.0 * phase, crate::PauliString::identity());
                Ok(())
            }
        }
    }

    /// Inline a call to `def`. Its body sees its arguments and the global
    /// registers, inputs and gates, but not the caller's local names.
    fn subroutine(
        &self,
        circ: &mut Circuit,
        def: &Subroutine,
        args: &[Ex],
        scope: &Scope,
        line: usize,
    ) -> Result<(), Error> {
        if args.len() != def.params.len() {
            return Err(error(
                line,
                format!("`{}` takes {} arguments", def.name, def.params.len()),
            ));
        }
        let mut inner = Scope {
            nested: true,
            ..Scope::default()
        };
        let mut used: Vec<usize> = Vec::new();
        for (param, arg) in def.params.iter().zip(args) {
            match param {
                SubParam::Value(name) => {
                    inner
                        .values
                        .insert(name.clone(), self.angle(arg, scope, line)?);
                }
                SubParam::Qubits(name, size) => {
                    let operand = match arg {
                        Ex::Ident(n) => Operand {
                            name: n.clone(),
                            index: None,
                        },
                        Ex::Index(n, k) => Operand {
                            name: n.clone(),
                            index: Some((**k).clone()),
                        },
                        _ => return Err(error(line, format!("`{name}` takes qubits"))),
                    };
                    let qubits = self.qubits(&operand, scope, line)?;
                    let want = match size {
                        Some(size) => {
                            let v = self.int(size, &Scope::default(), line)?;
                            if v < 0 {
                                return Err(error(
                                    line,
                                    format!("register size must be non-negative, got {v}"),
                                ));
                            }
                            v as usize
                        }
                        None => 1,
                    };
                    if qubits.len() != want {
                        return Err(error(
                            line,
                            format!("`{name}` takes {want} qubits, got {}", qubits.len()),
                        ));
                    }
                    if let Some(q) = qubits.iter().find(|q| used.contains(q)) {
                        return Err(error(line, format!("qubit {q} passed twice")));
                    }
                    used.extend(&qubits);
                    match size {
                        Some(_) => inner.arrays.insert(name.clone(), qubits),
                        None => inner
                            .qubits
                            .insert(name.clone(), qubits[0])
                            .map(|q| vec![q]),
                    };
                }
            }
        }
        // Recursion could only be infinite, with no return values.
        if self.depth.get() >= 64 {
            return Err(error(line, format!("`{}` recurses too deeply", def.name)));
        }
        self.depth.set(self.depth.get() + 1);
        let result = self.statements(circ, &def.body, &inner);
        self.depth.set(self.depth.get() - 1);
        result
    }

    /// The qubit lists of a gate call: whole registers broadcast together.
    fn broadcast(
        &self,
        operands: &[Operand],
        scope: &Scope,
        line: usize,
    ) -> Result<Vec<Vec<usize>>, Error> {
        let resolved = operands
            .iter()
            .map(|o| self.qubits(o, scope, line))
            .collect::<Result<Vec<_>, _>>()?;
        let n = resolved.iter().map(Vec::len).max().unwrap_or(0);
        if resolved.iter().any(|r| r.len() != 1 && r.len() != n) {
            return Err(error(line, "broadcast registers have different sizes"));
        }
        Ok((0..n)
            .map(|k| {
                resolved
                    .iter()
                    .map(|r| if r.len() == 1 { r[0] } else { r[k] })
                    .collect()
            })
            .collect())
    }

    fn register(
        &self,
        registers: &HashMap<String, Register>,
        operand: &Operand,
        scope: &Scope,
        line: usize,
        kind: &str,
    ) -> Result<Vec<usize>, Error> {
        let register = registers
            .get(&operand.name)
            .ok_or_else(|| error(line, format!("unknown {kind} `{}`", operand.name)))?;
        match &operand.index {
            Some(index) => {
                let k = self.int(index, scope, line)?;
                if k < 0 || k as usize >= register.size {
                    return Err(error(
                        line,
                        format!("index {k} out of range for `{}`", operand.name),
                    ));
                }
                Ok(vec![register.start + k as usize])
            }
            None => Ok((register.start..register.start + register.size).collect()),
        }
    }

    fn qubits(&self, operand: &Operand, scope: &Scope, line: usize) -> Result<Vec<usize>, Error> {
        if let Some(&q) = scope.qubits.get(&operand.name) {
            if operand.index.is_some() {
                return Err(error(line, "gate arguments can't be indexed"));
            }
            return Ok(vec![q]);
        }
        if let Some(array) = scope.arrays.get(&operand.name) {
            return match &operand.index {
                None => Ok(array.clone()),
                Some(index) => {
                    let k = self.int(index, scope, line)?;
                    match usize::try_from(k).ok().and_then(|k| array.get(k)) {
                        Some(&q) => Ok(vec![q]),
                        None => Err(error(
                            line,
                            format!("index {k} out of range for `{}`", operand.name),
                        )),
                    }
                }
            };
        }
        self.register(&self.qregs, operand, scope, line, "qubit register")
    }

    fn clbits(&self, operand: &Operand, scope: &Scope, line: usize) -> Result<Vec<usize>, Error> {
        self.register(&self.cregs, operand, scope, line, "bit register")
    }

    /// An angle: a number, or an affine combination of input parameters.
    fn angle(&self, e: &Ex, scope: &Scope, line: usize) -> Result<Angle, Error> {
        let constant = |a: Angle| match a {
            Angle::Value(v) => Ok(v),
            _ => Err(error(line, "angle is not linear in parameters")),
        };
        Ok(match e {
            Ex::Num(v) => Angle::Value(*v),
            Ex::Bool(b) => Angle::Value(*b as u8 as f64),
            Ex::Ident(name) => match name.as_str() {
                _ if scope.values.contains_key(name) => scope.values[name].clone(),
                _ if self.inputs.contains_key(name) => Angle::from(self.inputs[name]),
                "pi" | "π" => Angle::Value(PI),
                "tau" | "τ" => Angle::Value(TAU),
                "euler" | "ℇ" => Angle::Value(E),
                _ => return Err(error(line, format!("unknown name `{name}`"))),
            },
            Ex::Neg(a) => -self.angle(a, scope, line)?,
            Ex::Bin(op, a, b) => {
                let (a, b) = (self.angle(a, scope, line)?, self.angle(b, scope, line)?);
                match op {
                    Op::Add => a + b,
                    Op::Sub => a - b,
                    Op::Mul => match (a, b) {
                        (x, Angle::Value(v)) | (Angle::Value(v), x) => x * v,
                        _ => return Err(error(line, "angle is not linear in parameters")),
                    },
                    Op::Div => a * (1.0 / constant(b)?),
                    Op::Pow => Angle::Value(constant(a)?.powf(constant(b)?)),
                    _ => return Err(error(line, "expected an arithmetic expression")),
                }
            }
            Ex::Call(f, args) => {
                let [x] = args.as_slice() else {
                    return Err(error(line, format!("`{f}` takes one argument")));
                };
                let x = constant(self.angle(x, scope, line)?)?;
                Angle::Value(match f.as_str() {
                    "sin" => x.sin(),
                    "cos" => x.cos(),
                    "tan" => x.tan(),
                    "arcsin" | "asin" => x.asin(),
                    "arccos" | "acos" => x.acos(),
                    "arctan" | "atan" => x.atan(),
                    "exp" => x.exp(),
                    "ln" | "log" => x.ln(),
                    "sqrt" => x.sqrt(),
                    _ => return Err(error(line, format!("unknown function `{f}`"))),
                })
            }
            Ex::Index(..) | Ex::Not(_) | Ex::BitNot(_) => {
                return Err(error(line, "expected a number"));
            }
        })
    }

    fn int(&self, e: &Ex, scope: &Scope, line: usize) -> Result<i64, Error> {
        match self.angle(e, scope, line)? {
            Angle::Value(v) if v.fract() == 0.0 => Ok(v as i64),
            _ => Err(error(line, "expected an integer")),
        }
    }

    /// A classical condition over the bit registers.
    fn condition(&self, e: &Ex, scope: &Scope, line: usize) -> Result<Expr, Error> {
        Ok(match e {
            Ex::Num(v) if v.fract() == 0.0 && *v >= 0.0 => Expr::Value(*v as u64),
            Ex::Bool(b) => Expr::Value(*b as u64),
            Ex::Ident(name) if self.cregs.contains_key(name) => {
                let r = self.cregs[name];
                if r.array {
                    Expr::Register((r.start..r.start + r.size).collect())
                } else {
                    Expr::Bit(r.start)
                }
            }
            Ex::Ident(_) => Expr::Value(self.int(e, scope, line)?.max(0) as u64),
            Ex::Index(name, index) => {
                let operand = Operand {
                    name: name.clone(),
                    index: Some((**index).clone()),
                };
                Expr::Bit(self.clbits(&operand, scope, line)?[0])
            }
            Ex::Not(a) => Expr::Not(Box::new(self.condition(a, scope, line)?)),
            Ex::BitNot(a) => {
                let width = match &**a {
                    Ex::Ident(name) if self.cregs.contains_key(name) => {
                        self.cregs[name].size as u32
                    }
                    _ => 64,
                };
                Expr::BitNot {
                    value: Box::new(self.condition(a, scope, line)?),
                    width,
                }
            }
            Ex::Bin(op, a, b) => {
                let op = match op {
                    Op::And => BinaryOp::And,
                    Op::Or => BinaryOp::Or,
                    Op::BitAnd => BinaryOp::BitAnd,
                    Op::BitOr => BinaryOp::BitOr,
                    Op::BitXor => BinaryOp::BitXor,
                    Op::Eq => BinaryOp::Equal,
                    Op::Ne => BinaryOp::NotEqual,
                    Op::Lt => BinaryOp::Less,
                    Op::Le => BinaryOp::LessEqual,
                    Op::Gt => BinaryOp::Greater,
                    Op::Ge => BinaryOp::GreaterEqual,
                    _ => return Err(error(line, "arithmetic is not supported in conditions")),
                };
                Expr::binary(
                    op,
                    self.condition(a, scope, line)?,
                    self.condition(b, scope, line)?,
                )
            }
            _ => return Err(error(line, "unsupported condition")),
        })
    }

    /// One gate on `call.qubits`, with modifiers.
    fn call(&self, circ: &mut Circuit, call: GateCall<'_>, scope: &Scope) -> Result<(), Error> {
        let Some((first, rest)) = call.modifiers.split_first() else {
            return self.base_gate(circ, call);
        };
        let next = GateCall {
            modifiers: rest,
            ..call
        };
        match first {
            Modifier::Inv => {
                let mut inner = self.empty();
                self.call(&mut inner, next, scope)?;
                circ.extend(&inner.inverse())
                    .map_err(|e| error(call.line, e.to_string()))?;
            }
            Modifier::Pow(k) => {
                let k = self.int(k, scope, call.line)?;
                let mut inner = self.empty();
                self.call(&mut inner, next, scope)?;
                let step = if k < 0 { inner.inverse() } else { inner };
                for _ in 0..k.unsigned_abs() {
                    circ.extend(&step)
                        .map_err(|e| error(call.line, e.to_string()))?;
                }
            }
            Modifier::Ctrl { n, negative } => {
                if call.qubits.len() <= *n {
                    return Err(error(
                        call.line,
                        format!("`{}` needs qubits besides its controls", call.name),
                    ));
                }
                let (controls, targets) = call.qubits.split_at(*n);
                let mut inner = self.empty();
                self.call(
                    &mut inner,
                    GateCall {
                        qubits: targets,
                        ..next
                    },
                    scope,
                )?;
                let controlled = inner
                    .control(controls)
                    .map_err(|e| error(call.line, format!("can't control `{}`: {e}", call.name)))?;
                let mut flips = self.empty();
                if *negative {
                    for &c in controls {
                        flips.x(c);
                    }
                }
                for part in [&flips, &controlled, &flips] {
                    circ.extend(part)
                        .map_err(|e| error(call.line, e.to_string()))?;
                }
            }
        }
        Ok(())
    }

    fn base_gate(&self, circ: &mut Circuit, call: GateCall<'_>) -> Result<(), Error> {
        if try_1q_gate(circ, call)? || try_2q_gate(circ, call)? || try_multi_q_gate(circ, call)? {
            return Ok(());
        }
        self.user_gate(circ, call)
    }

    fn user_gate(&self, circ: &mut Circuit, call: GateCall<'_>) -> Result<(), Error> {
        let def = self
            .gates
            .get(call.name)
            .ok_or_else(|| error(call.line, format!("unknown gate `{}`", call.name)))?;
        if def.params.len() != call.args.len() || def.qubits.len() != call.qubits.len() {
            return Err(error(
                call.line,
                format!(
                    "`{}` takes {} parameters and {} qubits",
                    call.name,
                    def.params.len(),
                    def.qubits.len()
                ),
            ));
        }
        let scope = Scope {
            values: def
                .params
                .iter()
                .cloned()
                .zip(call.args.iter().cloned())
                .collect(),
            qubits: def
                .qubits
                .iter()
                .cloned()
                .zip(call.qubits.iter().copied())
                .collect(),
            arrays: HashMap::new(),
            nested: true,
            in_loop: false,
        };
        if self.depth.get() >= 64 {
            return Err(error(
                call.line,
                format!("`{}` recurses too deeply", call.name),
            ));
        }
        self.depth.set(self.depth.get() + 1);
        let result = (|| {
            for stmt in &def.body {
                match &stmt.kind {
                    Kind::Call { .. } | Kind::GlobalPhase(_) | Kind::Nothing => {
                        self.statement(circ, stmt, &scope)?
                    }
                    _ => return Err(error(stmt.line, "gate bodies may only call gates")),
                }
            }
            Ok(())
        })();
        self.depth.set(self.depth.get() - 1);
        result
    }
}

fn check_arity(call: GateCall<'_>, params: usize, n: usize) -> Result<(), Error> {
    if call.args.len() != params || call.qubits.len() != n {
        return Err(error(
            call.line,
            format!("`{}` takes {params} parameters and {n} qubits", call.name),
        ));
    }
    if (1..n).any(|k| call.qubits[..k].contains(&call.qubits[k])) {
        return Err(error(
            call.line,
            format!("`{}` uses a qubit twice", call.name),
        ));
    }
    Ok(())
}

fn const_angle(call: GateCall<'_>, idx: usize) -> Result<f64, Error> {
    match &call.args[idx] {
        Angle::Value(v) => Ok(*v),
        _ => Err(error(
            call.line,
            format!("`{}` can't take a parameter here", call.name),
        )),
    }
}

fn sx_matrix(dagger: bool) -> [[C64; 2]; 2] {
    let (a, b) = (C64::new(0.5, 0.5), C64::new(0.5, -0.5));
    if dagger {
        [[b, a], [a, b]]
    } else {
        [[a, b], [b, a]]
    }
}

fn try_1q_gate(circ: &mut Circuit, call: GateCall<'_>) -> Result<bool, Error> {
    let q = call.qubits;
    match call.name {
        "id" | "i" => check_arity(call, 0, 1)?,
        "u0" => check_arity(call, 1, 1)?,
        "x" => {
            check_arity(call, 0, 1)?;
            circ.x(q[0]);
        }
        "y" => {
            check_arity(call, 0, 1)?;
            circ.y(q[0]);
        }
        "z" => {
            check_arity(call, 0, 1)?;
            circ.z(q[0]);
        }
        "h" => {
            check_arity(call, 0, 1)?;
            circ.h(q[0]);
        }
        "s" => {
            check_arity(call, 0, 1)?;
            circ.s(q[0]);
        }
        "sdg" => {
            check_arity(call, 0, 1)?;
            circ.sdg(q[0]);
        }
        "t" => {
            check_arity(call, 0, 1)?;
            circ.t(q[0]);
        }
        "tdg" => {
            check_arity(call, 0, 1)?;
            circ.tdg(q[0]);
        }
        "sx" | "sxdg" => {
            check_arity(call, 0, 1)?;
            circ.unitary(sx_matrix(call.name == "sxdg"), q[0]);
        }
        "rx" => {
            check_arity(call, 1, 1)?;
            circ.rx(call.args[0].clone(), q[0]);
        }
        "ry" => {
            check_arity(call, 1, 1)?;
            circ.ry(call.args[0].clone(), q[0]);
        }
        "rz" => {
            check_arity(call, 1, 1)?;
            circ.rz(call.args[0].clone(), q[0]);
        }
        "p" | "phase" | "u1" => {
            check_arity(call, 1, 1)?;
            circ.p(call.args[0].clone(), q[0]);
        }
        "u2" => {
            check_arity(call, 2, 1)?;
            circ.u(PI / 2.0, const_angle(call, 0)?, const_angle(call, 1)?, q[0]);
        }
        "u" | "U" | "u3" => {
            check_arity(call, 3, 1)?;
            circ.u(
                const_angle(call, 0)?,
                const_angle(call, 1)?,
                const_angle(call, 2)?,
                q[0],
            );
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_2q_gate(circ: &mut Circuit, call: GateCall<'_>) -> Result<bool, Error> {
    let q = call.qubits;
    match call.name {
        "cx" | "CX" | "cnot" => {
            check_arity(call, 0, 2)?;
            circ.cx(q[0], q[1]);
        }
        "cy" => {
            check_arity(call, 0, 2)?;
            circ.cy(q[0], q[1]);
        }
        "cz" => {
            check_arity(call, 0, 2)?;
            circ.cz(q[0], q[1]);
        }
        "ch" => {
            check_arity(call, 0, 2)?;
            circ.controlled(Gate::H, q[0], q[1]);
        }
        "cp" | "cphase" | "cu1" => {
            check_arity(call, 1, 2)?;
            circ.cp(call.args[0].clone(), q[0], q[1]);
        }
        "crx" => {
            check_arity(call, 1, 2)?;
            circ.crx(call.args[0].clone(), q[0], q[1]);
        }
        "cry" => {
            check_arity(call, 1, 2)?;
            circ.cry(call.args[0].clone(), q[0], q[1]);
        }
        "crz" => {
            check_arity(call, 1, 2)?;
            circ.crz(call.args[0].clone(), q[0], q[1]);
        }
        "cu" => {
            check_arity(call, 4, 2)?;
            let phase = C64::cis(const_angle(call, 3)?);
            let u = Gate::Unitary(
                u_matrix(
                    const_angle(call, 0)?,
                    const_angle(call, 1)?,
                    const_angle(call, 2)?,
                )
                .map(|row| row.map(|x| x * phase)),
            );
            circ.controlled(u, q[0], q[1]);
        }
        "csx" => {
            check_arity(call, 0, 2)?;
            circ.controlled(Gate::Unitary(sx_matrix(false)), q[0], q[1]);
        }
        "cu3" => {
            check_arity(call, 3, 2)?;
            let u = u_matrix(
                const_angle(call, 0)?,
                const_angle(call, 1)?,
                const_angle(call, 2)?,
            );
            circ.controlled(Gate::Unitary(u), q[0], q[1]);
        }
        "swap" => {
            check_arity(call, 0, 2)?;
            circ.swap(q[0], q[1]);
        }
        "rxx" => {
            check_arity(call, 1, 2)?;
            circ.rxx(call.args[0].clone(), q[0], q[1]);
        }
        "ryy" => {
            check_arity(call, 1, 2)?;
            circ.ryy(call.args[0].clone(), q[0], q[1]);
        }
        "rzz" => {
            check_arity(call, 1, 2)?;
            circ.rzz(call.args[0].clone(), q[0], q[1]);
        }
        "rzx" => {
            check_arity(call, 1, 2)?;
            circ.rzx(call.args[0].clone(), q[0], q[1]);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

fn try_multi_q_gate(circ: &mut Circuit, call: GateCall<'_>) -> Result<bool, Error> {
    let q = call.qubits;
    match call.name {
        "ccx" | "toffoli" => {
            check_arity(call, 0, 3)?;
            circ.ccx(q[0], q[1], q[2]);
        }
        "c3x" | "c4x" => {
            let n = if call.name == "c3x" { 4 } else { 5 };
            check_arity(call, 0, n)?;
            circ.mcx(&q[..n - 1], q[n - 1]);
        }
        "c3sqrtx" => {
            check_arity(call, 0, 4)?;
            circ.multi_controlled(Gate::Unitary(sx_matrix(false)), &q[..3], q[3]);
        }
        "rccx" => {
            // Toffoli up to a relative phase, as in qelib1.inc.
            check_arity(call, 0, 3)?;
            let (a, b, c) = (q[0], q[1], q[2]);
            circ.h(c)
                .t(c)
                .cx(b, c)
                .tdg(c)
                .cx(a, c)
                .t(c)
                .cx(b, c)
                .tdg(c)
                .h(c);
        }
        "rc3x" => {
            check_arity(call, 0, 4)?;
            let (a, b, c, d) = (q[0], q[1], q[2], q[3]);
            circ.h(d).t(d).cx(c, d).tdg(d).h(d);
            circ.cx(a, d)
                .t(d)
                .cx(b, d)
                .tdg(d)
                .cx(a, d)
                .t(d)
                .cx(b, d)
                .tdg(d);
            circ.h(d).t(d).cx(c, d).tdg(d).h(d);
        }
        "cswap" | "fredkin" => {
            check_arity(call, 0, 3)?;
            circ.cswap(q[0], q[1], q[2]);
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Whether `body` has a `break` or `continue` for its own loop (outside
/// any nested loop).
fn breaks(body: &[Stmt]) -> bool {
    body.iter().any(|stmt| match &stmt.kind {
        Kind::Break | Kind::Continue => true,
        Kind::If {
            then, otherwise, ..
        } => breaks(then) || breaks(otherwise),
        _ => false,
    })
}

fn ex_mentions(ex: &Ex, ident: &str) -> bool {
    match ex {
        Ex::Num(_) | Ex::Bool(_) => false,
        Ex::Ident(name) => name == ident,
        Ex::Index(name, idx) => name == ident || ex_mentions(idx, ident),
        Ex::Call(name, args) => name == ident || args.iter().any(|a| ex_mentions(a, ident)),
        Ex::Neg(e) | Ex::Not(e) | Ex::BitNot(e) => ex_mentions(e, ident),
        Ex::Bin(_, a, b) => ex_mentions(a, ident) || ex_mentions(b, ident),
    }
}

fn operand_mentions(op: &Operand, ident: &str) -> bool {
    op.name == ident || op.index.as_ref().is_some_and(|e| ex_mentions(e, ident))
}

/// Conservatively check whether `ident` appears anywhere in `body`.
fn stmts_mention(body: &[Stmt], ident: &str) -> bool {
    body.iter().any(|stmt| match &stmt.kind {
        Kind::Nothing | Kind::Break | Kind::Continue => false,
        Kind::GlobalPhase(e) => ex_mentions(e, ident),
        Kind::Call {
            modifiers,
            args,
            operands,
            ..
        } => {
            modifiers.iter().any(|m| match m {
                Modifier::Pow(e) => ex_mentions(e, ident),
                _ => false,
            }) || args.iter().any(|a| ex_mentions(a, ident))
                || operands.iter().any(|o| operand_mentions(o, ident))
        }
        Kind::Measure { source, target } => {
            operand_mentions(source, ident)
                || target.as_ref().is_some_and(|t| operand_mentions(t, ident))
        }
        Kind::Assign { target, value } => {
            operand_mentions(target, ident) || ex_mentions(value, ident)
        }
        Kind::Reset(ops) => ops.iter().any(|o| operand_mentions(o, ident)),
        Kind::If {
            condition,
            then,
            otherwise,
        } => {
            ex_mentions(condition, ident)
                || stmts_mention(then, ident)
                || stmts_mention(otherwise, ident)
        }
        Kind::While { condition, body } => {
            ex_mentions(condition, ident) || stmts_mention(body, ident)
        }
        Kind::For { var, values, body } => {
            let val_hit = match values {
                Values::Range(a, step, b) => {
                    ex_mentions(a, ident)
                        || step.as_ref().is_some_and(|s| ex_mentions(s, ident))
                        || ex_mentions(b, ident)
                }
                Values::Set(set) => set.iter().any(|e| ex_mentions(e, ident)),
            };
            val_hit || (var != ident && stmts_mention(body, ident))
        }
        Kind::Qubits { .. }
        | Kind::Bits { .. }
        | Kind::Input { .. }
        | Kind::GateDef(_)
        | Kind::Def(_) => true,
    })
}

/// `U(θ, φ, λ)` as in OpenQASM.
fn u_matrix(theta: f64, phi: f64, lambda: f64) -> [[C64; 2]; 2] {
    let (s, c) = (theta / 2.0).sin_cos();
    [
        [C64::new(c, 0.0), -C64::cis(lambda) * s],
        [C64::cis(phi) * s, C64::cis(phi + lambda) * c],
    ]
}
