//! OpenQASM 3 import (and the OpenQASM 2 forms still in common use), and
//! export with [`dumps`].
//!
//! [`parse`] reads a program into a [`Circuit`]:
//!
//! - registers: `qubit[n] q;`, `qubit q;`, `bit[n] c;`, `bit c;`, and
//!   OpenQASM 2's `qreg`/`creg`, laid out in declaration order;
//! - `input float[64] θ;` or `input angle θ;`: circuit parameters, in
//!   declaration order, usable in gate angles linear in one of them;
//! - every gate of `stdgates.inc` and OpenQASM 2's `qelib1.inc`, gates
//!   defined with `gate`, the modifiers `inv @`, `pow(k) @` for integer
//!   `k`, and `ctrl(n) @` and `negctrl(n) @` on any gate (onto the native
//!   multi-controlled operations; see [`Circuit::control`]), and
//!   broadcasting over whole registers;
//! - `measure` in both syntaxes, `reset`, `barrier` (ignored), `gphase`;
//! - `if`/`else` and `while` on classical expressions of bits and
//!   registers, `for` loops over ranges or sets (unrolled, or kept as one
//!   body per pass when they `break` or `continue`), `break` and
//!   `continue`;
//! - `def` subroutines taking qubits, qubit arrays and numbers, without
//!   return values, inlined at each call.
//!
//! Angles may use `pi`, `π`, `tau`, `euler`, arithmetic and the usual
//! functions. Other statements (`let`, `switch`, timing, …) are
//! errors naming the line.

mod ast;
mod export;
mod lex;
mod lower;
mod parse;

pub use export::dumps;

use crate::circuit::Circuit;
use crate::error::Error;

/// Read an OpenQASM 3 (or 2) program. See the [module docs](self) for what
/// is supported.
pub fn parse(source: &str) -> Result<Circuit, Error> {
    let tokens = lex::lex(source)?;
    let program = parse::parse_tokens(tokens)?;
    lower::lower(&program)
}

fn error(line: usize, message: impl Into<String>) -> Error {
    Error::Parse {
        line,
        message: message.into(),
    }
}
