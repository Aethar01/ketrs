//! Abstract syntax tree for the OpenQASM 3 (and 2) parser.

#[derive(Clone, Debug)]
pub(super) enum Ex {
    Num(f64),
    Bool(bool),
    Ident(String),
    Index(String, Box<Ex>),
    Call(String, Vec<Ex>),
    Neg(Box<Ex>),
    Not(Box<Ex>),
    BitNot(Box<Ex>),
    Bin(Op, Box<Ex>, Box<Ex>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Debug)]
pub(super) struct Operand {
    pub(super) name: String,
    pub(super) index: Option<Ex>,
}

#[derive(Clone, Debug)]
pub(super) enum Modifier {
    Inv,
    /// `ctrl(n) @`, or `negctrl(n) @` (controlled on `|0⟩`) when `negative`.
    Ctrl {
        n: usize,
        negative: bool,
    },
    Pow(Ex),
}

#[derive(Clone, Debug)]
pub(super) enum Values {
    Range(Ex, Option<Ex>, Ex),
    Set(Vec<Ex>),
}

#[derive(Clone, Debug)]
pub(super) enum Kind {
    Qubits {
        name: String,
        size: Option<Ex>,
    },
    Bits {
        name: String,
        size: Option<Ex>,
        /// `bit b = …;`: the assignment or measurement that sets it.
        init: Option<Box<Kind>>,
    },
    Input {
        name: String,
    },
    GateDef(GateDef),
    Def(Subroutine),
    Call {
        name: String,
        modifiers: Vec<Modifier>,
        args: Vec<Ex>,
        operands: Vec<Operand>,
    },
    Measure {
        source: Operand,
        target: Option<Operand>,
    },
    /// `target = value;` for a classical value.
    Assign {
        target: Operand,
        value: Ex,
    },
    Reset(Vec<Operand>),
    If {
        condition: Ex,
        then: Vec<Stmt>,
        otherwise: Vec<Stmt>,
    },
    While {
        condition: Ex,
        body: Vec<Stmt>,
    },
    For {
        var: String,
        values: Values,
        body: Vec<Stmt>,
    },
    GlobalPhase(Ex),
    Break,
    Continue,
    Nothing,
}

#[derive(Clone, Debug)]
pub(super) struct GateDef {
    pub(super) name: String,
    pub(super) params: Vec<String>,
    pub(super) qubits: Vec<String>,
    pub(super) body: Vec<Stmt>,
}

/// A `def` subroutine without a return value, inlined at each call.
#[derive(Clone, Debug)]
pub(super) struct Subroutine {
    pub(super) name: String,
    pub(super) params: Vec<SubParam>,
    pub(super) body: Vec<Stmt>,
}

#[derive(Clone, Debug)]
pub(super) enum SubParam {
    /// `qubit q` (size `None`) or `qubit[n] q`.
    Qubits(String, Option<Ex>),
    /// A classical number: `float[64] x`, `angle a`, `int i`, ….
    Value(String),
}

#[derive(Clone, Debug)]
pub(super) struct Stmt {
    pub(super) kind: Kind,
    pub(super) line: usize,
}
