//! Recursive-descent parser for OpenQASM 3 (and 2) token streams.

use super::ast::{Ex, GateDef, Kind, Modifier, Op, Operand, Stmt, SubParam, Subroutine, Values};
use super::error;
use super::lex::{Tok, Token};
use crate::error::Error;

pub(super) fn parse_tokens(tokens: Vec<Token>) -> Result<Vec<Stmt>, Error> {
    Parser { tokens, pos: 0 }.program()
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        &self.tokens[self.pos].tok
    }

    fn peek_at(&self, k: usize) -> &Tok {
        &self.tokens[(self.pos + k).min(self.tokens.len() - 1)].tok
    }

    fn line(&self) -> usize {
        self.tokens[self.pos].line
    }

    fn next(&mut self) -> Tok {
        let tok = self.tokens[self.pos].tok.clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn is_sym(&self, s: &str) -> bool {
        matches!(self.peek(), Tok::Sym(t) if *t == s)
    }

    fn is_word(&self, w: &str) -> bool {
        matches!(self.peek(), Tok::Ident(t) if t == w)
    }

    fn eat_sym(&mut self, s: &str) -> bool {
        let found = self.is_sym(s);
        if found {
            self.next();
        }
        found
    }

    fn expect_sym(&mut self, s: &str) -> Result<(), Error> {
        if self.eat_sym(s) {
            Ok(())
        } else {
            Err(error(
                self.line(),
                format!("expected `{s}`, found {}", describe(self.peek())),
            ))
        }
    }

    fn ident(&mut self) -> Result<String, Error> {
        match self.next() {
            Tok::Ident(name) => Ok(name),
            other => Err(error(
                self.line(),
                format!("expected a name, found {}", describe(&other)),
            )),
        }
    }

    fn program(mut self) -> Result<Vec<Stmt>, Error> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            stmts.push(self.statement()?);
        }
        Ok(stmts)
    }

    /// A braced block, or a single statement.
    fn block(&mut self) -> Result<Vec<Stmt>, Error> {
        if self.eat_sym("{") {
            let mut stmts = Vec::new();
            while !self.eat_sym("}") {
                if *self.peek() == Tok::Eof {
                    return Err(error(self.line(), "unclosed `{`"));
                }
                stmts.push(self.statement()?);
            }
            Ok(stmts)
        } else {
            Ok(vec![self.statement()?])
        }
    }

    fn skip_to_semicolon(&mut self) {
        while !self.eat_sym(";") && *self.peek() != Tok::Eof {
            self.next();
        }
    }

    fn statement(&mut self) -> Result<Stmt, Error> {
        let line = self.line();
        let kind = self.statement_kind()?;
        Ok(Stmt { kind, line })
    }

    fn statement_kind(&mut self) -> Result<Kind, Error> {
        let word = match self.peek() {
            Tok::Ident(w) => w.clone(),
            other => {
                return Err(error(
                    self.line(),
                    format!("unexpected {}", describe(other)),
                ));
            }
        };
        match word.as_str() {
            "OPENQASM" | "include" | "barrier" => {
                self.skip_to_semicolon();
                Ok(Kind::Nothing)
            }
            "qubit" => self.decl_v3(true),
            "bit" => self.decl_v3(false),
            "qreg" => self.decl_v2(true),
            "creg" => self.decl_v2(false),
            "input" => self.input_decl(),
            "gate" => self.gate_def(),
            "measure" => self.measure_stmt(),
            "reset" => self.reset_stmt(),
            "if" => self.if_stmt(),
            "while" => self.while_stmt(),
            "for" => self.for_stmt(),
            "gphase" => self.gphase_stmt(),
            "def" => self.subroutine_def(),
            "break" | "continue" => {
                self.next();
                self.expect_sym(";")?;
                Ok(if word == "break" {
                    Kind::Break
                } else {
                    Kind::Continue
                })
            }
            "let" | "const" | "switch" | "box" | "delay" | "defcal" | "cal" | "extern"
            | "return" | "output" | "int" | "uint" | "float" | "angle" | "bool" | "complex"
            | "stretch" | "duration" => Err(error(
                self.line(),
                format!("`{word}` statements are not supported"),
            )),
            _ => self.assign_or_call(),
        }
    }

    fn decl_v3(&mut self, quantum: bool) -> Result<Kind, Error> {
        self.next();
        let size = if self.eat_sym("[") {
            let size = self.expr()?;
            self.expect_sym("]")?;
            Some(size)
        } else {
            None
        };
        let name = self.ident()?;
        let init = if !quantum && self.eat_sym("=") {
            let target = Operand {
                name: name.clone(),
                index: None,
            };
            Some(Box::new(self.assigned(target)?))
        } else {
            self.expect_sym(";")?;
            None
        };
        Ok(if quantum {
            Kind::Qubits { name, size }
        } else {
            Kind::Bits { name, size, init }
        })
    }

    fn decl_v2(&mut self, quantum: bool) -> Result<Kind, Error> {
        self.next();
        let name = self.ident()?;
        self.expect_sym("[")?;
        let size = Some(self.expr()?);
        self.expect_sym("]")?;
        self.expect_sym(";")?;
        Ok(if quantum {
            Kind::Qubits { name, size }
        } else {
            Kind::Bits {
                name,
                size,
                init: None,
            }
        })
    }

    fn input_decl(&mut self) -> Result<Kind, Error> {
        self.next();
        let ty = self.ident()?;
        if ty != "float" && ty != "angle" {
            return Err(error(
                self.line(),
                format!("inputs of type {ty} are not supported; use float or angle"),
            ));
        }
        if self.eat_sym("[") {
            self.expr()?;
            self.expect_sym("]")?;
        }
        let name = self.ident()?;
        self.expect_sym(";")?;
        Ok(Kind::Input { name })
    }

    fn gate_def(&mut self) -> Result<Kind, Error> {
        self.next();
        let name = self.ident()?;
        let mut params = Vec::new();
        if self.eat_sym("(") {
            while !self.eat_sym(")") {
                params.push(self.ident()?);
                self.eat_sym(",");
            }
        }
        let mut qubits = vec![self.ident()?];
        while self.eat_sym(",") {
            qubits.push(self.ident()?);
        }
        if !self.is_sym("{") {
            return Err(error(self.line(), "expected the gate body"));
        }
        let body = self.block()?;
        Ok(Kind::GateDef(GateDef {
            name,
            params,
            qubits,
            body,
        }))
    }

    fn measure_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        let source = self.operand()?;
        let target = if self.eat_sym("->") {
            Some(self.operand()?)
        } else {
            None
        };
        self.expect_sym(";")?;
        Ok(Kind::Measure { source, target })
    }

    fn reset_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        let operands = self.operands()?;
        self.expect_sym(";")?;
        Ok(Kind::Reset(operands))
    }

    fn if_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        self.expect_sym("(")?;
        let condition = self.expr()?;
        self.expect_sym(")")?;
        let then = self.block()?;
        let otherwise = if self.is_word("else") {
            self.next();
            self.block()?
        } else {
            Vec::new()
        };
        Ok(Kind::If {
            condition,
            then,
            otherwise,
        })
    }

    fn while_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        self.expect_sym("(")?;
        let condition = self.expr()?;
        self.expect_sym(")")?;
        let body = self.block()?;
        Ok(Kind::While { condition, body })
    }

    fn for_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        // An optional type before the variable: `for uint i in …`.
        if matches!(self.peek_at(1), Tok::Ident(w) if w != "in")
            || matches!(self.peek_at(1), Tok::Sym("["))
        {
            self.ident()?;
            if self.eat_sym("[") {
                self.expr()?;
                self.expect_sym("]")?;
            }
        }
        let var = self.ident()?;
        if !self.is_word("in") {
            return Err(error(self.line(), "expected `in`"));
        }
        self.next();
        let values = if self.eat_sym("[") {
            let start = self.expr()?;
            self.expect_sym(":")?;
            let second = self.expr()?;
            let values = if self.eat_sym(":") {
                Values::Range(start, Some(second), self.expr()?)
            } else {
                Values::Range(start, None, second)
            };
            self.expect_sym("]")?;
            values
        } else if self.eat_sym("{") {
            let mut set = Vec::new();
            while !self.eat_sym("}") {
                set.push(self.expr()?);
                self.eat_sym(",");
            }
            Values::Set(set)
        } else {
            return Err(error(self.line(), "expected a range `[a:b]` or set `{…}`"));
        };
        let body = self.block()?;
        Ok(Kind::For { var, values, body })
    }

    fn gphase_stmt(&mut self) -> Result<Kind, Error> {
        self.next();
        self.expect_sym("(")?;
        let phase = self.expr()?;
        self.expect_sym(")")?;
        self.expect_sym(";")?;
        Ok(Kind::GlobalPhase(phase))
    }

    fn subroutine_def(&mut self) -> Result<Kind, Error> {
        self.next();
        let name = self.ident()?;
        self.expect_sym("(")?;
        let mut params = Vec::new();
        while !self.eat_sym(")") {
            let ty = self.ident()?;
            let size = if self.eat_sym("[") {
                let size = self.expr()?;
                self.expect_sym("]")?;
                Some(size)
            } else {
                None
            };
            let param = self.ident()?;
            params.push(match ty.as_str() {
                "qubit" => SubParam::Qubits(param, size),
                "float" | "angle" | "int" | "uint" => SubParam::Value(param),
                _ => {
                    return Err(error(
                        self.line(),
                        format!("subroutine arguments of type {ty} are not supported"),
                    ));
                }
            });
            self.eat_sym(",");
        }
        if self.is_sym("->") {
            return Err(error(
                self.line(),
                "subroutines with return values are not supported",
            ));
        }
        if !self.is_sym("{") {
            return Err(error(self.line(), "expected the subroutine body"));
        }
        let body = self.block()?;
        Ok(Kind::Def(Subroutine { name, params, body }))
    }

    fn assign_or_call(&mut self) -> Result<Kind, Error> {
        if matches!(self.peek_at(1), Tok::Sym("=" | "[")) && self.assignment_ahead() {
            let target = self.operand()?;
            self.expect_sym("=")?;
            return self.assigned(target);
        }
        self.call()
    }

    /// The rest of `target = …;` after the `=`: a measurement or a
    /// classical value.
    fn assigned(&mut self, target: Operand) -> Result<Kind, Error> {
        let kind = if self.is_word("measure") {
            self.next();
            Kind::Measure {
                source: self.operand()?,
                target: Some(target),
            }
        } else {
            Kind::Assign {
                target,
                value: self.expr()?,
            }
        };
        self.expect_sym(";")?;
        Ok(kind)
    }

    /// Whether the statement ahead is `operand = …`.
    fn assignment_ahead(&self) -> bool {
        let mut k = 1;
        if matches!(self.peek_at(k), Tok::Sym("[")) {
            let mut depth = 0;
            loop {
                match self.peek_at(k) {
                    Tok::Sym("[") => depth += 1,
                    Tok::Sym("]") => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    Tok::Eof | Tok::Sym(";") => return false,
                    _ => {}
                }
                k += 1;
            }
            k += 1;
        }
        matches!(self.peek_at(k), Tok::Sym("="))
    }

    fn call_modifiers(&mut self) -> Result<Vec<Modifier>, Error> {
        let mut modifiers = Vec::new();
        loop {
            if self.is_word("inv") && matches!(self.peek_at(1), Tok::Sym("@")) {
                self.next();
                self.next();
                modifiers.push(Modifier::Inv);
            } else if (self.is_word("ctrl") || self.is_word("negctrl"))
                && matches!(self.peek_at(1), Tok::Sym("@" | "("))
            {
                let negative = self.is_word("negctrl");
                self.next();
                let n = if self.eat_sym("(") {
                    let n = self.expr()?;
                    self.expect_sym(")")?;
                    match n {
                        Ex::Num(v) if v >= 1.0 && v.fract() == 0.0 => v as usize,
                        _ => {
                            return Err(error(self.line(), "controls take a positive integer"));
                        }
                    }
                } else {
                    1
                };
                self.expect_sym("@")?;
                modifiers.push(Modifier::Ctrl { n, negative });
            } else if self.is_word("pow") && matches!(self.peek_at(1), Tok::Sym("(")) {
                self.next();
                self.next();
                let k = self.expr()?;
                self.expect_sym(")")?;
                self.expect_sym("@")?;
                modifiers.push(Modifier::Pow(k));
            } else {
                break;
            }
        }
        Ok(modifiers)
    }

    fn call(&mut self) -> Result<Kind, Error> {
        let modifiers = self.call_modifiers()?;
        let name = self.ident()?;
        let mut args = Vec::new();
        if self.eat_sym("(") {
            while !self.eat_sym(")") {
                args.push(self.expr()?);
                self.eat_sym(",");
            }
        }
        let operands = self.operands()?;
        self.expect_sym(";")?;
        Ok(Kind::Call {
            name,
            modifiers,
            args,
            operands,
        })
    }

    fn operand(&mut self) -> Result<Operand, Error> {
        let name = self.ident()?;
        let index = if self.eat_sym("[") {
            let index = self.expr()?;
            self.expect_sym("]")?;
            Some(index)
        } else {
            None
        };
        Ok(Operand { name, index })
    }

    /// Comma-separated operands, possibly none (as for subroutine calls).
    fn operands(&mut self) -> Result<Vec<Operand>, Error> {
        if self.is_sym(";") {
            return Ok(Vec::new());
        }
        let mut operands = vec![self.operand()?];
        while self.eat_sym(",") {
            operands.push(self.operand()?);
        }
        Ok(operands)
    }

    fn expr(&mut self) -> Result<Ex, Error> {
        self.binary(0)
    }

    /// Precedence climbing over the binary operators.
    fn binary(&mut self, level: usize) -> Result<Ex, Error> {
        const LEVELS: [&[(&str, Op)]; 8] = [
            &[("||", Op::Or)],
            &[("&&", Op::And)],
            &[("|", Op::BitOr)],
            &[("^", Op::BitXor)],
            &[("&", Op::BitAnd)],
            &[("==", Op::Eq), ("!=", Op::Ne)],
            &[("<", Op::Lt), ("<=", Op::Le), (">", Op::Gt), (">=", Op::Ge)],
            &[("+", Op::Add), ("-", Op::Sub)],
        ];
        if level == LEVELS.len() {
            return self.product();
        }
        let mut left = self.binary(level + 1)?;
        'outer: loop {
            for &(sym, op) in LEVELS[level] {
                if self.eat_sym(sym) {
                    let right = self.binary(level + 1)?;
                    left = Ex::Bin(op, Box::new(left), Box::new(right));
                    continue 'outer;
                }
            }
            return Ok(left);
        }
    }

    fn product(&mut self) -> Result<Ex, Error> {
        let mut left = self.unary()?;
        loop {
            let op = if self.eat_sym("*") {
                Op::Mul
            } else if self.eat_sym("/") {
                Op::Div
            } else {
                return Ok(left);
            };
            left = Ex::Bin(op, Box::new(left), Box::new(self.unary()?));
        }
    }

    fn unary(&mut self) -> Result<Ex, Error> {
        if self.eat_sym("-") {
            Ok(Ex::Neg(Box::new(self.unary()?)))
        } else if self.eat_sym("+") {
            self.unary()
        } else if self.eat_sym("!") {
            Ok(Ex::Not(Box::new(self.unary()?)))
        } else if self.eat_sym("~") {
            Ok(Ex::BitNot(Box::new(self.unary()?)))
        } else {
            let base = self.primary()?;
            if self.eat_sym("**") {
                Ok(Ex::Bin(Op::Pow, Box::new(base), Box::new(self.unary()?)))
            } else {
                Ok(base)
            }
        }
    }

    fn primary(&mut self) -> Result<Ex, Error> {
        let line = self.line();
        match self.next() {
            Tok::Int(v) => Ok(Ex::Num(v as f64)),
            Tok::Float(v) => Ok(Ex::Num(v)),
            Tok::Sym("(") => {
                let e = self.expr()?;
                self.expect_sym(")")?;
                Ok(e)
            }
            Tok::Ident(name) => match name.as_str() {
                "true" => Ok(Ex::Bool(true)),
                "false" => Ok(Ex::Bool(false)),
                _ if self.eat_sym("[") => {
                    let index = self.expr()?;
                    self.expect_sym("]")?;
                    Ok(Ex::Index(name, Box::new(index)))
                }
                _ if self.eat_sym("(") => {
                    let mut args = Vec::new();
                    while !self.eat_sym(")") {
                        args.push(self.expr()?);
                        self.eat_sym(",");
                    }
                    Ok(Ex::Call(name, args))
                }
                _ => Ok(Ex::Ident(name)),
            },
            other => Err(error(
                line,
                format!("expected an expression, found {}", describe(&other)),
            )),
        }
    }
}

fn describe(tok: &Tok) -> String {
    match tok {
        Tok::Ident(name) => format!("`{name}`"),
        Tok::Int(v) => format!("`{v}`"),
        Tok::Float(v) => format!("`{v}`"),
        Tok::Str => "a string".into(),
        Tok::Sym(s) => format!("`{s}`"),
        Tok::Eof => "the end of the program".into(),
    }
}
