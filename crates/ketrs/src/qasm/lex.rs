//! Lexer for OpenQASM 3 (and 2) source text.

use super::error;
use crate::error::Error;

#[derive(Clone, Debug, PartialEq)]
pub(super) enum Tok {
    Ident(String),
    Int(u64),
    Float(f64),
    Str,
    Sym(&'static str),
    Eof,
}

#[derive(Clone, Debug)]
pub(super) struct Token {
    pub(super) tok: Tok,
    pub(super) line: usize,
}

const SYMBOLS: [&str; 33] = [
    "->", "==", "!=", "<=", ">=", "&&", "||", "**", "<<", ">>", "++", ";", ",", "[", "]", "(", ")",
    "{", "}", ":", "=", "<", ">", "!", "~", "&", "|", "^", "+", "-", "*", "/", "@",
];

pub(super) fn lex(source: &str) -> Result<Vec<Token>, Error> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let (mut i, mut line) = (0, 1);
    while i < bytes.len() {
        let b = bytes[i];
        let rest = &source[i..];
        if b == b'\n' {
            line += 1;
            i += 1;
        } else if rest.starts_with("//") {
            match rest.find('\n') {
                Some(nl) => i += nl,
                None => i = bytes.len(),
            }
        } else if rest.starts_with("/*") {
            let start_line = line;
            i += 2;
            let body = &source[i..];
            let Some(end) = body.find("*/") else {
                return Err(error(start_line, "unterminated block comment"));
            };
            line += body[..end].bytes().filter(|&ch| ch == b'\n').count();
            i += end + 2;
        } else if b == b'"' {
            let start_line = line;
            i += 1;
            let body = &source[i..];
            let Some(end) = body.find('"') else {
                return Err(error(start_line, "unterminated string literal"));
            };
            line += body[..end].bytes().filter(|&ch| ch == b'\n').count();
            i += end + 1;
            tokens.push(Token {
                tok: Tok::Str,
                line: start_line,
            });
        } else if b.is_ascii_digit()
            || (b == b'.' && bytes.get(i + 1).is_some_and(u8::is_ascii_digit))
        {
            let start = i;
            let mut float = false;
            let mut has_underscore = false;
            while i < bytes.len() {
                let d = bytes[i];
                if d.is_ascii_digit() {
                    i += 1;
                } else if d == b'_' {
                    has_underscore = true;
                    i += 1;
                } else if d == b'.' {
                    float = true;
                    i += 1;
                } else if (d == b'e' || d == b'E')
                    && bytes
                        .get(i + 1)
                        .is_some_and(|n| n.is_ascii_digit() || *n == b'-' || *n == b'+')
                {
                    float = true;
                    i += 2;
                } else {
                    break;
                }
            }
            let slice = &source[start..i];
            let owned;
            let text = if has_underscore {
                owned = slice.replace('_', "");
                owned.as_str()
            } else {
                slice
            };
            let tok = if float {
                Tok::Float(
                    text.parse()
                        .map_err(|_| error(line, format!("bad number {text}")))?,
                )
            } else {
                Tok::Int(
                    text.parse()
                        .map_err(|_| error(line, format!("bad number {text}")))?,
                )
            };
            tokens.push(Token { tok, line });
        } else {
            let c = rest.chars().next().expect("i < bytes.len()");
            if c.is_whitespace() {
                i += c.len_utf8();
            } else if c.is_alphabetic() || c == '_' || c == '$' {
                let start = i;
                for ch in rest.chars() {
                    if ch.is_alphanumeric() || ch == '_' || ch == '$' {
                        i += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                tokens.push(Token {
                    tok: Tok::Ident(source[start..i].to_owned()),
                    line,
                });
            } else {
                let sym = SYMBOLS
                    .iter()
                    .copied()
                    .find(|s| rest.starts_with(s))
                    .ok_or_else(|| error(line, format!("unexpected character {c:?}")))?;
                i += sym.len();
                tokens.push(Token {
                    tok: Tok::Sym(sym),
                    line,
                });
            }
        }
    }
    tokens.push(Token {
        tok: Tok::Eof,
        line,
    });
    Ok(tokens)
}
