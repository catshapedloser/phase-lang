use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
pub struct Span {
    pub file_id: u32,
    pub start: u32,
    pub end: u32,
    pub line: u32,
    pub col: u32,
}

impl Span {
    pub fn new(file_id: u32, start: u32, end: u32, line: u32, col: u32) -> Self {
        Self {
            file_id,
            start,
            end,
            line,
            col,
        }
    }

    pub fn merge(self, other: Span) -> Span {
        Span {
            file_id: self.file_id,
            start: self.start.min(other.start),
            end: self.end.max(other.end),
            line: self.line,
            col: self.col,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TokenKind {
    Ident(String),
    IntLit {
        value: u64,
        suffix: Option<String>,
        raw: String,
    },
    FloatLit {
        value: f64,
        suffix: Option<String>,
        raw: String,
    },
    StrLit(String),
    CharLit(char),

    // Keywords (exact docs/GRAMMAR.md & grammar/phase.y set)
    KwTrue,
    KwFalse,
    KwMod,
    KwUse,
    KwPub,
    KwFn,
    KwLet,
    KwMut,
    KwStruct,
    KwSoa,
    KwTable,
    KwEnum,
    KwType,
    KwConst,
    KwExtern,
    KwIf,
    KwElse,
    KwMatch,
    KwFor,
    KwIn,
    KwWhile,
    KwPar,
    KwReduce,
    KwRegion,
    KwReturn,
    KwBreak,
    KwContinue,
    KwRequires,
    KwEnsures,
    KwInvariant,
    KwAssert,
    KwUnsafe,
    KwLin,
    KwAff,
    KwCopy,
    KwTensor,
    KwMps,
    KwQreg,
    KwQbit,
    KwQkernel,
    KwAlloc,
    KwContract,
    KwAs,

    // Multi-char operators & punctuation
    Arrow,      // ->
    FatArrow,   // =>
    DotDot,     // ..
    DotDotEq,   // ..=
    ColonColon, // ::
    PlusEq,     // +=
    MinusEq,    // -=
    StarEq,     // *=
    SlashEq,    // /=
    OrOr,       // ||
    AndAnd,     // &&
    EqEq,       // ==
    Neq,        // !=
    Le,         // <=
    Ge,         // >=
    LShift,     // <<
    RShift,     // >>

    // Single-char operators & punctuation
    LParen,     // (
    RParen,     // )
    LBrace,     // {
    RBrace,     // }
    LBracket,   // [
    RBracket,   // ]
    Comma,      // ,
    Colon,      // :
    Dot,        // .
    Semi,       // ; (explicit or auto-inserted)
    Hash,       // #
    At,         // @
    Underscore, // _
    Plus,       // +
    Minus,      // -
    Star,       // *
    Slash,      // /
    Percent,    // %
    Eq,         // =
    Bang,       // !
    Lt,         // <
    Gt,         // >
    Amp,        // &
    Pipe,       // |
    Caret,      // ^
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    pub lexeme: String,
    pub is_auto_semi: bool,
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum LexError {
    #[error("unexpected character '{ch}' at {line}:{col}")]
    UnexpectedChar { ch: char, line: u32, col: u32, offset: u32 },
    #[error("unterminated string literal at {line}:{col}")]
    UnterminatedString { line: u32, col: u32, offset: u32 },
    #[error("unterminated character literal at {line}:{col}")]
    UnterminatedChar { line: u32, col: u32, offset: u32 },
    #[error("invalid character literal at {line}:{col}: {reason}")]
    InvalidCharLiteral {
        reason: String,
        line: u32,
        col: u32,
        offset: u32,
    },
    #[error("unterminated block comment at {line}:{col}")]
    UnterminatedBlockComment { line: u32, col: u32, offset: u32 },
    #[error("invalid escape sequence '\\{ch}' at {line}:{col}")]
    InvalidEscape { ch: char, line: u32, col: u32, offset: u32 },
    #[error("invalid numeric literal '{raw}' at {line}:{col}: {reason}")]
    InvalidNumber {
        raw: String,
        reason: String,
        line: u32,
        col: u32,
        offset: u32,
    },
}

// 256-entry ASCII character classification LUT
const WS_BIT: u8 = 1 << 0;
const IDENT_START_BIT: u8 = 1 << 1;
const IDENT_CONT_BIT: u8 = 1 << 2;
const DIGIT_BIT: u8 = 1 << 3;
const DEC_NUM_CONT_BIT: u8 = 1 << 4;
const HEX_NUM_CONT_BIT: u8 = 1 << 5;
const BIN_NUM_CONT_BIT: u8 = 1 << 6;

const fn build_char_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    lut[b' ' as usize] |= WS_BIT;
    lut[b'\t' as usize] |= WS_BIT;
    lut[b'\r' as usize] |= WS_BIT;
    lut[b'\n' as usize] |= WS_BIT;

    let mut b = b'a';
    while b <= b'z' {
        lut[b as usize] |= IDENT_START_BIT | IDENT_CONT_BIT;
        if b <= b'f' {
            lut[b as usize] |= HEX_NUM_CONT_BIT;
        }
        b += 1;
    }

    let mut b = b'A';
    while b <= b'Z' {
        lut[b as usize] |= IDENT_START_BIT | IDENT_CONT_BIT;
        if b <= b'F' {
            lut[b as usize] |= HEX_NUM_CONT_BIT;
        }
        b += 1;
    }

    let mut b = b'0';
    while b <= b'9' {
        lut[b as usize] |= IDENT_CONT_BIT | DIGIT_BIT | DEC_NUM_CONT_BIT | HEX_NUM_CONT_BIT;
        if b <= b'1' {
            lut[b as usize] |= BIN_NUM_CONT_BIT;
        }
        b += 1;
    }

    lut[b'_' as usize] |=
        IDENT_START_BIT | IDENT_CONT_BIT | DEC_NUM_CONT_BIT | HEX_NUM_CONT_BIT | BIN_NUM_CONT_BIT;

    lut
}

static CHAR_LUT: [u8; 256] = build_char_lut();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AttrState {
    None,
    SawHash,
    SawAttrIdent,
    InAttrArgs { target_paren_depth: usize },
}

#[derive(Debug, Clone, Copy)]
struct LastTokenInfo {
    triggers_semi: bool,
    completes_attr: bool,
    span: Span,
}

#[inline(always)]
fn keyword_or_ident(word: &str) -> TokenKind {
    let bytes = word.as_bytes();
    match bytes.len() {
        1 => {
            if bytes[0] == b'_' {
                return TokenKind::Underscore;
            }
        }
        2 => match bytes {
            b"fn" => return TokenKind::KwFn,
            b"if" => return TokenKind::KwIf,
            b"in" => return TokenKind::KwIn,
            b"as" => return TokenKind::KwAs,
            _ => {}
        },
        3 => match bytes {
            b"let" => return TokenKind::KwLet,
            b"mut" => return TokenKind::KwMut,
            b"pub" => return TokenKind::KwPub,
            b"for" => return TokenKind::KwFor,
            b"use" => return TokenKind::KwUse,
            b"mod" => return TokenKind::KwMod,
            b"par" => return TokenKind::KwPar,
            b"lin" => return TokenKind::KwLin,
            b"aff" => return TokenKind::KwAff,
            b"soa" => return TokenKind::KwSoa,
            b"mps" => return TokenKind::KwMps,
            _ => {}
        },
        4 => match bytes {
            b"true" => return TokenKind::KwTrue,
            b"else" => return TokenKind::KwElse,
            b"type" => return TokenKind::KwType,
            b"enum" => return TokenKind::KwEnum,
            b"copy" => return TokenKind::KwCopy,
            b"qreg" => return TokenKind::KwQreg,
            b"qbit" => return TokenKind::KwQbit,
            _ => {}
        },
        5 => match bytes {
            b"false" => return TokenKind::KwFalse,
            b"match" => return TokenKind::KwMatch,
            b"while" => return TokenKind::KwWhile,
            b"const" => return TokenKind::KwConst,
            b"break" => return TokenKind::KwBreak,
            b"table" => return TokenKind::KwTable,
            b"alloc" => return TokenKind::KwAlloc,
            _ => {}
        },
        6 => match bytes {
            b"return" => return TokenKind::KwReturn,
            b"struct" => return TokenKind::KwStruct,
            b"tensor" => return TokenKind::KwTensor,
            b"region" => return TokenKind::KwRegion,
            b"reduce" => return TokenKind::KwReduce,
            b"assert" => return TokenKind::KwAssert,
            b"unsafe" => return TokenKind::KwUnsafe,
            b"extern" => return TokenKind::KwExtern,
            _ => {}
        },
        7 => match bytes {
            b"ensures" => return TokenKind::KwEnsures,
            b"qkernel" => return TokenKind::KwQkernel,
            _ => {}
        },
        8 => match bytes {
            b"continue" => return TokenKind::KwContinue,
            b"requires" => return TokenKind::KwRequires,
            b"contract" => return TokenKind::KwContract,
            _ => {}
        },
        9 => {
            if bytes == b"invariant" {
                return TokenKind::KwInvariant;
            }
        }
        _ => {}
    }
    TokenKind::Ident(word.to_owned())
}

#[inline(always)]
fn triggers_semi(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::Ident(_)
            | TokenKind::IntLit { .. }
            | TokenKind::FloatLit { .. }
            | TokenKind::StrLit(_)
            | TokenKind::CharLit(_)
            | TokenKind::KwTrue
            | TokenKind::KwFalse
            | TokenKind::KwQbit
            | TokenKind::KwReturn
            | TokenKind::KwBreak
            | TokenKind::KwContinue
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::RBrace
            | TokenKind::Gt
    )
}

#[inline(always)]
fn suppresses_semi_before(kind: &TokenKind) -> bool {
    matches!(
        kind,
        TokenKind::LBrace
            | TokenKind::RBrace
            | TokenKind::RParen
            | TokenKind::RBracket
            | TokenKind::Comma
            | TokenKind::Dot
            | TokenKind::Semi
            | TokenKind::KwElse
            | TokenKind::KwRequires
            | TokenKind::KwEnsures
    )
}

struct Lexer<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    #[inline]
    fn new(src: &'a str) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    #[inline(always)]
    fn bump_char(&mut self) -> Option<char> {
        let b = *self.bytes.get(self.pos)?;
        if b < 0x80 {
            self.pos += 1;
            if b == b'\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
            Some(b as char)
        } else {
            let ch = self.src[self.pos..].chars().next()?;
            self.pos += ch.len_utf8();
            self.col += 1;
            Some(ch)
        }
    }

    #[inline(always)]
    fn skip_ws_and_comments(&mut self) -> Result<bool, LexError> {
        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = self.pos;
        let mut line = self.line;
        let mut col = self.col;
        let mut saw_newline = false;

        while p < len {
            let b = bytes[p];
            if b == b' ' {
                let start = p;
                p += 1;
                while p < len && bytes[p] == b' ' {
                    p += 1;
                }
                col += (p - start) as u32;
                continue;
            }
            if b == b'\n' {
                saw_newline = true;
                line += 1;
                col = 1;
                p += 1;
                continue;
            }
            if (CHAR_LUT[b as usize] & WS_BIT) != 0 {
                col += 1;
                p += 1;
                continue;
            }

            if b == b'/' && p + 1 < len {
                let next = bytes[p + 1];
                if next == b'/' {
                    p += 2;
                    // Fast byte scan for newline
                    while p < len && bytes[p] != b'\n' {
                        p += 1;
                    }
                    if p < len {
                        saw_newline = true;
                        p += 1;
                        line += 1;
                        col = 1;
                    }
                    continue;
                } else if next == b'*' {
                    let start_line = line;
                    let start_col = col;
                    let start_off = p as u32;
                    p += 2;
                    col += 2;
                    let mut depth = 1usize;
                    while depth > 0 {
                        if p >= len {
                            self.pos = p;
                            self.line = line;
                            self.col = col;
                            return Err(LexError::UnterminatedBlockComment {
                                line: start_line,
                                col: start_col,
                                offset: start_off,
                            });
                        }
                        let c = bytes[p];
                        if c == b'/' && p + 1 < len && bytes[p + 1] == b'*' {
                            depth += 1;
                            p += 2;
                            col += 2;
                        } else if c == b'*' && p + 1 < len && bytes[p + 1] == b'/' {
                            depth -= 1;
                            p += 2;
                            col += 2;
                        } else if c == b'\n' {
                            saw_newline = true;
                            p += 1;
                            line += 1;
                            col = 1;
                        } else {
                            if (c & 0xC0) != 0x80 {
                                col += 1;
                            }
                            p += 1;
                        }
                    }
                    continue;
                }
            }

            break;
        }

        self.pos = p;
        self.line = line;
        self.col = col;
        Ok(saw_newline)
    }

    #[cold]
    fn lex_escape(&mut self) -> Result<char, LexError> {
        let line = self.line;
        let col = self.col;
        let offset = self.pos as u32;
        let ch = self.bump_char().ok_or(LexError::UnterminatedString {
            line,
            col,
            offset,
        })?;
        match ch {
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            '\\' => Ok('\\'),
            '"' => Ok('"'),
            '\'' => Ok('\''),
            '0' => Ok('\0'),
            'x' => {
                let mut val = 0u32;
                for _ in 0..2 {
                    let d = self.bump_char().ok_or(LexError::InvalidEscape {
                        ch: 'x',
                        line,
                        col,
                        offset,
                    })?;
                    let digit = d.to_digit(16).ok_or(LexError::InvalidEscape {
                        ch: d,
                        line,
                        col,
                        offset,
                    })?;
                    val = (val << 4) | digit;
                }
                char::from_u32(val).ok_or(LexError::InvalidEscape {
                    ch: 'x',
                    line,
                    col,
                    offset,
                })
            }
            'u' => {
                if self.bump_char() != Some('{') {
                    return Err(LexError::InvalidEscape {
                        ch: 'u',
                        line,
                        col,
                        offset,
                    });
                }
                let mut val = 0u32;
                let mut digits = 0usize;
                loop {
                    let c = self.bump_char().ok_or(LexError::InvalidEscape {
                        ch: 'u',
                        line,
                        col,
                        offset,
                    })?;
                    if c == '}' {
                        break;
                    }
                    let d = c.to_digit(16).ok_or(LexError::InvalidEscape {
                        ch: c,
                        line,
                        col,
                        offset,
                    })?;
                    digits += 1;
                    if digits > 6 {
                        return Err(LexError::InvalidEscape {
                            ch: c,
                            line,
                            col,
                            offset,
                        });
                    }
                    val = (val << 4) | d;
                }
                if digits == 0 {
                    return Err(LexError::InvalidEscape {
                        ch: 'u',
                        line,
                        col,
                        offset,
                    });
                }
                char::from_u32(val).ok_or(LexError::InvalidEscape {
                    ch: 'u',
                    line,
                    col,
                    offset,
                })
            }
            other => Err(LexError::InvalidEscape {
                ch: other,
                line,
                col,
                offset,
            }),
        }
    }

    fn lex_string(&mut self) -> Result<(TokenKind, String), LexError> {
        let start_pos = self.pos;
        let start_line = self.line;
        let start_col = self.col;
        let start_offset = self.pos as u32;

        let bytes = self.bytes;
        let len = bytes.len();
        let mut p = start_pos + 1; // skip opening '"'
        let mut line = start_line;
        let mut col = start_col + 1;
        let mut chunk_start = p;
        let mut out: Option<String> = None;

        while p < len {
            let b = bytes[p];
            if b == b'"' {
                let s = match out {
                    Some(mut buf) => {
                        buf.push_str(&self.src[chunk_start..p]);
                        buf
                    }
                    None => self.src[chunk_start..p].to_owned(),
                };
                p += 1;
                col += 1;
                self.pos = p;
                self.line = line;
                self.col = col;
                let raw = self.src[start_pos..p].to_owned();
                return Ok((TokenKind::StrLit(s), raw));
            }
            if b == b'\\' {
                let buf = out.get_or_insert_with(|| String::with_capacity(p - chunk_start + 8));
                buf.push_str(&self.src[chunk_start..p]);
                p += 1;
                col += 1;
                self.pos = p;
                self.line = line;
                self.col = col;
                let esc = self.lex_escape()?;
                buf.push(esc);
                p = self.pos;
                line = self.line;
                col = self.col;
                chunk_start = p;
                continue;
            }
            if b == b'\n' {
                line += 1;
                col = 1;
            } else if (b & 0xC0) != 0x80 {
                col += 1;
            }
            p += 1;
        }

        self.pos = p;
        self.line = line;
        self.col = col;
        Err(LexError::UnterminatedString {
            line: start_line,
            col: start_col,
            offset: start_offset,
        })
    }

    fn lex_char(&mut self) -> Result<(TokenKind, String), LexError> {
        let start_pos = self.pos;
        let bytes = self.bytes;
        // Fast path for single unescaped ASCII char literal like 'a'
        if start_pos + 2 < bytes.len() {
            let b1 = bytes[start_pos + 1];
            if b1 < 0x80
                && b1 != b'\\'
                && b1 != b'\''
                && b1 != b'\n'
                && bytes[start_pos + 2] == b'\''
            {
                self.pos = start_pos + 3;
                self.col += 3;
                let raw = self.src[start_pos..self.pos].to_owned();
                return Ok((TokenKind::CharLit(b1 as char), raw));
            }
        }

        let line = self.line;
        let col = self.col;
        let offset = self.pos as u32;
        self.bump_char(); // opening '\''
        let ch = match self.bump_char() {
            Some('\'') => {
                return Err(LexError::InvalidCharLiteral {
                    reason: "empty character literal".to_string(),
                    line,
                    col,
                    offset,
                });
            }
            Some('\\') => self.lex_escape()?,
            Some('\n') | None => {
                return Err(LexError::UnterminatedChar {
                    line,
                    col,
                    offset,
                });
            }
            Some(c) => c,
        };
        match self.bump_char() {
            Some('\'') => {
                let raw = self.src[start_pos..self.pos].to_owned();
                Ok((TokenKind::CharLit(ch), raw))
            }
            Some(_) => Err(LexError::InvalidCharLiteral {
                reason: "too many characters in character literal".to_string(),
                line,
                col,
                offset,
            }),
            None => Err(LexError::UnterminatedChar {
                line,
                col,
                offset,
            }),
        }
    }

    fn lex_number(&mut self) -> Result<(TokenKind, String), LexError> {
        let start_pos = self.pos;
        let line = self.line;
        let col = self.col;
        let offset = start_pos as u32;
        let bytes = self.bytes;
        let len = bytes.len();

        // Hex or binary integer literal
        if bytes[start_pos] == b'0' && start_pos + 1 < len {
            let b1 = bytes[start_pos + 1];
            if matches!(b1, b'x' | b'X' | b'b' | b'B') {
                let (radix, mask) = if b1 == b'x' || b1 == b'X' {
                    (16u32, HEX_NUM_CONT_BIT)
                } else {
                    (2u32, BIN_NUM_CONT_BIT)
                };
                let digits_start = start_pos + 2;
                let mut p = digits_start;
                let mut has_underscore = false;
                let mut has_digit = false;
                while p < len {
                    let b = bytes[p];
                    if (CHAR_LUT[b as usize] & mask) != 0 {
                        if b == b'_' {
                            has_underscore = true;
                        } else {
                            has_digit = true;
                        }
                        p += 1;
                    } else {
                        break;
                    }
                }
                let digits_end = p;
                self.col += (p - start_pos) as u32;
                self.pos = p;

                if !has_digit {
                    let raw = self.src[start_pos..self.pos].to_owned();
                    return Err(LexError::InvalidNumber {
                        raw,
                        reason: "missing digits after radix prefix".to_string(),
                        line,
                        col,
                        offset,
                    });
                }

                let suffix = self.lex_num_suffix();
                let raw = self.src[start_pos..self.pos].to_owned();

                let value = if !has_underscore {
                    u64::from_str_radix(&self.src[digits_start..digits_end], radix)
                } else {
                    let slice = &bytes[digits_start..digits_end];
                    if slice.len() <= 64 {
                        let mut buf = [0u8; 64];
                        let mut n = 0;
                        for &b in slice {
                            if b != b'_' {
                                buf[n] = b;
                                n += 1;
                            }
                        }
                        let s = std::str::from_utf8(&buf[..n]).unwrap();
                        u64::from_str_radix(s, radix)
                    } else {
                        let digits: String = self.src[digits_start..digits_end]
                            .chars()
                            .filter(|&c| c != '_')
                            .collect();
                        u64::from_str_radix(&digits, radix)
                    }
                }
                .map_err(|e| LexError::InvalidNumber {
                    raw: raw.clone(),
                    reason: e.to_string(),
                    line,
                    col,
                    offset,
                })?;

                return Ok((
                    TokenKind::IntLit {
                        value,
                        suffix,
                        raw: raw.clone(),
                    },
                    raw,
                ));
            }
        }

        // Decimal integer or float
        let mut p = start_pos;
        let mut has_underscore = false;
        let mut int_val: u64 = 0;
        let mut int_overflow = false;
        while p < len {
            let b = bytes[p];
            if (CHAR_LUT[b as usize] & DEC_NUM_CONT_BIT) != 0 {
                if b == b'_' {
                    has_underscore = true;
                } else if !int_overflow {
                    match int_val
                        .checked_mul(10)
                        .and_then(|v| v.checked_add((b - b'0') as u64))
                    {
                        Some(v) => int_val = v,
                        None => int_overflow = true,
                    }
                }
                p += 1;
            } else {
                break;
            }
        }

        let mut is_float = false;
        if p + 1 < len && bytes[p] == b'.' && (CHAR_LUT[bytes[p + 1] as usize] & DIGIT_BIT) != 0 {
            is_float = true;
            p += 1; // '.'
            while p < len {
                let b = bytes[p];
                if (CHAR_LUT[b as usize] & DEC_NUM_CONT_BIT) != 0 {
                    if b == b'_' {
                        has_underscore = true;
                    }
                    p += 1;
                } else {
                    break;
                }
            }
        }

        if p < len && matches!(bytes[p], b'e' | b'E') {
            is_float = true;
            p += 1;
            if p < len && matches!(bytes[p], b'+' | b'-') {
                p += 1;
            }
            let mut has_exp_digit = false;
            while p < len {
                let b = bytes[p];
                if (CHAR_LUT[b as usize] & DEC_NUM_CONT_BIT) != 0 {
                    if b == b'_' {
                        has_underscore = true;
                    } else {
                        has_exp_digit = true;
                    }
                    p += 1;
                } else {
                    break;
                }
            }
            if !has_exp_digit {
                self.col += (p - start_pos) as u32;
                self.pos = p;
                let raw = self.src[start_pos..p].to_owned();
                return Err(LexError::InvalidNumber {
                    raw,
                    reason: "expected exponent digits".to_string(),
                    line,
                    col,
                    offset,
                });
            }
        }

        let num_end = p;
        self.col += (p - start_pos) as u32;
        self.pos = p;

        let suffix = self.lex_num_suffix();
        let raw = self.src[start_pos..self.pos].to_owned();
        if matches!(suffix.as_deref(), Some("f16" | "f32" | "f64")) {
            is_float = true;
        }

        if is_float {
            let value = if !has_underscore {
                self.src[start_pos..num_end].parse::<f64>()
            } else {
                let slice = &bytes[start_pos..num_end];
                if slice.len() <= 64 {
                    let mut buf = [0u8; 64];
                    let mut n = 0;
                    for &b in slice {
                        if b != b'_' {
                            buf[n] = b;
                            n += 1;
                        }
                    }
                    let s = std::str::from_utf8(&buf[..n]).unwrap();
                    s.parse::<f64>()
                } else {
                    let cleaned: String = self.src[start_pos..num_end]
                        .chars()
                        .filter(|&c| c != '_')
                        .collect();
                    cleaned.parse::<f64>()
                }
            }
            .map_err(|e| LexError::InvalidNumber {
                raw: raw.clone(),
                reason: e.to_string(),
                line,
                col,
                offset,
            })?;

            Ok((
                TokenKind::FloatLit {
                    value,
                    suffix,
                    raw: raw.clone(),
                },
                raw,
            ))
        } else if !int_overflow {
            Ok((
                TokenKind::IntLit {
                    value: int_val,
                    suffix,
                    raw: raw.clone(),
                },
                raw,
            ))
        } else {
            let cleaned: String = self.src[start_pos..num_end]
                .chars()
                .filter(|&c| c != '_')
                .collect();
            let value = cleaned.parse::<u64>().map_err(|e| LexError::InvalidNumber {
                raw: raw.clone(),
                reason: e.to_string(),
                line,
                col,
                offset,
            })?;
            Ok((
                TokenKind::IntLit {
                    value,
                    suffix,
                    raw: raw.clone(),
                },
                raw,
            ))
        }
    }

    #[inline(always)]
    fn lex_num_suffix(&mut self) -> Option<String> {
        let bytes = self.bytes;
        let len = bytes.len();
        let start = self.pos;
        if start < len && (CHAR_LUT[bytes[start] as usize] & IDENT_START_BIT) != 0 {
            let mut p = start + 1;
            while p < len && (CHAR_LUT[bytes[p] as usize] & IDENT_CONT_BIT) != 0 {
                p += 1;
            }
            self.col += (p - start) as u32;
            self.pos = p;
            Some(self.src[start..p].to_owned())
        } else {
            None
        }
    }
}

/// Tokenizes `src` according to the Phase lexical rules in `docs/GRAMMAR.md`,
/// including nested block comments, literals, `>>` splitting inside generic/type lists,
/// and Go-style / attribute-aware `SEMI` insertion.
pub fn tokenize(file_id: u32, src: &str) -> Result<Vec<Token>, LexError> {
    let mut lexer = Lexer::new(src);
    let mut tokens: Vec<Token> = Vec::with_capacity(src.len() / 3 + 8);
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut brace_depth = 0usize;
    let mut attr_state = AttrState::None;
    let mut last_info: Option<LastTokenInfo> = None;

    // Generic/type `<...>` tracking for `>>` splitting per docs/GRAMMAR.md
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum GenericCtx {
        None,
        ExpectGenericKeywordLt, // after qreg, tensor, mps, alloc
        SawDeclKw,              // after type, struct, enum, fn
        ExpectDeclLt,           // after (type|struct|enum|fn) IDENT
        SawTypeAliasHeader,     // inside `type IDENT <...>` before `=`
        InType,                 // inside type expression
        SawAs,                  // after `as`, next `(` starts type
    }
    let mut gctx = GenericCtx::None;
    let mut fn_param_paren: Option<usize> = None;
    let mut struct_enum_brace: Vec<usize> = Vec::new();
    let mut angle_stack: Vec<(usize, usize)> = Vec::new();
    let mut pending_split_gt: Option<Span> = None;

    let bytes = src.as_bytes();
    let len = bytes.len();

    loop {
        let (mut kind, mut span, mut lexeme, saw_newline) = if let Some(pspan) =
            pending_split_gt.take()
        {
            (TokenKind::Gt, pspan, ">".to_owned(), false)
        } else {
            let saw_newline = lexer.skip_ws_and_comments()?;
            let start_pos = lexer.pos;
            if start_pos >= len {
                // Check trailing newline before EOF
                let trailing_ws = saw_newline
                    || src.ends_with('\n')
                    || tokens
                        .last()
                        .is_some_and(|t| src[t.span.end as usize..].contains('\n'));
                if trailing_ws && paren_depth == 0 && bracket_depth == 0 {
                    if let Some(last) = last_info {
                        if last.triggers_semi && !last.completes_attr {
                            tokens.push(Token {
                                kind: TokenKind::Semi,
                                span: Span::new(
                                    file_id,
                                    last.span.end,
                                    last.span.end,
                                    last.span.line,
                                    last.span.col,
                                ),
                                lexeme: ";".to_owned(),
                                is_auto_semi: true,
                            });
                        }
                    }
                }
                break;
            }

            let start = start_pos as u32;
            let line = lexer.line;
            let col = lexer.col;
            let b = bytes[start_pos];
            let cls = CHAR_LUT[b as usize];

            let (kind, lexeme) = if (cls & IDENT_START_BIT) != 0 {
                let mut p = start_pos + 1;
                while p < len && (CHAR_LUT[bytes[p] as usize] & IDENT_CONT_BIT) != 0 {
                    p += 1;
                }
                lexer.pos = p;
                lexer.col = col + (p - start_pos) as u32;
                let word = &src[start_pos..p];
                let kind = if b >= b'_' {
                    keyword_or_ident(word)
                } else {
                    TokenKind::Ident(word.to_owned())
                };
                (kind, word.to_owned())
            } else if (cls & DIGIT_BIT) != 0 {
                lexer.lex_number()?
            } else if b == b'"' {
                lexer.lex_string()?
            } else if b == b'\'' {
                lexer.lex_char()?
            } else {
                let next = if start_pos + 1 < len {
                    bytes[start_pos + 1]
                } else {
                    0
                };
                match b {
                    b'(' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::LParen, "(".to_owned())
                    }
                    b')' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::RParen, ")".to_owned())
                    }
                    b'{' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::LBrace, "{".to_owned())
                    }
                    b'}' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::RBrace, "}".to_owned())
                    }
                    b'[' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::LBracket, "[".to_owned())
                    }
                    b']' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::RBracket, "]".to_owned())
                    }
                    b',' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::Comma, ",".to_owned())
                    }
                    b';' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::Semi, ";".to_owned())
                    }
                    b'#' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::Hash, "#".to_owned())
                    }
                    b'@' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::At, "@".to_owned())
                    }
                    b'%' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::Percent, "%".to_owned())
                    }
                    b'^' => {
                        lexer.pos = start_pos + 1;
                        lexer.col = col + 1;
                        (TokenKind::Caret, "^".to_owned())
                    }
                    b'-' => match next {
                        b'>' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::Arrow, "->".to_owned())
                        }
                        b'=' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::MinusEq, "-=".to_owned())
                        }
                        _ => {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Minus, "-".to_owned())
                        }
                    },
                    b'=' => match next {
                        b'>' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::FatArrow, "=>".to_owned())
                        }
                        b'=' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::EqEq, "==".to_owned())
                        }
                        _ => {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Eq, "=".to_owned())
                        }
                    },
                    b'.' => {
                        if next == b'.' {
                            if start_pos + 2 < len && bytes[start_pos + 2] == b'=' {
                                lexer.pos = start_pos + 3;
                                lexer.col = col + 3;
                                (TokenKind::DotDotEq, "..=".to_owned())
                            } else {
                                lexer.pos = start_pos + 2;
                                lexer.col = col + 2;
                                (TokenKind::DotDot, "..".to_owned())
                            }
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Dot, ".".to_owned())
                        }
                    }
                    b':' => {
                        if next == b':' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::ColonColon, "::".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Colon, ":".to_owned())
                        }
                    }
                    b'+' => {
                        if next == b'=' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::PlusEq, "+=".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Plus, "+".to_owned())
                        }
                    }
                    b'*' => {
                        if next == b'=' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::StarEq, "*=".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Star, "*".to_owned())
                        }
                    }
                    b'/' => {
                        if next == b'=' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::SlashEq, "/=".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Slash, "/".to_owned())
                        }
                    }
                    b'|' => {
                        if next == b'|' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::OrOr, "||".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Pipe, "|".to_owned())
                        }
                    }
                    b'&' => {
                        if next == b'&' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::AndAnd, "&&".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Amp, "&".to_owned())
                        }
                    }
                    b'!' => {
                        if next == b'=' {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::Neq, "!=".to_owned())
                        } else {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Bang, "!".to_owned())
                        }
                    }
                    b'<' => match next {
                        b'=' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::Le, "<=".to_owned())
                        }
                        b'<' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::LShift, "<<".to_owned())
                        }
                        _ => {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Lt, "<".to_owned())
                        }
                    },
                    b'>' => match next {
                        b'=' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::Ge, ">=".to_owned())
                        }
                        b'>' => {
                            lexer.pos = start_pos + 2;
                            lexer.col = col + 2;
                            (TokenKind::RShift, ">>".to_owned())
                        }
                        _ => {
                            lexer.pos = start_pos + 1;
                            lexer.col = col + 1;
                            (TokenKind::Gt, ">".to_owned())
                        }
                    },
                    _ => {
                        let ch = lexer.bump_char().unwrap();
                        return Err(LexError::UnexpectedChar {
                            ch,
                            line,
                            col,
                            offset: start,
                        });
                    }
                }
            };

            let span = Span::new(file_id, start, lexer.pos as u32, line, col);
            (kind, span, lexeme, saw_newline)
        };

        // Split `>>` (`RShift`) inside `<...>` generic/type lists when at the matching ()/[] depth.
        if !angle_stack.is_empty() && kind == TokenKind::RShift {
            if let Some(&(bp, bb)) = angle_stack.last() {
                if paren_depth == bp && bracket_depth == bb {
                    pending_split_gt = Some(Span::new(
                        span.file_id,
                        span.start + 1,
                        span.end,
                        span.line,
                        span.col + 1,
                    ));
                    span.end = span.start + 1;
                    kind = TokenKind::Gt;
                    lexeme.truncate(1);
                }
            }
        }

        // Insert SEMI before `tok` if newline separated from eligible previous token.
        if saw_newline && paren_depth == 0 && bracket_depth == 0 {
            if let Some(last) = last_info {
                if last.triggers_semi
                    && !last.completes_attr
                    && !suppresses_semi_before(&kind)
                {
                    let semi_span = Span::new(
                        file_id,
                        last.span.end,
                        last.span.end,
                        last.span.line,
                        last.span.col,
                    );
                    tokens.push(Token {
                        kind: TokenKind::Semi,
                        span: semi_span,
                        lexeme: ";".to_owned(),
                        is_auto_semi: true,
                    });
                    attr_state = AttrState::None;
                }
            }
        }

        // Update generic/type context & angle_stack
        if let Some(&(bp, bb)) = angle_stack.last() {
            if paren_depth == bp && bracket_depth == bb {
                match &kind {
                    TokenKind::Lt => angle_stack.push((paren_depth, bracket_depth)),
                    TokenKind::Gt => {
                        angle_stack.pop();
                    }
                    _ => {}
                }
            }
        } else if kind == TokenKind::Lt
            && matches!(
                gctx,
                GenericCtx::ExpectGenericKeywordLt
                    | GenericCtx::ExpectDeclLt
                    | GenericCtx::InType
            )
        {
            angle_stack.push((paren_depth, bracket_depth));
        }

        // Transition generic context state
        match &kind {
            TokenKind::KwQreg | TokenKind::KwTensor | TokenKind::KwMps | TokenKind::KwAlloc => {
                gctx = GenericCtx::ExpectGenericKeywordLt;
            }
            TokenKind::KwType => {
                gctx = GenericCtx::SawDeclKw;
            }
            TokenKind::KwStruct | TokenKind::KwTable | TokenKind::KwEnum => {
                gctx = GenericCtx::SawDeclKw;
                struct_enum_brace.push(brace_depth);
            }
            TokenKind::KwFn => {
                gctx = GenericCtx::SawDeclKw;
                fn_param_paren = Some(paren_depth);
            }
            TokenKind::KwQkernel => {
                fn_param_paren = Some(paren_depth);
            }
            TokenKind::Ident(_) => {
                if gctx == GenericCtx::SawDeclKw {
                    if tokens.last().is_some_and(|t| t.kind == TokenKind::KwType) {
                        gctx = GenericCtx::SawTypeAliasHeader;
                    } else {
                        gctx = GenericCtx::ExpectDeclLt;
                    }
                } else if gctx == GenericCtx::ExpectDeclLt {
                    gctx = GenericCtx::None;
                }
            }
            TokenKind::Lt if gctx == GenericCtx::SawTypeAliasHeader => {
                angle_stack.push((paren_depth, bracket_depth));
            }
            TokenKind::Eq if gctx == GenericCtx::SawTypeAliasHeader => {
                gctx = GenericCtx::InType;
            }
            TokenKind::Arrow => {
                gctx = GenericCtx::InType;
            }
            TokenKind::KwAs => {
                gctx = GenericCtx::SawAs;
            }
            TokenKind::LParen if gctx == GenericCtx::SawAs => {
                gctx = GenericCtx::InType;
            }
            TokenKind::Colon => {
                let in_fn_params = fn_param_paren == Some(paren_depth.saturating_sub(1))
                    || paren_depth == 0;
                let in_struct_enum = struct_enum_brace
                    .last()
                    .is_some_and(|&bd| brace_depth == bd + 1);
                if paren_depth == 0 || in_fn_params || in_struct_enum {
                    gctx = GenericCtx::InType;
                }
            }
            TokenKind::Eq
            | TokenKind::Semi
            | TokenKind::LBrace
            | TokenKind::KwRequires
            | TokenKind::KwEnsures
            | TokenKind::KwIn
                if angle_stack.is_empty() =>
            {
                gctx = GenericCtx::None;
            }
            TokenKind::Comma if angle_stack.is_empty() && paren_depth > 0 => {
                if fn_param_paren.is_some_and(|fp| paren_depth == fp + 1) {
                    gctx = GenericCtx::None;
                }
            }
            TokenKind::RParen if angle_stack.is_empty() => {
                if fn_param_paren.is_some_and(|fp| paren_depth == fp + 1) {
                    fn_param_paren = None;
                }
                if gctx == GenericCtx::InType && paren_depth == 0 {
                    gctx = GenericCtx::None;
                }
            }
            TokenKind::RBrace if angle_stack.is_empty() => {
                if struct_enum_brace
                    .last()
                    .is_some_and(|&bd| brace_depth == bd + 1)
                {
                    struct_enum_brace.pop();
                }
                gctx = GenericCtx::None;
            }
            _ => {
                if gctx == GenericCtx::ExpectGenericKeywordLt && kind != TokenKind::Lt {
                    gctx = GenericCtx::None;
                }
            }
        }

        // Update delimiter nesting & attribute completion state.
        let mut completes_attr = false;
        match &kind {
            TokenKind::LParen => {
                if attr_state == AttrState::SawAttrIdent {
                    attr_state = AttrState::InAttrArgs {
                        target_paren_depth: paren_depth,
                    };
                }
                paren_depth += 1;
            }
            TokenKind::RParen => {
                paren_depth = paren_depth.saturating_sub(1);
                if let AttrState::InAttrArgs { target_paren_depth } = attr_state {
                    if paren_depth == target_paren_depth {
                        completes_attr = true;
                        attr_state = AttrState::None;
                    }
                }
            }
            TokenKind::LBracket => {
                bracket_depth += 1;
                if attr_state == AttrState::SawAttrIdent {
                    attr_state = AttrState::None;
                }
            }
            TokenKind::RBracket => {
                bracket_depth = bracket_depth.saturating_sub(1);
            }
            TokenKind::LBrace => {
                brace_depth += 1;
            }
            TokenKind::RBrace => {
                brace_depth = brace_depth.saturating_sub(1);
            }
            TokenKind::Hash => {
                attr_state = AttrState::SawHash;
            }
            TokenKind::Ident(_) | TokenKind::KwMps | TokenKind::KwSoa
                if attr_state == AttrState::SawHash =>
            {
                completes_attr = true;
                attr_state = AttrState::SawAttrIdent;
            }
            _ => {
                if !matches!(attr_state, AttrState::InAttrArgs { .. }) {
                    attr_state = AttrState::None;
                }
            }
        }

        last_info = Some(LastTokenInfo {
            triggers_semi: triggers_semi(&kind),
            completes_attr,
            span,
        });
        tokens.push(Token {
            kind,
            span,
            lexeme,
            is_auto_semi: false,
        });
    }

    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<TokenKind> {
        tokenize(0, src)
            .expect("lex ok")
            .into_iter()
            .map(|t| t.kind)
            .collect()
    }

    #[test]
    fn test_keywords_and_operators() {
        let ks = kinds(
            "fn qkernel let mut lin aff copy region alloc in par for reduce while if else match return break continue struct enum type const pub use mod extern as requires ensures invariant assert unsafe tensor mps qreg qbit true false contract || && -> => .. ..= :: += -= *= /= << >> == != <= >=",
        );
        assert_eq!(ks[0], TokenKind::KwFn);
        assert_eq!(ks[1], TokenKind::KwQkernel);
        assert!(ks.contains(&TokenKind::KwContract));
        assert!(ks.contains(&TokenKind::OrOr));
        assert!(ks.contains(&TokenKind::DotDotEq));
        assert!(ks.contains(&TokenKind::RShift));
    }

    #[test]
    fn test_literals_and_ranges() {
        let ks = kinds("0..a.len 0..=10 0xFF_u64 0b1010_i32 0.0f32 1.5e-2 'a' '\\n' \"hi\\t\"");
        assert_eq!(
            ks,
            vec![
                TokenKind::IntLit {
                    value: 0,
                    suffix: None,
                    raw: "0".into()
                },
                TokenKind::DotDot,
                TokenKind::Ident("a".into()),
                TokenKind::Dot,
                TokenKind::Ident("len".into()),
                TokenKind::IntLit {
                    value: 0,
                    suffix: None,
                    raw: "0".into()
                },
                TokenKind::DotDotEq,
                TokenKind::IntLit {
                    value: 10,
                    suffix: None,
                    raw: "10".into()
                },
                TokenKind::IntLit {
                    value: 255,
                    suffix: Some("u64".into()),
                    raw: "0xFF_u64".into()
                },
                TokenKind::IntLit {
                    value: 10,
                    suffix: Some("i32".into()),
                    raw: "0b1010_i32".into()
                },
                TokenKind::FloatLit {
                    value: 0.0,
                    suffix: Some("f32".into()),
                    raw: "0.0f32".into()
                },
                TokenKind::FloatLit {
                    value: 0.015,
                    suffix: None,
                    raw: "1.5e-2".into()
                },
                TokenKind::CharLit('a'),
                TokenKind::CharLit('\n'),
                TokenKind::StrLit("hi\t".into()),
            ]
        );
    }

    #[test]
    fn test_nested_block_comments_and_line_comments() {
        let ks = kinds("let a = 1 // comment\n/* outer /* inner */ outer */ let b = 2\n");
        assert_eq!(
            ks,
            vec![
                TokenKind::KwLet,
                TokenKind::Ident("a".into()),
                TokenKind::Eq,
                TokenKind::IntLit {
                    value: 1,
                    suffix: None,
                    raw: "1".into()
                },
                TokenKind::Semi,
                TokenKind::KwLet,
                TokenKind::Ident("b".into()),
                TokenKind::Eq,
                TokenKind::IntLit {
                    value: 2,
                    suffix: None,
                    raw: "2".into()
                },
                TokenKind::Semi,
            ]
        );
    }

    #[test]
    fn test_semi_insertion_triggers_and_suppression() {
        // Attributes suppress SEMI
        let attr_ks = kinds("#gpu\n#tile(64, 64)\npub fn f() {}");
        assert!(!attr_ks.contains(&TokenKind::Semi));

        // qbit and > trigger SEMI
        let q_ks = kinds("type Q = qreg<4>\ntype B = qbit\nfn f() {}");
        assert_eq!(
            q_ks.iter().filter(|k| **k == TokenKind::Semi).count(),
            2
        );

        // CHAR_LIT triggers SEMI
        let c_ks = kinds("let c = 'a'\nreturn c\n");
        assert_eq!(
            c_ks.iter().filter(|k| **k == TokenKind::Semi).count(),
            2
        );

        // else, requires, ensures, { suppress SEMI
        let ctrl_ks = kinds("fn f() -> f64\nrequires x > 0\n{\nif a {\n1\n}\nelse {\n2\n}\n}");
        assert_eq!(
            ctrl_ks.iter().filter(|k| **k == TokenKind::Semi).count(),
            0
        );

        // Inside () and [], newlines do NOT insert SEMI
        let paren_ks = kinds("foo(\na,\nb\n)");
        assert!(!paren_ks.contains(&TokenKind::Semi));
    }

    #[test]
    fn test_lex_all_five_examples() {
        let files = [
            include_str!("../../../examples/side_by_side/01_parallel_reduce/phase.ph"),
            include_str!("../../../examples/side_by_side/02_matmul_tile/phase.ph"),
            include_str!("../../../examples/side_by_side/03_graph_pagerank/phase.ph"),
            include_str!("../../../examples/side_by_side/04_mps_autodiff/phase.ph"),
            include_str!("../../../examples/side_by_side/05_vqe_hybrid/phase.ph"),
        ];
        for (idx, src) in files.iter().enumerate() {
            let toks = tokenize(idx as u32, src).expect("example lexes cleanly");
            assert!(!toks.is_empty());
        }
    }

    #[test]
    fn test_unterminated_comment_error() {
        assert!(matches!(
            tokenize(0, "/* outer /* inner */"),
            Err(LexError::UnterminatedBlockComment { .. })
        ));
    }

    #[test]
    fn test_binary_rshift_does_not_emit_semi_while_generic_splits() {
        let bin_ks = kinds("let x = a >>\n b\n");
        // Only the final `\n` after `b` emits Semi, NOT after `>>`!
        assert_eq!(bin_ks.iter().filter(|k| **k == TokenKind::Semi).count(), 1);
        assert!(bin_ks.contains(&TokenKind::RShift));

        let gen_ks = kinds("type Nested = Vec<qreg<2>>\ntype Next = i32\n");
        assert_eq!(gen_ks.iter().filter(|k| **k == TokenKind::Semi).count(), 2);
        assert!(!gen_ks.contains(&TokenKind::RShift));
    }
}
