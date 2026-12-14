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

fn keyword_or_ident(word: &str) -> TokenKind {
    match word {
        "true" => TokenKind::KwTrue,
        "false" => TokenKind::KwFalse,
        "mod" => TokenKind::KwMod,
        "use" => TokenKind::KwUse,
        "pub" => TokenKind::KwPub,
        "fn" => TokenKind::KwFn,
        "let" => TokenKind::KwLet,
        "mut" => TokenKind::KwMut,
        "struct" => TokenKind::KwStruct,
        "soa" => TokenKind::KwSoa,
        "table" => TokenKind::KwTable,
        "enum" => TokenKind::KwEnum,
        "type" => TokenKind::KwType,
        "const" => TokenKind::KwConst,
        "extern" => TokenKind::KwExtern,
        "if" => TokenKind::KwIf,
        "else" => TokenKind::KwElse,
        "match" => TokenKind::KwMatch,
        "for" => TokenKind::KwFor,
        "in" => TokenKind::KwIn,
        "while" => TokenKind::KwWhile,
        "par" => TokenKind::KwPar,
        "reduce" => TokenKind::KwReduce,
        "region" => TokenKind::KwRegion,
        "return" => TokenKind::KwReturn,
        "break" => TokenKind::KwBreak,
        "continue" => TokenKind::KwContinue,
        "requires" => TokenKind::KwRequires,
        "ensures" => TokenKind::KwEnsures,
        "invariant" => TokenKind::KwInvariant,
        "assert" => TokenKind::KwAssert,
        "unsafe" => TokenKind::KwUnsafe,
        "lin" => TokenKind::KwLin,
        "aff" => TokenKind::KwAff,
        "copy" => TokenKind::KwCopy,
        "tensor" => TokenKind::KwTensor,
        "mps" => TokenKind::KwMps,
        "qreg" => TokenKind::KwQreg,
        "qbit" => TokenKind::KwQbit,
        "qkernel" => TokenKind::KwQkernel,
        "alloc" => TokenKind::KwAlloc,
        "contract" => TokenKind::KwContract,
        "as" => TokenKind::KwAs,
        "_" => TokenKind::Underscore,
        _ => TokenKind::Ident(word.to_string()),
    }
}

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
    file_id: u32,
    src: &'a str,
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    col: u32,
}

impl<'a> Lexer<'a> {
    fn new(file_id: u32, src: &'a str) -> Self {
        Self {
            file_id,
            src,
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn peek_char(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn peek_byte(&self, offset: usize) -> Option<u8> {
        self.bytes.get(self.pos + offset).copied()
    }

    fn bump_char(&mut self) -> Option<char> {
        let ch = self.peek_char()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_ws_and_comments(&mut self) -> Result<bool, LexError> {
        let mut saw_newline = false;
        loop {
            match self.peek_byte(0) {
                Some(b' ' | b'\t' | b'\r') => {
                    self.bump_char();
                }
                Some(b'\n') => {
                    saw_newline = true;
                    self.bump_char();
                }
                Some(b'/') if self.peek_byte(1) == Some(b'/') => {
                    self.bump_char();
                    self.bump_char();
                    while let Some(c) = self.peek_char() {
                        if c == '\n' {
                            saw_newline = true;
                            self.bump_char();
                            break;
                        }
                        self.bump_char();
                    }
                }
                Some(b'/') if self.peek_byte(1) == Some(b'*') => {
                    let start_line = self.line;
                    let start_col = self.col;
                    let start_off = self.pos as u32;
                    self.bump_char();
                    self.bump_char();
                    let mut depth = 1usize;
                    while depth > 0 {
                        match (self.peek_byte(0), self.peek_byte(1)) {
                            (Some(b'/'), Some(b'*')) => {
                                depth += 1;
                                self.bump_char();
                                self.bump_char();
                            }
                            (Some(b'*'), Some(b'/')) => {
                                depth -= 1;
                                self.bump_char();
                                self.bump_char();
                            }
                            (Some(b'\n'), _) => {
                                saw_newline = true;
                                self.bump_char();
                            }
                            (Some(_), _) => {
                                self.bump_char();
                            }
                            (None, _) => {
                                return Err(LexError::UnterminatedBlockComment {
                                    line: start_line,
                                    col: start_col,
                                    offset: start_off,
                                });
                            }
                        }
                    }
                }
                _ => break,
            }
        }
        Ok(saw_newline)
    }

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
        let line = self.line;
        let col = self.col;
        let offset = self.pos as u32;
        self.bump_char(); // opening '"'
        let mut out = String::new();
        loop {
            match self.bump_char() {
                Some('"') => {
                    let raw = self.src[start_pos..self.pos].to_string();
                    return Ok((TokenKind::StrLit(out), raw));
                }
                Some('\\') => {
                    out.push(self.lex_escape()?);
                }
                Some(c) => out.push(c),
                None => {
                    return Err(LexError::UnterminatedString {
                        line,
                        col,
                        offset,
                    });
                }
            }
        }
    }

    fn lex_char(&mut self) -> Result<(TokenKind, String), LexError> {
        let start_pos = self.pos;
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
                let raw = self.src[start_pos..self.pos].to_string();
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
        let offset = self.pos as u32;

        if self.peek_byte(0) == Some(b'0') && matches!(self.peek_byte(1), Some(b'x' | b'X' | b'b' | b'B')) {
            let radix = match self.peek_byte(1) {
                Some(b'x' | b'X') => 16,
                _ => 2,
            };
            self.bump_char();
            self.bump_char();
            let digits_start = self.pos;
            while let Some(b) = self.peek_byte(0) {
                let valid = if radix == 16 {
                    b.is_ascii_hexdigit() || b == b'_'
                } else {
                    b == b'0' || b == b'1' || b == b'_'
                };
                if valid {
                    self.bump_char();
                } else {
                    break;
                }
            }
            let digits: String = self.src[digits_start..self.pos]
                .chars()
                .filter(|&c| c != '_')
                .collect();
            if digits.is_empty() {
                let raw = self.src[start_pos..self.pos].to_string();
                return Err(LexError::InvalidNumber {
                    raw,
                    reason: "missing digits after radix prefix".to_string(),
                    line,
                    col,
                    offset,
                });
            }
            let suffix = self.lex_num_suffix();
            let raw = self.src[start_pos..self.pos].to_string();
            let value = u64::from_str_radix(&digits, radix).map_err(|e| LexError::InvalidNumber {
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

        // Decimal integer or float
        while let Some(b) = self.peek_byte(0) {
            if b.is_ascii_digit() || b == b'_' {
                self.bump_char();
            } else {
                break;
            }
        }
        let mut is_float = false;
        if self.peek_byte(0) == Some(b'.') && self.peek_byte(1).is_some_and(|b| b.is_ascii_digit()) {
            is_float = true;
            self.bump_char(); // '.'
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_digit() || b == b'_' {
                    self.bump_char();
                } else {
                    break;
                }
            }
        }
        if matches!(self.peek_byte(0), Some(b'e' | b'E')) {
            is_float = true;
            self.bump_char();
            if matches!(self.peek_byte(0), Some(b'+' | b'-')) {
                self.bump_char();
            }
            let exp_start = self.pos;
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_digit() || b == b'_' {
                    self.bump_char();
                } else {
                    break;
                }
            }
            if !self.src[exp_start..self.pos].chars().any(|c| c.is_ascii_digit()) {
                let raw = self.src[start_pos..self.pos].to_string();
                return Err(LexError::InvalidNumber {
                    raw,
                    reason: "expected exponent digits".to_string(),
                    line,
                    col,
                    offset,
                });
            }
        }

        let num_end = self.pos;
        let suffix = self.lex_num_suffix();
        let raw = self.src[start_pos..self.pos].to_string();
        if matches!(suffix.as_deref(), Some("f16" | "f32" | "f64")) {
            is_float = true;
        }
        let cleaned: String = self.src[start_pos..num_end]
            .chars()
            .filter(|&c| c != '_')
            .collect();

        if is_float {
            let value = cleaned.parse::<f64>().map_err(|e| LexError::InvalidNumber {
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
        } else {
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

    fn lex_num_suffix(&mut self) -> Option<String> {
        let start = self.pos;
        if self.peek_byte(0).is_some_and(|b| b.is_ascii_alphabetic() || b == b'_') {
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    self.bump_char();
                } else {
                    break;
                }
            }
            Some(self.src[start..self.pos].to_string())
        } else {
            None
        }
    }

    fn next_raw_token(&mut self) -> Result<Option<(Token, bool)>, LexError> {
        let saw_newline = self.skip_ws_and_comments()?;
        let start = self.pos as u32;
        let line = self.line;
        let col = self.col;

        let ch = match self.peek_char() {
            Some(c) => c,
            None => return Ok(None),
        };

        let (kind, lexeme) = if ch.is_ascii_alphabetic() || ch == '_' {
            let start_pos = self.pos;
            while let Some(b) = self.peek_byte(0) {
                if b.is_ascii_alphanumeric() || b == b'_' {
                    self.bump_char();
                } else {
                    break;
                }
            }
            let word = &self.src[start_pos..self.pos];
            (keyword_or_ident(word), word.to_string())
        } else if ch.is_ascii_digit() {
            self.lex_number()?
        } else if ch == '"' {
            self.lex_string()?
        } else if ch == '\'' {
            self.lex_char()?
        } else {
            self.bump_char();
            match ch {
                '-' if self.peek_byte(0) == Some(b'>') => {
                    self.bump_char();
                    (TokenKind::Arrow, "->".to_string())
                }
                '-' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::MinusEq, "-=".to_string())
                }
                '-' => (TokenKind::Minus, "-".to_string()),
                '=' if self.peek_byte(0) == Some(b'>') => {
                    self.bump_char();
                    (TokenKind::FatArrow, "=>".to_string())
                }
                '=' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::EqEq, "==".to_string())
                }
                '=' => (TokenKind::Eq, "=".to_string()),
                '.' if self.peek_byte(0) == Some(b'.') && self.peek_byte(1) == Some(b'=') => {
                    self.bump_char();
                    self.bump_char();
                    (TokenKind::DotDotEq, "..=".to_string())
                }
                '.' if self.peek_byte(0) == Some(b'.') => {
                    self.bump_char();
                    (TokenKind::DotDot, "..".to_string())
                }
                '.' => (TokenKind::Dot, ".".to_string()),
                ':' if self.peek_byte(0) == Some(b':') => {
                    self.bump_char();
                    (TokenKind::ColonColon, "::".to_string())
                }
                ':' => (TokenKind::Colon, ":".to_string()),
                '+' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::PlusEq, "+=".to_string())
                }
                '+' => (TokenKind::Plus, "+".to_string()),
                '*' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::StarEq, "*=".to_string())
                }
                '*' => (TokenKind::Star, "*".to_string()),
                '/' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::SlashEq, "/=".to_string())
                }
                '/' => (TokenKind::Slash, "/".to_string()),
                '|' if self.peek_byte(0) == Some(b'|') => {
                    self.bump_char();
                    (TokenKind::OrOr, "||".to_string())
                }
                '|' => (TokenKind::Pipe, "|".to_string()),
                '&' if self.peek_byte(0) == Some(b'&') => {
                    self.bump_char();
                    (TokenKind::AndAnd, "&&".to_string())
                }
                '&' => (TokenKind::Amp, "&".to_string()),
                '!' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::Neq, "!=".to_string())
                }
                '!' => (TokenKind::Bang, "!".to_string()),
                '<' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::Le, "<=".to_string())
                }
                '<' if self.peek_byte(0) == Some(b'<') => {
                    self.bump_char();
                    (TokenKind::LShift, "<<".to_string())
                }
                '<' => (TokenKind::Lt, "<".to_string()),
                '>' if self.peek_byte(0) == Some(b'=') => {
                    self.bump_char();
                    (TokenKind::Ge, ">=".to_string())
                }
                '>' if self.peek_byte(0) == Some(b'>') => {
                    self.bump_char();
                    (TokenKind::RShift, ">>".to_string())
                }
                '>' => (TokenKind::Gt, ">".to_string()),
                '(' => (TokenKind::LParen, "(".to_string()),
                ')' => (TokenKind::RParen, ")".to_string()),
                '{' => (TokenKind::LBrace, "{".to_string()),
                '}' => (TokenKind::RBrace, "}".to_string()),
                '[' => (TokenKind::LBracket, "[".to_string()),
                ']' => (TokenKind::RBracket, "]".to_string()),
                ',' => (TokenKind::Comma, ",".to_string()),
                ';' => (TokenKind::Semi, ";".to_string()),
                '#' => (TokenKind::Hash, "#".to_string()),
                '@' => (TokenKind::At, "@".to_string()),
                '%' => (TokenKind::Percent, "%".to_string()),
                '^' => (TokenKind::Caret, "^".to_string()),
                other => {
                    return Err(LexError::UnexpectedChar {
                        ch: other,
                        line,
                        col,
                        offset: start,
                    });
                }
            }
        };

        let end = self.pos as u32;
        let tok = Token {
            kind,
            span: Span::new(self.file_id, start, end, line, col),
            lexeme,
            is_auto_semi: false,
        };
        Ok(Some((tok, saw_newline)))
    }
}

/// Tokenizes `src` according to the Phase lexical rules in `docs/GRAMMAR.md`,
/// including nested block comments, literals, `>>` splitting inside generic/type lists,
/// and Go-style / attribute-aware `SEMI` insertion.
pub fn tokenize(file_id: u32, src: &str) -> Result<Vec<Token>, LexError> {
    let mut lexer = Lexer::new(file_id, src);
    let mut tokens: Vec<Token> = Vec::new();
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
    let mut pending_split_gt: Option<Token> = None;

    loop {
        let (tok, saw_newline) = if let Some(ptok) = pending_split_gt.take() {
            (ptok, false)
        } else {
            match lexer.next_raw_token()? {
                Some(pair) => pair,
                None => {
                    // Check trailing newline before EOF
                    let trailing_ws = lexer.src.ends_with('\n')
                        || tokens.last().is_some_and(|t| {
                            lexer.src[t.span.end as usize..].contains('\n')
                        });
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
                                    lexeme: ";".to_string(),
                                    is_auto_semi: true,
                                });
                            }
                        }
                    }
                    break;
                }
            }
        };

        // Split `>>` (`RShift`) inside `<...>` generic/type lists when at the matching ()/[] depth.
        let tok = if tok.kind == TokenKind::RShift
            && angle_stack
                .last()
                .is_some_and(|&(bp, bb)| paren_depth == bp && bracket_depth == bb)
        {
            let first_span = Span::new(
                tok.span.file_id,
                tok.span.start,
                tok.span.start + 1,
                tok.span.line,
                tok.span.col,
            );
            let second_span = Span::new(
                tok.span.file_id,
                tok.span.start + 1,
                tok.span.end,
                tok.span.line,
                tok.span.col + 1,
            );
            pending_split_gt = Some(Token {
                kind: TokenKind::Gt,
                span: second_span,
                lexeme: ">".to_string(),
                is_auto_semi: false,
            });
            Token {
                kind: TokenKind::Gt,
                span: first_span,
                lexeme: ">".to_string(),
                is_auto_semi: false,
            }
        } else {
            tok
        };

        // Insert SEMI before `tok` if newline separated from eligible previous token.
        if saw_newline && paren_depth == 0 && bracket_depth == 0 {
            if let Some(last) = last_info {
                if last.triggers_semi
                    && !last.completes_attr
                    && !suppresses_semi_before(&tok.kind)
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
                        lexeme: ";".to_string(),
                        is_auto_semi: true,
                    });
                    attr_state = AttrState::None;
                }
            }
        }

        // Update generic/type context & angle_stack
        if let Some(&(bp, bb)) = angle_stack.last() {
            if paren_depth == bp && bracket_depth == bb {
                match &tok.kind {
                    TokenKind::Lt => angle_stack.push((paren_depth, bracket_depth)),
                    TokenKind::Gt => {
                        angle_stack.pop();
                    }
                    _ => {}
                }
            }
        } else {
            match (&gctx, &tok.kind) {
                (GenericCtx::ExpectGenericKeywordLt, TokenKind::Lt)
                | (GenericCtx::ExpectDeclLt, TokenKind::Lt)
                | (GenericCtx::InType, TokenKind::Lt) => {
                    angle_stack.push((paren_depth, bracket_depth));
                }
                _ => {}
            }
        }

        // Transition generic context state
        match &tok.kind {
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
                    // Check if previous token was KwType vs Struct/Enum/Fn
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
                let is_let_or_const = paren_depth == 0 || in_fn_params || in_struct_enum;
                if is_let_or_const {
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
                // Inside fn(...) params or tuple type; keep InType inside tuple type?
                // Wait: in `fn f(a: T, b: U)`, `,` ends `a`'s type before `b:`.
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
                if gctx == GenericCtx::ExpectGenericKeywordLt && tok.kind != TokenKind::Lt {
                    gctx = GenericCtx::None;
                }
            }
        }

        // Update delimiter nesting & attribute completion state.
        let mut completes_attr = false;
        match &tok.kind {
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
            triggers_semi: triggers_semi(&tok.kind),
            completes_attr,
            span: tok.span,
        });
        tokens.push(tok);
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
        // Only `1\n` and `2\n` don't insert before `}`! Wait: `}` suppresses SEMI before `}`!
        // And `else` suppresses SEMI after `}`! And `{` / `requires` suppress SEMI!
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
