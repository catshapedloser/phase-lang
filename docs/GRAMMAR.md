# Phase Formal Grammar (LALR(1), 0 Conflicts)

Verified 1:1 against `grammar/phase.y` via GNU Bison 2.3 (`0` shift/reduce, `0` reduce/reduce).

## 1. Lexical Rules, `SEMI` Insertion, and `>>` Splitting
- **Whitespace & Comments**: Spaces/tabs/CR ignored; `// ...` line and nested `/* ... */` block comments ignored.
- **Identifiers & Literals**: `IDENT` `[A-Za-z_][A-Za-z0-9_]*`; `INT_LIT` decimal/`0x`/`0b` + optional suffix (`i32`,`u64`,`usize`); `FLOAT_LIT` decimal + optional `f32`/`f64`; `STR_LIT` UTF-8 `"..."` with escapes; `CHAR_LIT` `'...'`.
- **Keywords**: `true` `false` `mod` `use` `pub` `fn` `let` `mut` `struct` `soa` `table` `enum` `type` `const` `extern` `if` `else` `match` `for` `in` `while` `par` `reduce` `region` `return` `break` `continue` `requires` `ensures` `invariant` `assert` `unsafe` `lin` `aff` `copy` `tensor` `mps` `qreg` `qbit` `qkernel` `alloc` `contract` `as`.
- **Built-in Scalar & Quantized Element Types** (resolved in type position): `bool` `char` `i8` `i16` `i32` `i64` `isize` `u8` `u16` `u32` `u64` `usize` `f16` `bf16` `f32` `f64` `b1` (1-bit binary `{-1,+1}`) `t2` (1.58-bit ternary `{-1,0,+1}`).
- **Automatic `SEMI` Rule**: Outside `(...)` and `[...]`, a `\n` after `{IDENT, INT_LIT, FLOAT_LIT, STR_LIT, CHAR_LIT, true, false, qbit, return, break, continue, ), ], }, >}` emits `SEMI` unless the preceding token completes a `#IDENT` or `#IDENT(...)` attribute prefix OR the next token is in `{ {, }, ), ], ',', '.', ';', else, requires, ensures }`.
- **Nested Generic `>>` Rule**: Inside type-argument / generic lists (`<...>`), `>>` (`RSHIFT`) splits into two `>` tokens.

## 2. Operator Precedence (Lowest to Highest)
1. `..` `..=` (non-assoc range) -> `||` (left) -> `&&` (left) -> `==` `!=` `<` `<=` `>` `>=` (non-assoc)
2. `|` (left) -> `^` (left) -> `&` (left) -> `<<` `>>` (left) -> `+` `-` (left) -> `*` `/` `%` `@` (left)
3. `as CastType` (left) -> Unary `!` `-` `*` `&` `&mut` (right) -> Postfix `.ident` `(args)` `[indices]` (left)

## 3. EBNF Grammar (1:1 with `grammar/phase.y`)
```ebnf
Program       ::= ( Item | SEMI )*
Item          ::= Attr* "pub"? ItemBody
Attr          ::= "#" IDENT ( "(" ArgList ")" )?
ItemBody      ::= "mod" IDENT SEMI | "use" UsePath SEMI
                | "const" IDENT ":" Type "=" Expr SEMI
                | "type" IDENT TypeParams? "=" Type SEMI
                | Mode? "struct" IDENT TypeParams? "{" Fields? "}"
                | Mode? "soa" "table" IDENT TypeParams? "{" SoaFields? "}"
                | Mode? "enum" IDENT TypeParams? "{" Variants? "}"
                | FnDecl | QKernelDecl | ExternDecl
UsePath       ::= Path ( "::" "{" IdentList "}" )? ;  Path ::= IDENT ( "::" IDENT )*
Mode          ::= "lin" | "aff" | "copy"
TypeParams    ::= "<" TypeParam ( "," TypeParam )* ">"
TypeParam     ::= Mode? IDENT ( ":" IDENT )? | "@" IDENT
Fields        ::= Field ( ("," | SEMI) Field )* ("," | SEMI)? ;  Field ::= "pub"? IDENT ":" Type
SoaFields     ::= SoaField ( ("," | SEMI) SoaField )* ("," | SEMI)? ;  SoaField ::= ( "@" IDENT )? "pub"? IDENT ":" Type
Variants      ::= Variant ( ("," | SEMI) Variant )* ("," | SEMI)?
Variant       ::= IDENT ( "(" TypeList ")" )?
ExternDecl    ::= "extern" STR_LIT ( FnSig SEMI | "{" ( FnSig SEMI )* "}" )
FnDecl        ::= FnSig Contract* Block
FnSig         ::= "fn" IDENT TypeParams? "(" Params? ")" ( "in" IDENT )? ( "->" Type )?
QKernelDecl   ::= "qkernel" IDENT "(" Params? ")" ( "->" Type )? Contract* Block
Params        ::= Param ( "," Param )* ","? ;  Param ::= "mut"? IDENT ":" Type
Contract      ::= ( "requires" | "ensures" ) Expr
Type          ::= Mode? BaseType ( "@" IDENT )?
BaseType      ::= NonBracketBaseType | "[" Type SEMI Expr "]"
NonBracketBaseType ::= Path ( "<" TypeList ">" )? | "qbit" | "qreg" "<" ConstDim ">"
                | "tensor" "<" Type ">" "[" ExprList "]" | "mps" "<" Type ">" "[" Expr SEMI Expr "]"
                | "&" "mut"? RefInner | "*" "mut"? InnerType
                | "(" TypeList? ")" | "fn" ( "@" IDENT )? "(" TypeList? ")" ( "->" InnerType )?
RefInner      ::= "[" Type ( SEMI Expr )? "]" | Mode? NonBracketBaseType
InnerType     ::= Mode? BaseType ;  ConstDim ::= INT_LIT | IDENT | "(" Expr ")"
CastType      ::= Path | "*" "mut"? CastType | "(" Type ")"
Block         ::= "{" Stmt* TailStmt? "}"
Stmt          ::= SEMI | TailStmt SEMI | Attr* ( "par" Block | "par"? "for" IDENT "in" Expr Block )
                | ( "while" Expr | "unsafe" ) Block
TailStmt      ::= Attr* "let" "mut"? Pattern ( ":" Type )? "=" Expr | UnaryExpr AssignOp Expr
                | ( "return" | "break" ) Expr? | "continue" | ( "invariant" | "assert" ) Expr | Expr
AssignOp      ::= "=" | "+=" | "-=" | "*=" | "/="
Pattern       ::= Path ( "(" PatternList ")" )? | "(" PatternList ")" | "_" | INT_LIT | CHAR_LIT | "true" | "false"
Expr          ::= BinExpr | IfExpr | MatchExpr | ParReduceExpr | ClosureExpr
BinExpr       ::= CastExpr ( BinOp CastExpr )* ;  CastExpr ::= UnaryExpr ( "as" CastType )*
UnaryExpr     ::= ( "!" | "-" | "*" | "&" "mut"? )* PostfixExpr
PostfixExpr   ::= PrimaryExpr ( "." IDENT | "(" ArgList? ")" ( "in" IDENT )? | "[" ExprList "]" )*
PrimaryExpr   ::= Literal | Path | "(" ")" | "(" Expr ( "," ExprList )? ")" | "[" ExprList? ","? "]"
                | Block | "region" IDENT Block | "alloc" "<" Type ">" "(" Expr ")" ( "in" IDENT )?
                | "qreg" "<" ConstDim ">" "(" ")"
                | "tensor" "<" Type ">" "[" ExprList "]" "(" ArgList? ")"
                | "mps" "<" Type ">" "[" Expr SEMI Expr "]" "(" ArgList? ")"
                | "contract" "(" ContractTerm ( "*" ContractTerm )* "->" "[" IdentList? "]" ")"
ContractTerm  ::= IDENT "[" IdentList "]"
IfExpr        ::= "if" Expr Block ( "else" ( Block | IfExpr ) )?
MatchExpr     ::= "match" Expr "{" ( MatchArm ( ("," | SEMI) MatchArm )* ("," | SEMI)? )? "}"
MatchArm      ::= Pattern "=>" Expr
ParReduceExpr ::= "par" "reduce" "(" ReduceOp "," Expr ")" "for" IDENT "in" Expr Block
ReduceOp      ::= "+" | "*" | "&" | "|" | "^" | IDENT
ClosureExpr   ::= "||" Expr | "|" IdentList "|" Expr
ArgList       ::= Arg ( "," Arg )* ","? ;  Arg ::= ( IDENT ":" )? Expr
```
