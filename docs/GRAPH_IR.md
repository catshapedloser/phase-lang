# Phase Dual-Representation Typed Graph IR (`GRAPH_IR`)

Every Phase program admits an **exact 1-to-1 bijection** between its concrete AST (from `grammar/phase.y`) and its canonical Typed Dual-Representation Graph IR, serialized identically in:
1. **JSON Format**: Conforms strictly to `schema/graph_ir.schema.json` (JSON Schema Draft 2020-12).
2. **Deterministic Binary Format (`.phir`)**: Compact little-endian wire format for zero-copy AI-agent patching, hashing, and compiler cache persistence.

---

## 1. Binary `.phir` Wire Format (Little-Endian)

### Header (40 bytes)
| Offset | Size | Field | Value / Description |
|---|---|---|---|
| `0x00` | 4 | `magic` | `0x50 0x48 0x49 0x52` (`"PHIR"`) |
| `0x04` | 2 | `version` | `1` (`u16`) |
| `0x06` | 2 | `flags` | Bit 0: `canonical_topo_sorted` (`1`), Bits 1..15: `0` |
| `0x08` | 4 | `module_str_id` | `u32` index into String Table |
| `0x0C` | 4 | `num_strings` | `u32` |
| `0x10` | 4 | `num_spans` | `u32` |
| `0x14` | 4 | `num_regions` | `u32` |
| `0x18` | 4 | `num_types` | `u32` |
| `0x1C` | 4 | `num_nodes` | `u32` |
| `0x20` | 4 | `num_edges` | `u32` |
| `0x24` | 4 | `num_roots` | `u32` |

### Canonical Sections (In Fixed Order)
1. **String Table**: `[len: u32, utf8_bytes: [u8; len]] * num_strings` (deduplicated in pre-order traversal for bit-identical determinism).
2. **Source Span Table** (`20 bytes/entry`): `[file_str: u32, start_byte: u32, end_byte: u32, line: u32, col: u32]`.
3. **Region Table** (`12 bytes/entry`): `[name_str: u32, parent_region: u32 (0xFFFFFFFF = none), span_id: u32]`.
4. **Type & Mode Table**:
   - `[mode: u8 (0=copy,1=aff,2=lin), kind: u8, region_id: u32, name_str: u32, bit_width: u16, elem_type: u32, n_params: u16, param_types: [u32; n_params], n_dims: u16, dim_nodes: [u32; n_dims]]`.
   - `dim_nodes` mirrors the `TypeRef` node's `dim` `AstChild` expression NodeIds (`[T; expr]`, `tensor<T>[expr_list]`, `mps<T>[expr; expr]`, `qreg<const_dim>`).
5. **Topological Node Table** (`40 bytes exact/entry`, 8-byte aligned):
   - `kind: u8` (1B), `linearity_mask: u8` (1B), `effect_mask: u16` (2B), `flags: u32` (4B)
   - `type_id: u32` (4B), `region_id: u32` (4B), `span_id: u32` (4B), `op_or_name_str: u32` (4B, `0xFFFFFFFF`=null), `aux_str: u32` (4B, `0xFFFFFFFF`=null), `_reserved: u32` (4B, `0`)
   - `imm_val: u64` (8B: exact raw bits of `i64`, `u64`, `f64::to_bits`, or Unicode scalar `char`).
   - `linearity_mask`: `0x01` `IS_LINEAR`, `0x02` `IS_AFFINE`, `0x04` `IS_COPY`, `0x08` `CONSUMED_ON_EXIT`, `0x10` `BORROW_SHARED`, `0x20` `BORROW_MUT`, `0x40` `EXPLICIT_DUP`.
   - `effect_mask`: `0x0001` `PURE`, `0x0002` `MEM_READ`, `0x0004` `MEM_WRITE`, `0x0008` `REGION_ALLOC`, `0x0010` `PARALLEL_FORK`, `0x0020` `QUANTUM_UNITARY`, `0x0040` `QUANTUM_MEASURE`, `0x0080` `FFI_CALL`, `0x0100` `UNSAFE_OP`, `0x0200` `TENSOR_AD`.
6. **Typed Edge Table** (`16 bytes exact/entry`, sorted by `(src, order, kind, slot_id)`):
   - `src: u32` (4B), `dst: u32` (4B), `kind: u8` (1B), `slot_id: u8` (1B), `order: u16` (2B), `_reserved: u32` (4B, `0`).
7. **Roots & Integrity Footer**:
   - `[root_id: u32] * num_roots`
   - `crc32c: u32` (Castagnoli CRC-32C over all preceding bytes `[0 .. file_len - 4)`).

---

## 2. Numeric Discriminant Tables (`.phir` Binary <-> JSON 1:1)

- **`Type.kind` (`u8`)**: `0=Unit`, `1=Bool`, `2=Int`, `3=UInt`, `4=Float`, `5=Str`, `6=Char`, `7=Named`, `8=Struct`, `9=Enum`, `10=Alias`, `11=Ref`, `12=MutRef`, `13=Slice`, `14=MutSlice`, `15=Ptr`, `16=MutPtr`, `17=Array`, `18=Tuple`, `19=Fn`, `20=Tensor`, `21=Mps`, `22=QBit`, `23=QReg`, `24=Infer`.
- **`Node.kind` (`u8`)**:
  `0=Program`, `1=Mod`, `2=Use`, `3=Const`, `4=TypeAlias`, `5=TypeParam`, `6=TypeRef`, `7=StructDecl`, `8=EnumDecl`, `9=FieldDecl`, `10=VariantDecl`, `11=ExternDecl`, `12=ExternFn`, `13=FnDecl`, `14=QKernelDecl`, `15=Param`, `16=Binding`, `17=ContractRequires`, `18=ContractEnsures`, `19=Block`, `20=Let`, `21=Assign`, `22=Return`, `23=Break`, `24=Continue`, `25=Invariant`, `26=Assert`, `27=Region`, `28=ParBlock`, `29=ParFor`, `30=ParReduce`, `31=For`, `32=While`, `33=UnsafeBlock`, `34=Literal`, `35=PathRef`, `36=TupleLit`, `37=ArrayLit`, `38=Alloc`, `39=QRegNew`, `40=TensorNew`, `41=MpsNew`, `42=TensorContract`, `43=ContractTerm`, `44=UnaryOp`, `45=BinaryOp`, `46=Range`, `47=Cast`, `48=FieldAccess`, `49=Index`, `50=Call`, `51=NamedArg`, `52=If`, `53=Match`, `54=MatchArm`, `55=Closure`, `56=Pattern`, `57=Attr`.
- **`Edge.kind` (`u8`)**: `0=AstChild`, `1=Data`, `2=Control`, `3=Region`, `4=Borrow`, `5=LinearConsume`, `6=TensorContract`, `7=ContractObligation`.
- **`Edge.slot` (`u8`)**:
  `0=item`, `1=attr`, `2=arg`, `3=type_param`, `4=type_ref`, `5=field`, `6=variant`, `7=payload`, `8=param`, `9=ret_type`, `10=requires`, `11=ensures`, `12=stmt`, `13=tail`, `14=pattern`, `15=init`, `16=lhs`, `17=rhs`, `18=value`, `19=cond`, `20=iter_var`, `21=iter_range`, `22=body`, `23=then_branch`, `24=else_branch`, `25=scrutinee`, `26=arm`, `27=term`, `28=dim`, `29=target`, `30=index`, `31=elem`.
- **`Literal` Encoding (`Node.kind == 34`)**: `flags & 0x7`: `0=Int(imm_i64)`, `1=UInt(imm_u64)`, `2=Float(imm_f64)`, `3=Bool((flags>>3)&1)`, `4=Str(op_or_name_str)`, `5=Char(imm_u64 as u32)`; optional type suffix in `aux_str`.
- **`Pattern` Encoding (`Node.kind == 56`)**: `flags & 0x7`: `0=Wildcard('_')`, `1=Path(op_or_name_str)`, `2=VariantTuple(op_or_name_str + payload*)`, `3=Tuple(pattern*)`, `4=LitInt(imm_i64)`, `5=LitBool((flags>>3)&1)`, `6=LitChar(imm_u64 as u32)`.

---

## 3. Lossless 1-to-1 AST <-> Graph IR Bijection

**Spanning `AstChild` Invariant**: Every AST node that syntactically contains a `Type` (`Const`, `TypeAlias`, `FieldDecl`, `Param`, annotated `Let`, `Cast`, `Alloc`, `QRegNew`, `TensorNew`, `MpsNew`, `FnDecl`, `QKernelDecl`, `ExternFn`, `VariantDecl`) owns explicit `TypeRef` `AstChild` child node(s), and each `TypeRef` owns `dim` `AstChild` edges to its dimension expressions (`Type.dim_nodes`). Filtering `edges` to `kind == AstChild` produces a **complete, zero-orphan spanning tree** isomorphic to the parser's AST.

| Grammar Production | `NodeKind` | Ordered `AstChild` Slots (`order = 0..k`) & `flags` | Overlay Edges |
|---|---|---|---|
| `Program` | `Program` | `item[0..n]` | — |
| `Attr` | `Attr` | `arg[0..k]` (`op_or_name_str` = attr name) | — |
| `Mod` / `Use` | `Mod` / `Use` | — (`op_or_name_str` = path, `aux_str` = grouped idents CSV, `flags bit0 = is_pub`) | — |
| `Const` / `TypeAlias` | `Const` / `TypeAlias` | `Const`: `type_ref`, `init`; `TypeAlias`: `type_param*`, `type_ref` (`flags bit0 = is_pub`) | `Data` |
| `TypeParam` / `TypeRef` | `TypeParam` / `TypeRef` | `TypeParam`: none (`flags bit0 = is_region @r`, `bits1..2 = explicit_mode 0..3`, `op_or_name_str` = name, `aux_str` = bound e.g. `"Dup"`); `TypeRef`: `dim*` (exact `dim_nodes` exprs, plus `type_id` for mode/region/structure) | `Region` |
| `StructDecl` / `EnumDecl` | `StructDecl` / `EnumDecl` | `attr*`, `type_param*`, `field*` / `variant*` (`flags bit0 = is_pub`, `bits1..2 = explicit_mode`) | `Region` |
| `FieldDecl` / `VariantDecl` | `FieldDecl` / `VariantDecl` | `FieldDecl`: `type_ref` (`flags bit0 = is_pub`); `VariantDecl`: `payload[0..k]` (`TypeRef` nodes) | — |
| `ExternDecl` / `ExternFn` | `ExternDecl` / `ExternFn` | `ExternDecl`: `item[0..n]` (`ExternFn`s, `aux_str` = ABI `"C"`, `flags bit0 = is_pub`, `bit1 = is_braced_block`); `ExternFn`: `param*`, `ret_type` (`TypeRef`) | `Control` |
| `FnDecl` / `QKernelDecl` | `FnDecl` / `QKernelDecl` | `attr*`, `type_param*`, `param*`, `ret_type` (`TypeRef`), `requires*`, `ensures*`, `body` (`flags bit0 = is_pub`, `aux_str` = fn `in r` region) | `Control`, `ContractObligation` |
| `Param` (`kind == 15`) | `Param` | `type_ref` (`TypeRef`; `op_or_name_str` = param ident, `flags bit0 = is_mut`) | `Data`, `Borrow` |
| `Block` | `Block` | `stmt*`, optional `tail` | `Control`, `Region` |
| `Let` / `Assign` | `Let` / `Assign` | `Let`: `attr*`, `pattern`, optional `type_ref` (`TypeRef`), `init` (`flags bit0 = is_mut`, `bit1 = has_type_ann`); `Assign`: `lhs`, `rhs` (`op_or_name_str` = `=`,`+=`,...) | `Data`, `Borrow`, `LinearConsume` |
| `Return`/`Break`/`Continue` | matching | optional `value` | `Control`, `LinearConsume` |
| `Invariant`/`Assert`/`Requires`/`Ensures` | matching | `cond` | `ContractObligation` |
| `Region` (expr) | `Region` | `body` (`op_or_name_str` = region ident) | `Region` |
| `ParBlock` / `ParFor` / `For` | matching | `attr*`, `iter_var` (`Binding` for `ParFor`/`For`), `iter_range`, `body` | `Control`, `Borrow` |
| `ParReduce` | `ParReduce` | `init`, `iter_var` (`Binding`), `iter_range`, `body` (`op_or_name_str` = reduce op) | `Data`, `Control` |
| `While` / `UnsafeBlock` | matching | `cond` (`While`), `body` | `Control` |
| `If` / `Match` / `MatchArm` | matching | `cond`/`scrutinee`, `then_branch`/`arm*`, `else_branch` | `Control` |
| `Alloc`/`QRegNew`/`TensorNew`/`MpsNew` | matching | `type_ref` (`TypeRef` carrying `dim*`), `arg*` (`Alloc` size or tensor/mps init args; `op_or_name_str` = explicit `in r`) | `Region`, `Data` |
| `TensorContract` / `ContractTerm` | matching | `TensorContract`: `term*` (`aux_str` = out indices CSV); `ContractTerm`: none (`op_or_name_str` = tensor ident, `aux_str` = indices CSV) | `TensorContract`, `Data` |
| `UnaryOp`/`BinaryOp`/`Range`/`Cast` | matching | `Cast`: `lhs`, `type_ref` (`TypeRef`); others: `lhs`, `rhs` (`flags bit0 = ..=` on `Range`, `op_or_name_str` = op) | `Data`, `Borrow` |
| `FieldAccess`/`Index`/`Call`/`NamedArg` | matching | `target`, `index*` / `arg*` (`NamedArg`: `value`, `op_or_name_str` = field name) | `Data`, `Borrow`, `LinearConsume` |
| `TupleLit`/`ArrayLit` | matching | `elem[0..n]` | `Data` |
| `Literal`/`PathRef`/`Closure`/`Pattern` | matching | `Closure`: `param*` (`Binding`), `body` (`flags bit0 = zero_arg_or_or`); `Pattern`: `payload*` | `Data` |
