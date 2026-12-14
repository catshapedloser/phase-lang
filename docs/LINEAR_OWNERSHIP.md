# Phase Quantum-Unified Linear Ownership & Region Specification

Phase enforces memory safety, race freedom, and quantum no-cloning in a single substructural type system with **zero garbage collection**, **zero reference counting**, and **zero hidden heap allocations**.

## 1. Substructural Kind Lattice (`copy <: aff <: lin`)

Every type `T` has a structural usage mode `mode(T) in {copy, aff, lin}`:

| Mode | Contraction (`dup` / implicit copy) | Weakening (implicit drop) | Default Types |
|---|---|---|---|
| `copy` | Implicitly copyable (bitwise `memcpy`, zero destructor) | Implicitly droppable (no-op) | `i8..i64`, `u8..u64`, `f16..f64`, `bool`, `usize`, `char`, `&T`, `*T`, `*mut T`, `copy struct` of `copy` fields |
| `aff` | **No implicit copy**; move-only by default. Explicit `dup(x)` allowed iff `T: Dup` | Dropped automatically at end of scope / region `r` (at most once) | `tensor<T>[...]`, `mps<T>[...]`, `alloc<T>` handles, `struct`/`enum` with `aff` fields, `&mut T` |
| `lin` | **Forbidden** (`dup(x)` is a compile-time error; Quantum No-Cloning Theorem) | **Forbidden** (must be consumed **exactly once** on every control-flow path) | `qbit`, `qreg<N>`, `lin struct`, linear channels/obligations |

### Lattice, Structs, `Dup` Bounds & Closure Captures
- Subkinding: `copy <: aff <: lin`. A `struct` or `enum` inherits the **supremum** (least upper bound) of its field modes:
  - Any `lin` field => `lin`; else any `aff` field => `aff`; else `copy` (if marked `copy` or all-primitive) or `aff` (if owning a destructor).
- Generic type parameters `<T>` default to `aff`; `<lin T>` accepts `{copy, aff, lin}`; `<copy T>` requires `T: copy`.
- Explicit duplication constraint (`<T: Dup>` / `<aff T: Dup>`): `T: Dup` holds iff `T` is `copy`, or an `aff` built-in (`tensor`, `mps`, `alloc` buffer) or `struct`/`enum` whose fields all satisfy `Dup` (never satisfied by `lin` or `qbit`/`qreg<N>`).
- **Closure Captures & Modes**:
  - Capturing any `lin` binding (by move) produces a **`lin` closure** (must be called exactly once).
  - Capturing a moved `aff` binding or `&mut` borrow produces an **`aff` closure** (NEVER `lin`: auto-dropped if uncalled, moved on call if consuming an `aff` capture).
  - Capturing only `copy` bindings / `&` shared borrows produces a `copy` closure (if no region-bound `&`) or `aff` closure carrying `@r` (`fn@r(...) -> ...`) bound to the shortest captured region `r`.

## 2. Zero-Cost Moves, Reassignment & Early-Exit Cleanup

1. **Move-by-default**: Binding `let y = x`, passing `f(x)`, or returning `x` for `mode(T) in {aff, lin}` performs a **zero-cost move** (`Owned -> Moved`). Reading/borrowing/moving a `Moved` binding is `E_USE_AFTER_MOVE`.
2. **Reassignment (`x = expr`) on `mut` bindings**:
   - Overwriting an `Owned` `lin` variable is `E_LIN_LEAK` (must be consumed/moved before reassigning); overwriting a `Moved` `lin` variable re-establishes `Owned`.
   - Overwriting an `Owned` `aff` variable runs its deterministic destructor before storing the new value (preventing leaks).
3. **Branch & Early-Exit Consistency**:
   - Across `if`/`else` and `match` arms, divergent moves of `aff` emit a stack drop-flag (or drop at the unmoved arm exit), whereas every live `lin` binding must have identical post-state (`Consumed` or `Owned`) on every branch (`E_LIN_BRANCH_MISMATCH`).
   - On `return`, `break`, and `continue`, the compiler emits deterministic LIFO drops for all live `aff` bindings in exited scopes AND `phase_region_exit` for every exited `region r`, rejecting any unconsumed `lin` binding (`E_LIN_LEAK`).
   - Across loops (`for`, `while`, `par for`), a loop body cannot consume an outer `lin` binding without re-establishing it in the same iteration.
4. **Explicit duplication (`dup`)**: `dup(x) -> T` is valid iff `mode(T) != lin` and `T: Dup`. Deep copies allocate explicitly in the active `region`.

## 3. Quantum No-Cloning, Disjoint Indexing & Classical Simulation Cap

`qbit` and `qreg<N>` are built-in `lin` types modeling physical quantum registers:

1. **No Cloning / No Broadcasting**: `dup(q)`, implicit copies, and immutable shared borrows `&qbit` / `&qreg<N>` are unconditionally rejected (`E_QUANTUM_CLONE`, `E_QUANTUM_SHARED_BORROW`).
2. **Unitary Evolution (`&mut qbit`) & Disjoint Indexing**:
   - Gates (`H(&mut q)`, `RY(&mut q, theta)`, `CNOT(&mut c, &mut t)`) take exclusive `&mut qbit` borrows.
   - Multiple `&mut q[i], &mut q[j]` borrows from the same `qreg<N>` are permitted via:
     (a) distinct compile-time constant indices `i != j`, (b) `split_at` disjoint sub-registers, or (c) **single-call argument lists** (`cnot(&mut q[i], &mut q[j])`) guarded by a call-site `i != j` runtime check (trapping if `i == j` unless statically proven `i != j`), ensuring aliased `&mut qbit` handles never persist across statements.
3. **Destructive Consumption & Deterministic Parallel Sampling**:
   - `measure(q) -> bool`, `measure_all(q) -> [bool; N]`, and `reset(q)` consume `lin` ownership (`E_LIN_LEAK` if unconsumed at scope exit).
   - Inside `par reduce` / `par for` shot loops, quantum measurement sampling uses a **deterministic lock-free per-iteration SplitMix64/Philox PRNG** keyed by `(seed, iter_index)`.
4. **Honest Classical Simulation Cap vs Hardware Export**:
   - Classical native execution of dense `qreg<N>` statevectors is explicitly capped (`N <= 20` default, hard limit `N <= 24` = 256 MiB for `Complex<f64>`). Larger qubit counts MUST use low-rank `mps<T>[N; chi]` compression (explicit bond dimension `chi` and truncation error reporting) or QPU export (`--emit qasm` OpenQASM 3.0 / `--emit cudaq`, unbounded `N`).

## 4. Region Inference, Slab Growth & Tensor AD Allocation

1. **Lexical Regions (`region r { ... }`) & Slab Arena Policy**:
   - `region r { ... }` is an expression yielding its block value after exiting `r`.
   - `alloc<T>(n) in r` forbids `lin` element types `T` (`E_LIN_IN_REGION_ALLOC` — arenas cannot drop `lin` obligations).
   - Allocations inside `r` draw cache-aligned memory from `r`'s slab arena (64 KiB initial slab, doubling chained slabs on overflow), reclaimed in `O(1)` at `}` (including on `return`/`break`/`continue`).
2. **Region Inference, Explicit Unification & Escape Analysis**:
   - Single-source borrows infer anonymous region parameters `'r0, 'r1` automatically. Functions returning references selectable from multiple inputs unify explicitly via `<@r>` (`fn pick<@r>(a: &T@r, b: &T@r) -> &T@r`). Values tagged `@r` cannot outlive `region r` (`E_REGION_ESCAPE`).
3. **Tensor Dimensions, Flat Views & Region-Scoped `grad(...)`**:
   - Parameter dimensions in `tensor<T>[dims]` reference in-scope `usize` parameters or compile-time constants (`chi: usize` in `fn f(a: &tensor<f64>[chi, 2, chi], chi: usize)`).
   - `.as_flat() -> &[T]` and `.as_flat_mut() -> &mut [T]` expose zero-copy contiguous 1D slice views.
   - `grad(|x| loss(x), param)` allocates non-scalar gradient tensors in the **caller's active `region r`** (`E_NO_ACTIVE_REGION` outside a `region`).

## 5. Non-Aliasing Disjoint Borrows & Lock-Free Parallelism

1. **Borrow Rules**: Multiple `&T`/`&[T]` allowed (except quantum types); at most one active `&mut T`/`&mut [T]` per place.
2. **Flat Slice ABI**: `&[T]` and `&mut [T]` are strictly `{ ptr: *T, len: usize }` (16 bytes on 64-bit).
3. **`par for` / `par reduce` Data-Race Closure**:
   - Inside `par for i in lo..hi` or `par reduce(...) for i in lo..hi`, any `&mut [T]` / `&mut tensor` slice mutated in the loop may ONLY be **read or written** at the exact same provably injective loop index expression (e.g., `rank[u]` read+written at `u` only — **never** non-injective cross-element reads like `a[(i + 1) % n]` on a mutated slice!). Cross-vertex reads (`rank[v]` while writing `next[u]`) require separate immutable `&[T]` and mutable `&mut [T]` buffers (`E_PAR_ALIAS`).
