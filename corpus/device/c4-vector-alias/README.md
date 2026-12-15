# Register vectors are values on every device

Storing a register-class vector copies it. A `vector<T, size N>` is a value
type, not a buffer-backed collection (`grammar/EBNF.md`, the type table:
"register-class numeric vector with static width `N` ... not buffer-backed";
and the copy-into section, "a value type is written by `←`"). Tensors, lists
and maps keep reference identity; a vector stored into one of their rows does
not.

Run `faber run corpus/acceptance/c4-vector-alias --device <cpu|metal> -- 3 0`.
Mode 0 stores the same vector in two tensor rows, then changes row 0 lane 3.
The two rows are independent copies, so row 0 lane 3 prints 9 while row 1 lane
3 and the original vector's lane 3 stay 4. Mode 1 stores two separate vectors
and prints the same lines: sharing a source vector and not sharing it are
indistinguishable, which is the rule.

Every execution path agrees: the MIR runner copies a register-class value on
every element, field and entry store (`DenseStorage::set`, `project_write`),
device tensor packing already used independent row values, and the type
classification (`TypeTable::is_aliasing_container`) no longer lists vectors
or matrices, so they never alias on `←`.
