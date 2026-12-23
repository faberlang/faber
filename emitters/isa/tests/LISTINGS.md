# ISA listing verification

Run from the repository root, supplying paths to the pre-#1476 Faber provider,
the candidate provider, an existing writable scratch directory, clang, and
llvm-objdump:

```sh
fsh emitters/isa/tests/listings.fab \
  "$REFERENCE_PLUGIN" "$CANDIDATE_PLUGIN" "$SCRATCH_DIR" \
  "$(command -v clang)" "$(command -v llvm-objdump)"
```

The integrated #1476 candidate passed **56 of 56 cases**: all 14 checked-in
LIR fixtures on AArch64 Mach-O and x86-64 ELF, with both `none` and `basic`
optimization. Each case checks byte-for-byte binary parity with the pre-#1476
Faber provider, assembly with clang, the number of decoded instructions, and
the mnemonic sequence after independently disassembling the original and
assembled objects. The verifier normalizes x86 `lock` prefix output and the
`movabsq`/`movq` encoding alias. Co-located helper tests also passed.

The assembler checks syntax and operand encodability, and the instruction
count catches omitted instructions. Mnemonic comparison does not prove that
all operands, relocations, data sections, or execution behavior match; the
pre-#1476 provider is not an independent Rust reference. The scratch directory
is reused and its `listing.s`, `listing.o`, and `candidate.o` files are
overwritten on each case.
