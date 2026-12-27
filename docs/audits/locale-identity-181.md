# Locale identity audit (#181)

This audit covers the 14 registered packs in `locale/registry.toml`; it does
not change spellings. The unregistered staging tree is not a gate input.

## Translation and parity

The diagnostic absent-row budget is zero for each of the 12 translated packs;
the legacy-placeholder baseline has no entries. The parity baseline records
only the two settled `conversion` keyword omissions in en and la. Validation
of all registered packs and the non-strict parity gate pass. Zero diagnostic
budget does **not** mean zero surface gaps: the parity gate reports 108
unbaselined deferred translated gaps. Each translated pack lacks the keywords
`arena`, `sine`, `aperi`, `punctum`, `spatium`, the types `fiunt`, `fiet`,
and the intrinsics `routed`, `determinans`. These are deferred by the normal
parity gate, not covered by the diagnostic absent-row budget. No pack or
baseline was changed in this audit.

## Heap and intrinsic spellings

The `heap` type is spelled `heap` in both core packs and 11 translated packs;
Hebrew spells it `ערימה`. The unregistered Japanese staging pack spells it
`ヒープ`, noted for completeness only. **Operator question:** should translated
packs be permitted to translate this type, or should it remain an identity row
like `queue` and `stack`? Do not change either spelling without a ruling.

Comparing owned `[intrinsics]` values within each registered pack identifies
these shared spellings (canonical keys shown; a shared spelling alone does not
establish a collision within a receiver family):

- All translated packs and en: `reperta`, `reperi`, `inventa`.
- All translated packs except ar and he, and en: `unio`, `union`.
- hi: `upper` / `maior`, `lower` / `minor`.
- vi, zh-Hans, zh-Hant: `fini` / `terminus`.
- zh-Hans and zh-Hant: `upper` / `maiuscula`, `lower` / `minuscula`,
  `extende` / `expande`.
- la has no duplicate owned intrinsic values.

The existing `locale_pack_completeness_intrinsic_surfaces_resolve_back_per_family`
test checks active registry entries against their owning receiver family; the
above raw duplicate inventory is not itself evidence of an ambiguous dispatch.
The missing translated intrinsic rows listed above are deferred parity gaps,
not evidence that a particular translated spelling should be chosen. Escalate
the heap identity policy and these unresolved surface gaps for a ruling rather
than inventing spellings here.
