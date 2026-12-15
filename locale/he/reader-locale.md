## Conventions (he — עברית טכנית מודרנית, RTL)

Hebrew is the second sealed RTL reader pack (alongside `ar`). Rows are written
in Hebrew script in **logical order**; right-to-left rendering is presentation
only. No row carries a bidi control character.

### Orthography
- Translated rows use Hebrew script only. Multi-word names join with `_`.
- Identity rows keep the shared source spelling (annotation keys, shader/pipeline,
  scan clause words, endian markers, tensor terms of art, `NaN`).

### Register
Modern Hebrew technical prose (`פונקציה`, `מחלקה`, `ממשק`, `מחרוזת`, `שלם`).

### Distinct neighbouring roles
- `varia` (`משתנה`) vs `in` (`הפניה_משתנה`); `nulla` (`ריק`) vs `nihil` (`כלום`)
  vs `vacuum` (`ריק_טיפוס`) vs `vacua` (`ריקון`).
- `iace`/`iacit` = `זרוק`/`זורק`; `si`/`sin`/`secus` = `אם`/`אחרת_אם`/`אחרת`.
- Keyword `modulus` (`עטיפה`) vs type (`טיפוס_עטיפה`); `conversion` (`המר`) vs
  `conversio` (`המרה`).

See `pack.toml` for sealed surface rows; diagnostics under `diagnostics/`.
