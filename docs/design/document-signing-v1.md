# Faber Document Signing Specification (v1)

Normative v1 specification for whole-document signing of `.fab` files using repeatable,
terminal `+++ signature` sections. Settles the framing, signer-message, and external
trust decisions tracked by `prior work`, `prior work`, and `prior work` (promoted ahead of `prior work`
to authenticate official published open-source `.fab` releases).

## Goals and Scope

A `.fab` signature attests to the exact bytes of the **file it lives in**—without runtime
consequences, without restricting open-source modification or redistribution, and without
coupling the signature to repository paths or package layout.

- **Single-file provenance:** Copying or vendoring one `.fab` file preserves its signature.
  Any edit to the unsigned bytes invalidates the digest; any edit to signer claims
  invalidates the signature.
- **Release-bound publication:** Official releases stamp each shipped `.fab` file at
  publication/export time with `role = "publisher"` and `release = "<version>"`. Rotating
  or revoking a release key requires only updating the external key registry and cutting a
  new release.
- **Additive multi-signing:** Future signatures (for example, `role = "author"`,
  `role = "reviewer"`, or a later package-level attestation) append as additional terminal
  `+++ signature` sections without rewriting earlier bytes or invalidating existing
  signatures.
- **Unsigned source compatibility:** Ordinary unsigned `.fab` files remain valid for
  normal editing, checking, compilation, and execution. Requiring a signature is always
  an external policy decision.

---

## 1. Reversible Trailer Framing and Marker Grammar (`prior work`)

### 1.1 Document Layout and Terminal-Only Rule

A signed `.fab` file consists of an **unsigned document prefix** `U` followed by a
**single line-ending separator** `EOL` and one or more **terminal signature sections**:

```text
<unsigned-document-bytes U><EOL><sig-section-1>[<EOL><sig-section-2> ...]
```

Rules enforced by the document scanner (`crates/radix-module/src/driver/frontmatter.rs`):

1. **Scanner authority:** Section boundaries are recognized exclusively by the Faber
   document scanner. Lines beginning with `+++` inside an open multiline `«…»` guillemet
   string or backtick template literal within a `+++ faber` / `+++ faber test` section are
   string payload, never markers.
2. **Terminal-only invariant:** Once the first `+++ signature` marker appears, **only**
   `+++ signature` markers may follow. Any ordinary section marker (including bare `+++`,
   `+++ toml`, `+++ faber`, `+++ faber test`, `+++ license`, `+++ latex explain`, stream
   sections, `+++ sexp`, or `+++ lean`) after a `+++ signature` marker is a hard scanner
   error (`SectionAfterSignature`).
3. **No signature-only documents:** A file cannot begin with `+++ signature` at byte 0
   (`m0 == 0`) and cannot consist solely of signature sections without a program, test, or
   IR section (`MissingProgram`).
4. **Canonical section rank:** `signature` has `Multiplicity::Repeatable`, canonical rank
   `15` (strictly after `lean proof` at rank `14`), and non-empty payload enforcement
   (empty or whitespace-only signature payloads are rejected).
5. **No program participation:** Signature sections never supply executable code, top-level
   TOML metadata, locale overrides, or diagnostics expectations.

### 1.2 Marker Grammar

Every signature marker line has the exact physical-line syntax (column 0, single ASCII
space `0x20` separators, no tabs, no leading or trailing spaces):

```ebnf
SIGNATURE_MARKER = "+++ signature " SIGNING_ALG " " DIGEST_ALG ":" DIGEST_HEX
SIGNING_ALG      = [a-z][a-z0-9-]*
DIGEST_ALG       = [a-z][a-z0-9-]*
DIGEST_HEX       = [0-9a-f]+    (* even length, 32..=256 hex chars; exact 64 for sha256 *)
```

- **Scanner vs. verifier split:**
  - Syntactically malformed markers (wrong token count, tabs, trailing space, uppercase
    hex, missing `:`, wrong length for `sha256`) are rejected at scan time with
    `FrontmatterError::MalformedMarker`.
  - Syntactically well-formed markers naming an algorithm not supported by v1 (for
    example, a future post-quantum algorithm appended beside an `ed25519` signature) are
    accepted by the scanner and reported distinctly by the v1 verifier as
    `UnsupportedAlgorithm`.
- **v1 supported pair:** `SIGNING_ALG = "ed25519"`, `DIGEST_ALG = "sha256"` (exact 64
  lowercase hex characters).

### 1.3 Single-EOL Separator Law (Exact Byte Recovery)

Let `m0` be the 0-based byte offset of the first `+++ signature` marker line in `source`.
Because `m0 > 0` and every marker starts at column 0 of a physical line, `source[..m0]`
always ends with a line ending: either CRLF (`\r\n`, `eol_len = 2`) or LF (`\n`,
`eol_len = 1`).

- **Recovery rule (strip):**
  ```text
  eol_len       = 2 if source[..m0].ends_with("\r\n") else 1
  unsigned_end  = m0 - eol_len
  unsigned_bytes = &source[..unsigned_end]
  ```
- **First-append rule (signing an unsigned document `U`):**
  1. `U` must be valid, non-empty, must not start with UTF-8 BOM (`U+FEFF`), and must not
     end with a lone CR (`\r` not preceded/followed by `\n`).
  2. Choose `EOL = "\r\n"` if `U` ends with `\r\n` (or has no final newline and uses CRLF
     line endings); otherwise `EOL = "\n"`.
  3. Append `EOL` + `<marker-line>` + `EOL` + `<canonical-toml-payload>` (every payload
     line terminated by `EOL`).
- **Why this is bijective (zero newline ambiguity):**
  - If `U` **ends with `\n`** (the standard case), appending `EOL = "\n"` produces
    `\n\n+++ signature ...` — an empty visual separator line before the first signature
    marker. Stripping the single `EOL` immediately before `m0` removes that empty separator
    line and recovers `U` including its final `\n`.
  - If `U` **does not end with `\n`**, appending `EOL = "\n"` produces
    `...<last-char>\n+++ signature ...` — no empty separator line before `m0`. Stripping
    the single `EOL` immediately before `m0` removes that forced line break and recovers
    `U` without a final `\n`.
  - If `U` **ends with trailing blank lines** (e.g. `\n\n`), appending `EOL = "\n"`
    produces `\n\n\n+++ signature ...`. Stripping the single `EOL` immediately before `m0`
    recovers `U` with all authored trailing blank lines intact.
  - Crucially, the preceding non-signature section in `SplitFrontmatter` ends at
    `unsigned_end` (not `content_end`), so `shebang`, `frontmatter_text`, `body`, `test`,
    and all ordinary `sections` are **byte-for-byte identical** before and after signing—
    preserving `portable_lean_freshness_stamp` even for source-only files lacking a final
    newline.

- **Subsequent-append rule (appending signature #2+ to an already-signed document `S`):**
  1. Verify that `S` has no malformed trailer and that all existing signatures using the
     same digest algorithm declare the same recomputed digest of `U` (refuse without
     mutating `S` otherwise).
  2. Never rewrite any existing byte of `S[..S.len()]`.
  3. Choose `EOL` matching `S`'s trailer line ending (`\r\n` if the last marker line ends
     in `\r\n`, else `\n`).
  4. If `S` ends with `\n` (the normal case for signed trailers), append **one** `EOL`
     (creating one empty separator line between signature sections), then `<marker-line>`,
     `EOL`, and `<canonical-toml-payload>` terminated by `EOL`.
  5. If an externally produced signed document `S` omitted the final newline on its last
     signature section, append **two** `EOL`s (closing the previous payload line and adding
     the inter-section empty separator line), then `<marker-line>`, `EOL`, and the payload.
     Because the scanner strips the single empty separator line before marker #2, signature
     #1's parsed TOML claims and `U` remain completely unchanged.

### 1.4 Worked Indexed Byte Examples

Every digest below is computed over the exact raw UTF-8 bytes of `U`:

| Case | Raw `U` (escaped) | `len(U)` | `m0` after first append | `eol_len` | Recovered `source[..m0 - eol_len]` | `sha256(U)` |
| --- | --- | ---: | ---: | ---: | --- | --- |
| No final newline | `main {}` | 7 | 8 (`main {}\n+++ ...`) | 1 | `source[..7]` = `main {}` | `153f967d08b5de278ada701541b5c56d0ab9731b9353433367587a48345b0652` |
| Single LF | `main {}\n` | 8 | 9 (`main {}\n\n+++ ...`) | 1 | `source[..8]` = `main {}\n` | `a75839bee76cc0df4a453a5c9347dfc6708b61116032afc27266a6ad9759d6c1` |
| Trailing blank LF | `main {}\n\n` | 9 | 10 (`main {}\n\n\n+++ ...`) | 1 | `source[..9]` = `main {}\n\n` | `886f519f7777d29c3816456b61e492a26722e29eb17d7bf6911af59e9c596ac4` |
| Single CRLF | `main {}\r\n` | 9 | 11 (`main {}\r\n\r\n+++ ...`) | 2 | `source[..9]` = `main {}\r\n` | `b9a1d8703c374bc5b6b89370b82caab2623adc46c47c97b4551918dec44f0362` |
| Trailing blank CRLF | `main {}\r\n\r\n` | 11 | 13 (`main {}\r\n\r\n\r\n+++ ...`) | 2 | `source[..11]` = `main {}\r\n\r\n` | `bef92e05a32eff9f035f4231510387621c5dce5a25c5580abcb02f91d3457715` |
| Shebang, no final NL | `#!/usr/bin/env faber\nmain {}` | 28 | 29 | 1 | `source[..28]` (includes shebang) | `c247a5e0daae0264c2b2a435a2b16cf0d7f7a77e050713139c1576011d7911a6` |
| Legacy bare `+++` header | `+++\nlocale = "en"\n+++\nmain {}\n` | 30 | 31 | 1 | `source[..30]` (includes bare header) | `31512d951d7a06f8326125a6d23f45e4744c35342cc8f8219210e919a8db37c3` |
| Standard `+++ toml` + `+++ faber` | `+++ toml\nlocale = "en"\n\n+++ faber\nmain {}\n` | 42 | 43 | 1 | `source[..42]` | `429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff` |
| Marker-like line inside `«…»` | `+++ toml\nlocale = "en"\n\n+++ faber\nmain {\n    let string s ← «\n+++ signature ed25519 sha256:0000000000000000000000000000000000000000000000000000000000000000\n»\n}\n` | 164 | 165 | 1 | `source[..164]` (inner line ignored) | `a0f4e6891b4c5e161ad514cce10c51d3a55004a8cb3891cbd5ded146f949ffa9` |

Notice that `main {}` (7 bytes) and `main {}\n` (8 bytes) never collide: the former places
`+++ signature` at offset 8 after a single `\n`, while the latter places `+++ signature`
at offset 9 after `\n\n`.

---

## 2. Versioned Signer Message and TOML Profile (`prior work`)

### 2.1 Algorithm Profile (v1)

| Component | v1 Algorithm | Normative Reference |
| --- | --- | --- |
| Whole-document digest | `sha256` | FIPS 180-4 SHA-256, 64 lowercase ASCII hex characters |
| Signature scheme | `ed25519` | RFC 8032 pure Ed25519 with strict canonical verification ($S < L$, valid encoding) |

### 2.2 Independent TOML Payload Profile (v1)

Each `+++ signature` section body is parsed independently as a strict TOML 1.0 document.

- **Structure:** Flat top-level table only. Tables (`[foo]`), inline tables, arrays,
  dotted keys, and duplicate keys are rejected (`MalformedPayload`).
- **Unknown fields:** Rejected in `version = 1` (`MalformedPayload`). Future schemas that
  introduce new fields MUST bump `version` (e.g. `version = 2`), which v1 verifiers report
  distinctly as `UnsupportedVersion`. This prevents unauthenticated claims from being
  silently ignored.
- **Fields:**

| Key | TOML Type | Required | Rules |
| --- | --- | --- | --- |
| `version` | integer | Required | Must equal `1`. Positive integers `> 1` report `UnsupportedVersion`; `<= 0` or wrong type report `MalformedPayload`. |
| `key` | string | Required | Non-empty ASCII matching `^[A-Za-z0-9._:@/-]{1,128}$`. External trust-store key identifier. |
| `role` | string | Required | Non-empty ASCII matching `^[a-z][a-z0-9_-]{0,63}$`. Standard roles: `"publisher"`, `"author"`, `"reviewer"`, `"ci"`. |
| `created` | string | Required | TOML **quoted string** (not native TOML datetime) in strict RFC 3339 UTC format `YYYY-MM-DDTHH:MM:SSZ` (valid calendar date/time, exact `T` and `Z`). |
| `release` | string | Optional | Non-empty printable ASCII without whitespace (`^[\x21-\x7E]{1,128}$`), e.g. `"1.37.0"`. Binds a file-level signature to a specific release version without binding file path or package layout. |
| `signature` | string | Required | Standard Base64 (RFC 4648 §4, with `=` padding, no whitespace/newlines) encoding the raw signature bytes (for `ed25519`: 64 bytes → 88 Base64 characters ending in `==`). Excluded from the signed message. |

Canonical serialization order emitted by `faber sign` (one key-value pair per line,
double-quoted strings, LF/CRLF matching trailer EOL):
`version`, `key`, `role`, optional `release`, `created`, `signature`.

### 2.3 Canonical Signed Message Bytes (v1)

Each signer signs the exact byte sequence constructed from its own marker algorithms, the
recomputed/declared document digest, and its own parsed claims (excluding `signature` and
`version`, as `version = 1` is fixed by the domain tag):

```text
lp(bytes) = u32_be(len(bytes)) || bytes

message =
    b"faber.document.signature.v1\n"       // 28-byte domain + schema version tag
 || lp(ascii(signing_alg))                 // e.g. "ed25519"
 || lp(ascii(digest_alg))                  // e.g. "sha256"
 || lp(ascii(digest_hex))                  // exact 64 lowercase ASCII hex chars
 || u32_be(len(claims))                    // number of signed claims
 || for (k, v) in sort_by_utf8_key(claims):
        lp(utf8(k)) || lp(utf8(v))
```

Where `claims` contains every present signed claim string (`created`, `key`, optional
`release`, `role`), sorted in ascending UTF-8 byte order of `k` (`"created"`, `"key"`,
optional `"release"`, `"role"`).

**Security properties guaranteed by this framing:**
1. **Domain separation:** The literal prefix `faber.document.signature.v1\n` ensures a
   document signature cannot collide with any other Ed25519 message domain.
2. **No concatenation ambiguity:** Every variable-length token and claim is preceded by a
   4-byte big-endian unsigned byte length (`u32_be`), and `len(claims)` is explicitly
   encoded.
3. **Omitted vs. empty distinction:** Omitting `release` yields `claim_count = 3`; an
   empty value (if ever permitted in a future version) would yield `claim_count = 4` with
   length `0`.
4. **Claim integrity:** Modifying `role`, `release`, `created`, `key`, `signing_alg`,
   `digest_alg`, or `digest_hex` alters the signed message bytes and fails verification.
5. **Multi-signer independence:** Appending a second signature section does not change
   `U`, `digest_hex`, or any field of signature #1, so signature #1's message bytes and
   signature stay bit-for-bit identical.

### 2.4 Worked Message Byte Vector

For the standard 42-byte document (`+++ toml\nlocale = "en"\n\n+++ faber\nmain {}\n`,
`sha256 = 429d11a1bbcf06923cde1e5186467c4da161898a5e65cf6429aa59bd02243cff`) with:
- `signing_alg = "ed25519"`, `digest_alg = "sha256"`
- `key = "faberlang-release-2026-12"`, `role = "publisher"`, `release = "1.37.0"`,
  `created = "2026-12-13T17:00:00Z"`

The canonical message is **234 bytes** (`sha256 = 11aa72e0ce98d320b048662b46191193a16b209207ffc3b4d61c5d35dbb70b53`):

```text
66616265722e646f63756d656e742e7369676e61747572652e76310a   # "faber.document.signature.v1\n" (28)
00000007 65643235353139                                    # lp("ed25519")
00000006 736861323536                                      # lp("sha256")
00000040 343239643131613162626366303639323363646531653531  # lp(digest_hex) (64 bytes)
         383634363763346461313631383938613565363563663634
         32396161353962643032323433636666
00000004                                                   # claim_count = 4
00000007 63726561746564  00000014 323032362d31322d31335431373a30303a30305a
00000003 6b6579          00000019 66616265726c616e672d72656c656173652d323032362d3132
00000007 72656c65617365  00000006 312e33372e30
00000004 726f6c65        00000009 7075626c6973686572
```

Omitting `release` produces a distinct **213-byte** message
(`sha256 = b47de83718918042dc887e7f4ee5f97c4c50bdf7a42a5255ad738e1f7df50242`) with
`claim_count = 3`.

### 2.5 Cryptographic Implementation Ownership

- **Immediate CLI/library path:** `radix` (`faber sign` / `faber verify` and reusable
  verification crate/module) uses `handroll::sha256` + `handroll::base64` and
  `ring::signature::{Ed25519KeyPair, UnparsedPublicKey, ED25519}` (all already present in
  `Cargo.lock`), supporting RFC 8410 PKCS#8 private key PEM and SPKI public key PEM as well
  as raw Base64 32-byte public keys in trust files.
- **Pure-Faber cross-check path (`prior work`):** Pure-Faber Ed25519 in `norma:crypto` implements
  the same RFC 8032 / RFC 8410 primitives and cross-checks against the shared v1 test
  vectors (`prior work`, `prior work`) without blocking initial CLI and release-signing delivery.

---

## 3. External Trust, Key Rotation, Revocation, and Quorum Policy (`prior work`)

### 3.1 Separation of Cryptographic Verification and Trust Policy

Verification is strictly two-stage:

1. **validation step 1 — Cryptographic Verification (per signature section):**
   For each `+++ signature` section in file order, independently classify:
   - `Valid` — declared digest equals recomputed digest of `U` **and** signature verifies
     under the resolved public key.
   - `DigestMismatch` — declared digest differs from recomputed digest of `U` (file was
     modified after signing, or conflicting digests across markers).
   - `InvalidSignature` — digest matches and key is known, but cryptographic signature
     verification failed (tampered claim such as `role`/`release`/`created`, or forged
     signature).
   - `UnknownKey` — `key` ID is not present in the caller's external trust store.
   - `UnsupportedVersion` — payload `version` is a positive integer other than `1`.
   - `UnsupportedAlgorithm` — `signing_alg` or `digest_alg` is not supported by v1.
   - `MalformedPayload` — invalid TOML, duplicate keys, missing/invalid fields, or unknown
     fields in `version = 1`.

2. **validation step 2 — External Policy Evaluation (whole document):**
   Policy inputs ALWAYS come from trusted caller configuration (external TOML file and/or
   CLI flags), **never** from inside the `.fab` document. A `.fab` file cannot declare its
   own trusted keys, required roles, or quorum.

### 3.2 External Trust & Policy File Format (v1)

```toml
version = 1

[policy]
# "optional": unsigned documents pass (UnsignedAllowed); any present signature must still verify
# "required": document MUST satisfy every [[policy.require]] rule (unsigned/stripped files fail)
mode = "required"
# Optional expected release claim (also overridable via CLI `--release`)
# release = "1.37.0"
# Optional minimum count of distinct authorized principals across all satisfied rules
min_distinct_principals = 1

[[policy.require]]
role = "publisher"
min_signers = 1

[[keys]]
id = "faberlang-release-2026-12"
principal = "faberlang-release"
algorithm = "ed25519"
# Standard Base64 of raw 32-byte Ed25519 public key (mutually exclusive with public_key_pem)
public_key = "<base64-32-bytes>"
roles = ["publisher"]
status = "active"              # "active" | "rotated" | "revoked"
not_before = "2026-12-01T00:00:00Z"
# not_after = "2027-03-01T00:00:00Z"
# revoked_at = "2026-12-20T00:00:00Z"
# releases = ["1.37.0"]        # optional allowlist of release versions this key may attest
```

### 3.3 Authorization, Rotation, Revocation, and Quorum Rules

For a `Valid` Stage-1 signature to count toward policy satisfaction, ALL of the following
must hold:

1. **Key status:**
   - `active`: authorized for signing and verification.
   - `rotated`: authorized only for verifying historical releases within its `not_before` /
     `not_after` window and `releases` allowlist (if configured); refused by `faber sign`
     for new signatures and disallowed if the policy requests `active_only = true`.
   - `revoked`: **never** counts toward any policy rule. Reported distinctly as
     `RevokedKey` (even when cryptographically valid).
2. **Role grant:** The claimed `role` in the signature MUST appear in the key's `roles`
   list in the external trust file. Otherwise reported as `UnauthorizedRole`.
3. **Time bounds:** When `not_before` or `not_after` is configured on the key, the signed
   `created` timestamp MUST satisfy `not_before <= created <= not_after`. Otherwise
   reported as `OutsideKeyValidity`. (Note: `created` is signer-asserted; external
   `revoked` status always overrides timestamps.)
4. **Release binding:**
   - If the key defines `releases = [...]`, the signature's `release` claim MUST be present
     and in that list (`ReleaseNotAllowed`).
   - If the policy or CLI specifies an expected `release` (e.g. `--release 1.37.0`), the
     signature's `release` claim MUST equal it (`ReleaseMismatch`).
5. **Distinct principals and aliases:**
   - Each `[[keys]]` entry names a `principal` (defaulting to `id` if omitted). Multiple
     keys with the same `principal` are aliases of one signer.
   - Within each `[[policy.require]]` rule and for `min_distinct_principals`, duplicate
     signatures by the same `principal` (same key or alias key) count **at most once**.
6. **Permissive vs. mandatory mode and stripping detection:**
   - Because the signature trailer is separable, an unsigned original document and a
     document whose signature trailer was stripped are byte-for-byte identical.
   - In `mode = "optional"` (default for ordinary development/compilation), a document with
     zero signatures returns `UnsignedAllowed`. Any present signature that is invalid or
     mismatched still fails (`InvalidSignature` / `DigestMismatch`).
   - In `mode = "required"` (official release verification, CI, export verification), zero
     signatures returns `PolicyUnmet` with every unmet `[[policy.require]]` rule listed
     explicitly (e.g. `MissingRequiredRole { role: "publisher", have: 0, need: 1 }`).
   - Removing one signature from a two-signature document leaves the remaining signature
     cryptographically `Valid`, while failing any policy rule that required the removed role.

### 3.4 Policy Decision Matrix (Two-Role Walkthrough)

Given a policy requiring `author` (`min_signers = 1`), `reviewer` (`min_signers = 1`), and
`min_distinct_principals = 2`:

| Scenario | validation step 1 (Crypto) | validation step 2 (Policy) | Verdict |
| --- | --- | --- | --- |
| Distinct authorized `author` + `reviewer` | Both `Valid` | Both authorized; 2 distinct principals | **Pass** |
| Same `principal` signs twice (or via alias key) as `author` and `reviewer` | Both `Valid` | Both role-authorized, but only 1 distinct principal (`have: 1, need: 2`) | **Fail** (`InsufficientDistinctPrincipals`) |
| `reviewer` key signs with `role = "author"` | `Valid` | Key lacks `"author"` in external `roles` (`UnauthorizedRole`) | **Fail** (`MissingRequiredRole("author")`) |
| Revoked `reviewer` key | `Valid` | Key has `status = "revoked"` (`RevokedKey`) | **Fail** (`MissingRequiredRole("reviewer")`) |
| `reviewer` section removed | `author` stays `Valid` | `reviewer` unmet (`have: 0, need: 1`) | **Fail** (`MissingRequiredRole("reviewer")`) |
| Entire signature trailer stripped | 0 signatures | `mode = "required"`: both roles unmet (`have: 0, need: 1`) | **Fail** (`PolicyUnmet`) |
| Unknown key alongside valid `author` + `reviewer` | 2 `Valid`, 1 `UnknownKey` | Both required roles met; unknown key surfaced in report (fails only if policy sets `reject_unknown_keys = true`) | **Pass** (with `UnknownKey` noted) |

---

## 4. Tooling & Release Publication Integration

1. **Formatter and cache guards (`prior work`, `prior work`):**
   - `faber format` and cache-refresh paths MUST check whether the input has a signature
     trailer before mutating bytes.
   - A no-op format leaves every byte (including trailer) identical.
   - Any formatting or cache change to signed content refuses silent in-place overwrite
     and requires an explicit opt-in (e.g. `--strip-signatures` or writing a separate
     unsigned edition) so stale signatures are never left attached to modified bytes.
2. **CLI surface (`faber sign` / `faber verify`):**
   - `faber sign --key-id <id> --private-key <pem-or-env> --role publisher [--release <ver>] <path...>`
     appends a valid v1 `+++ signature ed25519 sha256:<digest>` section using the
     Single-EOL Separator Law without reformatting or touching existing bytes.
   - `faber verify --keys <keys.toml> [--mode required|optional] [--release <ver>] [--json] <path...>`
     checks single files or directory trees and returns non-zero on any cryptographic or
     policy failure.
3. **Public release export (`scripta/export-public/releases.py`):**
   - Signing runs **after** export filtering/rewrites on the exact candidate tree for
     version `X.Y.Z`, stamping every exported `.fab` file with `role = "publisher"` and
     `release = "X.Y.Z"`.
   - `check_candidate` runs `faber verify --keys <public-keys.toml> --mode required --release X.Y.Z`
     across all exported `.fab` files before pushing the public release tag.
   - The same `faber sign` / `faber verify` commands apply directly to `gradus` and `proof`
     releases with no repository-specific format changes.
