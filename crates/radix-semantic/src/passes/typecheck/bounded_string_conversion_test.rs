//! CTFP-2 pins: bounded string conversion rows — `ascii<N> ↦ textus`,
//! `textus<N> ↦ textus`, `ascii<N> ↔ ascii<M>` (D7 resize: copy initialized
//! prefix, fail-closed overflow). The landed AEU-5 `lista<T,magnitudo N> ↦ tensor<T,[N]>`
//! row is pinned by `lista_tensor_conversio` tests — cited, not duplicated.

// --- ascii<N> ↦ text ------------------------------------------------------

// --- text<N> ↦ text -----------------------------------------------------

// --- ascii<N> ↔ ascii<M> (resize: copy initialized prefix) -----------------

// --- fail-closed overflow (D7 pattern) --------------------------------------

#[test]
fn probe_ascii_literal_to_bounded() {}
