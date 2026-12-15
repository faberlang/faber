//! CTFP-1 pins: register-class conversion rows (`vector`/`octeti` windows in,
//! register-out to `lista`/`octeti`, element bridges, bounded-list
//! materialization into registers).

// --- register-in: bytes<N> ↦ vector<T, N/width> windows -------------------

// --- register-out: vector<T, size N> ↦ list<T> / bytes<N> --------------------

// --- bridges: vector<T, size N> ↦ vector<U, size N> ----------------------------------

// --- bounded list<T, magnitudo N> ↦ vector<T, size N> (non-literal) ----------------------
