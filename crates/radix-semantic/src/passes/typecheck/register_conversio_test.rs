//! CTFP-1 pins: register-class conversio rows (`vector`/`octeti` windows in,
//! register-out to `lista`/`octeti`, element bridges, bounded-lista
//! materialization into registers).

// --- register-in: octeti<N> ↦ vector<T, N/width> windows -------------------

// --- register-out: vector<T, size N> ↦ lista<T> / octeti<N> --------------------

// --- bridges: vector<T, size N> ↦ vector<U, size N> ----------------------------------

// --- bounded lista<T, magnitudo N> ↦ vector<T, size N> (non-literal) ----------------------

