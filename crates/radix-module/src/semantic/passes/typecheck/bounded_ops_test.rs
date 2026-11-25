//! BB-8R pins: shared ops, prefix equality, and overflow alternate exit
//! across `lista<T, magnitudo N>`, `textus<N>`, `ascii<N>`, and `octeti<N>`.

#[test]
fn bounded_ops_do_not_invent_capacitas() {
    // Unknown methods on intrinsic receivers infer rather than error. The pin
    // is that `capacitas` is not a registered op on any family in this unit.
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Lista, "capacitas", 0).is_none());
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Textus, "capacitas", 0).is_none());
    assert!(radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::Ascii, "capacitas", 0).is_none());
}
