use super::concrete_word_policy;
use radix_hir::WordPolicySlot::{RopeLayout, SoftmaxMask};

#[test]
fn concrete_policy_carriers_match_methods_and_slots() {
    assert_eq!(
        concrete_word_policy(RopeLayout, "interleaved"),
        Some(("rope", "faber::TensorRopeLayout::Interleaved"))
    );
    assert_eq!(
        concrete_word_policy(RopeLayout, "half"),
        Some(("rope_half", "faber::TensorRopeLayout::Half"))
    );
    assert_eq!(
        concrete_word_policy(SoftmaxMask, "full"),
        Some(("softmax", "faber::TensorSoftmaxMask::Full"))
    );
    assert_eq!(
        concrete_word_policy(SoftmaxMask, "causal"),
        Some(("softmax_causal", "faber::TensorSoftmaxMask::Causal"))
    );
    assert_eq!(concrete_word_policy(RopeLayout, "causal"), None);
    assert_eq!(concrete_word_policy(SoftmaxMask, "half"), None);
    assert_eq!(concrete_word_policy(RopeLayout, "unknown"), None);
}

#[test]
fn policy_pick_requires_matching_carrier_slot() {
    use super::{PolicyPick, pick_word_policy};
    use radix_lexer::Symbol;
    use radix_types::{GenericPolicyArg, GenericWitness};

    let layout = Symbol(1);
    let other = Symbol(2);
    let facts = [(0, layout, RopeLayout)];
    let forwarded = GenericWitness::Policy(GenericPolicyArg::Param(layout));
    let resolve = |_| "half";
    assert_eq!(
        pick_word_policy(forwarded, RopeLayout, &facts, resolve),
        Some(PolicyPick::Forwarded(layout))
    );
    assert_eq!(
        pick_word_policy(forwarded, SoftmaxMask, &facts, resolve),
        None
    );
    assert_eq!(pick_word_policy(forwarded, RopeLayout, &[], resolve), None);
    assert_eq!(
        pick_word_policy(
            GenericWitness::Policy(GenericPolicyArg::Param(other)),
            RopeLayout,
            &facts,
            resolve
        ),
        None
    );
    let concrete = GenericWitness::Policy(GenericPolicyArg::Policy(layout));
    assert_eq!(
        pick_word_policy(concrete, RopeLayout, &[], resolve),
        Some(PolicyPick::Concrete("rope_half"))
    );
    assert_eq!(pick_word_policy(concrete, SoftmaxMask, &[], resolve), None);
}
