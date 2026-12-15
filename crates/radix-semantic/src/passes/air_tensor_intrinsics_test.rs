use super::air_tensor_intrinsics::is_allowed_tensor_intrinsic;

const ADMITTED_INTRINSICS: &[&str] = &[
    "addita",
    "addita_bias",
    "subtracta",
    "multiplicata",
    "divisa",
    // The pre-G-02 spellings `subtrahe`/`multiplica`/`divisio` were admitted
    // only until ruling C of prior work renamed the Tensor registry rows.
    // That rename landed in 43154f1f59, so they are retired and no longer
    // belong on this list.
    "nega",
    "summa",
    "mean",
    "maxima",
    "minima",
    "argmaxima",
    "argminima",
    "matmul",
    "transpose",
    "reshape",
    "expande",
    "exp",
    "ln",
    "relu",
    "sqrt",
    "gelu",
    "silu",
    "tanh",
    "softmax",
    "layer_norm",
    "summa_axis",
    "cross_entropy",
    "rms_norm",
    "rope",
    "attention",
    "gather",
    "reducta",
    "cumulata",
    "mappata",
    "filtrata",
];

#[test]
fn shared_air_tensor_allowlist_preserves_all_admitted_rows() {
    for method in ADMITTED_INTRINSICS {
        assert!(
            is_allowed_tensor_intrinsic(method),
            "expected AIR tensor intrinsic to remain admitted: {method}"
        );
    }
}

#[test]
fn shared_air_tensor_allowlist_remains_fail_closed() {
    // `activatio_tanh` is the retired AIR-lane spelling: the source Tensor
    // registry row and this allowlist are both canonical `tanh`, so the stale
    // name must fail closed here.
    for method in ["unknown", "cumulatax", "reducta_extra", "activatio_tanh"] {
        assert!(
            !is_allowed_tensor_intrinsic(method),
            "unknown tensor intrinsic must remain outside the AIR allowlist: {method}"
        );
    }
}
