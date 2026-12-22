use super::{
    FeatureListError, check_requires, is_valid_feature_tag, normalize_feature_tags,
    validate_feature_tags,
};

#[test]
fn feature_tag_grammar_accepts_valid_and_rejects_invalid() {
    for valid in [
        "a-v1",
        "rational-v1",
        "targeted-break-v1",
        "future-feature-v1",
        "tensor-core-2d-v12",
        "foo-v1-v2",
    ] {
        assert!(is_valid_feature_tag(valid), "expected valid tag: {valid}");
    }

    for invalid in [
        "",
        "rational",
        "rational-v0",
        "rational-v01",
        "rational-v",
        "rational-v1a",
        "-v1",
        "1foo-v1",
        "Foo-v1",
        "foo_bar-v1",
        "foo.bar-v1",
        "foo-V1",
    ] {
        assert!(
            !is_valid_feature_tag(invalid),
            "expected invalid tag: {invalid}"
        );
    }
}

#[test]
fn validate_feature_tags_checks_strict_utf8_order_and_uniqueness() {
    assert_eq!(validate_feature_tags::<&str>(&[]), Ok(()));
    assert_eq!(
        validate_feature_tags(&["alpha-v1", "rational-v1", "targeted-break-v1"]),
        Ok(())
    );

    assert_eq!(
        validate_feature_tags(&["bad_tag"]),
        Err(FeatureListError::InvalidTag {
            tag: "bad_tag".to_owned()
        })
    );
    assert_eq!(
        validate_feature_tags(&["rational-v1", "rational-v1"]),
        Err(FeatureListError::DuplicateTag {
            tag: "rational-v1".to_owned()
        })
    );
    assert_eq!(
        validate_feature_tags(&["targeted-break-v1", "rational-v1"]),
        Err(FeatureListError::UnsortedTag {
            previous: "targeted-break-v1".to_owned(),
            tag: "rational-v1".to_owned(),
        })
    );
}

#[test]
fn normalize_feature_tags_sorts_and_deduplicates() {
    let normalized = normalize_feature_tags([
        "targeted-break-v1",
        "rational-v1",
        "alpha-v2",
        "rational-v1",
    ])
    .expect("valid tags normalize");
    assert_eq!(
        normalized,
        vec![
            "alpha-v2".to_owned(),
            "rational-v1".to_owned(),
            "targeted-break-v1".to_owned(),
        ]
    );
    assert_eq!(
        normalize_feature_tags(["ok-v1", "BAD-v1"]),
        Err(FeatureListError::InvalidTag {
            tag: "BAD-v1".to_owned()
        })
    );
}

#[test]
fn check_requires_returns_sorted_deduped_missing_tags() {
    let empty: [&str; 0] = [];
    assert_eq!(check_requires(&empty, &["rational-v1"]), Ok(()));
    assert_eq!(
        check_requires(
            &["rational-v1", "targeted-break-v1"],
            &["alpha-v1", "rational-v1", "targeted-break-v1"],
        ),
        Ok(())
    );
    assert_eq!(
        check_requires(
            &["zeta-v1", "future-feature-v1", "zeta-v1", "alpha-v1"],
            &["alpha-v1", "rational-v1"],
        ),
        Err(vec!["future-feature-v1".to_owned(), "zeta-v1".to_owned(),])
    );
}
