use super::DecimalFormat;

#[test]
fn bounds_enforce_carrier_width_and_scale_limit() {
    assert_eq!(DecimalFormat::new(1, 0), None);
    assert_eq!(DecimalFormat::new(65, 0), None);

    // W = 2: max carrier = 1, so only S = 0 fits.
    let w2 = DecimalFormat::new(2, 0).expect("decimal[2, 0] is valid");
    assert_eq!(w2.bits(), 2);
    assert_eq!(w2.scale(), 0);
    assert_eq!(w2.carrier_range(), (-2, 1));
    assert_eq!(DecimalFormat::new(2, 1), None);

    // W = 8: max carrier = 127, so S = 2 (100 <= 127) fits, S = 3 (1000) does not.
    assert!(DecimalFormat::new(8, 2).is_some());
    assert_eq!(DecimalFormat::new(8, 3), None);

    // W = 32: max carrier = 2_147_483_647, so S = 9 fits, S = 10 does not.
    let w32 = DecimalFormat::new(32, 2).expect("decimal[32, 2] is valid");
    assert_eq!(
        w32.carrier_range(),
        (i128::from(i32::MIN), i128::from(i32::MAX))
    );
    assert!(DecimalFormat::new(32, 9).is_some());
    assert_eq!(DecimalFormat::new(32, 10), None);

    // W = 64: max carrier = 9_223_372_036_854_775_807, so S = 0..=18 fit, S = 19 does not.
    for scale in 0..=18 {
        assert!(
            DecimalFormat::new(64, scale).is_some(),
            "decimal[64, {scale}] should be valid"
        );
    }
    assert_eq!(DecimalFormat::new(64, 19), None);
    assert_eq!(DecimalFormat::new(64, 8), Some(DecimalFormat::D64));
}

#[test]
fn canonical_spelling_matches_locale_head() {
    assert_eq!(DecimalFormat::D64.format_spelling("decimal"), "d64");
    assert_eq!(DecimalFormat::D64.format_spelling("decimalis"), "d64");
    assert_eq!(
        DecimalFormat::new(64, 2)
            .expect("currency")
            .format_spelling("decimal"),
        "decimal[2]"
    );
    assert_eq!(
        DecimalFormat::new(64, 2)
            .expect("currency")
            .format_spelling("decimalis"),
        "decimalis[2]"
    );
    assert_eq!(
        DecimalFormat::new(32, 2)
            .expect("32-bit currency")
            .format_spelling("decimal"),
        "decimal[32, 2]"
    );
    assert_eq!(
        DecimalFormat::new(32, 2)
            .expect("32-bit currency")
            .format_spelling("decimalis"),
        "decimalis[32, 2]"
    );
}
