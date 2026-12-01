use super::{Edition, EditionParseError};
use std::str::FromStr;

#[test]
fn edition_order_and_progression_are_consistent() {
    assert_eq!(Edition::ALL, &[Edition::Balbus, Edition::Hyginus]);
    assert_eq!(Edition::DEFAULT, Edition::Balbus);
    assert_eq!(Edition::default(), Edition::DEFAULT);
    assert_eq!(Edition::LATEST, Edition::Hyginus);
    assert!(Edition::Balbus < Edition::Hyginus);

    for (index, &edition) in Edition::ALL.iter().enumerate() {
        assert_eq!(edition.ordinal(), index);
        assert_eq!(Edition::parse(edition.name()), Some(edition));
        assert_eq!(edition.to_string(), edition.name());
        assert_eq!(Edition::from_str(edition.name()), Ok(edition));
        assert_eq!(edition.next(), Edition::ALL.get(index + 1).copied());
    }
}

#[test]
fn edition_parse_rejects_years_uppercase_and_unknown_names() {
    for bad in [
        "", "2026", "2024", "Balbus", "HYGINUS", " balbus", "augustus",
    ] {
        assert_eq!(Edition::parse(bad), None, "unexpectedly parsed {bad:?}");
        assert_eq!(
            Edition::from_str(bad),
            Err(EditionParseError {
                spelling: bad.to_owned(),
            })
        );
    }
    assert_eq!(Edition::accepted_names(), "balbus, hyginus");
}
