use super::*;

fn count(value: u128) -> SpaceCount {
    SpaceCount::from(value)
}

#[test]
fn three_binary_outputs_follow_last_input_fastest() {
    for ordinal in 0..8 {
        assert!(contains_ordinal(&count(3), &count(2), &count(ordinal)));
        for input in 0..3 {
            let expected = (ordinal >> (2 - input)) & 1;
            assert_eq!(
                output_ordinal(&count(3), &count(2), &count(ordinal), &count(input)),
                Ok(count(expected))
            );
        }
    }
    assert_eq!(
        output_ordinal(&count(3), &count(2), &count(8), &count(0)),
        Err(MappingPointError::MappingOutOfBounds)
    );
    assert_eq!(
        output_ordinal(&count(3), &count(2), &count(0), &count(3)),
        Err(MappingPointError::InputOutOfBounds)
    );
}

#[test]
fn empty_domain_and_empty_codomain_obey_function_count() {
    assert!(contains_ordinal(&count(0), &count(0), &count(0)));
    assert!(!contains_ordinal(&count(0), &count(2), &count(1)));
    assert!(!contains_ordinal(&count(1), &count(0), &count(0)));
    assert_eq!(
        output_ordinal(&count(0), &count(2), &count(0), &count(0)),
        Err(MappingPointError::InputOutOfBounds)
    );
}

#[test]
fn wide_register_and_huge_symbolic_count_need_only_the_ordinal() {
    let mut high = count(1);
    for _ in 0..1023 {
        high = &high * &count(2);
    }
    let ordinal = &high + &count(1);
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(0)),
        Ok(count(1))
    );
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(1023)),
        Ok(count(1))
    );
    assert_eq!(
        output_ordinal(&count(1024), &count(2), &ordinal, &count(1)),
        Ok(count(0))
    );
    let huge: SpaceCount = "30000000000000000000000000000000000000000000000000000000000"
        .parse()
        .unwrap();
    assert!(contains_ordinal(&huge, &count(2), &count(7)));
    assert_eq!(
        output_ordinal(&huge, &count(2), &count(7), &count(0)),
        Ok(count(0))
    );
}
