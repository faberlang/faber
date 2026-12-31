use crate::{LeafError, LeafErrorKind};
use std::io;

fn kind_of(kind: io::ErrorKind) -> LeafErrorKind {
    LeafError::from_io("solum:lege", "p", &io::Error::new(kind, "x")).kind()
}

#[test]
fn from_io_keeps_the_kinds_that_have_a_home() {
    let table = [
        (io::ErrorKind::NotFound, LeafErrorKind::NotFound),
        (io::ErrorKind::PermissionDenied, LeafErrorKind::Permission),
        (io::ErrorKind::BrokenPipe, LeafErrorKind::Closed),
        (io::ErrorKind::AlreadyExists, LeafErrorKind::AlreadyExists),
        (io::ErrorKind::InvalidInput, LeafErrorKind::InvalidArgument),
        (io::ErrorKind::TimedOut, LeafErrorKind::TimedOut),
        (
            io::ErrorKind::ConnectionRefused,
            LeafErrorKind::ConnectionRefused,
        ),
        (
            io::ErrorKind::ConnectionReset,
            LeafErrorKind::ConnectionReset,
        ),
        (io::ErrorKind::AddrInUse, LeafErrorKind::AddrInUse),
        (io::ErrorKind::IsADirectory, LeafErrorKind::IsADirectory),
        (io::ErrorKind::NotADirectory, LeafErrorKind::NotADirectory),
    ];
    for (io_kind, expected) in table {
        assert_eq!(kind_of(io_kind), expected, "{io_kind:?}");
    }
}

#[test]
fn from_io_leaves_kinds_without_a_home_as_io() {
    for io_kind in [
        io::ErrorKind::Other,
        io::ErrorKind::WouldBlock,
        io::ErrorKind::Interrupted,
        io::ErrorKind::UnexpectedEof,
    ] {
        assert_eq!(kind_of(io_kind), LeafErrorKind::Io, "{io_kind:?}");
    }
}

#[test]
fn from_io_kinds_are_pairwise_distinct() {
    let kinds = [
        kind_of(io::ErrorKind::NotFound),
        kind_of(io::ErrorKind::PermissionDenied),
        kind_of(io::ErrorKind::BrokenPipe),
        kind_of(io::ErrorKind::AlreadyExists),
        kind_of(io::ErrorKind::InvalidInput),
        kind_of(io::ErrorKind::TimedOut),
        kind_of(io::ErrorKind::ConnectionRefused),
        kind_of(io::ErrorKind::ConnectionReset),
        kind_of(io::ErrorKind::AddrInUse),
    ];
    for (index, left) in kinds.iter().enumerate() {
        for right in &kinds[index + 1..] {
            assert_ne!(left, right);
        }
    }
}

#[test]
fn display_names_route_and_path() {
    let err = io::Error::new(io::ErrorKind::NotFound, "gone");
    let with_path = LeafError::from_io("solum:lege", "/no/such", &err);
    assert_eq!(with_path.to_string(), "solum:lege /no/such: gone");
    assert_eq!(with_path.route(), "solum:lege");
    assert_eq!(with_path.path(), "/no/such");

    let without_path = LeafError::from_io("caelum:lege", "", &err);
    assert_eq!(without_path.to_string(), "caelum:lege: gone");
}

#[test]
fn leaf_facts_carry_kind_word_and_path_only() {
    let error = LeafError::from_io(
        "solum:lege",
        "/nonexistent/x",
        &io::Error::from(io::ErrorKind::NotFound),
    );
    assert_eq!(error.facts(), ("NotFound", "/nonexistent/x"));
    let (word, path) = error.facts();
    assert!(!word.contains("os error"), "{word}");
    assert!(!path.contains("os error"), "{path}");
    assert!(!word.contains("solum"), "{word}");
    assert!(!path.contains("solum"), "{path}");
}

#[test]
fn variant_name_covers_every_kind() {
    let table = [
        (LeafErrorKind::NotFound, "NotFound"),
        (LeafErrorKind::Permission, "Permission"),
        (LeafErrorKind::NotADirectory, "NotADirectory"),
        (LeafErrorKind::IsADirectory, "IsADirectory"),
        (LeafErrorKind::InvalidArgument, "InvalidArgument"),
        (LeafErrorKind::AlreadyExists, "AlreadyExists"),
        (LeafErrorKind::TimedOut, "TimedOut"),
        (LeafErrorKind::ConnectionRefused, "ConnectionRefused"),
        (LeafErrorKind::ConnectionReset, "ConnectionReset"),
        (LeafErrorKind::AddrInUse, "AddrInUse"),
        (LeafErrorKind::Io, "Io"),
        (LeafErrorKind::Closed, "Closed"),
        (LeafErrorKind::Unset, "Unset"),
        (LeafErrorKind::Unavailable, "Unavailable"),
        (LeafErrorKind::Cancelled, "Cancelled"),
    ];
    assert_eq!(table.len(), LeafErrorKind::ALL.len());
    for (kind, expected) in table {
        assert_eq!(kind.variant_name(), expected, "{kind:?}");
    }
    let names = LeafErrorKind::ALL.map(LeafErrorKind::variant_name);
    for (index, left) in names.iter().enumerate() {
        for right in &names[index + 1..] {
            assert_ne!(left, right, "{left} appears twice");
        }
    }
}

#[test]
fn from_io_not_found_names_the_variant_and_keeps_the_path() {
    let error = LeafError::from_io(
        "solum:lege",
        "/p",
        &io::Error::new(io::ErrorKind::NotFound, "x"),
    );
    assert_eq!(error.kind().variant_name(), "NotFound");
    assert_eq!(error.path(), "/p");
}
