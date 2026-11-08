use super::*;

#[test]
fn failed_probe_preserves_the_prepare_error_message() {
    let connection = Connection::open_in_memory().expect("in-memory database");

    let error = prepare(&connection, "SELECT FROM")
        .expect_err("invalid SQL must fail during the boundary probe");
    match error {
        rusqlite::Error::SqliteFailure(_, Some(message)) => {
            assert!(
                message.contains("syntax error"),
                "unexpected message: {message}"
            );
        }
        other => panic!("expected a SQLite syntax error, got {other:?}"),
    }
}

/// Refused multi-statement SQL must be detected without compiling the tail
/// on the live connection: preparing `PRAGMA foreign_keys = OFF` applies
/// the pragma, so the old tail compilation silently flipped connection
/// state as a side effect of the rejection.
#[test]
fn extra_statement_detection_does_not_compile_the_tail_on_the_connection() {
    let connection = Connection::open_in_memory().expect("in-memory database");
    connection
        .pragma_update(None, "foreign_keys", true)
        .expect("enable foreign keys");

    let error = prepare(&connection, "SELECT 1; PRAGMA foreign_keys = OFF")
        .expect_err("multi-statement SQL must be refused");
    assert!(
        matches!(error, rusqlite::Error::MultipleStatement),
        "expected MultipleStatement, got {error:?}"
    );

    let foreign_keys: bool = connection
        .pragma_query_value(None, "foreign_keys", |row| row.get(0))
        .expect("read foreign_keys");
    assert!(
        foreign_keys,
        "refused SQL must leave connection pragmas untouched"
    );

    // Trivia after the first statement is still one statement.
    prepare(&connection, "SELECT 1; -- trailing comment\n")
        .expect("trailing comment is not a second statement");
}
