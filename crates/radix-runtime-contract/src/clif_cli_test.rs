use super::{Field, Kind, Source, decode_native_dispatch, encode_native_dispatch};

#[test]
fn native_dispatch_descriptor_round_trips() {
    let mut globals = String::new();
    let verbose = Field {
        name: "verbose",
        kind: Kind::Bool,
        source: Source::Option {
            short: "v",
            long: "verbose",
            flag: true,
        },
        default: Some("false"),
    };
    verbose.encode(&mut globals);

    let routes: [&[&str]; 2] = [&["greet", "g"], &["version", "v"]];
    let mut encoded = String::new();
    encode_native_dispatch(&mut encoded, &globals, routes);

    let (decoded_globals, decoded_routes) =
        decode_native_dispatch(&encoded).expect("valid native dispatch descriptor");
    assert_eq!(decoded_globals, vec![verbose]);
    assert_eq!(
        decoded_routes,
        vec![vec!["greet", "g"], vec!["version", "v"]]
    );
}
