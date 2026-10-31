//! Shared opener and reply carriers for every native leaf.

/// A positional opener value after the host flattened a bare valor or a list.
#[derive(Debug, Clone, PartialEq)]
pub enum Arg {
    Nil,
    Str(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Bytes(Vec<u8>),
    Strs(Vec<String>),
    Map(Vec<(String, String)>),
    /// Nested opener (HTTP header rows are a list of name/value maps).
    List(Vec<Arg>),
}

/// Successful leaf result.
#[derive(Debug, Clone, PartialEq)]
pub enum Reply {
    Unit,
    /// SQL NULL is a value, distinct from an absent/unit reply.
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    Strs(Vec<String>),
    Map(Vec<(String, Reply)>),
    /// Nested reply (HTTP header rows live inside the response map).
    List(Vec<Reply>),
}
