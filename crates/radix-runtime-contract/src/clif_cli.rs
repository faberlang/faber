//! Descriptor for the native CLIF entry's typed argument record.
//!
//! Fields travel in declaration order. Each string is length-prefixed in UTF-8 bytes, so
//! defaults need not be escaped and can contain separators, NULs and non-ASCII text.

/// Compiler-only process provider operation; not an identifier in source.
pub const RECORD_PROVIDER: &str = "cli:entry-record";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Text,
    Int,
    Float,
    Bool,
    Bytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source<'a> {
    Operand {
        rest: bool,
    },
    Option {
        short: &'a str,
        long: &'a str,
        flag: bool,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub struct Field<'a> {
    pub name: &'a str,
    pub kind: Kind,
    pub source: Source<'a>,
    pub default: Option<&'a str>,
}

fn push(output: &mut String, text: &str) {
    output.push_str(&text.len().to_string());
    output.push(':');
    output.push_str(text);
}

fn take<'a>(input: &mut &'a str) -> Option<&'a str> {
    let (length, rest) = input.split_once(':')?;
    let (value, rest) = rest.split_at_checked(length.parse().ok()?)?;
    *input = rest;
    Some(value)
}

impl Field<'_> {
    pub fn encode(&self, output: &mut String) {
        push(output, self.name);
        push(
            output,
            match self.kind {
                Kind::Text => "text",
                Kind::Int => "int",
                Kind::Float => "float",
                Kind::Bool => "bool",
                Kind::Bytes => "bytes",
            },
        );
        match self.source {
            Source::Operand { rest } => push(output, if rest { "rest" } else { "operand" }),
            Source::Option { short, long, flag } => {
                push(output, if flag { "flag" } else { "option" });
                push(output, short);
                push(output, long);
            }
        }
        match self.default {
            Some(value) => {
                push(output, "default");
                push(output, value);
            }
            None => push(output, "required-or-nullable"),
        }
    }
}

/// Decode one complete descriptor. Invalid encodings never yield a partial parser schema.
pub fn decode(mut input: &str) -> Option<Vec<Field<'_>>> {
    let mut fields = Vec::new();
    while !input.is_empty() {
        let name = take(&mut input)?;
        let kind = match take(&mut input)? {
            "text" => Kind::Text,
            "int" => Kind::Int,
            "float" => Kind::Float,
            "bool" => Kind::Bool,
            "bytes" => Kind::Bytes,
            _ => return None,
        };
        let source = match take(&mut input)? {
            mode @ ("rest" | "operand") => Source::Operand {
                rest: mode == "rest",
            },
            mode @ ("flag" | "option") => Source::Option {
                short: take(&mut input)?,
                long: take(&mut input)?,
                flag: mode == "flag",
            },
            _ => return None,
        };
        let default = match take(&mut input)? {
            "required-or-nullable" => None,
            "default" => Some(take(&mut input)?),
            _ => return None,
        };
        fields.push(Field {
            name,
            kind,
            source,
            default,
        });
    }
    Some(fields)
}
