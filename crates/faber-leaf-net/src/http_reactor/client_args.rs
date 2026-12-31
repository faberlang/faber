//! Argument parsing and `Reply` event encoding for the `http:client_*` leaf routes.

#[cfg(unix)]
mod unix_args {
    use super::super::client_types::{ClientEvent, ClientPoolConfig};
    use crate::error::LeafError;
    use crate::value::{Arg, Reply};

    pub(in crate::http_reactor) fn event_to_reply(event: ClientEvent) -> Reply {
        match event {
            ClientEvent::Response {
                req_id,
                status,
                headers,
                body,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("response".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
                ("status".to_owned(), Reply::Int(i64::from(status))),
                ("headers".to_owned(), headers_to_reply(&headers)),
                ("body".to_owned(), Reply::Bytes(body)),
            ]),
            ClientEvent::ResponseHead {
                req_id,
                status,
                headers,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("response_head".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
                ("status".to_owned(), Reply::Int(i64::from(status))),
                ("headers".to_owned(), headers_to_reply(&headers)),
            ]),
            ClientEvent::ResponseChunk { req_id, data } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("response_chunk".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
                ("data".to_owned(), Reply::Bytes(data)),
            ]),
            ClientEvent::ResponseEnd { req_id } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("response_end".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
            ]),
            ClientEvent::Writable { req_id, ws_id } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("writable".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
            ]),
            ClientEvent::WsOpen { ws_id, headers } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_open".to_owned())),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("headers".to_owned(), headers_to_reply(&headers)),
            ]),
            ClientEvent::WsText { ws_id, text } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_text".to_owned())),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("text".to_owned(), Reply::Str(text)),
            ]),
            ClientEvent::WsBytes { ws_id, data } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_bytes".to_owned())),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("data".to_owned(), Reply::Bytes(data)),
            ]),
            ClientEvent::WsClose {
                ws_id,
                code,
                reason,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("ws_close".to_owned())),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("code".to_owned(), Reply::Int(code)),
                ("reason".to_owned(), Reply::Str(reason)),
            ]),
            ClientEvent::Error {
                req_id,
                ws_id,
                error_kind,
                message,
            } => Reply::Map(vec![
                ("kind".to_owned(), Reply::Str("error".to_owned())),
                ("req_id".to_owned(), Reply::Int(req_id)),
                ("ws_id".to_owned(), Reply::Int(ws_id)),
                ("error_kind".to_owned(), Reply::Str(error_kind)),
                ("message".to_owned(), Reply::Str(message)),
            ]),
        }
    }

    fn headers_to_reply(headers: &[(String, String)]) -> Reply {
        Reply::List(
            headers
                .iter()
                .map(|(name, value)| {
                    Reply::Map(vec![
                        ("name".to_owned(), Reply::Str(name.clone())),
                        ("value".to_owned(), Reply::Str(value.clone())),
                    ])
                })
                .collect(),
        )
    }

    pub(in crate::http_reactor) fn parse_pool_config(
        route: &'static str,
        entries: &[(String, Arg)],
    ) -> Result<ClientPoolConfig, LeafError> {
        let mut cfg = ClientPoolConfig::default();
        for (key, value) in entries {
            match key.as_str() {
                "max_idle_per_host" => cfg.max_idle_per_host = non_neg_usize(route, key, value)?,
                "max_total_conns" => cfg.max_total_conns = pos_usize(route, key, value)?,
                "idle_timeout_ms" => cfg.idle_timeout_ms = non_neg_u64(route, key, value)?,
                "connect_timeout_ms" => cfg.connect_timeout_ms = non_neg_u64(route, key, value)?,
                "header_timeout_ms" => cfg.header_timeout_ms = non_neg_u64(route, key, value)?,
                "response_timeout_ms" => cfg.response_timeout_ms = non_neg_u64(route, key, value)?,
                "max_header_bytes" => cfg.max_header_bytes = pos_usize(route, key, value)?,
                "max_body_bytes" => cfg.max_body_bytes = pos_usize(route, key, value)?,
                "max_ws_message_bytes" => cfg.max_ws_message_bytes = pos_usize(route, key, value)?,
                "write_high_water" => cfg.write_high_water = pos_usize(route, key, value)?,
                "ca" => match value {
                    Arg::Nil => cfg.ca_pem = None,
                    Arg::Str(s) => cfg.ca_pem = Some(s.clone()),
                    _ => {
                        return Err(LeafError::invalid_argument(
                            route,
                            "ca must be textus or nil",
                        ));
                    }
                },
                _ => {}
            }
        }
        Ok(cfg)
    }

    fn non_neg_u64(route: &'static str, key: &str, arg: &Arg) -> Result<u64, LeafError> {
        match arg {
            Arg::Int(v) if *v >= 0 => u64::try_from(*v)
                .map_err(|_| LeafError::invalid_argument(route, format!("{key} overflow"))),
            _ => Err(LeafError::invalid_argument(
                route,
                format!("{key} must be a non-negative integer"),
            )),
        }
    }

    fn non_neg_usize(route: &'static str, key: &str, arg: &Arg) -> Result<usize, LeafError> {
        match arg {
            Arg::Int(v) if *v >= 0 => usize::try_from(*v)
                .map_err(|_| LeafError::invalid_argument(route, format!("{key} overflow"))),
            _ => Err(LeafError::invalid_argument(
                route,
                format!("{key} must be a non-negative integer"),
            )),
        }
    }

    fn pos_usize(route: &'static str, key: &str, arg: &Arg) -> Result<usize, LeafError> {
        match arg {
            Arg::Int(v) if *v > 0 => usize::try_from(*v)
                .map_err(|_| LeafError::invalid_argument(route, format!("{key} overflow"))),
            _ => Err(LeafError::invalid_argument(
                route,
                format!("{key} must be a positive integer"),
            )),
        }
    }

    pub(in crate::http_reactor) fn expect_int(
        route: &'static str,
        args: &[Arg],
        index: usize,
        name: &str,
    ) -> Result<i64, LeafError> {
        match args.get(index) {
            Some(Arg::Int(v)) => Ok(*v),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be numerus"),
            )),
            None => Err(LeafError::invalid_argument(
                route,
                format!("missing {name}"),
            )),
        }
    }

    pub(in crate::http_reactor) fn expect_str<'a>(
        route: &'static str,
        args: &'a [Arg],
        index: usize,
        name: &str,
    ) -> Result<&'a str, LeafError> {
        match args.get(index) {
            Some(Arg::Str(s)) => Ok(s.as_str()),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be textus"),
            )),
            None => Err(LeafError::invalid_argument(
                route,
                format!("missing {name}"),
            )),
        }
    }

    pub(in crate::http_reactor) fn optional_bool(
        route: &'static str,
        arg: Option<&Arg>,
        name: &str,
    ) -> Result<bool, LeafError> {
        match arg {
            None | Some(Arg::Nil) => Ok(false),
            Some(Arg::Bool(b)) => Ok(*b),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be bool or nil"),
            )),
        }
    }

    pub(in crate::http_reactor) fn optional_timeout_ms(
        route: &'static str,
        arg: Option<&Arg>,
    ) -> Result<Option<u64>, LeafError> {
        match arg {
            None | Some(Arg::Nil) => Ok(None),
            Some(Arg::Int(v)) if *v <= 0 => Ok(None),
            Some(Arg::Int(v)) => u64::try_from(*v)
                .map(Some)
                .map_err(|_| LeafError::invalid_argument(route, "timeout_ms overflow")),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                "timeout_ms must be numerus or nil",
            )),
        }
    }

    pub(in crate::http_reactor) fn bytes_or_str(
        route: &'static str,
        arg: &Arg,
        name: &str,
    ) -> Result<Vec<u8>, LeafError> {
        match arg {
            Arg::Bytes(b) => Ok(b.clone()),
            Arg::Str(s) => Ok(s.as_bytes().to_vec()),
            Arg::Nil => Ok(Vec::new()),
            Arg::List(items) if items.is_empty() => Ok(Vec::new()),
            Arg::Strs(items) if items.is_empty() => Ok(Vec::new()),
            _ => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be bytes or textus"),
            )),
        }
    }

    pub(in crate::http_reactor) fn parse_headers_arg(
        route: &'static str,
        arg: Option<&Arg>,
    ) -> Result<Vec<(String, String)>, LeafError> {
        match arg {
            None | Some(Arg::Nil | Arg::Strs(_)) => Ok(Vec::new()),
            Some(Arg::List(items)) => {
                let mut headers = Vec::new();
                for item in items {
                    let Arg::Map(fields) = item else {
                        continue;
                    };
                    let field_str = |target: &str| {
                        fields.iter().find_map(|(k, v)| match v {
                            Arg::Str(s) if k == target => Some(s.clone()),
                            _ => None,
                        })
                    };
                    if let (Some(name), Some(value)) = (field_str("name"), field_str("value")) {
                        headers.push((name, value));
                    }
                }
                Ok(headers)
            }
            Some(map @ Arg::Map(_)) => map
                .as_string_map()
                .ok_or_else(|| LeafError::invalid_argument(route, "header values must be textus")),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                "headers must be a list of maps, a string map, or nil",
            )),
        }
    }
}

#[cfg(unix)]
pub(in crate::http_reactor) use unix_args::{
    bytes_or_str, event_to_reply, expect_int, expect_str, optional_bool, optional_timeout_ms,
    parse_headers_arg, parse_pool_config,
};
