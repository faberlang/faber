//! Both ends use the shipped Unix reactors. No session owns a socket or event pump.
use super::driver::Ticket;
use faber_leaf::{Arg, Reply};
use std::collections::{HashMap, VecDeque};

fn call(route: &str, args: &[Arg]) -> Reply {
    faber_leaf::serve(route, args)
        .unwrap()
        .unwrap_or_else(|e| panic!("{route}: {e}"))
}
fn number(reply: Reply) -> i64 {
    let Reply::Int(n) = reply else {
        panic!("missing integer")
    };
    n
}
fn events(route: &str, id: i64, wait: i64) -> Vec<Reply> {
    let Reply::List(items) = call(route, &[Arg::Int(id), Arg::Int(wait), Arg::Int(256)]) else {
        panic!("missing events")
    };
    items
}
fn field<'a>(event: &'a Reply, name: &str) -> &'a Reply {
    let Reply::Map(fields) = event else {
        panic!("missing fields")
    };
    &fields.iter().find(|(k, _)| k == name).unwrap().1
}
fn text<'a>(event: &'a Reply, name: &str) -> &'a str {
    let Reply::Str(s) = field(event, name) else {
        panic!("missing text")
    };
    s
}
fn body(event: &Reply) -> &[u8] {
    let Reply::Bytes(b) = field(event, "body") else {
        panic!("missing body")
    };
    b
}

pub struct Transport {
    server: i64,
    pool: i64,
    url: String,
    width: usize,
    active: HashMap<i64, Ticket>,
    pub pending: VecDeque<(Ticket, String)>,
    pub sent: usize,
    pub received: usize,
    pub peak: usize,
}
impl Transport {
    pub fn open(width: usize) -> Self {
        let server = number(call(
            "http:server_bind",
            &[Arg::Map(vec![
                ("host".into(), Arg::Str("127.0.0.1".into())),
                ("port".into(), Arg::Int(0)),
                ("workers".into(), Arg::Int(2)),
            ])],
        ));
        let port = number(call("http:port", &[Arg::Int(server)]));
        let limit = i64::try_from(width).unwrap();
        let pool = number(call(
            "http:client_open_pool",
            &[Arg::Map(vec![
                ("max_idle_per_host".into(), Arg::Int(limit)),
                ("max_total_conns".into(), Arg::Int(limit)),
            ])],
        ));
        Self {
            server,
            pool,
            width,
            url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
            active: HashMap::new(),
            pending: VecDeque::new(),
            sent: 0,
            received: 0,
            peak: 0,
        }
    }
    pub fn idle(&self) -> bool {
        self.active.is_empty() && self.pending.is_empty()
    }
    pub fn tick(
        &mut self,
        project: impl Fn(usize, &str) -> String,
        provider: impl Fn(&[u8]) -> String,
    ) {
        while self.active.len() < self.width {
            let Some((ticket, wire)) = self.pending.pop_front() else {
                break;
            };
            let id = number(call(
                "http:client_start",
                &[
                    Arg::Int(self.pool),
                    Arg::Str("POST".into()),
                    Arg::Str(self.url.clone()),
                    Arg::Map(vec![(
                        "content-type".into(),
                        Arg::Str("application/json".into()),
                    )]),
                    Arg::Str(project(ticket.session, &wire)),
                    Arg::Bool(false),
                    Arg::Int(5000),
                ],
            ));
            assert!(self.active.insert(id, ticket).is_none());
            self.sent += 1;
        }
        self.peak = self.peak.max(self.active.len());
        if self.active.is_empty() {
            return;
        }
        // Reverse each ready batch so request order cannot stand in for correlation.
        for ev in events("http:server_next_events", self.server, 0)
            .into_iter()
            .rev()
        {
            if text(&ev, "kind") != "request" {
                continue;
            }
            assert_eq!(text(&ev, "path"), "/v1/chat/completions");
            let response = provider(body(&ev));
            let accepted = call(
                "http:server_reply",
                &[
                    Arg::Str(text(&ev, "id").to_owned()),
                    Arg::Int(200),
                    Arg::Nil,
                    Arg::Str(response),
                ],
            );
            assert!(matches!(accepted, Reply::Bool(true)));
        }
        for ev in events("http:client_next_events", self.pool, 1) {
            assert_eq!(text(&ev, "kind"), "response", "{ev:?}");
            assert!(matches!(field(&ev, "status"), Reply::Int(200)));
            let Reply::Int(id) = field(&ev, "req_id") else {
                panic!("no id")
            };
            let ticket = self.active.remove(id).unwrap();
            ticket.reply(std::str::from_utf8(body(&ev)).unwrap().to_owned());
            self.received += 1;
        }
    }
}
impl Drop for Transport {
    fn drop(&mut self) {
        drop(faber_leaf::serve(
            "http:client_close_pool",
            &[Arg::Int(self.pool)],
        ));
        drop(faber_leaf::serve("http:stop", &[Arg::Int(self.server)]));
    }
}
