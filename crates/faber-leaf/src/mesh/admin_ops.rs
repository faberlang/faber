//! Admin control-plane RPC handlers served over a mesh node's multiplexed UDS socket.

use super::node::NodeState;
use super::types::{BestRoute, MAX_DIGEST_NODE_COUNT, WirePacket, push_node_event};
use faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, RawFrame, Value, decode_value, encode_value_vec,
};
use faber_channel_wire::sys::current_rss_bytes;

fn parse_u16_csv(csv: &str) -> Vec<u16> {
    csv.split(',')
        .filter_map(|tok| tok.trim().parse::<u16>().ok())
        .collect()
}

impl NodeState {
    fn send_admin_reply(&mut self, cid: u64, conv_id: u32, val: &Value) {
        let frame = RawFrame {
            kind: FrameKind::Item,
            flags: FLAG_END_STREAM,
            ttl: 1,
            hops: 0,
            conv_id,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(val),
        };
        self.send_frame_to_cid(cid, &frame);
    }

    pub(super) fn build_stats_value(&mut self) -> Value {
        self.flush_ls_updates(true);
        let mut links: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        links.sort_unstable();
        let link_vals: Vec<Value> = links.iter().map(|&p| Value::Int(i64::from(p))).collect();
        Value::Map(vec![
            ("node_id".to_owned(), Value::Int(i64::from(self.my_id))),
            ("pid".to_owned(), Value::Int(i64::from(std::process::id()))),
            ("links".to_owned(), Value::List(link_vals)),
            (
                "link_count".to_owned(),
                Value::Int(i64::try_from(links.len()).unwrap_or(i64::MAX)),
            ),
            (
                "desired_count".to_owned(),
                Value::Int(i64::try_from(self.desired_peers.len()).unwrap_or(i64::MAX)),
            ),
            (
                "routes_count".to_owned(),
                Value::Int(i64::try_from(self.best_routes.len()).unwrap_or(i64::MAX)),
            ),
            (
                "gossip_tx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_tx).unwrap_or(i64::MAX)),
            ),
            (
                "gossip_rx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_rx).unwrap_or(i64::MAX)),
            ),
            (
                "transit_forwarded".to_owned(),
                Value::Int(i64::try_from(self.stats.transit_forwarded).unwrap_or(i64::MAX)),
            ),
            (
                "ttl_exceeded".to_owned(),
                Value::Int(i64::try_from(self.stats.ttl_exceeded).unwrap_or(i64::MAX)),
            ),
            (
                "local_served".to_owned(),
                Value::Int(i64::try_from(self.stats.local_served).unwrap_or(i64::MAX)),
            ),
            (
                "active_splices".to_owned(),
                Value::Int(i64::try_from(self.splices.len() / 2).unwrap_or(i64::MAX)),
            ),
            ("rss_bytes".to_owned(), Value::Int(current_rss_bytes())),
        ])
    }

    pub(super) fn build_routes_value(&mut self) -> Value {
        self.flush_ls_updates(true);
        let mut rows: Vec<(&String, &BestRoute)> = self.best_routes.iter().collect();
        rows.sort_by(|a, b| a.0.cmp(b.0));
        let mut list = Vec::with_capacity(rows.len());
        for (route, best) in rows {
            let nh = best.next_hop.map_or(-1i64, i64::from);
            list.push(Value::Map(vec![
                ("route".to_owned(), Value::Str(route.clone())),
                ("hops".to_owned(), Value::Int(i64::from(best.hops))),
                ("next_hop".to_owned(), Value::Int(nh)),
                ("origin".to_owned(), Value::Int(i64::from(best.origin))),
            ]));
        }
        let mut links: Vec<u16> = self.peer_to_conn.keys().copied().collect();
        links.sort_unstable();
        let link_vals: Vec<Value> = links
            .into_iter()
            .map(|p| Value::Int(i64::from(p)))
            .collect();
        Value::Map(vec![
            ("node_id".to_owned(), Value::Int(i64::from(self.my_id))),
            ("links".to_owned(), Value::List(link_vals)),
            ("routes".to_owned(), Value::List(list)),
            (
                "gossip_tx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_tx).unwrap_or(i64::MAX)),
            ),
            (
                "gossip_rx".to_owned(),
                Value::Int(i64::try_from(self.stats.gossip_rx).unwrap_or(i64::MAX)),
            ),
        ])
    }

    pub(super) fn handle_admin_open(&mut self, cid: u64, packet: &WirePacket) {
        let conv_id = packet.conv_id();
        let payload = decode_value(packet.payload()).unwrap_or(Value::Nil);
        match packet.route() {
            "admin:info" | "admin:stats" => {
                let val = self.build_stats_value();
                self.send_admin_reply(cid, conv_id, &val);
            }
            "admin:routes" => {
                let val = self.build_routes_value();
                self.send_admin_reply(cid, conv_id, &val);
            }
            "admin:route_digest" => {
                let raw_count = payload.get_i64("node_count").unwrap_or(0);
                let Ok(n) = usize::try_from(raw_count) else {
                    self.send_error_frame(cid, conv_id, 0, "node_count out of range");
                    return;
                };
                if n > MAX_DIGEST_NODE_COUNT {
                    self.send_error_frame(cid, conv_id, 0, "node_count out of range");
                    return;
                }
                let val = self.build_route_digest(n);
                self.send_admin_reply(cid, conv_id, &val);
            }
            "admin:add_link" => {
                let Some(pid) = payload
                    .get_i64("peer_id")
                    .and_then(|v| u16::try_from(v).ok())
                else {
                    self.send_error_frame(cid, conv_id, 0, "bad add_link peer_id");
                    return;
                };
                let sock = payload.get_str("sock").unwrap_or("").to_owned();
                if sock.is_empty() {
                    self.send_error_frame(cid, conv_id, 0, "bad add_link sock");
                    return;
                }
                if pid != self.my_id {
                    self.desired_peers.insert(pid, sock.clone());
                    if self.my_id < pid {
                        self.dial_peer(pid, &sock);
                    }
                }
                self.send_admin_reply(cid, conv_id, &Value::Bool(true));
            }
            "admin:add_links" => {
                let sock_dir = payload.get_str("sock_dir").unwrap_or("").to_owned();
                let csv = payload.get_str("peer_ids_csv").unwrap_or("");
                for pid in parse_u16_csv(csv) {
                    if pid == self.my_id {
                        continue;
                    }
                    let sock = format!("{sock_dir}/n-{pid}.sock");
                    self.desired_peers.insert(pid, sock.clone());
                    if self.my_id < pid {
                        self.dial_peer(pid, &sock);
                    }
                }
                self.send_admin_reply(cid, conv_id, &Value::Bool(true));
            }
            "admin:drop_link" => {
                if let Some(pid) = payload
                    .get_i64("peer_id")
                    .and_then(|v| u16::try_from(v).ok())
                {
                    self.desired_peers.remove(&pid);
                    self.pending_dials.remove(&pid);
                    if let Some(peer_cid) = self.peer_to_conn.get(&pid).copied() {
                        self.drop_conn(peer_cid);
                    }
                }
                self.send_admin_reply(cid, conv_id, &Value::Bool(true));
            }
            "admin:drop_links" => {
                let csv = payload.get_str("peer_ids_csv").unwrap_or("");
                for pid in parse_u16_csv(csv) {
                    self.desired_peers.remove(&pid);
                    self.pending_dials.remove(&pid);
                    if let Some(peer_cid) = self.peer_to_conn.get(&pid).copied() {
                        self.drop_conn(peer_cid);
                    }
                }
                self.send_admin_reply(cid, conv_id, &Value::Bool(true));
            }
            "admin:shutdown" => {
                self.send_admin_reply(cid, conv_id, &Value::Bool(true));
                push_node_event(
                    &self.events,
                    Value::Map(vec![("kind".to_owned(), Value::Str("shutdown".to_owned()))]),
                );
            }
            other => {
                self.send_error_frame(cid, conv_id, 0, &format!("unknown admin route: {other}"));
            }
        }
    }
}
