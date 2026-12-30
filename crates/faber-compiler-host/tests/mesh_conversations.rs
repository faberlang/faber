//! Credential-free generated sessions over two hosted endpoints and one relay.
#![cfg(unix)]
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::agent_address::{AgentAddress, PeerGrant, RuntimeId};
use faber_compiler_host::hosted::conversation::HostedConversations;
use faber_compiler_host::hosted::driver::{HostedDriver, SessionPoll};
use faber_compiler_host::hosted::plugins::{HostedPluginPool, HostedPlugins};
use faber_compiler_host::hosted::{COMPLETE_ROUTE, HostedSession};
use faber_compiler_host::hosted_mesh::{HostedMesh, MeshLimits};
use faber_compiler_host::mesh_auth::MeshIdentity;
use faber_compiler_host::{
    AgentHandle, CliDispatch, HandleKind, INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE,
};
use faber_gen_agent::{agent, config::Config};
use faber_leaf::{Arg, Reply};
use radix_mcp::{Server, ServerConfig};
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

fn leaf(route: &str, args: &[Arg]) -> Reply {
    faber_leaf::serve(route, args).unwrap().unwrap()
}
struct Relay(i64);
impl Drop for Relay {
    fn drop(&mut self) {
        drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(self.0)]));
    }
}
fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(v) = reply else { return None };
    v.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}
fn route_ready(node: i64, route: &str) -> bool {
    let data = leaf("mesh:routes", &[Arg::Int(node)]);
    let Some(Reply::List(rows)) = field(&data, "routes") else {
        return false;
    };
    rows.iter().any(|row| {
        matches!(field(row, "route"), Some(Reply::Str(s)) if s == route)
            && matches!(field(row, "hops"), Some(Reply::Int(1)))
    })
}
fn link(node: i64, peer: i64, addr: &str) {
    assert_eq!(
        leaf(
            "mesh:add_link",
            &[
                Arg::Int(node),
                Arg::Int(peer),
                Arg::Str(addr.into()),
                Arg::Nil,
                Arg::Nil
            ]
        ),
        Reply::Bool(true)
    );
}

enum Event {
    Poll,
    Provider(usize, ResponseSender, String),
    Work,
}
struct Scripted {
    id: usize,
    events: mpsc::Sender<Event>,
}
impl HostDispatch for Scripted {
    fn start(
        &self,
        req: SermoRequest,
        sender: ResponseSender,
        _: Cancellation,
    ) -> Result<(), DispatchError> {
        match req.route.as_str() {
            COMPLETE_ROUTE => {
                let Valor::Textus(wire) = req.opener else {
                    return Err(DispatchError::new("InvalidArgument", "completion"));
                };
                self.events
                    .send(Event::Provider(self.id, sender, wire))
                    .unwrap();
            }
            INBOX_DRAIN_ROUTE | INBOX_WAIT_ROUTE => {
                drop(sender.item(Valor::Textus(
                    r#"{"messages":[],"pending_notify":0,"cancelled":false,"done":true}"#.into(),
                )));
                drop(sender.done());
            }
            _ => return Err(DispatchError::new("host_unsupported_route", req.route)),
        }
        Ok(())
    }
}
fn answer(id: usize, step: usize, wire: &str) -> String {
    let request: Value = serde_json::from_str(wire).unwrap();
    let messages = request["messages"].as_array().unwrap();
    let last = messages.last().unwrap();
    let initiator = id == 0 || id == 3;
    let pair = if id < 2 { "pair-zero" } else { "pair-one" };
    let call = if initiator {
        match step {
            0 => Some((
                "conversation_send",
                json!({"peer":0,"conversation":pair,"message":"first-question"}),
            )),
            1 => {
                assert_eq!(last["tool_call_id"], format!("call-{id}-0"));
                let text: Value = serde_json::from_str(last["content"].as_str().unwrap()).unwrap();
                assert_eq!(text["source"]["kind"], "peer");
                assert_eq!(text["message"], "first-answer");
                Some((
                    "conversation_send",
                    json!({"peer":0,"conversation":pair,"message":format!("second-after-{}", text["message"].as_str().unwrap())}),
                ))
            }
            2 => {
                assert_eq!(last["tool_call_id"], format!("call-{id}-1"));
                let text: Value = serde_json::from_str(last["content"].as_str().unwrap()).unwrap();
                assert_eq!(text["source"]["kind"], "peer");
                assert_eq!(text["message"], "second-answer");
                None
            }
            _ => panic!("extra initiator completion"),
        }
    } else {
        match step {
            0 | 2 => Some(("conversation_receive", json!({}))),
            1 | 3 => {
                assert_eq!(last["tool_call_id"], format!("call-{id}-{}", step - 1));
                let received: Value =
                    serde_json::from_str(last["content"].as_str().unwrap()).unwrap();
                assert_eq!(received["source"]["kind"], "peer");
                assert_eq!(received["conversation"], pair);
                assert_eq!(
                    received["message"],
                    if step == 1 {
                        "first-question"
                    } else {
                        "second-after-first-answer"
                    }
                );
                Some((
                    "conversation_reply",
                    json!({"token":received["token"],"message":if step == 1 { "first-answer" } else { "second-answer" }}),
                ))
            }
            4 => {
                assert_eq!(last["tool_call_id"], format!("call-{id}-3"));
                None
            }
            _ => panic!("extra responder completion"),
        }
    };
    let message = if let Some((name, args)) = call {
        json!({"role":"assistant","content":null,"tool_calls":[{"type":"function","id":format!("call-{id}-{step}"),"function":{"name":name,"arguments":args.to_string()}}]})
    } else {
        json!({"role":"assistant","content":format!("done-{id}")})
    };
    json!({"choices":[{"finish_reason":if message["tool_calls"].is_array() { "tool_calls" } else { "stop" },"message":message}]}).to_string()
}

#[test]
fn generated_mesh_two_way_correlated_conversations() {
    let ar = RuntimeId::generate().unwrap();
    let br = RuntimeId::generate().unwrap();
    let handles: Vec<_> = (0..4)
        .map(|_| AgentHandle::allocate(HandleKind::Agent).unwrap())
        .collect();
    let addresses = [
        AgentAddress::new(ar.clone(), handles[0]).unwrap(),
        AgentAddress::new(br.clone(), handles[1]).unwrap(),
        AgentAddress::new(ar.clone(), handles[2]).unwrap(),
        AgentAddress::new(br.clone(), handles[3]).unwrap(),
    ];
    let ga = PeerGrant {
        local_runtime: ar.clone(),
        origins: vec![addresses[1].clone(), addresses[3].clone()],
        destinations: vec![addresses[0].clone(), addresses[2].clone()],
    };
    let gb = PeerGrant {
        local_runtime: br.clone(),
        origins: vec![addresses[0].clone(), addresses[2].clone()],
        destinations: vec![addresses[1].clone(), addresses[3].clone()],
    };
    let limits = MeshLimits {
        queued_per_session: 8,
        queued_per_peer: 16,
        queued_global: 16,
        rpc_per_peer: 1,
        rpc_global: 1,
    };
    let ak = [11_u8; 32];
    let bk = [12_u8; 32];
    let public = |seed: &[u8; 32]| -> [u8; 32] {
        Ed25519KeyPair::from_seed_unchecked(seed)
            .unwrap()
            .public_key()
            .as_ref()
            .try_into()
            .unwrap()
    };
    let ai = MeshIdentity::new(ar.clone(), &ak, vec![(br.clone(), public(&bk))]).unwrap();
    let bi = MeshIdentity::new(br.clone(), &bk, vec![(ar.clone(), public(&ak))]).unwrap();
    let a = HostedMesh::start_authenticated(
        ar.clone(),
        411,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        ga,
        ai,
        limits,
    )
    .unwrap();
    let b = HostedMesh::start_authenticated(
        br.clone(),
        413,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        gb,
        bi,
        limits,
    )
    .unwrap();
    let relay = match leaf(
        "mesh:start_node",
        &[
            Arg::Int(412),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec![]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    ) {
        Reply::Int(n) => Relay(n),
        _ => panic!("relay"),
    };
    let relay_addr = match leaf("mesh:addr", &[Arg::Int(relay.0)]) {
        Reply::Str(s) => s,
        _ => panic!("relay address"),
    };
    a.link(412, &relay_addr, Arg::Nil, Arg::Nil).unwrap();
    b.link(412, &relay_addr, Arg::Nil, Arg::Nil).unwrap();
    link(relay.0, 411, a.endpoint());
    link(relay.0, 413, b.endpoint());
    // Query relay convergence; endpoint IDs remain private to their services.
    let deadline = Instant::now() + Duration::from_secs(8);
    while !route_ready(relay.0, &HostedMesh::route(&ar))
        || !route_ready(relay.0, &HostedMesh::route(&br))
        || a.route_hops(&br).unwrap() != Some(2)
        || b.route_hops(&ar).unwrap() != Some(2)
    {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(5));
    }
    let (tx, rx) = mpsc::channel();
    let an = tx.clone();
    let sa = HostedConversations::new(a, 32, move || {
        drop(an.send(Event::Work));
    })
    .unwrap();
    let bn = tx.clone();
    let sb = HostedConversations::new(b, 32, move || {
        drop(bn.send(Event::Work));
    })
    .unwrap();
    let wake = tx.clone();
    let mut driver = HostedDriver::new(4, move || {
        drop(wake.send(Event::Poll));
    });
    let pool = HostedPluginPool::new(2, 32, 8, 64 * 1024);
    let mut driver_ids = HashMap::new();
    for id in 0..4 {
        let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
        let (service, peer) = if id == 0 || id == 2 {
            (&sa, if id == 0 { 1 } else { 3 })
        } else {
            (&sb, if id == 1 { 0 } else { 2 })
        };
        assert_eq!(
            service
                .register(&dispatch, handles[id], vec![addresses[peer].clone()])
                .unwrap(),
            addresses[id]
        );
        let delegate = Arc::new(Scripted {
            id,
            events: tx.clone(),
        });
        let host = Arc::new(HostedPlugins::new(dispatch, delegate, pool.clone()));
        let cfg = Config {
            hosted: true,
            prompt: format!("work-{id}"),
            model: id.to_string(),
            max_steps: 8,
            max_tool_output: 2048,
            enable_tools: true,
            read_only: false,
            final_synthesis: true,
            ..Config::faber_zero()
        };
        let h = driver
            .admit(HostedSession::new(host, agent::run(cfg)))
            .unwrap();
        driver_ids.insert(h, id);
    }
    let mut barrier = Vec::new();
    let mut steps = [0_usize; 4];
    let mut completed = 0;
    let mut released = false;
    while completed < 4 {
        assert!(
            Instant::now() < deadline,
            "generated sessions stalled: {completed}, pending {} {}",
            sa.pending(),
            sb.pending()
        );
        sa.poll().unwrap();
        sb.poll().unwrap();
        match rx.recv_timeout(Duration::from_millis(2)) {
            Ok(Event::Poll) => {
                if let Some((h, SessionPoll::Complete(out))) = driver.poll_next() {
                    let id = driver_ids.remove(&h).unwrap();
                    assert_eq!(out.result, Ok(0));
                    assert_eq!(out.stdout.trim(), format!("done-{id}"));
                    assert!(out.stderr.is_empty());
                    completed += 1;
                }
            }
            Ok(Event::Provider(id, sender, wire)) => {
                if !released {
                    barrier.push((id, sender, wire));
                    if barrier.len() == 4 {
                        released = true;
                        for (id, sender, wire) in barrier.drain(..).rev() {
                            let response = answer(id, steps[id], &wire);
                            steps[id] += 1;
                            sender.item(Valor::Textus(response)).unwrap();
                            sender.done().unwrap();
                        }
                    }
                } else {
                    let response = answer(id, steps[id], &wire);
                    steps[id] += 1;
                    sender.item(Valor::Textus(response)).unwrap();
                    sender.done().unwrap();
                }
            }
            Ok(Event::Work) | Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(e) => panic!("event channel: {e}"),
        }
    }
    while sa.pending() != 0 || sb.pending() != 0 {
        assert!(Instant::now() < deadline);
        sa.poll().unwrap();
        sb.poll().unwrap();
    }
    assert_eq!(steps, [3, 5, 5, 3]);
    assert!(driver.is_empty());
    for id in 0..4 {
        assert!(if id == 0 || id == 2 {
            sa.unregister(handles[id])
        } else {
            sb.unregister(handles[id])
        });
    }
}
