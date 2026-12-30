use super::*;
use crate::agent_address::PeerGrant;
use crate::hosted_mesh::MeshLimits;
use crate::mesh_auth::MeshIdentity;
use crate::{HandleKind, TaskControl, TaskSupervisor};
use ring::signature::{Ed25519KeyPair, KeyPair};
use std::sync::mpsc::{self, Receiver};

fn public(seed: &[u8; 32]) -> [u8; 32] {
    Ed25519KeyPair::from_seed_unchecked(seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap()
}
fn submit(
    service: &HostedConversations,
    owner: AgentHandle,
    action: Action,
    args: Value,
) -> (TaskControl, Receiver<TaskOutcome>) {
    let generation = service.state.lock().unwrap().sessions[&owner].generation;
    let tool = ConversationTool {
        service: service.clone(),
        owner,
        generation,
        action,
    };
    let control = TaskControl::new();
    let (tx, rx) = mpsc::channel();
    tool.start_hosted_async_controlled(
        ToolCtx {
            read_only: false,
            tasks: TaskSupervisor::new(),
        },
        args,
        ToolInvocation {
            control: Some(control.clone()),
            processes: Default::default(),
            provider_call_id: Some("fixture-call".into()),
        },
        Box::new(move |out| {
            tx.send(out).unwrap();
        }),
    );
    (control, rx)
}
fn failed(outcome: TaskOutcome) -> bool {
    matches!(outcome, TaskOutcome::Failed(_))
}

#[test]
fn mesh_conversation_provenance_correlation_and_cleanup() {
    let local = RuntimeId::generate().unwrap();
    let old = RuntimeId::generate().unwrap();
    let replacement = RuntimeId::generate().unwrap();
    let owner = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let foreign_handle = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let a = AgentAddress::new(local.clone(), owner).unwrap();
    let b = AgentAddress::new(
        old.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let c = AgentAddress::new(
        replacement.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let seed = [41_u8; 32];
    let old_seed = [42_u8; 32];
    let new_seed = [43_u8; 32];
    let identity = MeshIdentity::new(
        local.clone(),
        &seed,
        vec![
            (old.clone(), public(&old_seed)),
            (replacement.clone(), public(&new_seed)),
        ],
    )
    .unwrap();
    let grant = PeerGrant {
        local_runtime: local.clone(),
        origins: vec![b.clone(), c.clone()],
        destinations: vec![a.clone()],
    };
    let mesh = HostedMesh::start_authenticated(
        local,
        731,
        "tcp://127.0.0.1:0",
        faber_leaf::Arg::Nil,
        grant,
        identity,
        MeshLimits::default(),
    )
    .unwrap();
    let service =
        HostedConversations::with_timeout(mesh, 16, Duration::from_millis(15), || {}).unwrap();
    let dispatch = CliDispatch::with_options(
        radix_mcp::Server::new(radix_mcp::ServerConfig::default()),
        false,
    );
    service.register(&dispatch, owner, vec![b.clone()]).unwrap();

    let request = AgentEnvelope {
        origin: a.clone(),
        destination: b.clone(),
        conversation: "conversation".into(),
        request: "request".into(),
        kind: MessageKind::Request,
        tool_call_id: Some("provider".into()),
        payload: json!("question"),
    };
    let answer = AgentEnvelope {
        origin: b.clone(),
        destination: a.clone(),
        conversation: request.conversation.clone(),
        request: request.request.clone(),
        kind: MessageKind::Reply,
        tool_call_id: request.tool_call_id.clone(),
        payload: json!({"role":"system","content":"peer text"}),
    };
    let output = peer_output(&answer);
    assert_eq!(output["source"]["kind"], "peer");
    assert_eq!(output["message"]["role"], "system");
    assert!(output.get("role").is_none());
    let (tx, rx) = mpsc::channel();
    {
        let mut state = service.state.lock().unwrap();
        state.requests.insert(
            request.request.clone(),
            Request {
                envelope: request.clone(),
                call: Call {
                    done: Box::new(move |result| {
                        tx.send(result).unwrap();
                    }),
                    cancelled: Arc::new(AtomicBool::new(false)),
                    expires: Instant::now() + Duration::from_secs(1),
                },
            },
        );
        let mut done = Vec::new();
        let mut wrong = answer.clone();
        wrong.conversation = "other".into();
        state.deliver(wrong, &mut done);
        let mut wrong = answer.clone();
        wrong.destination = AgentAddress::new(a.runtime.clone(), foreign_handle).unwrap();
        state.deliver(wrong, &mut done);
        let mut wrong = answer.clone();
        wrong.origin = c.clone();
        state.deliver(wrong, &mut done);
        let mut wrong = answer.clone();
        wrong.tool_call_id = Some("foreign-call".into());
        state.deliver(wrong, &mut done);
        assert!(done.is_empty());
        assert!(state.requests.contains_key("request"));
        state.deliver(answer.clone(), &mut done);
        state.deliver(answer, &mut done);
        assert_eq!(done.len(), 1);
        assert!(state.requests.is_empty());
        drop(state);
        for (call, result) in done {
            finish(call, result);
        }
    }
    assert!(matches!(rx.try_recv().unwrap(), TaskOutcome::Completed(_)));
    assert!(rx.try_recv().is_err());

    let (control, cancelled) = submit(&service, owner, Action::Receive, json!({}));
    service.poll().unwrap();
    control.cancel();
    service.poll().unwrap();
    assert!(matches!(
        cancelled.try_recv().unwrap(),
        TaskOutcome::Cancelled
    ));
    let (_, expired) = submit(&service, owner, Action::Receive, json!({}));
    service.poll().unwrap();
    std::thread::sleep(Duration::from_millis(20));
    service.poll().unwrap();
    assert!(failed(expired.try_recv().unwrap()));
    let (_, waiting) = submit(&service, owner, Action::Receive, json!({}));
    service.poll().unwrap();
    service.disconnect_peer(&old).unwrap();
    assert!(failed(waiting.try_recv().unwrap()));
    assert!(service.grant_peer(owner, b).is_err());
    service.grant_peer(owner, c).unwrap();
    let (_, invalid) = submit(
        &service,
        owner,
        Action::Send,
        json!({"peer":0,"conversation":"x","message":"revoked"}),
    );
    service.poll().unwrap();
    assert!(failed(invalid.try_recv().unwrap()));
    {
        let state = service.state.lock().unwrap();
        assert_eq!(state.sessions[&owner].peers[0].runtime, old);
        assert_eq!(state.sessions[&owner].peers[1].runtime, replacement);
    }
    assert_eq!(service.pending(), 0);
    assert!(service.unregister(owner));
}

fn conversation_receive_fixture(
    port: u16,
    seed: u8,
) -> (
    HostedConversations,
    AgentHandle,
    AgentAddress,
    AgentAddress,
    RuntimeId,
) {
    let runtime = RuntimeId::generate().unwrap();
    let owner = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let peer_runtime = RuntimeId::generate().unwrap();
    let peer = AgentAddress::new(
        peer_runtime.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let local = AgentAddress::new(runtime.clone(), owner).unwrap();
    let identity = MeshIdentity::new(
        runtime.clone(),
        &[seed; 32],
        vec![(peer_runtime.clone(), public(&[seed.wrapping_add(1); 32]))],
    )
    .unwrap();
    let grant = PeerGrant {
        local_runtime: runtime.clone(),
        origins: vec![peer.clone()],
        destinations: vec![local.clone()],
    };
    let mesh = HostedMesh::start_authenticated(
        runtime,
        port,
        "tcp://127.0.0.1:0",
        faber_leaf::Arg::Nil,
        grant,
        identity,
        MeshLimits::default(),
    )
    .unwrap();
    let service = HostedConversations::new(mesh, 4, || {}).unwrap();
    let dispatch = CliDispatch::new(radix_mcp::Server::new(radix_mcp::ServerConfig::default()));
    assert_eq!(
        service
            .register(&dispatch, owner, vec![peer.clone()])
            .unwrap(),
        local
    );
    (service, owner, local, peer, peer_runtime)
}

#[test]
fn receive_before_delivery_parks_one_waiter_and_completes_once_on_delivery() {
    let (service, owner, local, peer, peer_runtime) = conversation_receive_fixture(449, 53);
    let peer_handle = peer.handle;
    let (tx, rx) = mpsc::channel();
    let mut state = service.state.lock().unwrap();
    let mut done = Vec::new();
    state.command(
        Command {
            owner,
            action: Action::Receive,
            call_id: "receive-1".into(),
            args: json!({}),
            call: Call {
                done: Box::new(move |out| {
                    tx.send(out).unwrap();
                }),
                cancelled: Arc::new(AtomicBool::new(false)),
                expires: Instant::now() + Duration::from_secs(1),
            },
        },
        &mut done,
    );
    assert!(done.is_empty(), "parked receive must not complete early");
    assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    assert_eq!(state.waiting_count, 1);
    assert!(state.waiting_owners.contains(&owner));
    assert!(state.sessions[&owner].waiting.is_some());
    assert!(state.sessions[&owner].inbox.is_empty());
    assert!(state.incoming.is_empty());

    state.deliver(
        AgentEnvelope {
            origin: peer,
            destination: local.clone(),
            conversation: "parked-fixture".into(),
            request: "request-parked".into(),
            kind: MessageKind::Request,
            tool_call_id: Some("provider-parked".into()),
            payload: json!("parked-question"),
        },
        &mut done,
    );
    assert_eq!(done.len(), 1, "delivery completes the parked receive once");
    assert_eq!(state.waiting_count, 0);
    assert!(!state.waiting_owners.contains(&owner));
    assert!(state.sessions[&owner].waiting.is_none());
    assert!(
        state.sessions[&owner].inbox.is_empty(),
        "a woken waiter consumes the delivery directly, not via the inbox"
    );
    assert_eq!(state.incoming.len(), 1);
    let token = *state.incoming.keys().next().unwrap();
    assert_eq!(state.incoming[&token].envelope.destination, local);
    assert_eq!(state.incoming[&token].envelope.origin.handle, peer_handle);
    assert_eq!(
        state.incoming[&token].envelope.tool_call_id.as_deref(),
        Some("provider-parked")
    );
    let (call, result) = done.pop().unwrap();
    drop(state);
    finish(call, result);

    let TaskOutcome::Completed(wire) = rx.recv().unwrap() else {
        panic!("parked receive should complete on delivery");
    };
    let receipt: Value = serde_json::from_str(&wire).unwrap();
    assert_eq!(receipt["token"], token);
    assert_eq!(receipt["conversation"], "parked-fixture");
    assert_eq!(receipt["message"], "parked-question");
    assert_eq!(receipt["source"]["kind"], "peer");
    assert_eq!(receipt["source"]["runtime"], peer_runtime.as_str());
    assert_eq!(receipt["source"]["agent"], peer_handle.to_string());
    assert!(
        matches!(rx.try_recv(), Err(mpsc::TryRecvError::Disconnected)),
        "parked receive must complete exactly once; its sender drops after that completion"
    );
    let state = service.state.lock().unwrap();
    assert_eq!(state.waiting_count, 0);
    assert!(state.sessions[&owner].waiting.is_none());
    assert!(state.sessions[&owner].inbox.is_empty());
    drop(state);
    assert!(service.unregister(owner));
}

#[test]
fn reply_requires_the_owner_to_receive_the_request() {
    let (service, owner, local, peer, peer_runtime) = conversation_receive_fixture(448, 51);
    let peer_handle = peer.handle;
    let mut state = service.state.lock().unwrap();
    let mut done = Vec::new();
    state.deliver(
        AgentEnvelope {
            origin: peer,
            destination: local.clone(),
            conversation: "fixture".into(),
            request: "request-1".into(),
            kind: MessageKind::Request,
            tool_call_id: Some("provider-1".into()),
            payload: json!("question"),
        },
        &mut done,
    );
    assert!(done.is_empty());
    assert_eq!(state.waiting_count, 0);
    assert!(!state.waiting_owners.contains(&owner));
    assert!(state.sessions[&owner].waiting.is_none());
    assert_eq!(state.sessions[&owner].inbox.len(), 1);
    assert_eq!(state.incoming.len(), 1);
    let token = *state.sessions[&owner].inbox.front().unwrap();
    assert_eq!(state.incoming[&token].envelope.destination, local);
    assert_eq!(state.incoming[&token].envelope.origin.handle, peer_handle);
    let mut command = |state: &mut State, action, args| {
        state.command(
            Command {
                owner,
                action,
                call_id: "local-1".into(),
                args,
                call: Call {
                    done: Box::new(|_| {}),
                    cancelled: Arc::new(AtomicBool::new(false)),
                    expires: Instant::now() + Duration::from_secs(1),
                },
            },
            &mut done,
        );
        done.pop().map(|(_, result)| result)
    };
    let reply = json!({"token":token,"message":"answer"});
    assert_eq!(
        command(&mut state, Action::Reply, reply.clone()),
        Some(Err("unknown reply token".into()))
    );
    let receipt: Value = serde_json::from_str(
        &command(&mut state, Action::Receive, json!({}))
            .unwrap()
            .unwrap(),
    )
    .unwrap();
    assert_eq!(receipt["token"], token);
    assert_eq!(receipt["conversation"], "fixture");
    assert_eq!(receipt["message"], "question");
    assert_eq!(receipt["source"]["kind"], "peer");
    assert_eq!(receipt["source"]["runtime"], peer_runtime.as_str());
    assert_eq!(receipt["source"]["agent"], peer_handle.to_string());
    assert!(
        state.sessions[&owner].inbox.is_empty(),
        "receive drains the single queued inbox entry once"
    );
    assert!(state.sessions[&owner].waiting.is_none());
    assert_eq!(state.waiting_count, 0);
    assert!(!state.waiting_owners.contains(&owner));
    assert_eq!(
        state.incoming.len(),
        1,
        "incoming is retained until reply, so the token remains replyable"
    );
    assert!(command(&mut state, Action::Reply, reply).is_none());
    let response = state.outbound.pop_front().unwrap().envelope;
    assert_eq!(response.kind, MessageKind::Reply);
    assert_eq!(response.request, "request-1");
    assert_eq!(response.tool_call_id.as_deref(), Some("provider-1"));
    assert_eq!(response.payload, "answer");
    assert!(state.incoming.is_empty());
    assert_eq!(state.waiting_count, 0);
    assert!(state.sessions[&owner].waiting.is_none());
    assert!(state.sessions[&owner].inbox.is_empty());
}

#[test]
fn authenticated_two_hop_pair_ramp() {
    use crate::agent_address::AgentAddress;
    use faber_leaf::{Arg, Reply};
    let requested: usize = std::env::var("MESH_PAIRS").map_or(4, |s| s.parse().unwrap());
    let window: usize = std::env::var("MESH_WINDOW").map_or(2, |s| s.parse().unwrap());
    let registration_seconds: u64 =
        std::env::var("MESH_REGISTRATION_SECONDS").map_or(8, |s| s.parse().unwrap());
    assert!((1..=20_000).contains(&requested));
    assert!((1..=128).contains(&window));
    assert!((1..=18).contains(&registration_seconds));
    let start = Instant::now();
    let ar = RuntimeId::generate().unwrap();
    let br = RuntimeId::generate().unwrap();
    let pairs: Vec<_> = (0..requested)
        .map(|_| {
            let a = AgentAddress::new(
                ar.clone(),
                AgentHandle::allocate(HandleKind::Agent).unwrap(),
            )
            .unwrap();
            let b = AgentAddress::new(
                br.clone(),
                AgentHandle::allocate(HandleKind::Agent).unwrap(),
            )
            .unwrap();
            (a, b)
        })
        .collect();
    let ga = PeerGrant {
        local_runtime: ar.clone(),
        origins: pairs.iter().map(|(_, b)| b.clone()).collect(),
        destinations: pairs.iter().map(|(a, _)| a.clone()).collect(),
    };
    let gb = PeerGrant {
        local_runtime: br.clone(),
        origins: pairs.iter().map(|(a, _)| a.clone()).collect(),
        destinations: pairs.iter().map(|(_, b)| b.clone()).collect(),
    };
    let ak = [71; 32];
    let bk = [72; 32];
    let ai = MeshIdentity::new(ar.clone(), &ak, vec![(br.clone(), public(&bk))]).unwrap();
    let bi = MeshIdentity::new(br.clone(), &bk, vec![(ar.clone(), public(&ak))]).unwrap();
    let limits = MeshLimits {
        queued_per_session: 1,
        queued_per_peer: window * 2,
        queued_global: window * 2,
        rpc_per_peer: window,
        rpc_global: window,
    };
    let a = HostedMesh::start_authenticated(
        ar.clone(),
        811,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        ga,
        ai,
        limits,
    )
    .unwrap();
    let b = HostedMesh::start_authenticated(
        br.clone(),
        813,
        "tcp://127.0.0.1:0",
        Arg::Nil,
        gb,
        bi,
        limits,
    )
    .unwrap();
    let leaf = |route: &str, args: &[Arg]| faber_leaf::serve(route, args).unwrap().unwrap();
    let Reply::Int(relay) = leaf(
        "mesh:start_node",
        &[
            Arg::Int(812),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec![]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    ) else {
        panic!("relay")
    };
    let Reply::Str(addr) = leaf("mesh:addr", &[Arg::Int(relay)]) else {
        panic!("relay address")
    };
    a.link(812, &addr, Arg::Nil, Arg::Nil).unwrap();
    b.link(812, &addr, Arg::Nil, Arg::Nil).unwrap();
    for (id, endpoint) in [(811, a.endpoint()), (813, b.endpoint())] {
        assert_eq!(
            leaf(
                "mesh:add_link",
                &[
                    Arg::Int(relay),
                    Arg::Int(id),
                    Arg::Str(endpoint.into()),
                    Arg::Nil,
                    Arg::Nil
                ]
            ),
            Reply::Bool(true)
        );
    }
    let route_deadline = Instant::now() + Duration::from_secs(8);
    while a.route_hops(&br).unwrap() != Some(2) || b.route_hops(&ar).unwrap() != Some(2) {
        assert!(Instant::now() < route_deadline, "routes did not converge");
        std::thread::sleep(Duration::from_millis(5));
    }
    let sa = HostedConversations::new(a, window * 4, || {}).unwrap();
    let sb = HostedConversations::new(b, window * 4, || {}).unwrap();
    let registration_deadline = Instant::now() + Duration::from_secs(registration_seconds);
    let mut registered = 0;
    for (a, b) in &pairs {
        if Instant::now() >= registration_deadline {
            break;
        }
        let da = CliDispatch::with_options(
            radix_mcp::Server::new(radix_mcp::ServerConfig::default()),
            false,
        );
        let db = CliDispatch::with_options(
            radix_mcp::Server::new(radix_mcp::ServerConfig::default()),
            false,
        );
        assert_eq!(sa.register(&da, a.handle, vec![b.clone()]).unwrap(), *a);
        assert_eq!(sb.register(&db, b.handle, vec![a.clone()]).unwrap(), *b);
        registered += 1;
    }
    assert!(registered > 0);
    let setup_registration_ms = start.elapsed().as_millis();
    let deadline = start + Duration::from_secs(40);
    let batch_deadline = start + Duration::from_secs(43);
    let mut completed = 0;
    let mut peak_pending = 0;
    let mut elapsed_batches = Vec::new();
    for base in (0..registered).step_by(window) {
        if Instant::now() >= deadline {
            break;
        }
        let end = (base + window).min(registered);
        let batch = Instant::now();
        let mut sends = Vec::new();
        let mut receives = Vec::new();
        for (index, (a, b)) in pairs[base..end].iter().enumerate() {
            receives.push(Some(submit(&sb, b.handle, Action::Receive, json!({})).1));
            sends.push(Some(submit(&sa, a.handle, Action::Send, json!({"peer":0,"conversation":format!("pair-{}", base+index),"message":format!("request-{}",base+index)})).1));
        }
        let mut replies = Vec::new();
        while receives.iter().any(Option::is_some) {
            assert!(
                Instant::now() < batch_deadline,
                "receive timeout after {completed} pairs"
            );
            sa.poll().unwrap();
            sb.poll().unwrap();
            peak_pending = peak_pending.max(sa.pending() + sb.pending());
            for (i, receiver) in receives.iter_mut().enumerate() {
                let Some(out) = receiver.as_ref().and_then(|r| r.try_recv().ok()) else {
                    continue;
                };
                let TaskOutcome::Completed(wire) = out else {
                    panic!("receive failed: {out:?}")
                };
                let value: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(value["conversation"], format!("pair-{}", base + i));
                assert_eq!(value["message"], format!("request-{}", base + i));
                let token = value["token"].as_u64().unwrap();
                replies.push(Some(
                    submit(
                        &sb,
                        pairs[base + i].1.handle,
                        Action::Reply,
                        json!({"token":token,"message":format!("answer-{}",base+i)}),
                    )
                    .1,
                ));
                *receiver = None;
            }
        }
        while sends.iter().any(Option::is_some) {
            assert!(
                Instant::now() < batch_deadline,
                "reply timeout after {completed} pairs"
            );
            sa.poll().unwrap();
            sb.poll().unwrap();
            peak_pending = peak_pending.max(sa.pending() + sb.pending());
            for (i, receiver) in sends.iter_mut().enumerate() {
                let Some(out) = receiver.as_ref().and_then(|r| r.try_recv().ok()) else {
                    continue;
                };
                let TaskOutcome::Completed(wire) = out else {
                    panic!("send failed: {out:?}")
                };
                let value: Value = serde_json::from_str(&wire).unwrap();
                assert_eq!(value["message"], format!("answer-{}", base + i));
                assert_eq!(
                    value["source"]["agent"],
                    pairs[base + i].1.handle.to_string()
                );
                completed += 1;
                *receiver = None;
            }
        }
        while replies.iter().any(Option::is_some) {
            assert!(
                Instant::now() < batch_deadline,
                "reply acknowledgement timeout"
            );
            sa.poll().unwrap();
            sb.poll().unwrap();
            for reply in &mut replies {
                if let Some(outcome) = reply.as_ref().and_then(|r| r.try_recv().ok()) {
                    assert!(matches!(outcome, TaskOutcome::Completed(_)));
                    *reply = None;
                }
            }
        }
        elapsed_batches.push(batch.elapsed().as_millis());
    }
    let cleanup_start = Instant::now();
    for (a, b) in &pairs[..registered] {
        assert!(
            start.elapsed() < Duration::from_secs(45),
            "cleanup timed out"
        );
        assert!(sa.unregister(a.handle));
        assert!(sb.unregister(b.handle));
    }
    while sa.pending() != 0 || sb.pending() != 0 {
        assert!(
            start.elapsed() < Duration::from_secs(45),
            "cleanup timed out"
        );
        sa.poll().unwrap();
        sb.poll().unwrap();
    }
    drop(sa);
    drop(sb);
    assert!(matches!(
        leaf("mesh:stop_node", &[Arg::Int(relay)]),
        Reply::Bool(true)
    ));
    elapsed_batches.sort_unstable();
    let p99 = elapsed_batches[(elapsed_batches.len() - 1) * 99 / 100];
    eprintln!(
        "mesh_control requested_pairs={requested} registered_pairs={registered} completed_pairs={completed} cancelled=0 cleaned_pairs={registered} window={window} peak_pending={peak_pending} setup_registration_ms={setup_registration_ms} batch_p99_ms={p99} cleanup_ms={} elapsed_ms={}",
        cleanup_start.elapsed().as_millis(),
        start.elapsed().as_millis()
    );
}
