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

#[test]
fn reply_requires_the_owner_to_receive_the_request() {
    let runtime = RuntimeId::generate().unwrap();
    let owner = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let peer_runtime = RuntimeId::generate().unwrap();
    let peer = AgentAddress::new(
        peer_runtime.clone(),
        AgentHandle::allocate(HandleKind::Agent).unwrap(),
    )
    .unwrap();
    let local = AgentAddress::new(runtime.clone(), owner).unwrap();
    let seed = [51_u8; 32];
    let peer_seed = [52_u8; 32];
    let identity = MeshIdentity::new(
        runtime.clone(),
        &seed,
        vec![(peer_runtime, public(&peer_seed))],
    )
    .unwrap();
    let grant = PeerGrant {
        local_runtime: runtime.clone(),
        origins: vec![peer.clone()],
        destinations: vec![local.clone()],
    };
    let mesh = HostedMesh::start_authenticated(
        runtime,
        448,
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
    let mut state = service.state.lock().unwrap();
    let mut done = Vec::new();
    state.deliver(
        AgentEnvelope {
            origin: peer,
            destination: local,
            conversation: "fixture".into(),
            request: "request-1".into(),
            kind: MessageKind::Request,
            tool_call_id: Some("provider-1".into()),
            payload: json!("question"),
        },
        &mut done,
    );
    assert!(done.is_empty());
    let token = *state.sessions[&owner].inbox.front().unwrap();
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
    assert_eq!(receipt["message"], "question");
    assert!(command(&mut state, Action::Reply, reply).is_none());
    let response = state.outbound.pop_front().unwrap().envelope;
    assert_eq!(response.kind, MessageKind::Reply);
    assert_eq!(response.request, "request-1");
    assert_eq!(response.tool_call_id.as_deref(), Some("provider-1"));
    assert_eq!(response.payload, "answer");
    assert!(state.incoming.is_empty());
}
