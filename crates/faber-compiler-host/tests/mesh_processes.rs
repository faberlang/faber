//! Independent runtime processes over one real loopback Mesh relay.
#![cfg(unix)]
use faber::Valor;
use faber::frame::{
    HostDispatch, sermo_open_with_dispatch, sermo_set_opener, try_sermo_materialize_textus_async,
};
use faber_compiler_host::agent_address::{
    AgentAddress, AgentEnvelope, MessageKind, PeerGrant, RuntimeId,
};
use faber_compiler_host::hosted::conversation::HostedConversations;
use faber_compiler_host::hosted::plugins::{HostedPluginPool, HostedPlugins};
use faber_compiler_host::hosted_mesh::{HostedMesh, MeshLimits};
use faber_compiler_host::mesh_auth::MeshIdentity;
use faber_compiler_host::{AgentHandle, CliDispatch, HandleKind, TASKS_SUBMIT_ROUTE};
use faber_leaf::{Arg, Reply};
use radix_mcp::{Server, ServerConfig};
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{Ed25519KeyPair, KeyPair};
use serde_json::{Value, json};
use std::future::Future;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::Arc;
use std::task::{Context, Poll, Waker};
use std::time::{Duration, Instant};

const CASE: &str = "independent_processes_exchange_and_restart";
const TIMEOUT: Duration = Duration::from_secs(12);
fn leaf(route: &str, args: &[Arg]) -> Reply {
    faber_leaf::serve(route, args).unwrap().unwrap()
}
fn address(runtime: &RuntimeId, handle: AgentHandle) -> AgentAddress {
    AgentAddress::new(runtime.clone(), handle).unwrap()
}
fn runtime(value: &Value) -> RuntimeId {
    RuntimeId::parse(value.as_str().unwrap()).unwrap()
}
fn bind_address(value: &str) -> String {
    let addr: std::net::SocketAddr = value
        .strip_prefix("tcp://")
        .expect("bind must use tcp://")
        .parse()
        .expect("bind must be a numeric socket address");
    assert_eq!(addr.port(), 0, "bind must request an ephemeral port");
    format!("tcp://{addr}")
}
fn bytes(value: &Value) -> [u8; 32] {
    let a = value.as_array().unwrap();
    std::array::from_fn(|i| u8::try_from(a[i].as_u64().unwrap()).unwrap())
}
fn store(path: &Path, value: &Value) {
    let temp = path.with_extension("tmp");
    std::fs::write(&temp, value.to_string()).unwrap();
    std::fs::rename(temp, path).unwrap();
    if std::env::var_os("FABER_MESH_PROCESS_STDIO").is_some()
        && let Some(name) = path.file_name().and_then(|name| name.to_str())
        && (name == "ready.json" || name == "probe-result.json" || name.starts_with("result-"))
    {
        println!("FABER_MESH_EVENT {}", json!({"name":name,"value":value}));
        std::io::stdout().flush().unwrap();
    }
}
fn load(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}
fn wait_file(path: &Path) -> Value {
    let until = Instant::now() + TIMEOUT;
    while !path.exists() {
        assert!(
            !path
                .parent()
                .is_some_and(|dir| dir.join("bridge-eof.json").exists()),
            "worker control stream closed before {}",
            path.display()
        );
        assert!(
            Instant::now() < until,
            "timed out waiting for {}",
            path.display()
        );
        std::thread::sleep(Duration::from_millis(5));
    }
    load(path)
}
struct Relay(i64);
impl Drop for Relay {
    fn drop(&mut self) {
        let _ = faber_leaf::serve("mesh:stop_node", &[Arg::Int(self.0)]);
    }
}
struct Process {
    child: Child,
    dir: PathBuf,
    next: usize,
    runtime: String,
    peer_index: usize,
    remote_input: Option<ChildStdin>,
}
impl Drop for Process {
    fn drop(&mut self) {
        drop(self.remote_input.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Process {
    fn launch(dir: PathBuf, mut config: Value) -> Self {
        std::fs::create_dir_all(&dir).unwrap();
        let runtime = config["runtime"].as_str().unwrap().to_owned();
        store(&dir.join("config.json"), &config);
        let remote_role = matches!(
            dir.file_name().and_then(|v| v.to_str()),
            Some("right" | "replacement" | "retired-probe" | "eof-probe")
        );
        let remote = remote_role
            && (std::env::var_os("FABER_MESH_SSH_HOST").is_some()
                || std::env::var_os("FABER_MESH_LOCAL_BRIDGE").is_some());
        let mut remote_input = None;
        let child = if remote {
            config["bind"] = json!(bind_address(
                &std::env::var("FABER_MESH_REMOTE_BIND")
                    .unwrap_or_else(|_| "tcp://127.0.0.1:0".into())
            ));
            let mut command = if let Ok(host) = std::env::var("FABER_MESH_SSH_HOST") {
                let executable =
                    std::env::var("FABER_MESH_SSH_TEST_EXE").expect("set FABER_MESH_SSH_TEST_EXE");
                assert!(
                    executable.starts_with('/')
                        && executable
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || b"/._-".contains(&c)),
                    "remote executable must be a shell-safe absolute path"
                );
                assert!(
                    !host.starts_with('-') && !host.is_empty(),
                    "invalid SSH host"
                );
                let mut command = Command::new("ssh");
                command.args([
                    "-T",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    "--",
                    &host,
                    "env",
                    "FABER_MESH_PROCESS_STDIO=1",
                    &executable,
                    "--exact",
                    CASE,
                    "--nocapture",
                ]);
                command
            } else {
                let mut command = Command::new(std::env::current_exe().unwrap());
                command
                    .args(["--exact", CASE, "--nocapture"])
                    .env("FABER_MESH_PROCESS_STDIO", "1");
                command
            };
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let mut input = child.stdin.take().unwrap();
            writeln!(input, "{}", json!({"name":"config.json","value":config})).unwrap();
            input.flush().unwrap();
            remote_input = Some(input);
            let output = child.stdout.take().unwrap();
            let output_dir = dir.clone();
            std::thread::spawn(move || {
                for line in BufReader::new(output).lines() {
                    let Ok(line) = line else {
                        break;
                    };
                    let Some((_, payload)) = line.split_once("FABER_MESH_EVENT ") else {
                        continue;
                    };
                    let Ok(event) = serde_json::from_str::<Value>(payload) else {
                        continue;
                    };
                    let Some(name) = event["name"].as_str() else {
                        continue;
                    };
                    if name == "ready.json"
                        || name == "probe-result.json"
                        || (name.starts_with("result-")
                            && name.ends_with(".json")
                            && name[7..name.len() - 5].bytes().all(|b| b.is_ascii_digit()))
                    {
                        store(&output_dir.join(name), &event["value"]);
                    }
                }
                store(&output_dir.join("bridge-eof.json"), &json!({"closed":true}));
            });
            child
        } else {
            Command::new(std::env::current_exe().unwrap())
                .args(["--exact", CASE, "--nocapture"])
                .env("FABER_MESH_PROCESS_DIR", &dir)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap()
        };
        Self {
            child,
            dir,
            next: 0,
            runtime,
            peer_index: 0,
            remote_input,
        }
    }
    fn send(&mut self, command: Value) -> usize {
        let id = self.next;
        self.next += 1;
        self.send_named(&format!("command-{id}.json"), &command);
        id
    }
    fn send_named(&mut self, name: &str, value: &Value) {
        if let Some(input) = &mut self.remote_input {
            writeln!(input, "{}", json!({"name":name,"value":value})).unwrap();
            input.flush().unwrap();
        } else {
            store(&self.dir.join(name), value);
        }
    }
    fn wait(&self, id: usize) -> Value {
        wait_file(&self.dir.join(format!("result-{id}.json")))
    }
    fn kill_and_wait(&mut self) {
        if self.remote_input.is_some() {
            self.send(json!({"op":"crash"}));
            let until = Instant::now() + TIMEOUT;
            loop {
                if let Some(status) = self.child.try_wait().unwrap() {
                    assert_eq!(
                        status.code(),
                        Some(73),
                        "remote worker crash not confirmed: {status}"
                    );
                    break;
                }
                assert!(Instant::now() < until, "remote worker did not terminate");
                std::thread::sleep(Duration::from_millis(2));
            }
        } else {
            self.child.kill().unwrap();
            self.child.wait().unwrap();
        }
    }
    fn await_exit(&mut self) {
        let until = Instant::now() + TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert!(status.success(), "child exited: {status}");
                return;
            }
            assert!(Instant::now() < until, "child did not exit");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    fn close_input_and_wait(&mut self) {
        drop(self.remote_input.take());
        let until = Instant::now() + TIMEOUT;
        loop {
            if let Some(status) = self.child.try_wait().unwrap() {
                assert_eq!(
                    status.code(),
                    Some(75),
                    "worker did not stop on control EOF"
                );
                return;
            }
            assert!(Instant::now() < until, "worker did not stop on control EOF");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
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
fn ready_route(node: i64, runtime: &RuntimeId) -> bool {
    let Reply::Map(fields) = leaf("mesh:routes", &[Arg::Int(node)]) else {
        return false;
    };
    let Some((_, Reply::List(rows))) = fields.iter().find(|(k, _)| k == "routes") else {
        return false;
    };
    rows.iter().any(|row| {
        let Reply::Map(fields) = row else {
            return false;
        };
        fields.iter().any(|(k, v)| {
            k == "route" && matches!(v, Reply::Str(s) if s == &HostedMesh::route(runtime))
        })
    })
}
fn wait_routes(relay: i64, runtimes: &[&RuntimeId]) {
    let until = Instant::now() + TIMEOUT;
    while !runtimes.iter().all(|runtime| ready_route(relay, runtime)) {
        assert!(Instant::now() < until, "relay routes did not converge");
        std::thread::sleep(Duration::from_millis(5));
    }
}
fn materialize(
    host: Arc<dyn HostDispatch>,
    id: usize,
    name: &str,
    args: Value,
) -> Pin<Box<dyn Future<Output = (usize, Result<String, String>)>>> {
    let mut s = sermo_open_with_dispatch(TASKS_SUBMIT_ROUTE, host);
    sermo_set_opener(
        &mut s,
        Valor::Textus(
            json!({"calls":[{"id":format!("call-{id}"),"name":name,"arguments":args}]}).to_string(),
        ),
    );
    Box::pin(async move {
        (
            id,
            try_sermo_materialize_textus_async(&mut s)
                .await
                .map_err(|e| format!("{e:?}")),
        )
    })
}
fn new_dispatch(
    service: &HostedConversations,
    local: AgentHandle,
    peer: AgentAddress,
) -> Arc<dyn HostDispatch> {
    let dispatch = CliDispatch::new(Server::new(ServerConfig::default()));
    service.register(&dispatch, local, vec![peer]).unwrap();
    Arc::new(HostedPlugins::new(
        dispatch,
        Arc::new(faber::leaf::LeafDispatch),
        HostedPluginPool::new(2, 16, 8, 8192),
    ))
}
fn child(dir: &Path) {
    let cfg = load(&dir.join("config.json"));
    let local_runtime = runtime(&cfg["runtime"]);
    let local = AgentHandle::allocate(HandleKind::Agent).unwrap();
    let peer_handle = local; // Each isolated process allocates its first handle here.
    let peers: Vec<_> = cfg["peers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| (runtime(&p["runtime"]), bytes(&p["public"])))
        .collect();
    let initial_peer = address(&runtime(&cfg["initial_peer"]), peer_handle);
    let origins = peers.iter().map(|(r, _)| address(r, peer_handle)).collect();
    let grant = PeerGrant {
        local_runtime: local_runtime.clone(),
        origins,
        destinations: vec![address(&local_runtime, local)],
    };
    let identity = MeshIdentity::new(local_runtime.clone(), &bytes(&cfg["seed"]), peers).unwrap();
    let mut mesh = HostedMesh::start_authenticated(
        local_runtime.clone(),
        cfg["node"].as_u64().unwrap() as u16,
        cfg["bind"].as_str().unwrap_or("tcp://127.0.0.1:0"),
        Arg::Nil,
        grant,
        identity,
        MeshLimits {
            queued_per_session: 16,
            queued_per_peer: 16,
            queued_global: 32,
            rpc_per_peer: 4,
            rpc_global: 8,
        },
    )
    .unwrap();
    mesh.link(900, cfg["relay"].as_str().unwrap(), Arg::Nil, Arg::Nil)
        .unwrap();
    let endpoint = mesh.endpoint().to_owned();
    if cfg["probe"] == true {
        mesh.register(local).unwrap();
        store(
            &dir.join("ready.json"),
            &json!({"endpoint":endpoint,"handle":local.raw(),"pid":std::process::id()}),
        );
        let command = wait_file(&dir.join("go.json"));
        let stale = AgentEnvelope {
            origin: address(&local_runtime, local),
            destination: initial_peer,
            conversation: "interrupted".into(),
            request: "retired-request".into(),
            kind: MessageKind::Reply,
            tool_call_id: Some(command["call_id"].as_str().unwrap().to_owned()),
            payload: json!("retired-reply"),
        };
        let id = mesh.send(&stale).unwrap();
        let until = Instant::now() + TIMEOUT;
        loop {
            mesh.poll(0).unwrap();
            if let Some(outcome) = mesh.take_completion(id) {
                store(
                    &dir.join("probe-result.json"),
                    &json!({"ok":outcome.ok,"error":outcome.error}),
                );
                return;
            }
            assert!(Instant::now() < until, "probe completion timed out");
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    let service =
        HostedConversations::with_timeout(mesh, 16, Duration::from_secs(2), || {}).unwrap();
    let host = new_dispatch(&service, local, initial_peer);
    store(
        &dir.join("ready.json"),
        &json!({"runtime":local_runtime.as_str(),"handle":local.raw(),"endpoint":endpoint,"pid":std::process::id()}),
    );
    let mut next = 0;
    let mut pending: Vec<Pin<Box<dyn Future<Output = (usize, Result<String, String>)>>>> =
        Vec::new();
    let until = Instant::now() + Duration::from_secs(45);
    while Instant::now() < until {
        service.poll().unwrap();
        let mut index = 0;
        while index < pending.len() {
            if let Poll::Ready((id, result)) = pending[index]
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
            {
                let _ = pending.remove(index);
                store(
                    &dir.join(format!("result-{id}.json")),
                    &json!({"result":result}),
                );
            } else {
                index += 1;
            }
        }
        let path = dir.join(format!("command-{next}.json"));
        if path.exists() {
            let cmd = load(&path);
            let id = next;
            next += 1;
            match cmd["op"].as_str().unwrap() {
                "send" | "receive" | "reply" => {
                    let name = match cmd["op"].as_str().unwrap() {
                        "send" => "conversation_send",
                        "receive" => "conversation_receive",
                        _ => "conversation_reply",
                    };
                    pending.push(materialize(host.clone(), id, name, cmd["args"].clone()));
                }
                "disconnect" => {
                    service.disconnect_peer(&runtime(&cmd["peer"])).unwrap();
                    store(&dir.join(format!("result-{id}.json")), &json!({"ok":true}));
                }
                "grant" => {
                    service
                        .grant_peer(local, address(&runtime(&cmd["peer"]), peer_handle))
                        .unwrap();
                    store(&dir.join(format!("result-{id}.json")), &json!({"ok":true}));
                }
                "pending" => store(
                    &dir.join(format!("result-{id}.json")),
                    &json!({"pending":service.pending()}),
                ),
                "crash" => std::process::exit(73),
                "stop" => {
                    assert!(service.unregister(local));
                    store(
                        &dir.join(format!("result-{id}.json")),
                        &json!({"ok":true,"pending":service.pending()}),
                    );
                    return;
                }
                other => panic!("unknown command {other}"),
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("child control timed out");
}
/// SSH worker: receive its private fixture config and commands over stdin;
/// only named control receipts are emitted to stdout by `store`.
fn stdio_child() {
    let dir = tempfile::tempdir().unwrap();
    let mut input = BufReader::new(std::io::stdin());
    let mut first = String::new();
    assert!(
        input.read_line(&mut first).unwrap() > 0,
        "missing worker config"
    );
    let config: Value = serde_json::from_str(&first).unwrap();
    assert_eq!(config["name"], "config.json");
    store(&dir.path().join("config.json"), &config["value"]);
    let input_dir = dir.path().to_owned();
    std::thread::spawn(move || {
        for line in input.lines() {
            let Ok(line) = line else {
                break;
            };
            let Ok(message) = serde_json::from_str::<Value>(&line) else {
                break;
            };
            let Some(name) = message["name"].as_str() else {
                break;
            };
            if name == "go.json"
                || (name.starts_with("command-")
                    && name.ends_with(".json")
                    && name[8..name.len() - 5].bytes().all(|b| b.is_ascii_digit()))
            {
                store(&input_dir.join(name), &message["value"]);
            } else {
                break;
            }
        }
        // Losing the controlling SSH stream must not orphan the worker.
        std::process::exit(75);
    });
    child(dir.path());
}
fn key() -> ([u8; 32], [u8; 32]) {
    let mut seed = [0; 32];
    SystemRandom::new().fill(&mut seed).unwrap();
    let public = Ed25519KeyPair::from_seed_unchecked(&seed)
        .unwrap()
        .public_key()
        .as_ref()
        .try_into()
        .unwrap();
    (seed, public)
}
fn config(
    runtime: &RuntimeId,
    seed: &[u8; 32],
    node: u16,
    relay: &str,
    initial_peer: &RuntimeId,
    peers: &[(&RuntimeId, &[u8; 32])],
) -> Value {
    json!({"runtime":runtime.as_str(),"seed":seed,"node":node,"relay":relay,"initial_peer":initial_peer.as_str(),"peers":peers.iter().map(|(r,k)| json!({"runtime":r.as_str(),"public":k})).collect::<Vec<_>>()})
}
fn reply_text(value: &Value, id: usize) -> Value {
    let wire = value["result"]["Ok"].as_str().unwrap();
    let batch: Value = serde_json::from_str(wire).unwrap();
    assert_eq!(batch["results"][0]["is_error"], false, "{batch}");
    assert_eq!(batch["results"][0]["id"], format!("call-{id}"));
    serde_json::from_str(batch["results"][0]["output"].as_str().unwrap()).unwrap()
}
fn assert_reply_ok(value: &Value) {
    let wire = value["result"]["Ok"].as_str().unwrap();
    let batch: Value = serde_json::from_str(wire).unwrap();
    assert_eq!(batch["results"][0]["is_error"], false, "{batch}");
}
fn attempt_text(value: &Value, id: usize) -> Result<String, String> {
    let wire = value["result"]["Ok"]
        .as_str()
        .ok_or_else(|| format!("host result: {value}"))?;
    let batch: Value = serde_json::from_str(wire).map_err(|error| error.to_string())?;
    let entry = &batch["results"][0];
    if entry["id"] != format!("call-{id}") || entry["is_error"] != false {
        return Err(format!("tool result: {entry}"));
    }
    entry["output"]
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| "missing output".into())
}
/// A finite authenticated application exchange gates route convergence.
fn wait_end_to_end(
    sender: &mut Process,
    receiver: &mut Process,
    errors: &mut Vec<String>,
) -> usize {
    let until = Instant::now() + TIMEOUT;
    let mut attempts = 0;
    loop {
        attempts += 1;
        let receive = call(receiver, "receive", json!({}));
        let peer_index = sender.peer_index;
        let send = call(
            sender,
            "send",
            json!({"peer":peer_index,"conversation":"readiness","message":"ping"}),
        );
        let incoming = attempt_text(&receiver.wait(receive), receive).and_then(|text| {
            serde_json::from_str::<Value>(&text).map_err(|error| error.to_string())
        });
        let result = match incoming {
            Ok(incoming) => {
                let reply = call(
                    receiver,
                    "reply",
                    json!({"token":incoming["token"],"message":"pong"}),
                );
                let sent = attempt_text(&receiver.wait(reply), reply);
                let received = attempt_text(&sender.wait(send), send).and_then(|text| {
                    serde_json::from_str::<Value>(&text).map_err(|error| error.to_string())
                });
                match (sent, received) {
                    (Ok(_), Ok(value))
                        if value["message"] == "pong"
                            && value["source"]["runtime"] == receiver.runtime =>
                    {
                        Ok(())
                    }
                    (sent, received) => {
                        Err(format!("readiness reply {sent:?}, request {received:?}"))
                    }
                }
            }
            Err(error) => {
                let sent = attempt_text(&sender.wait(send), send);
                Err(format!("readiness receive {error}; send {sent:?}"))
            }
        };
        match result {
            Ok(()) => return attempts,
            Err(error) => {
                assert!(
                    Instant::now() < until,
                    "end-to-end readiness failed after {attempts} attempts: {error}"
                );
                errors.push(error);
            }
        }
    }
}
fn call(proc: &mut Process, op: &str, args: Value) -> usize {
    proc.send(json!({"op":op,"args":args}))
}
fn round_trip(
    sender: &mut Process,
    receiver: &mut Process,
    label: &str,
    message: &str,
    response: &str,
) -> Value {
    let receive = call(receiver, "receive", json!({}));
    let peer_index = sender.peer_index;
    let send = call(
        sender,
        "send",
        json!({"peer":peer_index,"conversation":label,"message":message}),
    );
    let request = reply_text(&receiver.wait(receive), receive);
    assert_eq!(request["message"], message);
    assert_eq!(request["conversation"], label);
    assert_eq!(request["source"]["runtime"], sender.runtime);
    let reply = call(
        receiver,
        "reply",
        json!({"token":request["token"],"message":response}),
    );
    assert_reply_ok(&receiver.wait(reply));
    let answer = reply_text(&sender.wait(send), send);
    assert_eq!(answer["message"], response);
    assert_eq!(answer["source"]["runtime"], receiver.runtime);
    answer
}
#[test]
fn independent_processes_exchange_and_restart() {
    if std::env::var_os("FABER_MESH_PROCESS_STDIO").is_some() {
        stdio_child();
        return;
    }
    if let Some(dir) = std::env::var_os("FABER_MESH_PROCESS_DIR") {
        child(Path::new(&dir));
        return;
    }
    let started = Instant::now();
    let ssh = std::env::var_os("FABER_MESH_SSH_HOST").is_some();
    if ssh {
        assert!(
            std::env::var_os("FABER_MESH_SSH_TEST_EXE").is_some(),
            "set the remote absolute test executable"
        );
        assert!(
            std::env::var_os("FABER_MESH_RELAY_BIND").is_some(),
            "set a reachable relay bind address"
        );
        assert!(
            std::env::var_os("FABER_MESH_RELAY_ADVERTISE_HOST").is_some(),
            "set the relay advertise host"
        );
        assert!(
            std::env::var_os("FABER_MESH_REMOTE_BIND").is_some(),
            "set a reachable remote bind address"
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let a = RuntimeId::generate().unwrap();
    let b = RuntimeId::generate().unwrap();
    let replacement = RuntimeId::generate().unwrap();
    assert!(a != b && a != replacement && b != replacement);
    let (aseed, apub) = key();
    let (bseed, bpub) = key();
    let (cseed, cpub) = key();
    let relay = match leaf(
        "mesh:start_node",
        &[
            Arg::Int(900),
            Arg::Str(bind_address(
                &std::env::var("FABER_MESH_RELAY_BIND")
                    .unwrap_or_else(|_| "tcp://127.0.0.1:0".into()),
            )),
            Arg::Strs(vec![]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    ) {
        Reply::Int(id) => Relay(id),
        _ => panic!("relay start"),
    };
    let relay_addr = match leaf("mesh:addr", &[Arg::Int(relay.0)]) {
        Reply::Str(addr) => addr,
        _ => panic!("relay address"),
    };
    let remote_relay_addr = if ssh {
        let relay_socket: std::net::SocketAddr =
            relay_addr.strip_prefix("tcp://").unwrap().parse().unwrap();
        let host: std::net::IpAddr = std::env::var("FABER_MESH_RELAY_ADVERTISE_HOST")
            .unwrap()
            .parse()
            .expect("relay advertise host must be a numeric IP address");
        format!(
            "tcp://{}",
            std::net::SocketAddr::new(host, relay_socket.port())
        )
    } else {
        relay_addr.clone()
    };
    let mut left = Process::launch(
        dir.path().join("left"),
        config(
            &a,
            &aseed,
            901,
            &relay_addr,
            &b,
            &[(&b, &bpub), (&replacement, &cpub)],
        ),
    );
    let mut right = Process::launch(
        dir.path().join("right"),
        config(&b, &bseed, 902, &remote_relay_addr, &a, &[(&a, &apub)]),
    );
    let lr = wait_file(&left.dir.join("ready.json"));
    let rr = wait_file(&right.dir.join("ready.json"));
    if !ssh {
        assert_ne!(lr["pid"], rr["pid"]);
    }
    assert_eq!(lr["handle"], rr["handle"]);
    link(relay.0, 901, lr["endpoint"].as_str().unwrap());
    link(relay.0, 902, rr["endpoint"].as_str().unwrap());
    wait_routes(relay.0, &[&a, &b]);
    let mut readiness_errors = Vec::new();
    let mut readiness_attempts = wait_end_to_end(&mut left, &mut right, &mut readiness_errors);
    readiness_attempts += wait_end_to_end(&mut right, &mut left, &mut readiness_errors);
    let first = round_trip(&mut left, &mut right, "left-to-right", "left-1", "right-1");
    let derived = format!("left-2-after-{}", first["message"].as_str().unwrap());
    round_trip(&mut left, &mut right, "left-to-right", &derived, "right-2");
    let first = round_trip(&mut right, &mut left, "right-to-left", "right-1", "left-1");
    let derived = format!("right-2-after-{}", first["message"].as_str().unwrap());
    round_trip(&mut right, &mut left, "right-to-left", &derived, "left-2");
    let receive = call(&mut right, "receive", json!({}));
    let old_send = call(
        &mut left,
        "send",
        json!({"peer":0,"conversation":"interrupted","message":"pending-before-restart"}),
    );
    let old_request = reply_text(&right.wait(receive), receive);
    assert_eq!(old_request["message"], "pending-before-restart");
    right.kill_and_wait();
    let revoke = left.send(json!({"op":"disconnect","peer":b.as_str()}));
    left.wait(revoke);
    let old_result = left.wait(old_send);
    let old_wire = old_result["result"]["Ok"].as_str().unwrap();
    let old_batch: Value = serde_json::from_str(old_wire).unwrap();
    assert_eq!(old_batch["results"][0]["is_error"], true);
    let grant = left.send(json!({"op":"grant","peer":replacement.as_str()}));
    left.wait(grant);
    left.peer_index = 1;
    let mut new_right = Process::launch(
        dir.path().join("replacement"),
        config(
            &replacement,
            &cseed,
            903,
            &remote_relay_addr,
            &a,
            &[(&a, &apub)],
        ),
    );
    let nr = wait_file(&new_right.dir.join("ready.json"));
    assert_eq!(nr["handle"], lr["handle"]);
    if !ssh {
        assert_ne!(nr["pid"], rr["pid"]);
    }
    link(relay.0, 903, nr["endpoint"].as_str().unwrap());
    wait_routes(relay.0, &[&a, &replacement]);
    readiness_attempts += wait_end_to_end(&mut left, &mut new_right, &mut readiness_errors);
    readiness_attempts += wait_end_to_end(&mut new_right, &mut left, &mut readiness_errors);
    let fresh_receive = call(&mut new_right, "receive", json!({}));
    let peer_index = left.peer_index;
    let fresh_send = call(
        &mut left,
        "send",
        json!({"peer":peer_index,"conversation":"after-restart","message":"new-request"}),
    );
    let fresh_request = reply_text(&new_right.wait(fresh_receive), fresh_receive);
    assert_eq!(fresh_request["message"], "new-request");
    // A fixture process reuses the retired identity solely to send a benign
    // old-incarnation reply through the public Mesh API after revocation.
    let mut probe_config = config(&b, &bseed, 904, &remote_relay_addr, &a, &[(&a, &apub)]);
    probe_config["probe"] = json!(true);
    let mut probe = Process::launch(dir.path().join("retired-probe"), probe_config);
    let probe_ready = wait_file(&probe.dir.join("ready.json"));
    link(relay.0, 904, probe_ready["endpoint"].as_str().unwrap());
    probe.send_named("go.json", &json!({"call_id":format!("call-{old_send}")}));
    let probe_result = wait_file(&probe.dir.join("probe-result.json"));
    assert_eq!(probe_result["ok"], false, "retired identity was accepted");
    assert!(
        probe_result["error"]
            .as_str()
            .is_some_and(|error| error.contains("unknown peer identity")),
        "unexpected refusal: {probe_result}"
    );
    probe.await_exit();
    let reply = call(
        &mut new_right,
        "reply",
        json!({"token":fresh_request["token"],"message":"replacement-reply"}),
    );
    assert_reply_ok(&new_right.wait(reply));
    assert_eq!(
        reply_text(&left.wait(fresh_send), fresh_send)["message"],
        "replacement-reply"
    );
    for process in [&mut left, &mut new_right] {
        let p = process.send(json!({"op":"pending"}));
        assert_eq!(process.wait(p)["pending"], 0);
        let stop = process.send(json!({"op":"stop"}));
        assert_eq!(process.wait(stop)["pending"], 0);
        process.await_exit();
    }
    let bridge = ssh || std::env::var_os("FABER_MESH_LOCAL_BRIDGE").is_some();
    if bridge {
        let eof_runtime = RuntimeId::generate().unwrap();
        let (seed, _) = key();
        let mut worker = Process::launch(
            dir.path().join("eof-probe"),
            config(
                &eof_runtime,
                &seed,
                905,
                &remote_relay_addr,
                &a,
                &[(&a, &apub)],
            ),
        );
        wait_file(&worker.dir.join("ready.json"));
        worker.close_input_and_wait();
    }
    let receipt = json!({"topology":"three independent runtime incarnations, retired identity probe, and one relay", "ssh_worker_used":ssh, "bridge_eof_tested":bridge, "runtime_ids":[a.as_str(),b.as_str(),replacement.as_str()],"same_local_handle":lr["handle"],"readiness_attempts":readiness_attempts,"readiness_errors":readiness_errors,"dependent_round_trips_each_direction":2,"restart_mid_request":true,"stale_reply_probe":"retired identity refused; synthetic request correlation", "stale_reply_error":probe_result["error"], "replacement_delivery":true,"process_cleanup":"owned child handles exited","failures":0,"multi_machine_tested":false,"elapsed_ms":started.elapsed().as_millis(),"package_version":env!("CARGO_PKG_VERSION"), "build_identity":std::env::var("FABER_MESH_BUILD_ID").unwrap_or_else(|_| "unspecified".into())});
    if let Some(path) = std::env::var_os("FABER_MESH_RECEIPT") {
        store(Path::new(&path), &receipt);
    }
    println!("{receipt}");
}
