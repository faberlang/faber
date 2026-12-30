//! Opt-in volume controls on a tiny default end-to-end check. The provider
//! is local and scripted. No model keys, external services, or CLI installation.
#![cfg(unix)]
#[path = "reactor/driver.rs"]
mod driver;
#[path = "reactor/history.rs"]
mod history;
#[path = "reactor/scheduler.rs"]
mod scheduler;
#[path = "reactor/transport.rs"]
mod transport;
use driver::{Driver, Event, Ticket};
use history::{History, Store};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};
use transport::Transport;

fn catalog(name: &str) -> Arc<str> {
    json!({"tools":[{
        "name": name,
        "description": "fixture",
        "annotations": {"readOnlyHint": true},
        "inputSchema": {
            "type": "object",
            "properties": {"index": {"type":"integer"}},
            "required": ["index"]
        }
    }]})
    .to_string()
    .into()
}
fn setting(key: &str, default: usize) -> usize {
    std::env::var(key).map_or(default, |s| s.parse().unwrap())
}
struct Tree {
    parents: usize,
    fanout: usize,
    shared_bytes: usize,
}
impl Tree {
    fn child(&self, parent: usize, index: usize) -> usize {
        self.parents + parent * self.fanout + index
    }
    fn parent(&self, id: usize) -> usize {
        (id - self.parents) / self.fanout
    }
    fn count(&self) -> usize {
        self.parents * (1 + self.fanout)
    }
    fn respond(&self, body: &[u8]) -> String {
        let req: Value = serde_json::from_slice(body).unwrap();
        let id = req["model"].as_str().unwrap().parse::<usize>().unwrap();
        let parent = id < self.parents;
        let tool = if parent {
            "spawn_agent"
        } else {
            "history_read"
        };
        let tools = req["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["function"]["name"], tool);
        let messages = req["messages"].as_array().unwrap();
        assert_eq!(messages[0]["role"], "system");
        let prefix = messages[0]["content"].as_str().unwrap();
        assert_eq!(prefix.len(), self.shared_bytes);
        assert!(prefix.bytes().all(|b| b == b'x'));
        let source = if parent {
            format!("source-{id}")
        } else if ((id - self.parents) % self.fanout).is_multiple_of(2) {
            format!("summary-{id}")
        } else {
            format!("source-{}", self.parent(id))
        };
        assert_eq!(messages[1]["content"], source);
        let messages = &messages[2..];
        assert_eq!(messages[0]["content"], format!("work-{id}"));
        let msg = if messages.len() == 1 {
            let count = if parent { self.fanout } else { 1 };
            let calls: Vec<_> = (0..count)
                .map(|index| {
                    let argument = if parent { index } else { 1 + self.parent(id) };
                    json!({"type":"function","id":format!("{id}-{index}"),
                        "function":{"name":tool,"arguments":json!({"index":argument}).to_string()}})
                })
                .collect();
            json!({"role":"assistant","content":null,"tool_calls":calls})
        } else {
            let last = messages.last().unwrap();
            let answer = if parent && last["role"] == "tool" {
                assert_eq!(messages.len(), self.fanout + 2);
                for (i, m) in messages[2..].iter().enumerate() {
                    assert_eq!(m["tool_call_id"], format!("{id}-{i}"));
                    assert_eq!(m["content"], format!("started-{}", self.child(id, i)));
                }
                "waiting".to_owned()
            } else {
                if parent {
                    assert_eq!(last["content"], format!("joined-{id}"));
                } else {
                    assert_eq!(last["tool_call_id"], format!("{id}-0"));
                    assert_eq!(last["content"], format!("source-{}", self.parent(id)));
                }
                format!("done-{id}")
            };
            json!({"role":"assistant","content":answer})
        };
        let reason = if msg["tool_calls"].is_array() {
            "tool_calls"
        } else {
            "stop"
        };
        json!({"choices":[{"message":msg,"finish_reason":reason}]}).to_string()
    }
}
struct Family {
    view: History,
    original: usize,
    parked: Option<Ticket>,
    finished: usize,
}
fn finish_child(parents: &mut [Family], tree: &Tree, id: usize) {
    let p = tree.parent(id);
    let family = &mut parents[p];
    family.finished += 1;
    if family.finished == tree.fanout {
        let ticket = family.parked.take().expect("parent must still be parked");
        wait_reply(ticket, false, vec![format!("joined-{p}")]);
    }
}
fn wait_reply(ticket: Ticket, done: bool, messages: Vec<String>) {
    ticket.reply(
        json!({"done":done,"messages":messages,"pending_notify":0,"cancelled":false}).to_string(),
    );
}
fn run(tree: &Tree, width: usize, cancel_every: usize, hold_ms: usize) {
    let start = Instant::now();
    let mut http = Transport::open(width);
    let mut driver = Driver::new();
    let mut store = Store::default();
    let mut parents = Vec::new();
    let shared = store.add("x".repeat(tree.shared_bytes));
    let parent_catalog = catalog("spawn_agent");
    let child_catalog = catalog("history_read");
    for id in 0..tree.parents {
        let original = store.add(format!("source-{id}"));
        parents.push(Family {
            view: store.branch(vec![shared, original]),
            original,
            parked: None,
            finished: 0,
        });
        driver.start(id, parent_catalog.clone());
    }
    let mut children = vec![None; tree.count() - tree.parents];
    // Hold the first child completion requests until every parent is waiting
    // on its inbox. This makes the live count independent of reactor speed.
    let mut held = Vec::with_capacity(children.len());
    let mut parked = 0;
    let mut cancelled = 0;
    let mut completed = 0;
    let mut released = false;
    while driver.len() > 0 {
        assert!(
            start.elapsed() < Duration::from_secs(50),
            "stalled with {} live, {parked} parents parked, {} held",
            driver.len(),
            held.len()
        );
        let mut progress = false;
        for _ in 0..512 {
            let Ok(event) = driver.events.try_recv() else {
                break;
            };
            progress = true;
            match event {
                Event::Poll => {
                    if let Some(id) = driver.step() {
                        completed += 1;
                        if id >= tree.parents {
                            finish_child(&mut parents, tree, id);
                        }
                    }
                }
                Event::Post(ticket, wire) => {
                    if !released && ticket.session >= tree.parents {
                        held.push((ticket, wire));
                    } else {
                        http.pending.push_back((ticket, wire));
                    }
                }
                Event::Batch(ticket, wire) => {
                    let id = ticket.session;
                    let batch: Value = serde_json::from_str(&wire).unwrap();
                    let calls = batch["calls"].as_array().unwrap();
                    let mut results = Vec::new();
                    for (i, call) in calls.iter().enumerate() {
                        let args: Value =
                            serde_json::from_str(call["arguments"].as_str().unwrap()).unwrap();
                        let output = if id < tree.parents {
                            assert_eq!(args["index"], i);
                            assert_eq!(call["name"], "spawn_agent");
                            let child = tree.child(id, i);
                            let mut view = parents[id].view.clone();
                            if i % 2 == 0 {
                                store.compact(&mut view, 1..2, format!("summary-{child}"));
                            }
                            children[child - tree.parents] = Some(view);
                            driver.start(child, child_catalog.clone());
                            format!("started-{child}")
                        } else {
                            assert_eq!(call["name"], "history_read");
                            let view = children[id - tree.parents].as_ref().unwrap();
                            let p = tree.parent(id);
                            let original =
                                usize::try_from(args["index"].as_u64().unwrap()).unwrap();
                            assert_eq!(original, parents[p].original);
                            assert_eq!(store.search(view, "source-"), [original]);
                            if tree.parents > 1 {
                                assert!(
                                    store
                                        .read(view, parents[(p + 1) % tree.parents].original)
                                        .is_none()
                                );
                            }
                            store.read(view, original).unwrap().to_owned()
                        };
                        results.push(json!({"id":call["id"],"output":output}));
                    }
                    ticket.reply(json!({"results":results}).to_string());
                }
                Event::Wait(ticket) => {
                    let id = ticket.session;
                    if id < tree.parents && !released {
                        assert!(parents[id].parked.replace(ticket).is_none());
                        parked += 1;
                    } else {
                        wait_reply(ticket, true, vec![]);
                    }
                }
            }
        }
        if !released && parked == tree.parents && held.len() == children.len() {
            assert_eq!(driver.len(), tree.count());
            assert!(http.idle());
            eprintln!(
                "parked={} parents={parked} entries={} frame_bytes={} elapsed_ms={}",
                driver.len(),
                store.len(),
                driver.frame_bytes,
                start.elapsed().as_millis()
            );
            if hold_ms > 0 {
                std::thread::sleep(Duration::from_millis(hold_ms as u64));
            }
            released = true;
            for (ticket, body) in held.drain(..).rev() {
                let id = ticket.session;
                if cancel_every != 0 && (id - tree.parents).is_multiple_of(cancel_every) {
                    driver.cancel(ticket);
                    finish_child(&mut parents, tree, id);
                    cancelled += 1;
                } else {
                    http.pending.push_back((ticket, body));
                }
            }
        }
        assert!(progress || !http.idle() || driver.len() == 0, "lost wake");
        http.tick(
            |id, wire| {
                let view = if id < tree.parents {
                    &parents[id].view
                } else {
                    children[id - tree.parents].as_ref().unwrap()
                };
                store.project(view, wire)
            },
            |body| tree.respond(body),
        );
    }
    assert!(released);
    assert_eq!(driver.peak, tree.count());
    assert_eq!(
        cancelled,
        if cancel_every == 0 {
            0
        } else {
            children.len().div_ceil(cancel_every)
        }
    );
    assert!(
        parents
            .iter()
            .all(|p| p.finished == tree.fanout && p.parked.is_none())
    );
    // Each host owns one catalog reference. Leaked wakes and retained dispatch
    // objects would keep these counts above one even with an empty run queue.
    assert_eq!(Arc::strong_count(&parent_catalog), 1);
    assert_eq!(Arc::strong_count(&child_catalog), 1);
    assert_eq!(completed + cancelled, tree.count());
    assert_eq!(
        http.sent,
        tree.parents * 3 + (children.len() - cancelled) * 2
    );
    assert_eq!(http.received, http.sent);
    while let Ok(event) = driver.events.try_recv() {
        assert!(
            matches!(event, Event::Poll),
            "unexpected event after completion"
        );
        assert!(driver.step().is_none());
    }
    assert!(http.idle());
    eprintln!(
        "completed={completed} cancelled={cancelled} peak={} http={} max_inflight={} polls={} shared_bytes={} elapsed_ms={}",
        driver.peak,
        http.received,
        http.peak,
        driver.polls,
        tree.shared_bytes,
        start.elapsed().as_millis()
    );
}
#[test]
fn generated_sessions_share_reactors() {
    scheduler::exercise();
    let tree = Tree {
        parents: setting("AGENT_PARENTS", 3),
        fanout: setting("AGENT_FANOUT", 4),
        shared_bytes: setting("AGENT_HISTORY_BYTES", 64),
    };
    let width = setting("AGENT_WINDOW", 16);
    let waves = setting("AGENT_WAVES", 1);
    assert!((1..=262_144).contains(&tree.shared_bytes));
    assert!((1..=100_000).contains(&tree.parents) && (1..=100).contains(&tree.fanout));
    assert!(tree.count() <= 200_000 && (1..=2048).contains(&width) && (1..=100).contains(&waves));
    for _ in 0..waves {
        run(
            &tree,
            width,
            setting("AGENT_CANCEL_EVERY", 7),
            setting("AGENT_HOLD_MS", 0).min(5000),
        );
    }
}
