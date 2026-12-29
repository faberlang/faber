//! Immutable entries live for one experiment. Compaction changes just the view.
use serde_json::{Value, json};
use std::collections::HashSet;
use std::sync::Arc;

struct Entry {
    text: String,
    sources: Vec<usize>,
}
#[derive(Default)]
pub struct Store(Vec<Entry>);
#[derive(Clone)]
pub struct History(Arc<Vec<usize>>);
impl Store {
    pub fn add(&mut self, text: String) -> usize {
        let id = self.0.len();
        self.0.push(Entry {
            text,
            sources: Vec::new(),
        });
        id
    }
    pub fn branch(&self, ids: Vec<usize>) -> History {
        assert!(ids.iter().all(|&id| id < self.0.len()));
        History(Arc::new(ids))
    }
    // Insert the shared prefix only when the request acquires an HTTP slot.
    // A suspended agent retains the IDs and its own local tail.
    pub fn project(&self, view: &History, wire: &str) -> String {
        let mut request: Value = serde_json::from_str(wire).unwrap();
        let messages = request["messages"].as_array_mut().unwrap();
        let prefix = view.0.iter().enumerate().map(|(pos, &id)| {
            let role = if pos == 0 { "system" } else { "user" };
            json!({"role": role, "content": self.0[id].text})
        });
        messages.splice(0..0, prefix);
        request.to_string()
    }
    pub fn compact(&mut self, view: &mut History, range: std::ops::Range<usize>, summary: String) {
        let ids = Arc::make_mut(&mut view.0);
        let id = self.0.len();
        let sources = ids.splice(range, [id]).collect();
        self.0.push(Entry {
            text: summary,
            sources,
        });
    }
    pub fn search(&self, view: &History, query: &str) -> Vec<usize> {
        let mut seen = HashSet::new();
        let mut stack = view.0.as_ref().clone();
        let mut hits = Vec::new();
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            let entry = &self.0[id];
            if entry.text.contains(query) {
                hits.push(id);
            }
            stack.extend(&entry.sources);
        }
        hits
    }
    pub fn read(&self, view: &History, id: usize) -> Option<&str> {
        let mut stack = view.0.as_ref().clone();
        while let Some(key) = stack.pop() {
            if key == id {
                return Some(&self.0[key].text);
            }
            stack.extend(&self.0[key].sources);
        }
        None
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
}
