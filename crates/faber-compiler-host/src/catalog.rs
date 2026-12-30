//! Immutable, content-addressed catalog snapshots shared between live sessions.

use serde_json::Value;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Immutable catalog snapshot. Hold the `Arc` returned by the dispatch to reuse it.
pub struct Catalog {
    pub(crate) value: Value,
    pub(crate) wire: Arc<str>,
    model_wire: Arc<str>,
}

impl Catalog {
    /// OpenAI-compatible tool array; when disabled, return the empty array used
    /// for no-tools and final-synthesis turns. The gateway omits empty tools.
    #[must_use]
    pub fn model_tools_wire(&self, enabled: bool) -> Arc<str> {
        if enabled {
            Arc::clone(&self.model_wire)
        } else {
            static EMPTY: OnceLock<Arc<str>> = OnceLock::new();
            Arc::clone(EMPTY.get_or_init(|| Arc::from("[]")))
        }
    }
}

fn cache() -> &'static Mutex<HashMap<Arc<str>, Weak<Catalog>>> {
    static CACHE: OnceLock<Mutex<HashMap<Arc<str>, Weak<Catalog>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

pub(crate) fn intern(value: Value) -> Arc<Catalog> {
    // The complete ordered projection is the key: this captures registry changes,
    // plugin schemas, and effective visibility without trusting a session ID.
    let wire: Arc<str> = value.to_string().into();
    let mut entries = cache()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = entries.get(&wire).and_then(Weak::upgrade) {
        return existing;
    }
    let model: Vec<Value> = value["tools"].as_array().into_iter().flatten().filter_map(|entry| {
        let name = entry.get("name")?.as_str()?;
        if name.trim().is_empty() { return None; }
        let description = entry.get("description").and_then(Value::as_str).unwrap_or("");
        let schema = entry.get("inputSchema").filter(|v| v.is_object()).cloned()
            .unwrap_or_else(|| serde_json::json!({"type":"object", "properties":{}}));
        Some(serde_json::json!({"type":"function", "function": {"name": name, "description": description, "parameters": schema}}))
    }).collect();
    let catalog = Arc::new(Catalog {
        value,
        wire: Arc::clone(&wire),
        model_wire: Value::Array(model).to_string().into(),
    });
    entries.insert(wire, Arc::downgrade(&catalog));
    catalog
}

impl Drop for Catalog {
    fn drop(&mut self) {
        let mut entries = cache()
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Another thread may have installed a replacement after the last strong
        // reference disappeared but before this destructor acquired the lock.
        if entries
            .get(&self.wire)
            .is_some_and(|entry| entry.strong_count() == 0)
        {
            entries.remove(&self.wire);
        }
    }
}

#[cfg(test)]
#[path = "catalog_test.rs"]
mod tests;
