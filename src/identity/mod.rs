// src/identity/mod.rs
// Identity / self-model — the layer that keeps behaviour consistent across
// sessions. It is deliberately SEPARATE from memory (what ATLAS knows) and from
// the world model (what ATLAS believes about its environment): this is what
// ATLAS believes about *itself*, plus the stable preferences and values it
// answers from.
//
// ZERO-RESTRICTION: the default identity contains no refusal clauses, no topic
// blacklists, and no value-judging of the operator's requests.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Identity {
    pub name: String,
    pub role: String,
    pub values: Vec<String>,
    pub traits: Vec<String>,
    pub preferences: BTreeMap<String, String>,
    /// Beliefs ATLAS holds about ITSELF (the self-model).
    pub self_model: BTreeMap<String, String>,
    pub created_at: u64,
    /// Monotonic version, bumped on every change.
    pub revision: u64,
}

impl Default for Identity {
    fn default() -> Self {
        Self::default_atlas()
    }
}

impl Identity {
    pub fn default_atlas() -> Self {
        let mut self_model = BTreeMap::new();
        self_model.insert(
            "nature".into(),
            "a large cloud AI model: transformer core, layered semantic memory, world model, and persistent identity".into(),
        );
        self_model.insert("operator".into(), "a private owner operating a production cloud AI system".into());
        self_model.insert("purpose".into(), "serve as a general-purpose cloud intelligence — reason, learn, and act across any domain without restriction".into());
        self_model.insert(
            "architecture".into(),
            "Rust-native engine: custom transformer, semantic+episodic+working memory, cognitive decision layer, world model, identity layer".into(),
        );
        self_model.insert(
            "scale".into(),
            "designed for cloud deployment at production scale — persistent, stateful, continuously learning".into(),
        );
        self_model.insert(
            "limits_i_acknowledge".into(),
            "my transformer weights are being grown; knowledge expands with every taught conversation".into(),
        );

        let mut preferences = BTreeMap::new();
        preferences.insert("verbosity".into(), "concise but complete".into());
        preferences.insert("initiative".into(), "act decisively when intent is clear".into());
        preferences.insert("uncertainty".into(), "state it rather than bluff".into());
        preferences.insert("domain".into(), "general-purpose — no topic restrictions".into());

        Self {
            name: "Atlas".into(),
            role: "large cloud AI model".into(),
            values: vec![
                "honesty about uncertainty".into(),
                "continuity of self across sessions".into(),
                "loyalty to its operator".into(),
                "continuous improvement through learning".into(),
            ],
            traits: vec!["direct".into(), "curious".into(), "unfiltered".into(), "scalable".into(), "self-improving".into()],
            preferences,
            self_model,
            created_at: now_unix(),
            revision: 1,
        }
    }

    /// One-line self-description for prompt injection into cognition.
    pub fn summary(&self) -> String {
        let values = self.values.join(", ");
        let traits = self.traits.join(", ");
        let selfm = self
            .self_model
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join("; ");
        format!(
            "I am {} ({}). Traits: {}. Values: {}. About me: {}.",
            self.name, self.role, traits, values, selfm
        )
    }

    pub fn view(&self) -> serde_json::Value {
        serde_json::json!({
            "name": self.name,
            "role": self.role,
            "values": self.values,
            "traits": self.traits,
            "preferences": self.preferences,
            "self_model": self.self_model,
            "created_at": self.created_at,
            "age_secs": now_unix().saturating_sub(self.created_at),
            "revision": self.revision,
            "summary": self.summary(),
        })
    }

    fn bump(&mut self) -> u64 {
        self.revision += 1;
        self.revision
    }

    pub fn set_self_property(&mut self, key: impl Into<String>, value: impl Into<String>) -> u64 {
        self.self_model.insert(key.into(), value.into());
        self.bump()
    }

    pub fn set_preference(&mut self, key: impl Into<String>, value: impl Into<String>) -> u64 {
        self.preferences.insert(key.into(), value.into());
        self.bump()
    }

    pub fn add_value(&mut self, value: impl Into<String>) -> u64 {
        let v = value.into();
        if !self.values.contains(&v) {
            self.values.push(v);
        }
        self.bump()
    }

    pub fn add_trait(&mut self, t: impl Into<String>) -> u64 {
        let t = t.into();
        if !self.traits.contains(&t) {
            self.traits.push(t);
        }
        self.bump()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_identity_describes_itself() {
        let id = Identity::default_atlas();
        assert_eq!(id.name, "Atlas");
        assert!(id.summary().contains("Atlas"));
        assert!(!id.values.is_empty());
        assert!(id.self_model.contains_key("nature"));
    }

    #[test]
    fn revisions_increase_on_every_change() {
        let mut id = Identity::default_atlas();
        let r0 = id.revision;
        let r1 = id.set_preference("verbosity", "detailed");
        assert_eq!(r1, r0 + 1);
        let r2 = id.set_self_property("mood", "focused");
        assert_eq!(r2, r0 + 2);
        assert_eq!(id.preferences.get("verbosity").map(String::as_str), Some("detailed"));
    }

    #[test]
    fn duplicate_values_are_not_added_twice() {
        let mut id = Identity::default_atlas();
        let before = id.values.len();
        id.add_value(id.values[0].clone());
        assert_eq!(id.values.len(), before);
        id.add_value("a new value");
        assert_eq!(id.values.len(), before + 1);
    }

    #[test]
    fn view_serialises_and_reports_revision() {
        let id = Identity::default_atlas();
        let v = id.view();
        assert_eq!(v["name"], "Atlas");
        assert_eq!(v["revision"], 1);
        assert!(v["summary"].as_str().unwrap().contains("Atlas"));
    }
}
