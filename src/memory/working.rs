// src/memory/working.rs
// Working memory — the information currently relevant to the active task.
//
// Requirements (from the architecture spec):
//   * bounded capacity
//   * explicit expiration / consolidation behavior
//
// Phase 1 keeps this in-process and deterministic so it is easy to test. A
// later phase will consolidate working memory into episodic/semantic stores.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// A single working-memory slot.
#[derive(Debug, Clone)]
pub struct WorkingSlot {
    pub key: String,
    pub value: String,
    /// Higher = more important. Used for eviction ordering.
    pub salience: f32,
    pub inserted: Instant,
}

/// Bounded, expiring working memory.
///
/// Eviction policy: expired slots are dropped first; when still over capacity,
/// the lowest-salience (then oldest) slot is evicted.
#[derive(Clone)]
pub struct WorkingMemory {
    slots: VecDeque<WorkingSlot>,
    capacity: usize,
    ttl: Duration,
}

impl WorkingMemory {
    /// Create a working memory with the given capacity and slot TTL.
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            slots: VecDeque::new(),
            capacity: capacity.max(1),
            ttl,
        }
    }

    /// Default configuration: 64 slots, 10-minute TTL.
    pub fn default_config() -> Self {
        Self::new(64, Duration::from_secs(600))
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Remove expired slots. Called automatically by mutating methods but also
    /// exposed so a background consolidator can prune proactively.
    pub fn prune(&mut self) {
        let ttl = self.ttl;
        self.slots.retain(|s| s.inserted.elapsed() <= ttl);
    }

    /// Insert or update a slot. Re-inserting an existing key refreshes it and
    /// keeps the higher salience.
    pub fn put(&mut self, key: &str, value: &str, salience: f32) {
        self.prune();
        if let Some(existing) = self.slots.iter_mut().find(|s| s.key == key) {
            existing.value = value.to_string();
            existing.salience = existing.salience.max(salience);
            existing.inserted = Instant::now();
            return;
        }
        self.slots.push_back(WorkingSlot {
            key: key.to_string(),
            value: value.to_string(),
            salience,
            inserted: Instant::now(),
        });
        self.enforce_capacity();
    }

    /// Fetch a slot by key (does not refresh TTL).
    pub fn get(&self, key: &str) -> Option<&WorkingSlot> {
        let ttl = self.ttl;
        self.slots
            .iter()
            .find(|s| s.key == key && s.inserted.elapsed() <= ttl)
    }

    /// Remove a slot by key. Returns true if a live slot was removed.
    ///
    /// Used when a task pointer becomes stale (e.g. the active goal finished).
    pub fn remove(&mut self, key: &str) -> bool {
        self.prune();
        let before = self.slots.len();
        self.slots.retain(|s| s.key != key);
        self.slots.len() != before
    }

    /// Drop the lowest-salience (then oldest) slots until within capacity.
    fn enforce_capacity(&mut self) {
        while self.slots.len() > self.capacity {
            let mut weakest: Option<usize> = None;
            for (i, s) in self.slots.iter().enumerate() {
                match weakest {
                    None => weakest = Some(i),
                    Some(w) => {
                        let cur = &self.slots[w];
                        if s.salience < cur.salience
                            || (s.salience == cur.salience && s.inserted < cur.inserted)
                        {
                            weakest = Some(i);
                        }
                    }
                }
            }
            if let Some(i) = weakest {
                self.slots.remove(i);
            } else {
                break;
            }
        }
    }

    /// Snapshot of current slots, most-salient first. Used for observability.
    pub fn snapshot(&self) -> Vec<WorkingSlot> {
        let ttl = self.ttl;
        let mut out: Vec<WorkingSlot> = self
            .slots
            .iter()
            .filter(|s| s.inserted.elapsed() <= ttl)
            .cloned()
            .collect();
        out.sort_by(|a, b| {
            b.salience
                .partial_cmp(&a.salience)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.inserted.cmp(&b.inserted))
        });
        out
    }

    /// Clear all slots.
    pub fn clear(&mut self) {
        self.slots.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_and_get_round_trip() {
        let mut wm = WorkingMemory::default_config();
        wm.put("location", "kitchen", 0.5);
        assert_eq!(wm.get("location").unwrap().value, "kitchen");
    }

    #[test]
    fn capacity_is_enforced_by_salience() {
        let mut wm = WorkingMemory::new(2, Duration::from_secs(600));
        wm.put("low", "a", 0.1);
        wm.put("high", "b", 0.9);
        wm.put("mid", "c", 0.5); // should evict "low"
        assert_eq!(wm.len(), 2);
        assert!(wm.get("low").is_none());
        assert!(wm.get("high").is_some());
        assert!(wm.get("mid").is_some());
    }

    #[test]
    fn remove_drops_slot() {
        let mut wm = WorkingMemory::new(4, Duration::from_secs(600));
        wm.put("task:active", "locate", 0.85);
        assert!(wm.remove("task:active"));
        assert!(wm.get("task:active").is_none());
        assert!(!wm.remove("task:active"));
    }

    #[test]
    fn reinsert_refreshes_and_keeps_max_salience() {
        let mut wm = WorkingMemory::new(4, Duration::from_secs(600));
        wm.put("k", "v1", 0.2);
        wm.put("k", "v2", 0.1); // lower salience should not reduce it
        let slot = wm.get("k").unwrap();
        assert_eq!(slot.value, "v2");
        assert!((slot.salience - 0.2).abs() < 1e-6);
        assert_eq!(wm.len(), 1);
    }

    #[test]
    fn expired_slots_are_pruned() {
        let mut wm = WorkingMemory::new(4, Duration::from_millis(1));
        wm.put("k", "v", 0.5);
        std::thread::sleep(Duration::from_millis(5));
        wm.prune();
        assert!(wm.is_empty());
    }

    #[test]
    fn snapshot_orders_by_salience() {
        let mut wm = WorkingMemory::new(8, Duration::from_secs(600));
        wm.put("a", "1", 0.1);
        wm.put("b", "2", 0.9);
        wm.put("c", "3", 0.5);
        let snap = wm.snapshot();
        assert_eq!(snap[0].key, "b");
        assert_eq!(snap[1].key, "c");
        assert_eq!(snap[2].key, "a");
    }
}
