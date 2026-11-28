// src/memory/episodic.rs
// Episodic memory — *what happened*, in order, with what result.
//
// The durable, cross-process form of this lives in Postgres (kind = 'episodic').
// This module provides the in-process hot buffer the cognitive loop writes to on
// every turn, so the recent past is always available without a round-trip.
//
// Bounded and deterministic, matching `WorkingMemory`'s style: expired episodes
// are dropped first, then the lowest-salience (then oldest) episode is evicted.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

/// A single remembered event.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Episode {
    /// What happened, in one line (e.g. "[THINK] msg='hello' memory_used=8").
    pub summary: String,
    /// Optional longer detail (observation content, plan, failure reason, ...).
    #[serde(default)]
    pub detail: String,
    /// Unix timestamp (seconds) when the event was observed.
    pub timestamp: u64,
    /// Higher = more significant. Only used for in-process eviction ordering.
    #[serde(default = "default_salience")]
    pub salience: f32,
    /// Monotonic insertion instant, used to break salience ties by recency.
    #[serde(skip, default = "Instant::now")]
    pub inserted: Instant,
}

fn default_salience() -> f32 {
    0.5
}

impl Episode {
    pub fn new(
        summary: impl Into<String>,
        detail: impl Into<String>,
        timestamp: u64,
        salience: f32,
    ) -> Self {
        Self {
            summary: summary.into(),
            detail: detail.into(),
            timestamp,
            salience,
            inserted: Instant::now(),
        }
    }

    /// Age of this episode according to the wall clock (saturating).
    pub fn age_secs(&self, now: u64) -> u64 {
        now.saturating_sub(self.timestamp)
    }
}


/// Bounded, expiring episodic buffer.
pub struct EpisodicMemory {
    episodes: VecDeque<Episode>,
    capacity: usize,
    ttl: Duration,
}

impl EpisodicMemory {
    pub fn new(capacity: usize, ttl: Duration) -> Self {
        Self {
            episodes: VecDeque::new(),
            capacity: capacity.max(1),
            ttl,
        }
    }

    /// Default configuration: 512 episodes, 24-hour TTL.
    pub fn default_config() -> Self {
        Self::new(512, Duration::from_secs(24 * 3600))
    }

    /// Rebuild a buffer from an existing set of episodes.
    ///
    /// Used to take a portable snapshot for retrieval without holding the lock
    /// that owns the live buffer.
    pub fn from_episodes(episodes: &[Episode], capacity: usize, ttl: Duration) -> Self {
        let mut em = Self::new(capacity, ttl);
        for e in episodes {
            em.episodes.push_back(e.clone());
        }
        em.enforce_capacity();
        em
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.episodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.episodes.is_empty()
    }

    /// Drop expired episodes (requires `&mut`; callers that only read use
    /// `live`, which filters without mutating).
    pub fn prune(&mut self) {
        let ttl = self.ttl;
        self.episodes.retain(|e| e.inserted.elapsed() <= ttl);
    }

    /// Read-only view of the live episodes, oldest first.
    fn live(&self) -> Vec<Episode> {
        let ttl = self.ttl;
        self.episodes
            .iter()
            .filter(|e| e.inserted.elapsed() <= ttl)
            .cloned()
            .collect()
    }

    /// Record an event. Returns `false` if it was dropped by capacity pressure.
    pub fn record(&mut self, episode: Episode) -> bool {
        self.prune();
        self.episodes.push_back(episode);
        self.enforce_capacity();
        !self.episodes.is_empty() && self.episodes.back().is_some()
    }

    /// Recent episodes, newest first, at most `limit`.
    pub fn recent(&self, limit: usize) -> Vec<Episode> {
        let mut live = self.live();
        live.reverse();
        live.truncate(limit);
        live
    }

    /// Episodes whose summary contains `needle` (case-insensitive),
    /// most-salient then newest first.
    pub fn search(&self, needle: &str, limit: usize) -> Vec<Episode> {
        let needle = needle.to_ascii_lowercase();
        let mut hits: Vec<Episode> = self
            .live()
            .into_iter()
            .filter(|e| needle.is_empty() || e.summary.to_ascii_lowercase().contains(&needle))
            .collect();
        hits.sort_by(|a, b| {
            b.salience
                .partial_cmp(&a.salience)
                .unwrap_or(std::cmp::Ordering::Equal)
                // Newer is better when salience ties.
                .then_with(|| b.inserted.cmp(&a.inserted))
        });
        hits.truncate(limit);
        hits
    }

    /// Snapshot of every live episode, oldest first (used for consolidation).
    pub fn all(&self) -> Vec<Episode> {
        self.live()
    }

    pub fn clear(&mut self) {

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn record_and_recent_are_newest_first() {
        let mut em = EpisodicMemory::default_config();
        em.record(Episode::new("first", "", 100, 0.5));
        em.record(Episode::new("second", "", 200, 0.5));
        let recent = em.recent(10);
        assert_eq!(recent.len(), 2);
        assert_eq!(recent[0].summary, "second");
        assert_eq!(recent[1].summary, "first");
    }

    #[test]
    fn capacity_evicts_lowest_salience() {
        let mut em = EpisodicMemory::new(2, Duration::from_secs(600));
        em.record(Episode::new("low", "", 1, 0.1));
        em.record(Episode::new("high", "", 2, 0.9));
        em.record(Episode::new("mid", "", 3, 0.5));
        assert_eq!(em.len(), 2);
        assert!(em.recent(10).iter().all(|e| e.summary != "low"));
    }

    #[test]
    fn ttl_prunes_expired_episodes() {
        let mut em = EpisodicMemory::new(8, Duration::from_millis(1));
        em.record(Episode::new("gone", "", 1, 0.5));
        std::thread::sleep(Duration::from_millis(5));
        em.prune();
        assert!(em.is_empty());
    }

    #[test]
    fn search_is_case_insensitive_and_ranked() {
        let mut em = EpisodicMemory::default_config();
        em.record(Episode::new("Mila ate the apple", "", 1, 0.2));
        em.record(Episode::new("apple fell", "", 2, 0.9));
        em.record(Episode::new("unrelated", "", 3, 1.0));
        let hits = em.search("apple", 5);
        assert_eq!(hits.len(), 2);
        // higher salience first
        assert_eq!(hits[0].summary, "apple fell");
        assert_eq!(hits[1].summary, "Mila ate the apple");
    }

    #[test]
    fn empty_needle_returns_everything_bounded() {
        let mut em = EpisodicMemory::default_config();
        for i in 0..5 {
            em.record(Episode::new(format!("e{}", i), "", i, 0.5));
        }
        assert_eq!(em.search("", 3).len(), 3);
    }

    #[test]
    fn age_is_saturating() {
        let e = Episode::new("x", "", 100, 0.5);
        assert_eq!(e.age_secs(150), 50);
        assert_eq!(e.age_secs(10), 0);
    }

    #[test]
    fn episode_round_trips_json() {
        let e = Episode::new("s", "d", 42, 0.7);
        let json = serde_json::to_string(&e).unwrap();
        let back: Episode = serde_json::from_str(&json).unwrap();
        assert_eq!(back.summary, "s");
        assert_eq!(back.detail, "d");
        assert_eq!(back.timestamp, 42);
    }
}

        self.episodes.clear();
    }

    /// Evict the lowest-salience (then oldest) episodes until within capacity.
    fn enforce_capacity(&mut self) {
        while self.episodes.len() > self.capacity {
            let mut weakest: Option<usize> = None;
            for (i, e) in self.episodes.iter().enumerate() {
                match weakest {
                    None => weakest = Some(i),
                    Some(w) => {
                        let cur = &self.episodes[w];
                        if e.salience < cur.salience
                            || (e.salience == cur.salience && e.inserted < cur.inserted)
                        {
                            weakest = Some(i);
                        }
                    }
                }
            }
            match weakest {
                Some(i) => {
                    self.episodes.remove(i);
                }
                None => break,
            }
        }
    }
}
