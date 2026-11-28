// src/brain/mod.rs
// The brain layer: state, attention, goals, and the cognitive loop.
//
// This is additive to the existing `human_brain.rs`. Nothing here replaces or
// disables current behavior; `BrainEngine` wraps the existing retrieval-brained
// engine through the new interfaces.

pub mod attention;
pub mod brain;
pub mod decision;
pub mod goals;
pub mod state;

#[allow(unused_imports)]
pub use brain::{BrainEngine, ProcessOutcome, ProcessStep};
#[allow(unused_imports)]
pub use decision::{
    MemoryDecision, MemoryEvidence, MemorySource, RelevancePolicy,
};
#[allow(unused_imports)]
pub use goals::{Goal, GoalStatus};
#[allow(unused_imports)]
pub use state::BrainState;
