// src/cognition/mod.rs
// Cognition layer: reasoning, planning, prediction, agency.
//
// Planning is implemented in `planning`. Agency — intrinsic goal generation plus
// a self-driven tick loop — is implemented in `agency`, so the system no longer
// waits for an inbound HTTP request before acting.
//
// Reasoning and prediction remain intentionally ABSENT rather than stubbed with
// fake behavior.

pub mod planning;
pub mod agency;

#[allow(unused_imports)]
pub use planning::{Plan, PlanStep, Planner};
