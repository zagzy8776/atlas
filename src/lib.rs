// src/lib.rs
// THE SHARED SPINE.
//
// WHY THIS EXISTS
// ---------------
// Every module in this tree was written assuming a single crate root: `train`
// calls `crate::neural_network`, `neural_network` calls `crate::train::backprop`,
// and `driver` calls `crate::tokenizer`. Under a single binary that is trivially
// true, because `src/main.rs` declares all of them.
//
// A SECOND binary (`[[bin]]`) does NOT inherit those declarations: for
// `src/pack_shard.rs` the crate root IS `pack_shard`, so `crate::train` does not
// exist and the tool cannot name the shard writer it is supposed to use. The
// existing precedent (`src/storage_gc.rs`) dodges the problem by being 100% `std`
// with zero project imports — a luxury our tools cannot take, since they must
// share `ShardMeta`, `tokenizer_fingerprint` and `BpeTokenizer`.
//
// So the module tree lives here, once, and both the server and the tools consume
// it. `main.rs` keeps its `mod` declarations for the modules only it uses and
// imports the shared ones, so `train::foo` still resolves exactly as before.
//
// Nothing about the server's behaviour changes: this file is a relocation of
// declarations, not a rewrite of code.

// ── Shared modules (used by the server AND the tooling binaries) ──────────────
pub mod types;
pub mod parser;
pub mod img;
pub mod proxy;
pub mod human_brain;
pub mod neural_network;
pub mod tokenizer;
pub mod brain;
pub mod cognition;
pub mod learning;
pub mod memory;
pub mod knowledge;
pub mod tools;
pub mod train;
pub mod identity;
pub mod perception;
pub mod world;
