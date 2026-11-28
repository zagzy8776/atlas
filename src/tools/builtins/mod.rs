// src/tools/builtins/mod.rs
// Built-in tools. Every capability here is provided by the *runtime*, not the
// weights — so ATLAS can browse, read, write, compute and query without any of
// it being baked into the neural network.

pub mod compute;
pub mod data;
pub mod fs;
pub mod ingest;
pub mod knowledge;
pub mod memory;
pub mod web;

#[allow(unused_imports)]
pub use compute::{CalculatorTool, RunCodeTool};
#[allow(unused_imports)]
pub use data::DatabaseQueryTool;
#[allow(unused_imports)]
pub use fs::{ListDirTool, ReadFileTool, WriteFileTool};
#[allow(unused_imports)]
pub use ingest::RssIngestTool;
#[allow(unused_imports)]
pub use knowledge::KnowledgeSearchTool;
#[allow(unused_imports)]
pub use memory::{MemorySearchTool, MemoryWriteTool};
#[allow(unused_imports)]
pub use web::{OpenUrlTool, WebSearchTool};
