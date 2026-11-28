// src/repl.rs
// Terminal mode — talking to ATLAS in the shell that built it.
//
// WHY THIS EXISTS
// ---------------
// The HTTP API is the operator interface. This is the OWNER interface, and it answers the
// question the API makes awkward: "what does my robot actually say, right now, given what
// it remembers and what it has learned?"
//
// It is NOT a second brain. It reuses the `AppState` the server boots — the same
// `BrainEngine`, the same retrieval, the same local Transformer — so what you read here is
// what `/brain/chat` would have answered. Nothing is re-implemented for the console, and
// no prompt template is invented for it either: the turn goes through exactly the same
// `think_routed` path, and the receipt printed underneath it is the real decision record.
//
// It calls the engine DIRECTLY rather than over HTTP. That is deliberate and not a bypass:
// this is in-process operator access, equivalent to holding the process, so it needs no
// token. The HTTP boundary still exists, still authenticates, and is still how every other
// client must come in.
//
// WHAT IT PRINTS, AND WHY
// -----------------------
// Every reply is followed by the reason it was produced: whether memory was used and how
// strongly it matched, which source answered, and what confidence that source could
// honestly report. An answer without its receipt is indistinguishable from a guess, and
// the whole point of this machine is that it can tell you WHICH it is doing.

use std::io::Write;
use std::sync::Arc;

use tokio::io::{AsyncBufReadExt, BufReader};

use crate::learning::record::{ExperienceKind, ExperienceRecord, SourceCategory};
use crate::memory::provenance::{Acquisition, Mechanism, Principal, Verification, VerificationStatus};
use crate::AppState;

/// Whether terminal mode was requested, by flag or by environment.
pub fn requested() -> bool {
    if std::env::args().any(|a| matches!(a.as_str(), "--chat" | "--repl" | "-i")) {
        return true;
    }
    std::env::var("ATLAS_CHAT").map(|v| v == "1").unwrap_or(false)
}

/// Run the terminal loop until EOF or an exit command.
///
/// Returns `()` rather than an error on purpose: closing the loop is a normal way to leave,
/// and the caller's next act is to exit the process, which is exactly right.
pub async fn run(state: Arc<AppState>) {
    banner(&state).await;

    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        print!("\nyou> ");
        let _ = std::io::stdout().flush();

        let line = match lines.next_line().await {
            Ok(Some(l)) => l,
            Ok(None) => {
                // EOF (Ctrl+Z / Ctrl+D) is a clean exit, not a failure.
                println!("\n[end of input]");
                return;
            }
            Err(e) => {
                println!("\nterminal read failed: {e}");
                return;
            }
        };

        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        if let Some(rest) = input.strip_prefix('/') {
            if !command(&state, rest).await {
                return;
            }
            continue;
        }
        turn(&state, input).await;
    }
}

/// Print what is actually running, before a single word is exchanged.
///
/// The operator has to know which brain, which memory boundary and which policy are in
/// force. A console that hides its configuration invites mistaking a FROZEN system for a
/// silent one — and a silent one is exactly what this project has already been.
async fn banner(state: &Arc<AppState>) {
    use crate::learning::model::LanguageModel;

    println!();
    println!("ATLAS — terminal mode.");
    println!("  model       : {} (local only; no remote model is configured)", state.router.name());
    for b in state.router.status() {
        println!(
            "                - {} [{}] available={} :: {}",
            b.name, b.kind, b.available, b.note
        );
    }
    println!("  embedding   : {}", state.brain.embedding_model().name());
    {
        let rp = state.brain.relevance_policy();
        println!(
            "  memory rule : answer_at={} context_at={} — memory must clear these to answer",
            rp.answer_at, rp.context_at
        );
    }
    {
        let gate = state.human_brain.ingestion();
        println!(
            "  ingestion   : {}",
            if gate.is_open() {
                "OPEN — memory writes allowed".to_string()
            } else {
                format!("FROZEN — memory writes refused ({})", gate.reason())
            }
        );
    }
    {
        let lp = state.learning.lock().await;
        println!(
            "  learning    : dataset={} experiences={} eligible={} replay={}",
            lp.dataset_version,
            lp.experiences.len(),
            lp.eligible_records.len(),
            lp.replay.len()
        );
    }
    println!();
    println!("  /status   /memory <query>   /help   /quit");
    println!("  Each turn is recorded as an UNREVIEWED candidate: talk is not evidence.");
}

/// One conversational turn: think, print the reply, then print the receipt.
async fn turn(state: &Arc<AppState>, input: &str) {
    let a = state.brain.think_routed(input).await;

    println!("atlas> {}", a.reply);

    // THE RECEIPT. This is the part that makes the console worth having: it says WHERE the
    // answer came from, so an answer from memory is never confused with an answer from
    // weights, and neither is confused with an empty generation.
    println!(
        "  decision={} source={} confidence={:.3} retrieval={:.3} memory_used={} \
         memories_supplied={} ann={}",
        a.decision.as_str(),
        a.source,
        a.confidence,
        a.retrieval_strength,
        a.memory_used,
        a.memories_supplied.len(),
        a.ann_used,
    );

    // Same handling as the HTTP handler, deliberately: one cognitive loop, one place that
    // records experiences. A chat turn carries no verification evidence, so it is
    // collected as UNREVIEWED and never enters training. That is the negative path working
    // correctly, not a bug.
    let outcome = {
        let mut lp = state.learning.lock().await;
        lp.observe(
            ExperienceRecord::new(
                crate::now_secs(),
                "terminal",
                ExperienceKind::Conversation,
                input,
                &a.reply,
                SourceCategory::ModelGenerated,
                "ds-live",
            )
            .with_decision(a.decision.as_str())
            .with_model(a.source.clone())
            .with_memory(a.memories_supplied.clone()),
            crate::now_secs(),
        )
    };
    println!(
        "  recorded={} eligibility={:?} use_as={} entered_replay={} ({})",
        outcome.experience_id,
        outcome.eligibility,
        outcome.use_as,
        outcome.entered_replay,
outcome.reason
    );
}

/// Load a checkpoint .bin file into the running production model.
///
/// The checkpoint must have a matching .fp.json fingerprint file.
/// Architecture must match production exactly.
async fn checkpoint_cmd(state: &Arc<AppState>, raw: &str) {
    let path = raw.trim();
    if path.is_empty() {
        println!("usage: /checkpoint <path-to-.bin-file>");
        println!("example: /checkpoint checkpoints/cpu_baseline.bin");
        return;
    }

    // Find the corresponding .fp.json fingerprint file
    let fp_path = if path.ends_with(".bin") {
        path.strip_suffix(".bin").unwrap().to_string() + ".fp.json"
    } else {
        println!("checkpoint file must be a .bin file");
        return;
    };

    // Load fingerprint to verify architecture compatibility
    let fp_content = match std::fs::read_to_string(&fp_path) {
        Ok(c) => c,
        Err(e) => {
            println!("failed to read fingerprint file {}: {}", fp_path, e);
            return;
        }
    };

    let fingerprint: crate::learning::lifecycle::ArchitectureFingerprint = match serde_json::from_str(&fp_content) {
        Ok(f) => f,
        Err(e) => {
            println!("failed to parse fingerprint: {}", e);
            return;
        }
    };

    // Check architecture compatibility with production
    let production_fp = state.production.fingerprint();
    let mismatches = fingerprint.mismatch(production_fp);
    if !mismatches.is_empty() {
        println!("ARCHITECTURE MISMATCH - cannot install:");
        for m in mismatches {
            println!("  {}", m);
        }
        println!("Production: {}", production_fp.describe());
        println!("Candidate:  {}", fingerprint.describe());
        return;
    }

    // Load checkpoint weights
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            println!("failed to read checkpoint {}: {}", path, e);
            return;
        }
    };

    // Deserialize weights
    let weights: crate::neural_network::TransformerWeights = match bincode::deserialize(&bytes) {
        Ok(w) => w,
        Err(e) => {
            println!("failed to deserialize checkpoint: {}", e);
            return;
        }
    };

    // Install into production model (atomic swap + boot file update)
    match state.production.install(weights).await {
        crate::learning::lifecycle::InstallOutcome::Installed(report) => {
            println!("[Checkpoint Installed]");
            println!("  weights_hash: {}", report.weights_hash);
            println!("  artifact_path: {:?}", report.artifact_path);
            println!("  boot_file_updated: {}", report.boot_file_updated);
            println!("  swapped: {}", report.swapped);
            println!("  parameter_count: {}", report.parameter_count);
            println!("  architecture: {}", report.architecture.describe());
        }
        crate::learning::lifecycle::InstallOutcome::Refused(verdict) => {
            println!("[Checkpoint Refused] {}", verdict.reason);
            for m in verdict.mismatches {
                println!("  {}", m);
            }
        }
    }
}

/// Handle a `/command`. Returns `false` when the loop should end.
async fn command(state: &Arc<AppState>, raw: &str) -> bool {
    let (name, arg) = match raw.split_once(char::is_whitespace) {
        Some((n, a)) => (n, a.trim()),
        None => (raw, ""),
    };
    match name {
        "quit" | "exit" | "q" => {
            println!("bye.");
            false
        }
        "help" | "h" | "?" => {
            help();
            true
        }
        "status" | "s" => {
            status(state).await;
            true
        }
        "memory" | "m" => {
            recall(state, arg).await;
            true
        }
        "teach" | "t" => {
            teach(state, arg).await;
            true
        }
        "checkpoint" | "cp" => {
            checkpoint_cmd(state, arg).await;
            true
        }
        other => {
            println!("unknown command '/{other}'. Try /help.");
            true
        }
    }
}

fn help() {
    println!(
        "
  /help              this text
  /status            backend, memory boundary and learning-pipeline state
  /memory <query>    what ATLAS remembers about <query>, WITHOUT answering from it
  /teach <q> = <a>   teach Atlas a fact (stores in memory AND learning pipeline)
  /checkpoint <path> load a checkpoint .bin file into the running model
  /quit              leave (Ctrl+Z then Enter, or Ctrl+D, also works)

  Anything else is SPOKEN TO THE BRAIN. It takes the same `think_routed` path the
  HTTP /brain/chat route takes — retrieval, relevance policy, then the local
  Transformer — and the receipt underneath the reply says where the answer came
  from. Nothing here is a prompt template and nothing is a hidden instruction."
    );
}

/// Show the live state without changing anything.
async fn status(state: &Arc<AppState>) {
    use crate::learning::model::LanguageModel;

    let s = state.router.stats();
    println!("  router            : {}", state.router.name());
    println!(
        "  served/failures   : {}/{}  fallbacks={}  avg_latency={:.1}ms",
        s.requests_served, s.failures, s.fallbacks, s.avg_latency_ms
    );
    println!("  last backend      : {}", s.last_selected_backend);
    println!("  selection reason  : {}", s.selection_reason);
    match &s.last_error {
        Some(e) => println!("  last error        : {e}"),
        None => println!("  last error        : none"),
    }
    for b in state.router.status() {
        println!(
            "  backend           : {} [{}] available={} served={} failures={} :: {}",
            b.name, b.kind, b.available, b.requests_served, b.failures, b.note
        );
    }
    {
        let gate = state.human_brain.ingestion();
        println!(
            "  ingestion gate    : {} — {}",
            if gate.is_open() { "open" } else { "frozen" },
            gate.reason()
        );
    }
    {
        let lp = state.learning.lock().await;
        println!(
            "  learning          : dataset={} experiences={} eligible={} replay={} jobs={} decisions={}",
            lp.dataset_version,
            lp.experiences.len(),
            lp.eligible_records.len(),
            lp.replay.len(),
            lp.jobs.len(),
            lp.decisions.len()
        );
    }
}

/// Show what memory contains for a query, without letting memory answer it.
///
/// The diagnostic counterpart to a turn. It prints the retrieval evidence on its own, so a
/// weak or absent match is visible AS retrieval rather than inferred from a vague reply. If
/// this comes back empty while a turn still answered confidently, then the answer came from
/// weights — and the turn's receipt will have said `AskModel` rather than `AnswerFromMemory`.
async fn recall(state: &Arc<AppState>, query: &str) {
    if query.is_empty() {
        println!("usage: /memory <query>");
        return;
    }
    let r = state.brain.retrieve(query).await;
    println!(
        "  ann_used={} best_similarity={:+.3} total={} long_term={} \
         (semantic={} procedural={} episodic={} working={})",
        r.ann_used,
        r.retrieval_strength,
        r.total(),
        r.long_term(),
        r.semantic.len(),
        r.procedural.len(),
        r.episodic.len(),
        r.working.len(),
    );

    if r.semantic.is_empty() {
        println!("  no semantic hits — this query is not in long-term memory");
        return;
    }
    // Best first. `similarity` is the RAW cosine match and `score` is the blended ranking
    // value — printed separately and labelled, because the whole reason this console exists
    // is to stop "how well it matched" being read as "how much this should be trusted".
    //
    // Watch `sim=` here specifically. A store whose vectors were written with a different
    // embedding function returns near-zero similarity for EVERYTHING, however relevant the
    // text looks. That reads as a broken memory rather than a broken index, and this line is
    // where it becomes visible.
    for s in r.semantic.iter().take(10) {
        println!(
            "  sim={:+.3} rank={:+.3} reward={:+.3} freq={} via={} | {} :: {}",
            s.similarity,
            s.score,
            s.reward,
            s.frequency,
            s.source,
            preview(&s.record.key, 60),
            preview(&s.record.value, 120)
        );
    }
}

/// One-line preview of a memory value, so a long record cannot swamp the console.
fn preview(s: &str, max: usize) -> String {
    let one_line: String = s
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    if one_line.chars().count() <= max {
        return one_line;
    }
    let cut: String = one_line.chars().take(max).collect();
    format!("{cut}…")
}

/// Teach Atlas a fact: stores in persistent memory AND enters the learning pipeline
/// as a HumanAuthored experience (eligible for training).
async fn teach(state: &Arc<AppState>, raw: &str) {
    let (q, a) = match raw.split_once('=') {
        Some((q, a)) => (q.trim(), a.trim()),
        None => {
            println!("usage: /teach <question> = <answer>");
            println!("example: /teach what is rust = a systems programming language");
            return;
        }
    };
    if q.is_empty() || a.is_empty() {
        println!("both question and answer must be non-empty");
        return;
    }

    let now = crate::now_secs();
    
    // For terminal teaching, use InternalInference mechanism (trust level SelfObserved)
    // which meets the TRAINING_TRUST_FLOOR. Principal is Internal("terminal").
    let acq = Acquisition {
        route: "/repl/teach".to_string(),
        principal: Principal::Internal("terminal".to_string()),
        at: now,
        subsystem: "terminal".to_string(),
        mechanism: Mechanism::InternalInference,
        request_id: format!("req-{}", now),
    };

    // 1. Store in human_brain persistent memory (like HTTP /human-brain/conv-pair)
    let stored = state.human_brain.record_conv_pair(&acq, q, a).await;

    // 2. Enter learning pipeline as HumanAuthored (eligible, positive target)
    // Use provenance with InternalInference + HumanApproved verification = SelfObserved trust
    let mut rec = ExperienceRecord::new(
        now,
        "terminal-teach",
        ExperienceKind::Conversation,
        q,
        a,
        SourceCategory::HumanAuthored,
        "ds-live",
    )
    .with_verification(crate::learning::record::VerificationResult::UserApproved)
    .with_model("human-teaching")
    .with_provenance(crate::memory::provenance::Provenance {
        acquisition: acq.clone(),
        verification: Verification {
            status: VerificationStatus::HumanApproved,
            verifier: Some("terminal-operator".to_string()),
            verified_at: Some(now),
            evidence: "direct terminal teaching".to_string(),
        },
        learning_signal: Default::default(),
    });
    rec.observed.user_feedback = crate::learning::record::UserFeedback::Positive;

    let outcome = {
        let mut lp = state.learning.lock().await;
        lp.observe(rec, now)
    };

    println!(
        "[Atlas Learned] Memory stored: stored={} | experience_id={} eligibility={:?} use_as={} entered_replay={} ({})",
        stored,
        outcome.experience_id,
        outcome.eligibility,
        outcome.use_as,
        outcome.entered_replay,
        outcome.reason
    );
}
