// Train a 16000 vocab BPE tokenizer on small corpus
use atlas_engine::neural_network::BpeTokenizer;
use atlas_engine::tokenizer::load_jsonl_corpus;
use std::fs;

fn main() {
    println!("Loading small corpus...");
    let mut corpus: Vec<String> = Vec::new();
    
    // Add distill corpus
    if let Ok(d) = load_jsonl_corpus("data/distill_corpus.jsonl") {
        let count = d.len();
        corpus.extend(d);
        println!("Added {} distill docs", count);
    }
    
    // Add arithmetic data
    if let Ok(d) = load_jsonl_corpus("data/synth/arith_train.jsonl") {
        let count = d.len();
        corpus.extend(d);
        println!("Added {} arith train docs", count);
    }
    if let Ok(d) = load_jsonl_corpus("data/synth/arith_val.jsonl") {
        let count = d.len();
        corpus.extend(d);
        println!("Added {} arith val docs", count);
    }
    
    // Add some wikitext (first 1000 lines)
    if let Ok(raw) = fs::read_to_string("data/corpus/wikitext103.jsonl") {
        let mut count = 0;
        for line in raw.lines().take(1000) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                if let Some(text) = v.get("text").and_then(|t| t.as_str()) {
                    if !text.trim().is_empty() {
                        corpus.push(text.to_string());
                        count += 1;
                    }
                }
            }
        }
        println!("Added {} wikitext docs", count);
    }
    
    println!("Total corpus: {} documents", corpus.len());
    
    println!("Training tokenizer to 16000 vocab...");
    let mut tokenizer = BpeTokenizer::new();
    let report = tokenizer.train(&corpus, 16000);
    
    println!("Training report:");
    println!("  merges_learned: {}", report.merges_learned);
    println!("  vocab_size: {}", report.vocab_size);
    println!("  target_vocab: {}", report.target_vocab);
    println!("  stopped_reason: {}", report.stopped_reason);
    
    // Measure coverage
    let metrics = tokenizer.measure(&corpus, 16000);
    println!("Metrics:");
    println!("  coverage: {:.2}%", metrics.coverage * 100.0);
    println!("  usable_vocab: {}", metrics.usable_vocab);
    println!("  compression_ratio: {:.2}", metrics.compression_ratio);
    
    // Save
    fs::create_dir_all("checkpoints").ok();
    tokenizer.save("checkpoints/production_tokenizer_16k.bin")
        .expect("Failed to save tokenizer");
    
    let fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tokenizer);
    println!("  fingerprint: {}", fp);
    println!("\nTokenizer saved to checkpoints/production_tokenizer_16k.bin");
}