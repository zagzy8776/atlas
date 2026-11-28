// Extract the tokenizer from the RESOLVED serving model.
//
// The path comes from `ATLAS_MODEL_PATH` (absolute) or the compile-time anchor —
// never from the working directory — and the model must pass the self-consistency
// check before anything is read out of it.
use atlas_engine::neural_network::{model_path_from_env, TransformerWeights};

fn main() {
    let resolved = match model_path_from_env() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("✗ {e}");
            std::process::exit(2);
        }
    };
    println!("Model: {}  [{}]", resolved.path.display(), resolved.source_label());

    let weights = match TransformerWeights::load_verified(&resolved.path) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("✗ {e}");
            std::process::exit(1);
        }
    };
    
    println!("Loaded weights:");
    println!("  vocab_size: {}", weights.config.vocab_size);
    println!("  embed_dim: {}", weights.config.embed_dim);
    println!("  hidden_dim: {}", weights.config.hidden_dim);
    println!("  num_layers: {}", weights.config.num_layers);
    println!("  num_heads: {}", weights.config.num_heads);
    println!("  seq_len: {}", weights.config.seq_len);
    println!("  tokenizer merges: {}", weights.tokenizer.merges.len());
    println!("  tokenizer vocab: {}", weights.tokenizer.vocab.len());
    
    let fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&weights.tokenizer);
    println!("  tokenizer fingerprint: {}", fp);
    
    weights.tokenizer.save("checkpoints/production_tokenizer.bin")
        .expect("Failed to save tokenizer");
    
    println!("\nTokenizer saved to checkpoints/production_tokenizer.bin");
}