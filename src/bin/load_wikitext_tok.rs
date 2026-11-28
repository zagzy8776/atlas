// Try to load wikitext_tok.bin as a tokenizer
use atlas_engine::neural_network::BpeTokenizer;

fn main() {
    match BpeTokenizer::load("data/corpus/wikitext_tok.bin") {
        Ok(tok) => {
            println!("Loaded wikitext_tok.bin:");
            println!("  vocab: {}", tok.vocab.len());
            println!("  merges: {}", tok.merges.len());
            let fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tok);
            println!("  fingerprint: {}", fp);
            tok.save("checkpoints/wikitext_tokenizer.bin").expect("save failed");
            println!("Saved to checkpoints/wikitext_tokenizer.bin");
        }
        Err(e) => {
            println!("Failed to load as tokenizer: {}", e);
        }
    }
}