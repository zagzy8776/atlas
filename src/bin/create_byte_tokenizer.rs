// Create a byte-level tokenizer (256 vocab, 0 merges) and save it
use atlas_engine::neural_network::BpeTokenizer;
use std::fs;

fn main() {
    let tokenizer = BpeTokenizer::new();
    println!("Byte-level tokenizer:");
    println!("  vocab: {}", tokenizer.vocab.len());
    println!("  merges: {}", tokenizer.merges.len());
    
    let fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tokenizer);
    println!("  fingerprint: {}", fp);
    
    fs::create_dir_all("checkpoints").ok();
    tokenizer.save("checkpoints/byte_tokenizer.bin")
        .expect("Failed to save tokenizer");
    
    println!("\nByte tokenizer saved to checkpoints/byte_tokenizer.bin");
}