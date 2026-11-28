// Load 8000 vocab tokenizer from text files and save as .bin
use atlas_engine::neural_network::BpeTokenizer;
use std::fs;
use std::collections::HashMap;

fn hex_decode(hex: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(hex.len() / 2);
    let mut chars = hex.chars();
    while let (Some(h), Some(l)) = (chars.next(), chars.next()) {
        if let (Some(hb), Some(lb)) = (h.to_digit(16), l.to_digit(16)) {
            bytes.push(((hb << 4) | lb) as u8);
        }
    }
    bytes
}

fn main() {
    println!("Loading vocab from atlas_vocab.txt...");
    let vocab_content = fs::read_to_string("data/tok8000/atlas_vocab.txt")
        .expect("Failed to read vocab file");
    
    let mut vocab: HashMap<usize, Vec<u8>> = HashMap::new();
    let mut max_id = 0;
    
    for line in vocab_content.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            if let Ok(id) = parts[0].parse::<usize>() {
                let hex = parts[1];
                let bytes = hex_decode(hex);
                vocab.insert(id, bytes);
                if id > max_id { max_id = id; }
            }
        }
    }
    println!("Loaded {} vocab entries, max_id: {}", vocab.len(), max_id);
    
    println!("Loading merges from atlas_vocab.plumbing.txt...");
    let plumbing_content = fs::read_to_string("data/tok8000/atlas_vocab.plumbing.txt")
        .expect("Failed to read plumbing file");
    
    let mut merges: HashMap<(usize, usize), usize> = HashMap::new();
    let mut merge_count = 0;
    
    for line in plumbing_content.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 3 {
            if let (Ok(a), Ok(b), Ok(new_id)) = (parts[0].parse::<usize>(), parts[1].parse::<usize>(), parts[2].parse::<usize>()) {
                merges.insert((a, b), new_id);
                merge_count += 1;
            }
        }
    }
    println!("Loaded {} merges", merge_count);
    
    // Build tokenizer
    let mut tokenizer = BpeTokenizer::new();
    tokenizer.vocab = vocab;
    tokenizer.merges = merges;
    
    // Verify
    println!("Tokenizer vocab size: {}", tokenizer.vocab.len());
    println!("Tokenizer merges: {}", tokenizer.merges.len());
    
    let fp = atlas_engine::learning::lifecycle::tokenizer_fingerprint(&tokenizer);
    println!("Tokenizer fingerprint: {}", fp);
    
    // Save
    fs::create_dir_all("checkpoints").ok();
    tokenizer.save("checkpoints/atlas_8k_tokenizer.bin")
        .expect("Failed to save tokenizer");
    
    println!("\nTokenizer saved to checkpoints/atlas_8k_tokenizer.bin");
}