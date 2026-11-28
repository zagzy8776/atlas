// Generate fingerprint file for cpu_baseline.bin
use atlas_engine::neural_network::TransformerWeights;
use atlas_engine::learning::lifecycle::ArchitectureFingerprint;
use std::fs;

fn main() {
    let weights = TransformerWeights::load_from_file("checkpoints/cpu_baseline.bin")
        .expect("Failed to load cpu_baseline.bin");
    
    let fp = ArchitectureFingerprint::of(&weights);
    println!("Fingerprint: {}", fp.describe());
    
    let json = serde_json::to_string_pretty(&fp).expect("serialize failed");
    fs::write("checkpoints/cpu_baseline.fp.json", json).expect("write failed");
    
    println!("Fingerprint saved to checkpoints/cpu_baseline.fp.json");
}