// src/perception/model.rs
// Perception interfaces — the SEAM, not the intelligence.
//
// These traits do NOT pretend to be smart. They convert raw sensor bytes into
// STRUCTURED observations so the cognitive layer never has to interpret
// arbitrary sensor data itself. A stub returns "nothing detected" honestly; a
// real model (vision/ASR/sensor driver) can be dropped in later without
// touching the world model or the cognitive runtime.

/// Normalised bounding box (0..1 space) — model-agnostic.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct BBox {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

/// One detected object.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Detection {
    pub label: String,
    pub confidence: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bbox: Option<BBox>,
}

/// A speech transcript fragment.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Transcript {
    pub text: String,
    pub is_final: bool,
    pub confidence: f32,
}

/// A single numeric sensor reading.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Reading {
    pub sensor: String,
    pub value: f64,
    pub unit: String,
    pub confidence: f32,
}

/// Vision: describe a frame. Stub returns no detections.
pub trait VisionModel: Send + Sync {
    fn name(&self) -> &'static str;
    /// `frame` is opaque (encoded image bytes) — the implementation decides.
    fn describe(&self, frame: &[u8]) -> Vec<Detection>;
}

/// Audio: transcribe PCM. Stub returns an empty transcript.
pub trait AudioModel: Send + Sync {
    fn name(&self) -> &'static str;
    fn transcribe(&self, pcm: &[f32]) -> Transcript;
}

/// Sensors: read the current device state. Stub returns no readings.
pub trait SensorModel: Send + Sync {
    fn name(&self) -> &'static str;
    fn read(&self) -> Vec<Reading>;
}

// ── Honest stubs (registered by default until real models are attached) ──────

/// Reports NOTHING rather than inventing detections.
pub struct NullVisionModel;
impl VisionModel for NullVisionModel {
    fn name(&self) -> &'static str {
        "null-vision"
    }
    fn describe(&self, _frame: &[u8]) -> Vec<Detection> {
        Vec::new()
    }
}

pub struct NullAudioModel;
impl AudioModel for NullAudioModel {
    fn name(&self) -> &'static str {
        "null-audio"
    }
    fn transcribe(&self, _pcm: &[f32]) -> Transcript {
        Transcript { text: String::new(), is_final: false, confidence: 0.0 }
    }
}

pub struct NullSensorModel;
impl SensorModel for NullSensorModel {
    fn name(&self) -> &'static str {
        "null-sensors"
    }
    fn read(&self) -> Vec<Reading> {
        Vec::new()
    }
}
