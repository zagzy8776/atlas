// src/perception/mod.rs
// Perception layer: converts raw sensor bytes into STRUCTURED observations.
//
// Flow (Increment 5):
//   raw bytes → VisionModel / AudioModel / SensorModel → Observation → WorldModel
//
// The cognitive layer consumes `Observation`, never raw sensor bytes. That is
// the whole point of the seam: perception can be swapped without the world
// model or the reasoning loop knowing anything changed.

pub mod model;
pub mod web;

#[allow(unused_imports)]
pub use model::{
    AudioModel, BBox, Detection, NullAudioModel, NullSensorModel, NullVisionModel, Reading,
    SensorModel, Transcript, VisionModel,
};

use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub fn now_unix() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Where an observation came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    Vision,
    Audio,
    Text,
    Sensor,
    Tool,
}

impl Modality {
    pub fn as_str(self) -> &'static str {
        match self {
            Modality::Vision => "vision",
            Modality::Audio => "audio",
            Modality::Text => "text",
            Modality::Sensor => "sensor",
            Modality::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "vision" => Some(Modality::Vision),
            "audio" => Some(Modality::Audio),
            "text" => Some(Modality::Text),
            "sensor" => Some(Modality::Sensor),
            "tool" => Some(Modality::Tool),
            _ => None,
        }
    }
}

/// The structured payload of an observation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ObsValue {
    Objects { detections: Vec<Detection> },
    Speech { transcript: String, is_final: bool },
    Reading { sensor: String, value: f64, unit: String },
    Note { text: String },
}

/// A structured observation — the ONLY thing perception hands to cognition.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub modality: Modality,
    /// Which model/sensor produced it (e.g. "null-vision", "mic", "user").
    pub source: String,
    pub value: ObsValue,
    pub timestamp: u64,
    /// Confidence in the observation itself (e.g. a detector score).
    pub confidence: f32,
}

impl Observation {
    pub fn new(
        modality: Modality,
        source: impl Into<String>,
        value: ObsValue,
        confidence: f32,
        timestamp: u64,
    ) -> Self {
        Self { modality, source: source.into(), value, timestamp, confidence }
    }

    /// Convenience constructor for a plain text note.
    pub fn note(source: impl Into<String>, text: impl Into<String>, confidence: f32) -> Self {
        Self::new(
            Modality::Text,
            source,
            ObsValue::Note { text: text.into() },
            0.8f32.max(confidence),
            now_unix(),
        )
    }

    /// One-line rendering used for working + episodic memory.
    pub fn summary(&self) -> String {
        match &self.value {
            ObsValue::Objects { detections } => {
                let items: Vec<String> = detections
                    .iter()
                    .take(6)
                    .map(|d| format!("{}({:.2})", d.label, d.confidence))
                    .collect();
                format!("{}: {} object(s): {}", self.source, detections.len(), items.join(", "))
            }
            ObsValue::Speech { transcript, is_final } => format!(
                "{}: \"{}\"{}",
                self.source,
                transcript,
                if *is_final { " (final)" } else { " (partial)" }
            ),
            ObsValue::Reading { sensor, value, unit } => {
                format!("{}: {sensor}={value}{unit}", self.source)
            }
            ObsValue::Note { text } => format!("{}: {}", self.source, text),
        }
    }
}

/// The set of attached perception models. Defaults to honest NULL stubs.
#[derive(Clone)]
pub struct PerceptionStack {
    pub vision: Arc<dyn VisionModel>,
    pub audio: Arc<dyn AudioModel>,
    pub sensors: Arc<dyn SensorModel>,
}

impl Default for PerceptionStack {
    fn default() -> Self {
        Self::stubs()
    }
}

impl PerceptionStack {
    /// No models attached — every model reports "nothing".
    pub fn stubs() -> Self {
        Self {
            vision: Arc::new(NullVisionModel),
            audio: Arc::new(NullAudioModel),
            sensors: Arc::new(NullSensorModel),
        }
    }

    pub fn describe(&self) -> serde_json::Value {
        serde_json::json!({
            "vision": self.vision.name(),
            "audio": self.audio.name(),
            "sensors": self.sensors.name(),
            "mode": if self.vision.name().starts_with("null") { "stub" } else { "active" },
        })
    }

    /// Run the vision model over a frame and wrap the result as an Observation.
    pub fn vision_observation(&self, frame: &[u8], ts: u64) -> Observation {
        let detections = self.vision.describe(frame);
        let confidence = detections.iter().map(|d| d.confidence).fold(0.0f32, f32::max);
        Observation::new(
            Modality::Vision,
            self.vision.name(),
            ObsValue::Objects { detections },
            confidence,
            ts,
        )
    }

    pub fn audio_observation(&self, pcm: &[f32], ts: u64) -> Observation {
        let t = self.audio.transcribe(pcm);
        Observation::new(
            Modality::Audio,
            self.audio.name(),
            ObsValue::Speech { transcript: t.text, is_final: t.is_final },
            t.confidence,
            ts,
        )
    }

    /// One observation carrying the first sensor reading.
    pub fn sensor_observation(&self, ts: u64) -> Observation {
        let readings = self.sensors.read();
        let first = readings.first().cloned().unwrap_or(Reading {
            sensor: "none".into(),
            value: 0.0,
            unit: String::new(),
            confidence: 0.0,
        });
        Observation::new(
            Modality::Sensor,
            self.sensors.name(),
            ObsValue::Reading { sensor: first.sensor, value: first.value, unit: first.unit },
            first.confidence,
            ts,
        )
    }

    /// Every sensor reading at once, for callers that want the full set.
    pub fn all_sensor_readings(&self) -> Vec<Reading> {
        self.sensors.read()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_models_report_nothing_rather_than_inventing() {
        let lv = NullVisionModel;
        assert!(lv.describe(&[1, 2, 3]).is_empty());
        let la = NullAudioModel;
        assert!(la.transcribe(&[0.1, 0.2]).text.is_empty());
        let ls = NullSensorModel;
        assert!(ls.read().is_empty());
    }

    #[test]
    fn observation_summaries_render_structured_content() {
        let obs = Observation::new(
            Modality::Vision,
            "cam",
            ObsValue::Objects {
                detections: vec![Detection {
                    label: "person".into(),
                    confidence: 0.91,
                    bbox: None,
                }],
            },
            0.91,
            7,
        );
        let s = obs.summary();
        assert!(s.contains("person(0.91)"), "summary was {s}");

        let speech = Observation::new(
            Modality::Audio,
            "mic",
            ObsValue::Speech { transcript: "hello".into(), is_final: true },
            0.5,
            8,
        );
        assert!(speech.summary().contains("hello"));
        assert!(speech.summary().contains("final"));
    }

    #[test]
    fn modality_round_trips() {
        for m in [Modality::Vision, Modality::Audio, Modality::Text, Modality::Sensor, Modality::Tool] {
            assert_eq!(Modality::parse(m.as_str()), Some(m));
        }
        assert_eq!(Modality::parse("nope"), None);
    }

    #[test]
    fn observation_serialises_with_a_tagged_payload() {
        let obs = Observation::note("user", "hello", 0.9);
        let j = serde_json::to_string(&obs).unwrap();
        assert!(j.contains("\"kind\":\"note\""));
        let back: Observation = serde_json::from_str(&j).unwrap();
        assert_eq!(back.source, "user");
    }

    #[test]
    fn stack_reports_stub_mode_when_unwired() {
        let st = PerceptionStack::stubs();
        let d = st.describe();
        assert_eq!(d["mode"], "stub");
        // A frame through a stub yields an observation with zero detections.
        let obs = st.vision_observation(&[9, 9], 1);
        match obs.value {
            ObsValue::Objects { detections } => assert!(detections.is_empty()),
            other => panic!("unexpected {other:?}"),
        }
    }
}
