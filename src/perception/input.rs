use super::Modality;

/// Raw media already obtained by an explicit caller or platform adapter.
/// The perception module never opens a path or fetches a URL from this value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MediaPayload {
    pub mime_type: String,
    pub bytes: Vec<u8>,
}

impl MediaPayload {
    pub fn new(mime_type: impl Into<String>, bytes: Vec<u8>) -> Self {
        Self {
            mime_type: mime_type.into(),
            bytes,
        }
    }

    pub fn byte_len(&self) -> usize {
        self.bytes.len()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInput {
    pub media: MediaPayload,
    pub captured_at_ms: Option<u64>,
    pub alt_text: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioInput {
    pub media: MediaPayload,
    pub sample_rate_hz: u32,
    pub channels: u8,
    pub duration_ms: u64,
    pub captured_at_ms: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoFrame {
    pub timestamp_ms: u64,
    pub image: MediaPayload,
}

/// Timestamped frames and an optional synchronized audio track.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoInput {
    pub frames: Vec<VideoFrame>,
    pub audio: Option<AudioInput>,
    pub duration_ms: u64,
}

/// A caller-provided screen capture. Capturing the screen is outside this crate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScreenInput {
    pub image: MediaPayload,
    pub captured_at_ms: u64,
    pub application: Option<String>,
    pub window_title: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DocumentInput {
    pub media: MediaPayload,
    pub filename: Option<String>,
    pub page_count: Option<u32>,
}

/// Supported inputs for the common perception pipeline.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Input {
    Text(String),
    Image(ImageInput),
    Audio(AudioInput),
    Video(VideoInput),
    Screen(ScreenInput),
    Document(DocumentInput),
}

impl Input {
    pub fn modality(&self) -> Modality {
        match self {
            Self::Text(_) => Modality::Text,
            Self::Image(_) => Modality::Image,
            Self::Audio(_) => Modality::Audio,
            Self::Video(_) => Modality::Video,
            Self::Screen(_) => Modality::Screen,
            Self::Document(_) => Modality::Document,
        }
    }
}
