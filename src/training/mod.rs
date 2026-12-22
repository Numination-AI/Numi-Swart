pub mod closed_curve;

pub use closed_curve::{
    AttemptSummary, CarColor, Curve, Pace, Replay, ReplayFrame, ReplayLesson,
    Segment, Track, TrainingConfig, TrainingDataset, TrainingExample,
    TrainingMetrics, TrainingObservation, TrainingReport, TrainingTarget,
    train_closed_curve, train_closed_curve_with_config,
};
