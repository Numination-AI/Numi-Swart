pub mod closed_curve;
pub mod store_ethics;
#[cfg(feature = "candle-engine")]
pub mod neural;

pub use closed_curve::{
    AttemptSummary, CarColor, Curve, Pace, Replay, ReplayFrame, ReplayLesson,
    Segment, Track, TrainingConfig, TrainingDataset, TrainingExample,
    TrainingMetrics, TrainingObservation, TrainingReport, TrainingTarget,
    train_closed_curve, train_closed_curve_with_config,
};
pub use store_ethics::{
    StoreCaseResult, StoreExamAnswer, StoreExamCase, StoreExamOption,
    StoreExamReport, store_ethics_exam,
};
#[cfg(feature = "candle-engine")]
pub use neural::{NeuralTrainingConfig, NeuralTrainingSummary, TrainingStage, train_from_jsonl, train_from_jsonl_paths};
