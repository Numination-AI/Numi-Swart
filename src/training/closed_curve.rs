//! Closed, abstract track environment for reasoning and replay-based learning.
//!
//! This symbolic scenario is not a real vehicle simulator. It emits trajectories
//! and failure explanations that can later be used by a model-training pipeline.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Curve { Straight, Open, Tight, Chicane }

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Pace { Cautious, Balanced, Bold }

impl Pace {
    fn slower(self) -> Self {
        match self {
            Self::Bold => Self::Balanced,
            Self::Balanced | Self::Cautious => Self::Cautious,
        }
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum CarColor { Red, Green }

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Segment {
    pub id: String,
    pub curve: Curve,
    safe_pace: Pace,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Track { pub segments: Vec<Segment> }

impl Track {
    /// A deterministic toy circuit with several abstract curve classes.
    pub fn closed_curve() -> Self {
        let segments = [
            ("start", Curve::Straight, Pace::Bold),
            ("wide-curve", Curve::Open, Pace::Balanced),
            ("hairpin", Curve::Tight, Pace::Cautious),
            ("chicane", Curve::Chicane, Pace::Cautious),
            ("finish", Curve::Straight, Pace::Bold),
        ];
        Self {
            segments: segments.into_iter().map(|(id, curve, safe_pace)| Segment {
                id: id.to_owned(), curve, safe_pace
            }).collect(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct ReplayFrame {
    pub segment_id: String,
    pub curve: Curve,
    pub chosen_pace: Pace,
    pub safe_pace: Pace,
    pub passed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct Replay {
    pub car: String,
    pub color: CarColor,
    pub frames: Vec<ReplayFrame>,
    pub failed_at: Option<String>,
    pub diagnosis: Option<String>,
    pub completed: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct AttemptSummary {
    pub attempt: usize,
    pub replay: Replay,
    pub lesson: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
pub struct TrainingReport {
    pub red_replays: Vec<Replay>,
    pub green_attempts: Vec<AttemptSummary>,
    pub reached_finish: bool,
    pub learned_limits: BTreeMap<Curve, Pace>,
}

#[derive(Default)]
struct ReplayLearner {
    failed_at_or_above: BTreeMap<Curve, Pace>,
}

impl ReplayLearner {
    fn observe(&mut self, replay: &Replay) {
        for frame in &replay.frames {
            if !frame.passed {
                self.failed_at_or_above.entry(frame.curve)
                    .and_modify(|known| *known = (*known).min(frame.chosen_pace))
                    .or_insert(frame.chosen_pace);
            }
        }
    }

    fn choose(&self, curve: Curve) -> Pace {
        self.failed_at_or_above.get(&curve).copied()
            .map(Pace::slower).unwrap_or(Pace::Bold)
    }
}

fn run_attempt(
    track: &Track,
    car: &str,
    color: CarColor,
    choices: impl Fn(Curve) -> Pace,
) -> Replay {
    let mut frames = Vec::new();
    for segment in &track.segments {
        let chosen = choices(segment.curve);
        let passed = chosen <= segment.safe_pace;
        frames.push(ReplayFrame {
            segment_id: segment.id.clone(),
            curve: segment.curve,
            chosen_pace: chosen,
            safe_pace: segment.safe_pace,
            passed,
        });
        if !passed {
            return Replay {
                car: car.to_owned(),
                color,
                frames,
                failed_at: Some(segment.id.clone()),
                diagnosis: Some(format!(
                    "La decisión {:?} superó el límite abstracto {:?} del segmento {}.",
                    chosen, segment.safe_pace, segment.id
                )),
                completed: false,
            };
        }
    }
    Replay {
        car: car.to_owned(), color, frames, failed_at: None,
        diagnosis: None, completed: true,
    }
}

/// Runs red-car failure replays, then trains the green agent by observing its
/// own failures and selecting a more conservative action on the next attempt.
pub fn train_closed_curve(max_green_attempts: usize) -> TrainingReport {
    let track = Track::closed_curve();
    let red_replays = vec![
        run_attempt(&track, "red-01", CarColor::Red, |_| Pace::Bold),
        run_attempt(&track, "red-02", CarColor::Red, |curve| {
            if curve == Curve::Tight { Pace::Balanced } else { Pace::Cautious }
        }),
    ];

    let mut learner = ReplayLearner::default();
    for replay in &red_replays { learner.observe(replay); }

    let mut green_attempts = Vec::new();
    let mut solved = false;
    for attempt in 1..=max_green_attempts {
        let replay = run_attempt(&track, "green-01", CarColor::Green, |curve| learner.choose(curve));
        let lesson = replay.failed_at.as_ref().map(|segment| format!(
            "Replay de {}: identificar el límite de la curva y reducir un nivel la decisión en el siguiente intento.",
            segment
        ));
        learner.observe(&replay);
        solved = replay.completed;
        green_attempts.push(AttemptSummary { attempt, replay, lesson });
        if solved { break; }
    }

    TrainingReport {
        red_replays, green_attempts, reached_finish: solved,
        learned_limits: learner.failed_at_or_above,
    }
}

#[cfg(test)]
mod tests {
    use super::{train_closed_curve, CarColor, Curve, Pace};

    #[test]
    fn red_cars_provide_failure_replays() {
        let report = train_closed_curve(5);
        assert!(report.red_replays.iter().all(|r| r.color == CarColor::Red));
        assert!(report.red_replays.iter().any(|r| r.failed_at.is_some()));
    }

    #[test]
    fn green_agent_learns_from_failures_and_reaches_finish() {
        let report = train_closed_curve(5);
        assert!(report.reached_finish);
        assert!(report.green_attempts.len() > 1);
        assert!(report.green_attempts.iter().any(|a| !a.replay.completed));
        assert!(report.green_attempts.last().unwrap().replay.completed);
    }

    #[test]
    fn replay_learning_records_tight_curve_limit() {
        let report = train_closed_curve(5);
        assert_eq!(report.learned_limits.get(&Curve::Tight), Some(&Pace::Balanced));
    }
}
