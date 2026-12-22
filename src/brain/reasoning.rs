//! Bounded, inspectable decision reasoning.
//!
//! This module evaluates explicit candidate actions. It is not a language model
//! and does not generate hidden chain-of-thought. A learned model can later
//! supply candidates and evidence; this layer ranks and verifies them.

use serde::{Deserialize, Serialize};

use super::{decision::Decision, planner::Plan, self_reflect::Review};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningMode {
    Direct,
    #[default]
    Structured,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct Candidate {
    pub id: String,
    pub action: String,
    /// Estimated usefulness in the inclusive range 0..=1.
    pub expected_value: f32,
    /// Estimated resource cost in the inclusive range 0..=1.
    pub cost: f32,
    /// Estimated risk in the inclusive range 0..=1.
    pub risk: f32,
    /// Strength of available evidence in the inclusive range 0..=1.
    pub evidence_strength: f32,
    #[serde(default)]
    pub steps: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ReasoningConstraints {
    pub max_cost: f32,
    pub max_risk: f32,
    pub min_evidence: f32,
    pub max_plan_steps: usize,
}

impl Default for ReasoningConstraints {
    fn default() -> Self {
        Self {
            max_cost: 1.0,
            max_risk: 1.0,
            min_evidence: 0.0,
            max_plan_steps: 12,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ReasoningRequest {
    pub objective: String,
    #[serde(default)]
    pub context: Vec<String>,
    pub candidates: Vec<Candidate>,
    #[serde(default)]
    pub constraints: ReasoningConstraints,
    #[serde(default)]
    pub mode: ReasoningMode,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct CandidateEvaluation {
    pub candidate_id: String,
    pub score: f32,
    pub eligible: bool,
    pub reasons: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ReasoningEvent {
    ContextReceived { item_count: usize },
    CandidateEvaluated { candidate_id: String, score: f32, eligible: bool },
    CandidateSelected { candidate_id: String },
    ReflectionCompleted { passed: bool, issue_count: usize },
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
pub struct ReasoningResult {
    pub decision: Option<Decision>,
    pub plan: Plan,
    pub evaluations: Vec<CandidateEvaluation>,
    pub review: Review,
    pub events: Vec<ReasoningEvent>,
    pub explanation: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ReasoningEngine;

impl ReasoningEngine {
    pub fn reason(&self, request: ReasoningRequest) -> ReasoningResult {
        let mut events = vec![ReasoningEvent::ContextReceived {
            item_count: request.context.len(),
        }];
        let constraints_valid = valid_unit(request.constraints.max_cost)
            && valid_unit(request.constraints.max_risk)
            && valid_unit(request.constraints.min_evidence);

        let mut evaluations = request.candidates.iter().map(|candidate| {
            let mut reasons = Vec::new();
            let values_valid = valid_candidate(candidate);
            if !values_valid {
                reasons.push("Candidate metrics must be finite and between 0 and 1.".to_owned());
            }
            if candidate.cost > request.constraints.max_cost {
                reasons.push("Cost exceeds the configured limit.".to_owned());
            }
            if candidate.risk > request.constraints.max_risk {
                reasons.push("Risk exceeds the configured limit.".to_owned());
            }
            if candidate.evidence_strength < request.constraints.min_evidence {
                reasons.push("Evidence is below the required minimum.".to_owned());
            }
            if candidate.id.trim().is_empty() || candidate.action.trim().is_empty() {
                reasons.push("Candidate identifier and action must not be empty.".to_owned());
            }
            let eligible = constraints_valid && values_valid && reasons.is_empty();
            let score = if values_valid {
                candidate.expected_value * candidate.evidence_strength
                    - candidate.cost * 0.25
                    - candidate.risk * 0.5
            } else {
                0.0
            };
            CandidateEvaluation {
                candidate_id: candidate.id.clone(),
                score,
                eligible,
                reasons,
            }
        }).collect::<Vec<_>>();

        for evaluation in &evaluations {
            events.push(ReasoningEvent::CandidateEvaluated {
                candidate_id: evaluation.candidate_id.clone(),
                score: evaluation.score,
                eligible: evaluation.eligible,
            });
        }

        let mut ranked = evaluations.iter()
            .enumerate()
            .filter(|(_, evaluation)| evaluation.eligible)
            .collect::<Vec<_>>();
        ranked.sort_by(|(left_index, left), (right_index, right)| {
            right.score.total_cmp(&left.score)
                .then_with(|| left_index.cmp(right_index))
        });

        let selected = ranked.first().and_then(|(index, _)| {
            request.candidates.get(*index).map(|candidate| (*index, candidate))
        });

        let (decision, plan, review, explanation) = if let Some((index, candidate)) = selected {
            let score = evaluations[index].score;
            let second_score = ranked.get(1).map(|(_, item)| item.score).unwrap_or(0.0);
            let margin = (score - second_score).max(0.0);
            let confidence = (0.5 * candidate.evidence_strength + 0.5 * margin.clamp(0.0, 1.0))
                .clamp(0.0, 1.0);
            let decision = Decision::new(
                candidate.id.clone(),
                candidate.action.clone(),
                score,
                confidence,
            ).ok();
            let review = Review::check_decision(
                &candidate.id,
                score.is_finite(),
                candidate.cost <= request.constraints.max_cost
                    && candidate.risk <= request.constraints.max_risk
                    && candidate.evidence_strength >= request.constraints.min_evidence
                    && constraints_valid,
            );
            let plan = match request.mode {
                ReasoningMode::Direct => Plan {
                    objective: request.objective.clone(),
                    steps: Vec::new(),
                },
                ReasoningMode::Structured => Plan::from_steps(
                    request.objective.clone(),
                    candidate.steps.clone(),
                    request.constraints.max_plan_steps,
                ),
            };
            if let Some(decision) = &decision {
                events.push(ReasoningEvent::CandidateSelected {
                    candidate_id: decision.candidate_id.clone(),
                });
            }
            let explanation = format!(
                "Selected '{}' using value, evidence, cost and risk scores. Confidence is an estimate, not a guarantee.",
                candidate.id
            );
            (decision, plan, review, explanation)
        } else {
            let issue = if constraints_valid {
                "No candidate satisfies the hard constraints."
            } else {
                "Reasoning constraints are invalid; limits must be finite and between 0 and 1."
            };
            (
                None,
                Plan { objective: request.objective.clone(), steps: Vec::new() },
                Review::failed(vec![issue.to_owned()]),
                issue.to_owned(),
            )
        };

        events.push(ReasoningEvent::ReflectionCompleted {
            passed: review.passed,
            issue_count: review.issues.len(),
        });

        // Keep the evaluation list stable and useful for diagnostics.
        evaluations.shrink_to_fit();
        ReasoningResult { decision, plan, evaluations, review, events, explanation }
    }
}

fn valid_unit(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn valid_candidate(candidate: &Candidate) -> bool {
    valid_unit(candidate.expected_value)
        && valid_unit(candidate.cost)
        && valid_unit(candidate.risk)
        && valid_unit(candidate.evidence_strength)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn candidate(id: &str, value: f32, cost: f32, risk: f32, evidence: f32) -> Candidate {
        Candidate {
            id: id.to_owned(),
            action: format!("Execute {id}"),
            expected_value: value,
            cost,
            risk,
            evidence_strength: evidence,
            steps: vec!["Inspect inputs".into(), "Execute action".into(), "Verify result".into()],
        }
    }

    #[test]
    fn selects_best_eligible_candidate_and_builds_plan() {
        let result = ReasoningEngine.reason(ReasoningRequest {
            objective: "Complete the task".into(),
            context: vec!["The deadline is near".into()],
            candidates: vec![
                candidate("risky", 1.0, 0.8, 0.9, 0.8),
                candidate("balanced", 0.9, 0.2, 0.1, 0.95),
            ],
            constraints: ReasoningConstraints {
                max_cost: 0.5, max_risk: 0.3, min_evidence: 0.7, max_plan_steps: 2,
            },
            mode: ReasoningMode::Structured,
        });
        assert_eq!(result.decision.as_ref().unwrap().candidate_id, "balanced");
        assert_eq!(result.plan.steps.len(), 2);
        assert!(result.review.passed);
    }

    #[test]
    fn rejects_candidates_that_break_hard_constraints() {
        let result = ReasoningEngine.reason(ReasoningRequest {
            objective: "Avoid excess risk".into(),
            context: vec![],
            candidates: vec![candidate("unsafe", 1.0, 0.1, 0.9, 1.0)],
            constraints: ReasoningConstraints {
                max_cost: 1.0, max_risk: 0.2, min_evidence: 0.0, max_plan_steps: 4,
            },
            mode: ReasoningMode::Structured,
        });
        assert!(result.decision.is_none());
        assert!(!result.review.passed);
    }

    #[test]
    fn rejects_non_finite_candidate_metrics() {
        let result = ReasoningEngine.reason(ReasoningRequest {
            objective: "Validate data".into(),
            context: vec![],
            candidates: vec![candidate("bad", f32::NAN, 0.1, 0.1, 0.9)],
            constraints: ReasoningConstraints::default(),
            mode: ReasoningMode::Direct,
        });
        assert!(result.decision.is_none());
    }

    #[test]
    fn confidence_is_bounded() {
        let result = ReasoningEngine.reason(ReasoningRequest {
            objective: "Choose".into(),
            context: vec![],
            candidates: vec![candidate("only", 1.0, 0.0, 0.0, 1.0)],
            constraints: ReasoningConstraints::default(),
            mode: ReasoningMode::Structured,
        });
        let confidence = result.decision.unwrap().confidence;
        assert!((0.0..=1.0).contains(&confidence));
    }
}
