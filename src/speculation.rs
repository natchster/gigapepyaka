use std::time::Instant;

use anyhow::Result;
use serde::Serialize;

use crate::dflash::DFlashSchedule;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum SpeculationMode {
    #[default]
    Off,
    NextN,
    DFlash,
}

#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct SpeculationTelemetry {
    pub blocks: usize,
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    pub acceptance_rate: f64,
    pub verified_positions: usize,
    pub correction_tokens: usize,
    pub bonus_tokens: usize,
    pub draft_seconds: f64,
    pub verification_seconds: f64,
    pub replay_seconds: f64,
}

impl SpeculationTelemetry {
    fn finish(&mut self) {
        self.acceptance_rate = if self.proposed_tokens == 0 {
            0.0
        } else {
            self.accepted_tokens as f64 / self.proposed_tokens as f64
        };
    }
}

#[derive(Debug)]
pub struct SpeculativeOutcome<H> {
    pub output_ids: Vec<u32>,
    pub stopped_on_eos: bool,
    pub final_hidden: H,
    pub fallback_token: Option<u32>,
    pub telemetry: SpeculationTelemetry,
}

#[derive(Debug)]
struct Verification<H> {
    accepted: usize,
    next_token: u32,
    anchor_hidden: H,
    final_hidden: H,
    replay: Vec<(u32, H)>,
    verified_positions: usize,
}

#[derive(Debug)]
pub struct PairedTarget<S, H> {
    pub anchor_prediction: u32,
    pub anchor_hidden: H,
    pub proposal_prediction: u32,
    pub proposal_hidden: H,
    pub anchor_state: S,
    pub proposal_state: S,
}

#[derive(Debug, Clone, Copy)]
enum PendingToken {
    Correction,
    Bonus,
}

#[allow(clippy::too_many_arguments)]
pub fn generate_speculative<S, D, H>(
    initial_token: u32,
    initial_hidden: H,
    target_state: &mut S,
    draft_state: &mut D,
    max_tokens: usize,
    eos_token_id: u32,
    paired: bool,
    mut propose: impl FnMut(u32, &H, &mut D) -> Result<Vec<u32>>,
    mut target: impl FnMut(u32, &mut S) -> Result<(u32, H)>,
    mut target_pair: impl FnMut(u32, u32, &mut S) -> Result<PairedTarget<S, H>>,
    mut commit_anchor: impl FnMut(&H, &mut D) -> Result<()>,
    mut replay: impl FnMut(u32, &H, &mut D) -> Result<()>,
    mut on_token: impl FnMut(u32) -> Result<()>,
) -> Result<SpeculativeOutcome<H>>
where
    S: Clone,
    H: Clone,
{
    let mut output_ids = Vec::with_capacity(max_tokens);
    let mut stopped_on_eos = false;
    let mut telemetry = SpeculationTelemetry::default();
    let mut token = initial_token;
    let mut hidden = initial_hidden;
    let mut pending = None;

    while output_ids.len() < max_tokens {
        if token == eos_token_id {
            stopped_on_eos = true;
            break;
        }
        output_ids.push(token);
        on_token(token)?;
        match pending.take() {
            Some(PendingToken::Correction) => telemetry.correction_tokens += 1,
            Some(PendingToken::Bonus) => telemetry.bonus_tokens += 1,
            None => {}
        }
        if output_ids.len() == max_tokens {
            break;
        }

        let draft_start = Instant::now();
        let mut proposals = propose(token, &hidden, draft_state)?;
        telemetry.draft_seconds += draft_start.elapsed().as_secs_f64();
        proposals.truncate(max_tokens - output_ids.len());
        if let Some(eos) = proposals.iter().position(|&id| id == eos_token_id) {
            proposals.truncate(eos + 1);
        }

        let verification_start = Instant::now();
        let verification = if paired && proposals.len() == 1 && proposals[0] != eos_token_id {
            verify_block_pair(token, proposals[0], target_state, &mut target_pair)?
        } else {
            verify_block(token, &proposals, eos_token_id, target_state, &mut target)?
        };
        telemetry.verification_seconds += verification_start.elapsed().as_secs_f64();
        telemetry.blocks += 1;
        telemetry.proposed_tokens += proposals.len();
        telemetry.accepted_tokens += verification.accepted;
        telemetry.verified_positions += verification.verified_positions;

        for &(accepted, _) in &verification.replay {
            output_ids.push(accepted);
            on_token(accepted)?;
        }

        let replay_start = Instant::now();
        commit_anchor(&verification.anchor_hidden, draft_state)?;
        for (accepted, previous_hidden) in &verification.replay {
            replay(*accepted, previous_hidden, draft_state)?;
        }
        telemetry.replay_seconds += replay_start.elapsed().as_secs_f64();

        pending = Some(
            if !proposals.is_empty() && verification.accepted == proposals.len() {
                PendingToken::Bonus
            } else {
                PendingToken::Correction
            },
        );
        token = verification.next_token;
        hidden = verification.final_hidden;
    }

    telemetry.finish();
    Ok(SpeculativeOutcome {
        output_ids,
        stopped_on_eos,
        final_hidden: hidden,
        fallback_token: None,
        telemetry,
    })
}

#[allow(clippy::too_many_arguments)]
pub fn generate_speculative_dflash<S, D, H>(
    initial_token: u32,
    initial_hidden: H,
    target_state: &mut S,
    draft_state: &mut D,
    max_tokens: usize,
    eos_token_id: u32,
    chunked: bool,
    mut schedule: impl FnMut(&mut D) -> DFlashSchedule,
    mut propose: impl FnMut(u32, &H, &mut D) -> Result<Vec<u32>>,
    mut target: impl FnMut(u32, &mut S) -> Result<(u32, H)>,
    mut target_block: impl FnMut(&[u32], &mut S) -> Result<Vec<(u32, H)>>,
    mut commit_anchor: impl FnMut(&H, &mut D) -> Result<()>,
    mut replay: impl FnMut(u32, &H, &mut D) -> Result<()>,
    mut on_token: impl FnMut(u32) -> Result<()>,
) -> Result<SpeculativeOutcome<H>>
where
    S: Clone,
    H: Clone,
{
    let mut output_ids = Vec::with_capacity(max_tokens);
    let mut stopped_on_eos = false;
    let mut telemetry = SpeculationTelemetry::default();
    let mut token = initial_token;
    let mut hidden = initial_hidden;
    let mut pending = None;

    while output_ids.len() < max_tokens {
        if token == eos_token_id {
            stopped_on_eos = true;
            break;
        }
        output_ids.push(token);
        on_token(token)?;
        match pending.take() {
            Some(PendingToken::Correction) => telemetry.correction_tokens += 1,
            Some(PendingToken::Bonus) => telemetry.bonus_tokens += 1,
            None => {}
        }
        if output_ids.len() == max_tokens {
            break;
        }

        let action = schedule(draft_state);
        if action == DFlashSchedule::Fallback {
            telemetry.finish();
            return Ok(SpeculativeOutcome {
                output_ids,
                stopped_on_eos: false,
                final_hidden: hidden,
                fallback_token: Some(token),
                telemetry,
            });
        }
        let draft_start = Instant::now();
        let mut proposals = if action == DFlashSchedule::Draft {
            propose(token, &hidden, draft_state)?
        } else {
            Vec::new()
        };
        telemetry.draft_seconds += draft_start.elapsed().as_secs_f64();
        proposals.truncate(max_tokens - output_ids.len());
        if let Some(eos) = proposals.iter().position(|&id| id == eos_token_id) {
            proposals.truncate(eos + 1);
        }

        let verification_start = Instant::now();
        let verification = if chunked {
            verify_block_chunked(
                token,
                &proposals,
                eos_token_id,
                target_state,
                &mut target_block,
                &mut target,
            )?
        } else {
            verify_block(token, &proposals, eos_token_id, target_state, &mut target)?
        };
        telemetry.verification_seconds += verification_start.elapsed().as_secs_f64();
        telemetry.blocks += 1;
        telemetry.proposed_tokens += proposals.len();
        telemetry.accepted_tokens += verification.accepted;
        telemetry.verified_positions += verification.verified_positions;

        for &(accepted, _) in &verification.replay {
            output_ids.push(accepted);
            on_token(accepted)?;
        }

        let replay_start = Instant::now();
        commit_anchor(&verification.anchor_hidden, draft_state)?;
        for (accepted, previous_hidden) in &verification.replay {
            replay(*accepted, previous_hidden, draft_state)?;
        }
        telemetry.replay_seconds += replay_start.elapsed().as_secs_f64();

        pending = Some(
            if !proposals.is_empty() && verification.accepted == proposals.len() {
                PendingToken::Bonus
            } else {
                PendingToken::Correction
            },
        );
        token = verification.next_token;
        hidden = verification.final_hidden;
    }

    telemetry.finish();
    Ok(SpeculativeOutcome {
        output_ids,
        stopped_on_eos,
        final_hidden: hidden,
        fallback_token: None,
        telemetry,
    })
}

fn verify_block_chunked<S, H>(
    anchor: u32,
    proposals: &[u32],
    eos_token_id: u32,
    state: &mut S,
    target_block: &mut impl FnMut(&[u32], &mut S) -> Result<Vec<(u32, H)>>,
    target: &mut impl FnMut(u32, &mut S) -> Result<(u32, H)>,
) -> Result<Verification<H>>
where
    S: Clone,
    H: Clone,
{
    if proposals.is_empty() {
        return verify_block(anchor, proposals, eos_token_id, state, target);
    }
    let mut inputs = Vec::with_capacity(proposals.len() + 1);
    inputs.push(anchor);
    inputs.extend_from_slice(proposals);
    let original = state.clone();
    let mut branch = state.clone();
    let outputs = target_block(&inputs, &mut branch)?;
    if outputs.len() != inputs.len() {
        anyhow::bail!("chunked target returned the wrong output count");
    }
    let mut accepted = 0;
    for (index, &proposal) in proposals.iter().enumerate() {
        if outputs[index].0 != proposal || proposal == eos_token_id {
            break;
        }
        accepted += 1;
    }

    if accepted > 0 && accepted < proposals.len() {
        let mut rebuilt = original;
        let mut sequential = Vec::with_capacity(accepted + 1);
        for &token in inputs.iter().take(accepted + 1) {
            sequential.push(target(token, &mut rebuilt)?);
        }
        *state = rebuilt;
        let next_token = sequential[accepted].0;
        let replay = (1..=accepted)
            .map(|index| (proposals[index - 1], sequential[index - 1].1.clone()))
            .collect();
        return Ok(Verification {
            accepted,
            next_token,
            anchor_hidden: sequential[0].1.clone(),
            final_hidden: sequential[accepted].1.clone(),
            replay,
            verified_positions: outputs.len(),
        });
    }

    if accepted == proposals.len() {
        *state = branch;
    }
    let replay = (1..=accepted)
        .map(|index| (proposals[index - 1], outputs[index - 1].1.clone()))
        .collect();
    Ok(Verification {
        accepted,
        next_token: outputs[accepted].0,
        anchor_hidden: outputs[0].1.clone(),
        final_hidden: outputs[accepted].1.clone(),
        replay,
        verified_positions: outputs.len(),
    })
}

fn verify_block_pair<S, H>(
    anchor: u32,
    proposal: u32,
    state: &mut S,
    target_pair: &mut impl FnMut(u32, u32, &mut S) -> Result<PairedTarget<S, H>>,
) -> Result<Verification<H>>
where
    S: Clone,
    H: Clone,
{
    let mut branch = state.clone();
    let paired = target_pair(anchor, proposal, &mut branch)?;
    let accepted = usize::from(paired.anchor_prediction == proposal);
    let (next_token, final_hidden, final_state) = if accepted == 1 {
        (
            paired.proposal_prediction,
            paired.proposal_hidden,
            paired.proposal_state,
        )
    } else {
        (
            paired.anchor_prediction,
            paired.anchor_hidden.clone(),
            paired.anchor_state,
        )
    };
    *state = final_state;
    let replay = if accepted == 1 {
        vec![(proposal, paired.anchor_hidden.clone())]
    } else {
        Vec::new()
    };
    Ok(Verification {
        accepted,
        next_token,
        anchor_hidden: paired.anchor_hidden,
        final_hidden,
        replay,
        verified_positions: 2,
    })
}

fn verify_block<S, H>(
    anchor: u32,
    proposals: &[u32],
    eos_token_id: u32,
    state: &mut S,
    target: &mut impl FnMut(u32, &mut S) -> Result<(u32, H)>,
) -> Result<Verification<H>>
where
    S: Clone,
    H: Clone,
{
    let mut branch = state.clone();
    let (mut prediction, hidden) = target(anchor, &mut branch)?;
    let mut checkpoints = vec![(branch.clone(), hidden)];
    let mut accepted = 0;
    let mut replay = Vec::new();

    for &proposal in proposals {
        if prediction != proposal || proposal == eos_token_id {
            break;
        }
        let previous_hidden = checkpoints[accepted].1.clone();
        let (next_prediction, hidden) = target(proposal, &mut branch)?;
        checkpoints.push((branch.clone(), hidden));
        replay.push((proposal, previous_hidden));
        accepted += 1;
        prediction = next_prediction;
    }

    let (_, final_hidden) = &checkpoints[accepted];
    *state = checkpoints[accepted].0.clone();
    Ok(Verification {
        accepted,
        next_token: prediction,
        anchor_hidden: checkpoints[0].1.clone(),
        final_hidden: final_hidden.clone(),
        replay,
        verified_positions: checkpoints.len(),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    #[derive(Debug, Clone, Default, PartialEq, Eq)]
    struct ToyState {
        position: usize,
        tokens: Vec<u32>,
    }

    fn scripted_target(
        predictions: BTreeMap<u32, u32>,
    ) -> impl FnMut(u32, &mut ToyState) -> Result<(u32, u32)> {
        move |token, state| {
            state.tokens.push(token);
            state.position += 1;
            Ok((predictions[&token], token + 100))
        }
    }

    fn scripted_target_block(
        predictions: BTreeMap<u32, u32>,
    ) -> impl FnMut(&[u32], &mut ToyState) -> Result<Vec<(u32, u32)>> {
        move |tokens, state| {
            tokens
                .iter()
                .map(|&token| {
                    state.tokens.push(token);
                    state.position += 1;
                    Ok((predictions[&token], token + 100))
                })
                .collect()
        }
    }

    fn scripted_target_pair(
        predictions: BTreeMap<u32, u32>,
    ) -> impl FnMut(u32, u32, &mut ToyState) -> Result<PairedTarget<ToyState, u32>> {
        move |anchor, proposal, proposal_state| {
            let mut anchor_state = proposal_state.clone();
            anchor_state.tokens.push(anchor);
            anchor_state.position += 1;
            proposal_state.tokens.push(anchor);
            proposal_state.position += 1;
            proposal_state.tokens.push(proposal);
            proposal_state.position += 1;
            Ok(PairedTarget {
                anchor_prediction: predictions[&anchor],
                anchor_hidden: anchor + 100,
                proposal_prediction: predictions[&proposal],
                proposal_hidden: proposal + 100,
                anchor_state,
                proposal_state: proposal_state.clone(),
            })
        }
    }

    fn run(
        initial: u32,
        proposals: Vec<Vec<u32>>,
        predictions: BTreeMap<u32, u32>,
        max_tokens: usize,
        eos: u32,
    ) -> (SpeculativeOutcome<u32>, ToyState, ToyState, Vec<Vec<u32>>) {
        let mut target_state = ToyState::default();
        let mut draft_state = ToyState::default();
        let mut proposal_index = 0;
        let mut replayed = Vec::new();
        let outcome = generate_speculative(
            initial,
            0,
            &mut target_state,
            &mut draft_state,
            max_tokens,
            eos,
            false,
            |token, _, state| {
                state.tokens.push(token);
                state.position += 1;
                let result = proposals[proposal_index].clone();
                proposal_index += 1;
                Ok(result)
            },
            scripted_target(predictions),
            |_, _, _| unreachable!("paired verification is disabled"),
            |_, _| Ok(()),
            |token, previous_hidden, state| {
                state.tokens.push(token);
                state.position += 1;
                replayed.push(vec![token, *previous_hidden]);
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        (outcome, target_state, draft_state, replayed)
    }

    fn predictions(values: &[(u32, u32)]) -> BTreeMap<u32, u32> {
        values.iter().copied().collect()
    }

    #[test]
    fn chunked_immediate_rejection_keeps_original_state() {
        let predictions = predictions(&[(10, 99), (11, 12), (12, 13)]);
        let mut state = ToyState::default();
        let mut target_block = scripted_target_block(predictions.clone());
        let mut target = scripted_target(predictions);
        let result =
            verify_block_chunked(10, &[11, 12], 2, &mut state, &mut target_block, &mut target)
                .unwrap();
        assert_eq!(result.accepted, 0);
        assert_eq!(result.next_token, 99);
        assert_eq!(result.final_hidden, 110);
        assert!(state.tokens.is_empty());
        assert!(result.replay.is_empty());
        assert_eq!(result.verified_positions, 3);
    }

    #[test]
    fn chunked_full_acceptance_commits_whole_block() {
        let predictions = predictions(&[(10, 11), (11, 12), (12, 13)]);
        let mut state = ToyState::default();
        let mut target_block = scripted_target_block(predictions.clone());
        let mut target = scripted_target(predictions);
        let result =
            verify_block_chunked(10, &[11, 12], 2, &mut state, &mut target_block, &mut target)
                .unwrap();
        assert_eq!(result.accepted, 2);
        assert_eq!(result.next_token, 13);
        assert_eq!(state.tokens, [10, 11, 12]);
        assert_eq!(state.position, 3);
        assert_eq!(result.replay, [(11, 110), (12, 111)]);
        assert_eq!(result.final_hidden, 112);
    }

    #[test]
    fn chunked_partial_acceptance_replays_only_accepted_prefix() {
        let predictions = predictions(&[(10, 11), (11, 99), (12, 13)]);
        let mut state = ToyState::default();
        let mut target_block = scripted_target_block(predictions.clone());
        let mut target = scripted_target(predictions);
        let result =
            verify_block_chunked(10, &[11, 12], 2, &mut state, &mut target_block, &mut target)
                .unwrap();
        assert_eq!(result.accepted, 1);
        assert_eq!(result.next_token, 99);
        assert_eq!(state.tokens, [10, 11]);
        assert_eq!(state.position, 2);
        assert_eq!(result.replay, [(11, 110)]);
        assert_eq!(result.final_hidden, 111);
        assert_eq!(result.verified_positions, 3);
    }

    #[test]
    fn paired_rejection_commits_only_anchor_state() {
        let predictions = predictions(&[(10, 99), (11, 12)]);
        let mut state = ToyState::default();
        let result =
            verify_block_pair(10, 11, &mut state, &mut scripted_target_pair(predictions)).unwrap();
        assert_eq!(result.accepted, 0);
        assert_eq!(result.next_token, 99);
        assert_eq!(result.anchor_hidden, 110);
        assert_eq!(result.final_hidden, 110);
        assert!(result.replay.is_empty());
        assert_eq!(result.verified_positions, 2);
        assert_eq!(state.tokens, [10]);
        assert_eq!(state.position, 1);
    }

    #[test]
    fn paired_acceptance_commits_proposal_without_rebuild() {
        let predictions = predictions(&[(10, 11), (11, 12)]);
        let mut state = ToyState::default();
        let result =
            verify_block_pair(10, 11, &mut state, &mut scripted_target_pair(predictions)).unwrap();
        assert_eq!(result.accepted, 1);
        assert_eq!(result.next_token, 12);
        assert_eq!(result.anchor_hidden, 110);
        assert_eq!(result.final_hidden, 111);
        assert_eq!(result.replay, [(11, 110)]);
        assert_eq!(state.tokens, [10, 11]);
        assert_eq!(state.position, 2);
    }

    #[test]
    fn paired_failure_leaves_original_state_untouched() {
        let mut state = ToyState {
            position: 7,
            tokens: vec![7],
        };
        let error = verify_block_pair(10, 11, &mut state, &mut |_,
                                                                _,
                                                                _|
         -> Result<
            PairedTarget<ToyState, u32>,
        > {
            Err(anyhow::anyhow!("injected paired failure"))
        })
        .unwrap_err();
        assert!(error.to_string().contains("injected paired failure"));
        assert_eq!(state.tokens, [7]);
        assert_eq!(state.position, 7);
    }

    #[test]
    fn empty_proposals_execute_one_ordinary_correction_step() {
        let (outcome, target, _, replayed) =
            run(10, vec![vec![]], predictions(&[(10, 11), (11, 12)]), 2, 2);

        assert_eq!(outcome.output_ids, [10, 11]);
        assert_eq!(target.tokens, [10]);
        assert_eq!(target.position, 1);
        assert!(replayed.is_empty());
        assert_eq!(outcome.telemetry.proposed_tokens, 0);
        assert_eq!(outcome.telemetry.accepted_tokens, 0);
        assert_eq!(outcome.telemetry.correction_tokens, 1);
        assert_eq!(outcome.telemetry.bonus_tokens, 0);
        assert_eq!(outcome.telemetry.verified_positions, 1);
    }

    #[test]
    fn all_accept_commits_bonus_and_replays_accepted_tokens() {
        let (outcome, target, draft, replayed) = run(
            10,
            vec![vec![11, 12]],
            predictions(&[(10, 11), (11, 12), (12, 13)]),
            4,
            2,
        );

        assert_eq!(outcome.output_ids, [10, 11, 12, 13]);
        assert_eq!(target.tokens, [10, 11, 12]);
        assert_eq!(target.position, 3);
        assert_eq!(draft.tokens, [10, 11, 12]);
        assert_eq!(replayed, [vec![11, 110], vec![12, 111]]);
        assert_eq!(outcome.telemetry.accepted_tokens, 2);
        assert_eq!(outcome.telemetry.bonus_tokens, 1);
        assert_eq!(outcome.telemetry.correction_tokens, 0);
        assert_eq!(outcome.telemetry.verified_positions, 3);
        assert_eq!(outcome.final_hidden, 112);
    }

    #[test]
    fn first_rejection_commits_only_anchor_and_emits_correction() {
        let (outcome, target, draft, replayed) =
            run(10, vec![vec![99]], predictions(&[(10, 11)]), 2, 2);

        assert_eq!(outcome.output_ids, [10, 11]);
        assert_eq!(target.tokens, [10]);
        assert_eq!(draft.tokens, [10]);
        assert!(replayed.is_empty());
        assert_eq!(outcome.telemetry.accepted_tokens, 0);
        assert_eq!(outcome.telemetry.correction_tokens, 1);
        assert_eq!(outcome.telemetry.verified_positions, 1);
    }

    #[test]
    fn middle_rejection_stops_early_and_rolls_back_rejected_suffix() {
        let (outcome, target, _, replayed) = run(
            10,
            vec![vec![11, 99, 13]],
            predictions(&[(10, 11), (11, 12), (12, 14)]),
            3,
            2,
        );

        assert_eq!(outcome.output_ids, [10, 11, 12]);
        assert_eq!(target.tokens, [10, 11], "rejected token was evaluated");
        assert_eq!(target.position, 2);
        assert_eq!(replayed, [vec![11, 110]]);
        assert_eq!(outcome.telemetry.accepted_tokens, 1);
        assert_eq!(outcome.telemetry.correction_tokens, 1);
        assert_eq!(outcome.telemetry.verified_positions, 2);
    }

    #[test]
    fn eos_proposal_is_not_emitted_accepted_or_replayed() {
        let (outcome, target, _, replayed) = run(10, vec![vec![2]], predictions(&[(10, 2)]), 8, 2);

        assert!(outcome.stopped_on_eos);
        assert_eq!(outcome.output_ids, [10]);
        assert_eq!(target.tokens, [10]);
        assert!(replayed.is_empty());
        assert_eq!(outcome.telemetry.accepted_tokens, 0);
        assert_eq!(outcome.telemetry.verified_positions, 1);
    }

    #[test]
    fn eos_bonus_stops_after_all_accepted_proposals() {
        let (outcome, target, _, replayed) =
            run(10, vec![vec![11]], predictions(&[(10, 11), (11, 2)]), 8, 2);

        assert!(outcome.stopped_on_eos);
        assert_eq!(outcome.output_ids, [10, 11]);
        assert_eq!(target.tokens, [10, 11]);
        assert_eq!(replayed, [vec![11, 110]]);
        assert_eq!(outcome.telemetry.bonus_tokens, 0);
    }

    #[test]
    fn token_limit_skips_unneeded_draft_and_does_not_emit_bonus() {
        let mut target_state = ToyState::default();
        let mut draft_state = ToyState::default();
        let mut proposals = 0;
        let outcome = generate_speculative(
            10,
            0,
            &mut target_state,
            &mut draft_state,
            1,
            2,
            false,
            |_, _, _| {
                proposals += 1;
                Ok(vec![11])
            },
            scripted_target(predictions(&[(10, 11)])),
            |_, _, _| unreachable!("paired verification is disabled"),
            |_, _| Ok(()),
            |_, _, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();
        assert_eq!(outcome.output_ids, [10]);
        assert_eq!(proposals, 0);
        assert!(target_state.tokens.is_empty());

        let (outcome, target, _, replayed) =
            run(10, vec![vec![11]], predictions(&[(10, 11), (11, 12)]), 2, 2);
        assert_eq!(outcome.output_ids, [10, 11]);
        assert_eq!(target.tokens, [10, 11]);
        assert_eq!(replayed, [vec![11, 110]]);
        assert_eq!(outcome.telemetry.bonus_tokens, 0);
    }

    #[test]
    fn every_successful_block_observes_its_anchor_even_without_acceptance() {
        let mut target_state = ToyState::default();
        let mut draft_state = ToyState::default();
        let mut anchors = Vec::new();
        let outcome = generate_speculative(
            10,
            0,
            &mut target_state,
            &mut draft_state,
            3,
            2,
            false,
            |_, _, _| Ok(vec![99]),
            |token, state| {
                state.tokens.push(token);
                state.position += 1;
                Ok((token + 1, token + 100))
            },
            |_, _, _| unreachable!("paired verification is disabled"),
            |hidden, _| {
                anchors.push(*hidden);
                Ok(())
            },
            |_, _, _| Ok(()),
            |_| Ok(()),
        )
        .unwrap();

        assert_eq!(outcome.output_ids, [10, 11, 12]);
        assert_eq!(anchors, [110, 111]);
        assert_eq!(outcome.telemetry.accepted_tokens, 0);
        assert_eq!(outcome.telemetry.correction_tokens, 2);
    }

    #[test]
    fn target_failure_rolls_back_entire_uncommitted_branch() {
        let mut target_state = ToyState {
            position: 7,
            tokens: vec![7],
        };
        let original = target_state.clone();
        let error = verify_block(
            10,
            &[11],
            2,
            &mut target_state,
            &mut |token, state: &mut ToyState| {
                state.tokens.push(token);
                state.position += 1;
                if token == 11 {
                    anyhow::bail!("injected target failure");
                }
                Ok((11, token))
            },
        )
        .unwrap_err();
        assert!(error.to_string().contains("injected"));
        assert_eq!(target_state, original);
    }
}
