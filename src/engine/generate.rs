use super::*;

impl GigaChat4 {
    pub fn generate(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
    ) -> Result<GenerationResult> {
        self.generate_with_prefill_chunk_size(
            prompt_ids,
            max_tokens,
            eos_token_id,
            DEFAULT_PREFILL_CHUNK_SIZE,
        )
    }

    pub fn generate_with_prefill_chunk_size(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
    ) -> Result<GenerationResult> {
        self.generate_with_callback(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            |_| Ok(()),
        )
    }

    pub fn generate_with_callback(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerationResult> {
        self.generate_internal(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            SpeculationMode::Off,
            on_token,
        )
    }

    pub fn generate_auto(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        speculation: SpeculationMode,
    ) -> Result<GenerationResult> {
        self.generate_internal(prompt_ids, max_tokens, eos_token_id, 0, speculation, |_| {
            Ok(())
        })
    }

    pub fn generate_with_speculation(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
    ) -> Result<GenerationResult> {
        self.generate_internal(
            prompt_ids,
            max_tokens,
            eos_token_id,
            prefill_chunk_size,
            speculation,
            |_| Ok(()),
        )
    }

    fn generate_internal(
        &self,
        prompt_ids: &[u32],
        max_tokens: usize,
        eos_token_id: u32,
        prefill_chunk_size: usize,
        speculation: SpeculationMode,
        mut on_token: impl FnMut(u32) -> Result<()>,
    ) -> Result<GenerationResult> {
        validate_speculation_weights(speculation, self.nextn.is_some(), self.dflash.is_some())?;
        let warm_prefill = self.prefill_warm.get();
        let mut state = self.initial_state()?;
        let mut draft_state = match speculation {
            SpeculationMode::Off => None,
            SpeculationMode::NextN => Some(DraftState::NextN(NextNState::new()?)),
            SpeculationMode::DFlash => Some(DraftState::DFlash(DFlashState::default())),
        };
        let prefill_start = Instant::now();
        let prefill_chunk_size = if prefill_chunk_size == 0 {
            automatic_prefill_chunk_size(prompt_ids.len(), self.prefill_warm.get())
        } else {
            prefill_chunk_size
        };
        let (logits, final_hidden) =
            if speculation == SpeculationMode::Off && self.use_prefix_cache.get() {
                self.prefill_cached(prompt_ids, &mut state, prefill_chunk_size)?
            } else {
                self.prefill_internal(
                    prompt_ids,
                    &mut state,
                    prefill_chunk_size,
                    draft_state.as_mut(),
                )?
            };
        let clear_cache = std::env::var("GIGA_CLEAR_AFTER_PREFILL").as_deref() == Ok("on");
        if clear_cache {
            mlx_rs::memory::clear_cache()?;
        }
        let mut candidate = greedy_candidate(&logits, false)?;
        let pipeline = speculation == SpeculationMode::Off
            && pipelined_prefill_decode_enabled(warm_prefill)
            && prompt_ids.len() <= prefill_chunk_size
            && max_tokens > 1;
        let mut pipelined_following = None;
        if pipeline {
            transforms::async_eval([&candidate.valid, &candidate.token])?;
            let logits = self.forward_token_for_greedy(&candidate.token, &mut state)?;
            let following = greedy_candidate(&logits, true)?;
            transforms::async_eval([&following.valid, &following.token])?;
            pipelined_following = Some(following);
        } else {
            candidate.evaluate()?;
        }
        let mut prefill_elapsed = None;

        let decode_start = Instant::now();
        let (output_ids, stopped_on_eos, telemetry) = match speculation {
            SpeculationMode::Off => {
                let mut output_ids = Vec::with_capacity(max_tokens);
                let mut stopped_on_eos = false;
                let profile_generation =
                    std::env::var("GIGA_PROFILE_GENERATION").as_deref() == Ok("1");
                while output_ids.len() < max_tokens {
                    let forward_start = Instant::now();
                    let following = if output_ids.len() + 1 >= max_tokens {
                        None
                    } else if let Some(following) = pipelined_following.take() {
                        Some(following)
                    } else {
                        let logits = self.forward_token_for_greedy(&candidate.token, &mut state)?;
                        let following = greedy_candidate(&logits, true)?;
                        transforms::async_eval([&following.valid, &following.token])?;
                        Some(following)
                    };
                    let forward_elapsed = forward_start.elapsed();
                    let read_start = Instant::now();
                    let next = candidate.read()?;
                    if profile_generation {
                        eprintln!(
                            "generation profile token={} forward_ms={:.3} read_ms={:.3}",
                            output_ids.len(),
                            forward_elapsed.as_secs_f64() * 1000.0,
                            read_start.elapsed().as_secs_f64() * 1000.0,
                        );
                    }
                    if prefill_elapsed.is_none() {
                        prefill_elapsed = Some(prefill_start.elapsed());
                    }
                    if next == eos_token_id {
                        stopped_on_eos = true;
                        break;
                    }
                    output_ids.push(next);
                    on_token(next)?;
                    let Some(following) = following else {
                        break;
                    };
                    candidate = following;
                }
                (output_ids, stopped_on_eos, None)
            }
            SpeculationMode::NextN => {
                let initial_token = candidate.read()?;
                let Some(DraftState::NextN(draft_state)) = draft_state.as_mut() else {
                    unreachable!()
                };
                let outcome = generate_speculative(
                    initial_token,
                    final_hidden,
                    &mut state,
                    draft_state,
                    max_tokens,
                    eos_token_id,
                    nextn_pair_verify_enabled(),
                    |token, hidden, draft_state| {
                        let logits = self
                            .nextn
                            .as_ref()
                            .expect("checked NextN weights")
                            .forward(token, hidden, draft_state)?;
                        let proposal = greedy_candidate(&logits, true)?.read()?;
                        draft_state.evaluate()?;
                        Ok(vec![proposal])
                    },
                    |token, state| {
                        let hidden = self.forward_hidden_token(token, state)?;
                        let logits = self.uncapped_output_logits(&hidden)?;
                        let prediction = greedy_candidate(&logits, true)?.read()?;
                        Ok((prediction, hidden))
                    },
                    |anchor, proposal, state| {
                        self.forward_nextn_pair_for_greedy(anchor, proposal, state)
                    },
                    |_, _| Ok(()),
                    |token, previous_hidden, draft_state| {
                        self.nextn
                            .as_ref()
                            .expect("checked NextN weights")
                            .forward(token, previous_hidden, draft_state)?;
                        draft_state.evaluate()
                    },
                    &mut on_token,
                )?;
                (
                    outcome.output_ids,
                    outcome.stopped_on_eos,
                    Some(outcome.telemetry),
                )
            }
            SpeculationMode::DFlash => {
                let initial_token = candidate.read()?;
                let Some(DraftState::DFlash(draft_state)) = draft_state.as_mut() else {
                    unreachable!()
                };
                let (output_ids, stopped_on_eos, telemetry) = self.decode_dflash(
                    initial_token,
                    &mut state,
                    draft_state,
                    max_tokens,
                    eos_token_id,
                    &mut on_token,
                )?;
                (output_ids, stopped_on_eos, Some(telemetry))
            }
        };
        let prefill_elapsed = prefill_elapsed.unwrap_or_else(|| prefill_start.elapsed());
        let decode_elapsed = decode_start.elapsed();
        let output_len = output_ids.len();
        Ok(GenerationResult {
            output_ids,
            output_text: None,
            stopped_on_eos,
            prefill_seconds: seconds(prefill_elapsed),
            decode_seconds: seconds(decode_elapsed),
            prefill_tokens_per_second: prompt_ids.len() as f64 / seconds(prefill_elapsed),
            decode_tokens_per_second: output_len.saturating_sub(1) as f64 / seconds(decode_elapsed),
            speculation: telemetry,
        })
    }

    fn decode_dflash(
        &self,
        initial_token: u32,
        state: &mut GenerationState,
        draft_state: &mut DFlashState,
        max_tokens: usize,
        eos_token_id: u32,
        on_token: &mut impl FnMut(u32) -> Result<()>,
    ) -> Result<(Vec<u32>, bool, SpeculationTelemetry)> {
        let adaptive = dflash_adaptive_enabled();
        let outcome = generate_speculative_dflash(
            initial_token,
            DFlashHidden {
                features: Vec::new(),
            },
            state,
            draft_state,
            max_tokens,
            eos_token_id,
            dflash_chunked_verify_enabled(),
            |draft_state| {
                if adaptive {
                    draft_state.schedule()
                } else {
                    DFlashSchedule::Draft
                }
            },
            |token, _, draft_state| {
                let proposals = self.dflash.as_ref().expect("loaded DFlash draft").propose(
                    token,
                    &self.embeddings,
                    &self.lm_head,
                    draft_state,
                )?;
                if adaptive {
                    draft_state.record_adaptive(proposals.len());
                }
                Ok(proposals)
            },
            |token, state| {
                let (hidden, features) = self.forward_hidden_token_array_internal(
                    &Array::from_slice(&[token], &[1]),
                    state,
                    true,
                )?;
                let logits = self.uncapped_output_logits(&hidden)?;
                let prediction = greedy_candidate(&logits, true)?.read()?;
                Ok((prediction, DFlashHidden { features }))
            },
            |tokens, state| self.forward_dflash_block_for_greedy(tokens, state),
            |hidden, draft_state| {
                draft_state.observe(hidden.features.clone());
                Ok(())
            },
            |_, previous_hidden, draft_state| {
                draft_state.observe(previous_hidden.features.clone());
                Ok(())
            },
            &mut *on_token,
        )?;
        let mut output_ids = outcome.output_ids;
        let mut stopped_on_eos = outcome.stopped_on_eos;
        if let Some(anchor) = outcome.fallback_token {
            stopped_on_eos = self.continue_ordinary_after_dflash(
                anchor,
                state,
                &mut output_ids,
                max_tokens,
                eos_token_id,
                &mut *on_token,
            )?;
        }
        Ok((output_ids, stopped_on_eos, outcome.telemetry))
    }

    #[cfg(test)]
    pub(crate) fn prefill_dflash_for_generation(
        &self,
        prompt_ids: &[u32],
        prefill_chunk_size: usize,
    ) -> Result<(GenerationState, DFlashState, Array)> {
        validate_speculation_weights(
            SpeculationMode::DFlash,
            self.nextn.is_some(),
            self.dflash.is_some(),
        )?;
        let mut state = self.initial_state()?;
        let mut draft_state = DraftState::DFlash(DFlashState::default());
        let (logits, _) = self.prefill_internal(
            prompt_ids,
            &mut state,
            prefill_chunk_size,
            Some(&mut draft_state),
        )?;
        let DraftState::DFlash(draft_state) = draft_state else {
            unreachable!()
        };
        Ok((state, draft_state, logits))
    }

    #[cfg(test)]
    pub(crate) fn generate_dflash_from_prefill(
        &self,
        mut state: GenerationState,
        mut draft_state: DFlashState,
        logits: &Array,
        max_tokens: usize,
        eos_token_id: u32,
    ) -> Result<GenerationResult> {
        validate_speculation_weights(
            SpeculationMode::DFlash,
            self.nextn.is_some(),
            self.dflash.is_some(),
        )?;
        let candidate = greedy_candidate(logits, false)?;
        let decode_start = Instant::now();
        let (output_ids, stopped_on_eos, telemetry) = self.decode_dflash(
            candidate.read()?,
            &mut state,
            &mut draft_state,
            max_tokens,
            eos_token_id,
            &mut |_| Ok(()),
        )?;
        let decode_elapsed = decode_start.elapsed();
        let output_len = output_ids.len();
        Ok(GenerationResult {
            output_ids,
            output_text: None,
            stopped_on_eos,
            prefill_seconds: 0.0,
            decode_seconds: seconds(decode_elapsed),
            prefill_tokens_per_second: 0.0,
            decode_tokens_per_second: output_len.saturating_sub(1) as f64 / seconds(decode_elapsed),
            speculation: Some(telemetry),
        })
    }
}

pub(super) fn validate_speculation_weights(
    speculation: SpeculationMode,
    nextn_loaded: bool,
    dflash_loaded: bool,
) -> Result<()> {
    match speculation {
        SpeculationMode::NextN if !nextn_loaded => {
            bail!("NextN weights are not loaded; initialize with --speculation nextn")
        }
        SpeculationMode::DFlash if !dflash_loaded => {
            bail!("DFlash weights are not loaded; initialize with --speculation dflash")
        }
        _ => Ok(()),
    }
}
