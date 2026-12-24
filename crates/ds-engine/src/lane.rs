//! Explicit lane-selection machine for the continuous-batching scheduler loop.
//!
//! Before this module the scheduler's per-iteration choice between the chunked
//! prefill lane, the decode lane, and the batched mixed step was implicit: a bare
//! `let mut prefill_turn = true` boolean flipped in two separate places ~110 lines
//! apart, read inside a compound condition
//! (`if has_prefill && (!has_decode || prefill_turn)`), while `has_prefill` /
//! `has_decode` were re-derived by four independent scans of `active` and by two
//! `prefill_idx < promt_tokens.len()` filters.
//!
//! The machine below states the same policy in one place: one `State` (which lane
//! ran last), one `Event` (what work exists this iteration), one pure `step`. The
//! chosen lane is part of the returned state, so the transition function keeps the
//! `fn step(State, Event) -> State` shape — no effects are needed because the lane
//! bodies still run their own GPU work in the loop.
//!
//! Behavior is preserved exactly, including the fall-through to the batched mixed
//! step when neither lane has work and the tie rule "decode wins on the iteration
//! after a prefill chunk". See the tests at the bottom.

/// The lane one scheduler iteration runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum Lane {
    /// One chunked prefill for the sequence furthest into its prompt.
    Prefill,
    /// One decode step (DSpark-5 fast path for a single stream, else batched decode).
    Decode,
    /// Neither lane has work: fall through to the batched mixed `forward_real_step`.
    Batched,
}

/// Which lane gets the tie when both lanes have work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum Turn {
    /// The next iteration prefers the chunked prefill lane.
    PrefillNext,
    /// The next iteration prefers the decode lane (a prefill chunk just ran).
    DecodeNext,
}

/// Everything the machine remembers between iterations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    /// Which lane gets the tie on the next iteration.
    pub turn: Turn,
    /// The lane the machine chose for this iteration.
    pub chosen: Lane,
}

impl Default for State {
    fn default() -> Self {
        Self::new()
    }
}

impl State {
    /// Initial state of one engine loop: prefill first, nothing chosen yet.
    #[inline]
    pub fn new() -> Self {
        Self {
            turn: Turn::PrefillNext,
            chosen: Lane::Batched,
        }
    }
}

/// What work exists this iteration. Passed in, never read inside `step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    /// Whether at least one sequence still has prompt tokens to prefill.
    pub has_prefill: bool,
    /// Whether at least one sequence is ready to decode.
    pub has_decode: bool,
}

/// The one atomic scheduling transition: pure, deterministic, no I/O, no clock.
///
/// Ordering: a prefill chunk yields the next iteration to decode (`Turn::DecodeNext`)
/// so a long prompt cannot starve active decodes; a decode step yields back to
/// prefill. An iteration with no work leaves `turn` untouched, so a late arrival
/// keeps the fairness position it had.
pub fn step(state: State, event: Event) -> State {
    if event.has_prefill && (!event.has_decode || state.turn == Turn::PrefillNext) {
        State {
            turn: Turn::DecodeNext,
            chosen: Lane::Prefill,
        }
    } else if event.has_decode {
        State {
            turn: Turn::PrefillNext,
            chosen: Lane::Decode,
        }
    } else {
        State {
            turn: state.turn,
            chosen: Lane::Batched,
        }
    }
}

/// Phase of one sequence, derived from the same two fields the loop already had.
///
/// This replaces four scattered `prefill_idx < promt_tokens.len()` comparisons so
/// "is this request still prefilling?" has one answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::exhaustive_enums,
    reason = "`specs/SchedulerLane.tla` proves this machine over exactly these arms, so an unhandled future arm has to be a compile error rather than a silent default"
)]
pub enum SeqPhase {
    /// Prompt tokens are still being written into the KV window.
    Prefilling,
    /// Prompt is fully in KV; the sequence is generating.
    Decoding,
}

/// Reports whether a sequence is still writing its prompt into the KV window.
#[inline]
pub fn seq_phase(prefill_idx: usize, promt_tokens: usize) -> SeqPhase {
    if prefill_idx < promt_tokens {
        SeqPhase::Prefilling
    } else {
        SeqPhase::Decoding
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both lanes have work.
    fn both_lanes() -> Event {
        Event {
            has_prefill: true,
            has_decode: true,
        }
    }

    /// Only the prefill lane has work.
    fn prefill_only() -> Event {
        Event {
            has_prefill: true,
            has_decode: false,
        }
    }

    /// Only the decode lane has work.
    fn decode_only() -> Event {
        Event {
            has_prefill: false,
            has_decode: true,
        }
    }

    /// Neither lane has work.
    fn no_work() -> Event {
        Event {
            has_prefill: false,
            has_decode: false,
        }
    }

    #[test]
    fn new_state_prefills_first() {
        let state = State::new();
        assert_eq!(state.turn, Turn::PrefillNext);
        assert_eq!(state.chosen, Lane::Batched);
    }

    #[test]
    fn prefill_only_work_keeps_prefilling() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, prefill_only());
            assert_eq!(state.chosen, Lane::Prefill);
        }
        assert_eq!(state.turn, Turn::DecodeNext, "turn is set even with no decoder present");
    }

    #[test]
    fn decode_only_work_keeps_decoding() {
        let mut state = State::new();
        for _ in 0..3 {
            state = step(state, decode_only());
            assert_eq!(state.chosen, Lane::Decode);
        }
        assert_eq!(state.turn, Turn::PrefillNext);
    }

    #[test]
    fn both_lanes_alternate_one_prefill_then_one_decode() {
        let mut state = State::new();
        let mut lanes = Vec::new();
        for _ in 0..6 {
            state = step(state, both_lanes());
            lanes.push(state.chosen);
        }
        assert_eq!(
            lanes,
            vec![
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode,
                Lane::Prefill,
                Lane::Decode
            ]
        );
    }

    #[test]
    fn no_work_falls_through_to_the_batched_step_and_keeps_turn() {
        let after_prefill = step(State::new(), prefill_only());
        let idled = step(after_prefill, no_work());
        assert_eq!(idled.chosen, Lane::Batched);
        assert_eq!(idled.turn, Turn::DecodeNext, "an idle iteration must not steal fairness");

        // A decoder arriving after the idle iteration is served immediately.
        let next = step(idled, both_lanes());
        assert_eq!(next.chosen, Lane::Decode);
    }

    #[test]
    fn seq_phase_maches_the_loops_previous_predicate() {
        assert_eq!(seq_phase(0, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(4, 5), SeqPhase::Prefilling);
        assert_eq!(seq_phase(5, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(6, 5), SeqPhase::Decoding);
        assert_eq!(seq_phase(0, 0), SeqPhase::Decoding, "an empty prompt decodes immediately");
    }

    #[test]
    fn everystate_conform_scheduler_lane_trace() {
        use std::io::Write as _;

        let turn_str = |t: Turn| match t {
            Turn::PrefillNext => "prefill",
            Turn::DecodeNext => "decode",
        };
        let lane_str = |l: Lane| match l {
            Lane::Prefill => "prefill",
            Lane::Decode => "decode",
            Lane::Batched => "batched",
        };

        // Drive real `lane::step` across a 2-slot interleaved prefill + decode + abort sequence
        // and verify every state transition conforms to `specs/SchedulerLane.tla`.
        let mut s = State::new();
        let mut lines = vec![format!(
            r#"{{"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0,"dsparkViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        )];
        // Admit slot 1 (leaves laneTurn/lastLane unchanged)
        lines.push(format!(
            r#"{{"action":"Admit","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}"}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // PrefillFinish slot 1 (synced=true)
        s = step(s, prefill_only());
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillFinish","params":[1,true],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // DecodeDsparkB1 slot 1 (only active slot, dsparkSynced=true)
        s = step(s, decode_only());
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeDsparkB1","params":[1],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0,"dsparkViolation":false}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Admit slot 2 while slot 1 is decoding
        lines.push(format!(
            r#"{{"action":"Admit","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}"}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Interleaved: PrefillChunk slot 2 -> yields turn to Decode
        s = step(s, both_lanes());
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillChunk","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":1}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Next tick MUST serve DecodeBatched -> resets prefillStreak to 0
        s = step(s, both_lanes());
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeBatched","state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // An image-encoder slice for slot 2 is the same `PrefillChunk` transition: the slot stays
        // in prefill and the very next tick is decode again.
        s = step(s, both_lanes());
        assert_eq!(s.chosen, Lane::Prefill);
        lines.push(format!(
            r#"{{"action":"PrefillChunk","params":[2],"state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":1}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        s = step(s, both_lanes());
        assert_eq!(s.chosen, Lane::Decode);
        lines.push(format!(
            r#"{{"action":"DecodeBatched","state":{{"laneTurn":"{}","lastLane":"{}","prefillStreak":0}}}}"#,
            turn_str(s.turn),
            lane_str(s.chosen),
        ));
        // Abort slot 2 mid-prefill, then complete slot 1
        lines.push(r#"{"action":"AbortSlot","params":[2],"state":{"prefillStreak":0}}"#.into());
        lines.push(r#"{"action":"CompleteDecode","params":[1],"state":{"kvFree":6,"totalReserved":0}}"#.into());

        let spec_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../specs/SchedulerLane.tla");
        if spec_path.exists()
            && std::process::Command::new("everystate")
                .arg("--version")
                .output()
                .is_ok()
        {
            let tmp = std::env::temp_dir().join(format!(
                "ds-scheduler-lane-conform-{}.jsonl",
                std::process::id()
            ));
            {
                let mut f = std::fs::File::create(&tmp).unwrap();
                for l in &lines {
                    writeln!(f, "{l}").unwrap();
                }
            }
            let out = std::process::Command::new("everystate")
                .args(["conform", "-trace"])
                .arg(&tmp)
                .arg(&spec_path)
                .output()
                .expect("run everystate conform");
            let _ = std::fs::remove_file(&tmp);
            assert!(
                out.status.success(),
                "everystate conform failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
    }
}
