//! Pure accounting state for a bracket of streamed CUDA launches.
//!
//! Event ownership stays with the caller: transitions return the previous
//! retained end event so it can be destroyed after any elapsed-time query.

/// Owns at most one end-event handle while a stream timing bracket is open.
#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Clone))]
pub struct StreamBracket<E> {
    state: State<E>,
}

#[derive(Debug, PartialEq, Eq)]
#[cfg_attr(test, derive(Clone))]
enum State<E> {
    Closed,
    Open {
        previous_end: Option<E>,
        idle_ns: Option<u64>,
        steps: u64,
    },
}

impl<E> Default for StreamBracket<E> {
    fn default() -> Self {
        Self {
            state: State::Closed,
        }
    }
}

impl<E> StreamBracket<E> {
    /// Start a fresh bracket, returning any event retained by an older one.
    pub fn open(&mut self) -> Option<E> {
        let (event, _) = self.close();
        self.state = State::Open {
            previous_end: None,
            idle_ns: Some(0),
            steps: 0,
        };
        event
    }

    /// Accumulate one retired batch. Missing timing or a missing cross-batch
    /// gap poisons the whole bracket. `gap` is queried before the old event
    /// is returned to the caller for destruction.
    pub fn retire(
        &mut self,
        end: Option<E>,
        in_step_idle_ns: Option<u64>,
        gap: impl FnOnce(&E) -> Option<u64>,
    ) -> Option<E> {
        match &mut self.state {
            State::Closed => end,
            State::Open {
                previous_end,
                idle_ns,
                steps,
            } => {
                let cross = if *steps == 0 {
                    Some(0)
                } else {
                    previous_end.as_ref().and_then(gap)
                };
                let timed = end.as_ref().and(in_step_idle_ns);
                *idle_ns = idle_ns
                    .zip(timed)
                    .zip(cross)
                    .map(|((total, step), gap)| total.saturating_add(step).saturating_add(gap));
                *steps = steps.saturating_add(1);
                std::mem::replace(previous_end, end)
            }
        }
    }

    /// Finish and reset. The caller owns the returned event.
    pub fn close(&mut self) -> (Option<E>, Option<u64>) {
        match std::mem::replace(&mut self.state, State::Closed) {
            State::Closed => (None, None),
            State::Open {
                previous_end,
                idle_ns,
                ..
            } => (previous_end, idle_ns),
        }
    }
}

#[cfg(test)]
#[path = "stream_bracket_proof_test.rs"]
mod proof_test;
