//! Resource-token ledger for one SQLite connection owner.

use super::super::ROUTE_BEGIN;
use super::super::fault::{DbFault, fault_error};
use crate::error::LeafError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenState {
    Transaction,
    Prepared { owner: i64 },
}

#[derive(Default)]
pub(super) struct TokenLedger {
    states: HashMap<i64, TokenState>,
}

static NEXT_RESOURCE_TOKEN: AtomicI64 = AtomicI64::new(1);

impl TokenLedger {
    pub(super) fn alloc(&mut self, state: TokenState) -> Result<i64, LeafError> {
        let token = NEXT_RESOURCE_TOKEN
            .try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
                current.checked_add(1)
            })
            .map_err(|_| {
                fault_error(DbFault::transport(
                    ROUTE_BEGIN,
                    "database token space exhausted",
                ))
            })?;
        self.states.insert(token, state);
        Ok(token)
    }

    pub(super) fn state(&self, token: i64) -> Option<TokenState> {
        self.states.get(&token).copied()
    }

    pub(super) fn close_transaction(&mut self, token: i64) {
        self.states.remove(&token);
        self.states
            .retain(|_, state| *state != (TokenState::Prepared { owner: token }));
    }

    pub(super) fn close_prepared(&mut self, token: i64) {
        self.states.remove(&token);
    }

    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.states.len()
    }
}

#[cfg(test)]
pub(crate) fn churn_active_count() -> usize {
    let mut ledger = TokenLedger::default();
    for _ in 0..1000 {
        let tx = match ledger.alloc(TokenState::Transaction) {
            Ok(token) => token,
            Err(_) => break,
        };
        match ledger.alloc(TokenState::Prepared { owner: tx }) {
            Ok(_) => {}
            Err(_) => break,
        }
        ledger.close_transaction(tx);
    }
    ledger.active_len()
}
