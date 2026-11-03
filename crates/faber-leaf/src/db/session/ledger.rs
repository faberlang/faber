//! Live resource identities for one SQLite connection owner.
//!
//! Transaction and prepared-statement tokens share a process-wide positive counter, separate
//! from connection handles. Each owner keeps only its active tokens: closing a transaction
//! removes it and its children, avoiding unbounded tombstone storage. Tokens are never reused;
//! `None` from lookup cannot distinguish a closed token from one belonging to another connection
//! or one never allocated. `prepared` owns SQLite objects and validates route ownership against
//! this side table. Allocation records a token before its SQLite object is published; callers
//! remove pending transaction tokens when begin fails and invalidate children on completion.
//! The ledger does not validate owners, track connection mode, or finalize statements: callers
//! must keep the table and retained-object maps coherent. Exhaustion returns a transport fault
//! without wrapping the counter. No SQLite resources, provider calls, or file I/O live here.

use super::super::ROUTE_BEGIN;
use super::super::fault::{DbFault, fault_error};
use crate::error::LeafError;
use std::collections::HashMap;
use std::sync::atomic::{AtomicI64, Ordering};

/// Logical owner of an active token; actual SQLite lifetimes remain in the surrounding loops.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TokenState {
    /// An active or pending transaction token allocated before SQLite begins the transaction.
    Transaction,
    /// A retained statement belonging to its enclosing connection/transaction mode.
    ///
    /// `owner` is zero for connection ownership, otherwise the enclosing transaction token.
    Prepared { owner: i64 },
}

/// Per-connection active-token side table, mutated only by that connection's owner thread.
#[derive(Default)]
pub(super) struct TokenLedger {
    /// Only currently live/pending entries; absence carries no issuance or ownership evidence.
    states: HashMap<i64, TokenState>,
}

// Shared by every owner's ledger, so a live token cannot accidentally resolve in two connections.
// This counter is deliberately independent of the connection-handle allocator and is never reset.
static NEXT_RESOURCE_TOKEN: AtomicI64 = AtomicI64::new(1);

impl TokenLedger {
    /// Allocate a process-unique resource token and remember its state locally.
    ///
    /// Returns `Transport` on checked counter exhaustion (reported under `db:begin` even when
    /// allocating a statement). Does not check that a prepared state's owner is itself live.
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

    /// Copy the active state; `None` means not in this ledger, without a historical distinction.
    pub(super) fn state(&self, token: i64) -> Option<TokenState> {
        self.states.get(&token).copied()
    }

    /// Forget a transaction and all prepared children with that owner; absent tokens are harmless.
    /// The caller must drop the actual statements before consuming/dropping the SQLite transaction.
    /// This updates identity only and does not itself commit, roll back, or finalize anything.
    pub(super) fn close_transaction(&mut self, token: i64) {
        self.states.remove(&token);
        self.states
            .retain(|_, state| *state != (TokenState::Prepared { owner: token }));
    }

    /// Forget one token; the caller is responsible for checking that it denotes a statement and
    /// removing/finalizing the matching SQLite object. Other tokens, including children, are
    /// untouched.
    pub(super) fn close_prepared(&mut self, token: i64) {
        self.states.remove(&token);
    }

    /// Count live entries for the focused churn proof; no closed-token history is retained.
    #[cfg(test)]
    pub(super) fn active_len(&self) -> usize {
        self.states.len()
    }
}

/// Exercise paired transaction/statement teardown without SQLite and report retained entries.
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
