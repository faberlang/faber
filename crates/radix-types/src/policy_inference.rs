//! Constraint storage for policy inference, independent of type inference.
//!
//! This is not connected to syntax lowering yet. A missing witness remains
//! missing rather than selecting a policy default.

use crate::GenericPolicyArg;

/// Identity of a policy hole within one inference table.
///
/// Use only with the table that allocated it; an out-of-range handle panics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyVar(usize);

/// Conflicting policy witnesses for a single hole.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PolicyConflict {
    /// Previously established witness.
    pub existing: GenericPolicyArg,
    /// Incompatible new witness.
    pub incoming: GenericPolicyArg,
}

/// Policy holes and their equality constraints for one inference session.
#[derive(Debug, Default)]
pub struct PolicyInference {
    parents: Vec<usize>,
    witnesses: Vec<Option<GenericPolicyArg>>,
}

impl PolicyInference {
    /// Allocate an independent unsolved hole.
    pub fn fresh(&mut self) -> PolicyVar {
        let index = self.parents.len();
        self.parents.push(index);
        self.witnesses.push(None);
        PolicyVar(index)
    }

    fn root(&self, var: PolicyVar) -> usize {
        let mut index = var.0;
        while self.parents[index] != index {
            index = self.parents[index];
        }
        index
    }

    /// Return the solved witness, if any. No default is supplied.
    pub fn witness(&self, var: PolicyVar) -> Option<GenericPolicyArg> {
        self.witnesses[self.root(var)]
    }

    /// Constrain a hole to a concrete policy or forwarded parameter.
    pub fn bind(
        &mut self,
        var: PolicyVar,
        incoming: GenericPolicyArg,
    ) -> Result<(), PolicyConflict> {
        let root = self.root(var);
        if let Some(existing) = self.witnesses[root] {
            if existing != incoming {
                return Err(PolicyConflict { existing, incoming });
            }
        }
        self.witnesses[root] = Some(incoming);
        Ok(())
    }

    /// Require two holes to have the same witness, without changing either on conflict.
    pub fn equate(&mut self, left: PolicyVar, right: PolicyVar) -> Result<(), PolicyConflict> {
        let a = self.root(left);
        let b = self.root(right);
        if a == b {
            return Ok(());
        }
        if let (Some(existing), Some(incoming)) = (self.witnesses[a], self.witnesses[b]) {
            if existing != incoming {
                return Err(PolicyConflict { existing, incoming });
            }
        }
        self.parents[b] = a;
        self.witnesses[a] = self.witnesses[a].or(self.witnesses[b]);
        Ok(())
    }
}

#[cfg(test)]
#[path = "policy_inference_test.rs"]
mod tests;
