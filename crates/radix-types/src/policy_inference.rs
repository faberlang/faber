//! Constraint storage for policy inference, independent of type inference.
//!
//! Syntax lowering and call-site instantiation carry `via _` holes as
//! `GenericPolicyArg::Infer` with a [`PolicyVar`] allocated from the type
//! table's monotonic counter. Applied-type unification equates holes and binds
//! concrete or forwarded witnesses in [`PolicyInference`]; a hole without a
//! witness remains unsolved and is refused rather than selecting a policy
//! default.

use crate::GenericPolicyArg;

/// Identity of a policy hole within one inference session.
///
/// Indices are allocated monotonically by either [`PolicyInference::fresh`] or
/// the owning `TypeTable`'s counter; the table grows lazily as needed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct PolicyVar(usize);

impl PolicyVar {
    /// Wrap a raw index allocated by an owning table's counter.
    #[must_use]
    pub fn from_index(index: usize) -> Self {
        Self(index)
    }

    /// Read back the raw index wrapped by [`Self::from_index`], for wire codecs
    /// that carry the hole identity as an offset.
    #[must_use]
    pub fn to_index(self) -> usize {
        self.0
    }
}

/// A policy slot participating in an inference constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyTerm {
    /// An independently allocated inference hole.
    Infer(PolicyVar),
    /// A concrete policy or forwarded policy parameter.
    Witness(GenericPolicyArg),
}

impl PolicyTerm {
    /// Classify a semantic policy argument as an inference hole or witness.
    #[must_use]
    pub fn from_arg(arg: GenericPolicyArg) -> Self {
        match arg {
            GenericPolicyArg::Infer(var) => Self::Infer(var),
            witness @ (GenericPolicyArg::Policy(_) | GenericPolicyArg::Param(_)) => {
                Self::Witness(witness)
            }
        }
    }
}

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

    /// Ensure the table covers an externally allocated `PolicyVar`.
    fn ensure(&mut self, var: PolicyVar) {
        while self.parents.len() <= var.0 {
            let index = self.parents.len();
            self.parents.push(index);
            self.witnesses.push(None);
        }
    }

    fn root(&self, var: PolicyVar) -> usize {
        let mut index = var.0;
        while self.parents[index] != index {
            index = self.parents[index];
        }
        index
    }

    /// Return the solved witness, if any. No default is supplied.
    #[must_use]
    pub fn witness(&self, var: PolicyVar) -> Option<GenericPolicyArg> {
        if var.0 >= self.parents.len() {
            return None;
        }
        self.witnesses[self.root(var)]
    }

    /// Constrain a hole to a concrete policy or forwarded parameter.
    pub fn bind(
        &mut self,
        var: PolicyVar,
        incoming: GenericPolicyArg,
    ) -> Result<(), PolicyConflict> {
        self.ensure(var);
        let root = self.root(var);
        if let Some(existing) = self.witnesses[root] {
            if existing != incoming {
                return Err(PolicyConflict { existing, incoming });
            }
        }
        self.witnesses[root] = Some(incoming);
        Ok(())
    }

    /// Constrain two policy slots to be equal.
    ///
    /// Conflicts leave the table unchanged, including when neither side is a hole.
    pub fn unify(&mut self, left: PolicyTerm, right: PolicyTerm) -> Result<(), PolicyConflict> {
        match (left, right) {
            (PolicyTerm::Infer(a), PolicyTerm::Infer(b)) => self.equate(a, b),
            (PolicyTerm::Infer(var), PolicyTerm::Witness(witness))
            | (PolicyTerm::Witness(witness), PolicyTerm::Infer(var)) => self.bind(var, witness),
            (PolicyTerm::Witness(existing), PolicyTerm::Witness(incoming)) => {
                if existing == incoming {
                    Ok(())
                } else {
                    Err(PolicyConflict { existing, incoming })
                }
            }
        }
    }

    /// Require two holes to have the same witness, without changing either on conflict.
    pub fn equate(&mut self, left: PolicyVar, right: PolicyVar) -> Result<(), PolicyConflict> {
        self.ensure(left);
        self.ensure(right);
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
