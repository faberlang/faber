//! Live producer evidence for source-linked device calls. Never serialized.

use super::{
    FileExportKind, FileInterface, InterfaceBodyChannel, InterfaceCallable, InterfaceDeviceRole,
    InterfaceDeviceVisibility, InterfaceEligibilityProof, InterfaceLibraryIdentity,
    InterfaceTypeSnapshot, snapshot_interface_type_with_identity,
};
use crate::passes::kernel_eligibility::KernelEligibilityReport;
use crate::{DefId, Resolver, TypeTable};
use radix_hir::{HirItemKind, HirModule};
use radix_lexer::Interner;
use std::collections::BTreeMap;

/// Producer-attested exports that the caller's link graph can supply as source bodies.
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceSourceBodies {
    identity: InterfaceLibraryIdentity,
    helpers: BTreeMap<String, (InterfaceCallable, DeviceSourceHelper)>,
    kernels: BTreeMap<String, InterfaceCallable>,
}

/// A checked ordinary helper at its producer identity. IDs belong to the producer arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceSourceHelper {
    identity: InterfaceLibraryIdentity,
    definition: DefId,
    depth: usize,
}

impl DeviceSourceHelper {
    /// Maximum number of inlined call frames, including this helper.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.depth
    }

    /// Match only the original analyzed producer, not a same-spelled function in another module.
    #[must_use]
    pub fn matches(&self, identity: Option<&InterfaceLibraryIdentity>, definition: DefId) -> bool {
        identity == Some(&self.identity) && definition == self.definition
    }
}

impl DeviceSourceBodies {
    /// Returns `true` when no device helper or kernel source bodies were attested.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.helpers.is_empty() && self.kernels.is_empty()
    }

    /// Returns `true` when any `@ nucleum` kernel source body was attested.
    #[must_use]
    pub fn has_kernels(&self) -> bool {
        !self.kernels.is_empty()
    }

    /// Bind evidence to a freshly extracted interface and its actual source-link candidate.
    /// Call only on the producer's own analyzed module and with an authoritative link edge;
    /// do not use consumer-side signature stubs, facades, or a detached snapshot as a provider.
    #[must_use]
    pub fn from_producer(
        interface: &FileInterface,
        hir: &HirModule,
        types: &TypeTable,
        resolver: &Resolver,
        interner: &Interner,
        report: &KernelEligibilityReport,
    ) -> Option<Self> {
        let identity = interface.identity.clone()?;
        let depths = report.inline_helper_depths(hir, types, resolver);
        let mut helpers = BTreeMap::new();
        let mut kernels = BTreeMap::new();
        for item in &hir.items {
            let HirItemKind::Function(function) = &item.kind else {
                continue;
            };
            if function.body.is_none()
                || !item.annotations.iter().any(|annotation| {
                    interner.resolve(annotation.family)
                        == radix_syntax::AnnotationFamily::Public.canonical_name()
                })
            {
                continue;
            }
            let name = interner.resolve(function.name);
            let Some(FileExportKind::Function(callable)) =
                interface.exports.get(name).map(|export| &export.kind)
            else {
                continue;
            };
            let matches_type = |ty, expected: &InterfaceTypeSnapshot| {
                snapshot_interface_type_with_identity(
                    ty,
                    types,
                    interner,
                    resolver,
                    Some(&identity),
                )
                .is_ok_and(|actual| &actual == expected)
            };
            if function.is_kernel {
                if callable.device.as_ref().is_some_and(|device| {
                    device.role == InterfaceDeviceRole::Kernel
                        && device.visibility == InterfaceDeviceVisibility::Public
                        && device.body == InterfaceBodyChannel::Source
                }) {
                    kernels.insert(name.to_owned(), callable.clone());
                }
            } else if callable.device.is_none()
                && callable.eligibility_contract_valid()
                && callable.eligibility.as_ref().is_some_and(|row| {
                    row.proof == InterfaceEligibilityProof::PureStaticV1
                        && row.body == InterfaceBodyChannel::Source
                })
                && let Some(&depth) = depths.get(&item.def_id)
                && function.params.len() == callable.params.len()
                && function
                    .params
                    .iter()
                    .zip(&callable.params)
                    .all(|(param, exported)| matches_type(param.ty, &exported.ty))
                && function
                    .ret_ty
                    .is_some_and(|ty| matches_type(ty, &callable.ret))
            {
                helpers.insert(
                    name.to_owned(),
                    (
                        callable.clone(),
                        DeviceSourceHelper {
                            identity: identity.clone(),
                            definition: item.def_id,
                            depth,
                        },
                    ),
                );
            }
        }
        Some(Self {
            identity,
            helpers,
            kernels,
        })
    }

    pub(crate) fn helper(
        &self,
        interface: &FileInterface,
        member: &str,
        callable: &InterfaceCallable,
    ) -> Option<&DeviceSourceHelper> {
        let (proved, helper) = self.helpers.get(member)?;
        (interface.identity.as_ref() == Some(&self.identity) && proved == callable)
            .then_some(helper)
    }

    pub(crate) fn supplies_kernel(
        &self,
        interface: &FileInterface,
        member: &str,
        callable: &InterfaceCallable,
    ) -> bool {
        interface.identity.as_ref() == Some(&self.identity)
            && self.kernels.get(member) == Some(callable)
    }
}
