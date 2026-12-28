//! Translation helpers for the resolver's optional portable file-interface snapshot data.

use crate::file_interface::{
    InterfaceBodyChannel, InterfaceCanonicalBody, InterfaceConstValue, InterfaceDeviceContract,
    InterfaceDeviceRole, InterfaceDeviceVisibility, InterfaceEligibilityContract,
    InterfaceEligibilityProof, InterfaceNominalKind, InterfaceUnavailable,
};

/// Encode an ordinary callable's eligibility assertion without rechecking its producer proof.
///
/// Body-channel distinctions and compilation modes are preserved. Canonical bytes are copied as
/// opaque data; their derived digest is not stored on the wire and is recomputed on restoration.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_eligibility_to_wire(
    contract: &InterfaceEligibilityContract,
) -> radix_hir_fhir::EligibilityContractWire {
    radix_hir_fhir::EligibilityContractWire {
        proof: match contract.proof {
            InterfaceEligibilityProof::PureStaticV1 => {
                radix_hir_fhir::EligibilityProofWire::PureStaticV1
            }
            InterfaceEligibilityProof::ScalarF32V1 => {
                radix_hir_fhir::EligibilityProofWire::ScalarF32V1
            }
        },
        body: match &contract.body {
            InterfaceBodyChannel::Source => radix_hir_fhir::DeviceBodyChannelWire::Source,
            InterfaceBodyChannel::Missing => radix_hir_fhir::DeviceBodyChannelWire::Missing,
            InterfaceBodyChannel::Canonical(body) => {
                radix_hir_fhir::DeviceBodyChannelWire::Canonical {
                    template: body.template.clone(),
                    device_mode: body.device_mode,
                }
            }
        },
    }
}

/// Restore the eligibility assertion and rebuild a canonical body's digest from its bytes.
///
/// This neither decodes the body nor checks whether its channel is valid for the proof domain;
/// snapshot integrity and callable eligibility admission are separate boundaries.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_eligibility_from_wire(
    contract: radix_hir_fhir::EligibilityContractWire,
) -> InterfaceEligibilityContract {
    InterfaceEligibilityContract {
        proof: match contract.proof {
            radix_hir_fhir::EligibilityProofWire::PureStaticV1 => {
                InterfaceEligibilityProof::PureStaticV1
            }
            radix_hir_fhir::EligibilityProofWire::ScalarF32V1 => {
                InterfaceEligibilityProof::ScalarF32V1
            }
        },
        body: match contract.body {
            radix_hir_fhir::DeviceBodyChannelWire::Source => InterfaceBodyChannel::Source,
            radix_hir_fhir::DeviceBodyChannelWire::Missing => InterfaceBodyChannel::Missing,
            radix_hir_fhir::DeviceBodyChannelWire::Canonical {
                template,
                device_mode,
            } => {
                InterfaceBodyChannel::Canonical(InterfaceCanonicalBody::new(template, device_mode))
            }
        },
    }
}

/// Encode device role, launch visibility, and body availability as independent facts.
///
/// `Source` is only an availability marker, not an embedded source body. Canonical bytes retain
/// their producer mode so target qualification can refuse incompatible compiled bodies later.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_device_to_wire(
    contract: &InterfaceDeviceContract,
) -> radix_hir_fhir::DeviceContractWire {
    use radix_hir_fhir::{
        DeviceBodyChannelWire, DeviceContractWire, DeviceRoleWire, DeviceVisibilityWire,
    };
    DeviceContractWire {
        role: DeviceRoleWire::Kernel,
        visibility: match contract.visibility {
            InterfaceDeviceVisibility::Public => DeviceVisibilityWire::Public,
            InterfaceDeviceVisibility::Private => DeviceVisibilityWire::Private,
        },
        body: match &contract.body {
            InterfaceBodyChannel::Source => DeviceBodyChannelWire::Source,
            InterfaceBodyChannel::Missing => DeviceBodyChannelWire::Missing,
            InterfaceBodyChannel::Canonical(body) => DeviceBodyChannelWire::Canonical {
                template: body.template.clone(),
                device_mode: body.device_mode,
            },
        },
    }
}

/// Restore device metadata without interpreting body bytes or granting launch permission.
///
/// Canonical bodies regain a digest computed from the stored bytes, not a separately trusted
/// hash. The consumer must still check the compilation mode and decode/validate the body.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_device_from_wire(
    contract: radix_hir_fhir::DeviceContractWire,
) -> InterfaceDeviceContract {
    use radix_hir_fhir::{DeviceBodyChannelWire, DeviceVisibilityWire};
    InterfaceDeviceContract {
        role: InterfaceDeviceRole::Kernel,
        visibility: match contract.visibility {
            DeviceVisibilityWire::Public => InterfaceDeviceVisibility::Public,
            DeviceVisibilityWire::Private => InterfaceDeviceVisibility::Private,
        },
        body: match contract.body {
            DeviceBodyChannelWire::Source => InterfaceBodyChannel::Source,
            DeviceBodyChannelWire::Missing => InterfaceBodyChannel::Missing,
            DeviceBodyChannelWire::Canonical {
                template,
                device_mode,
            } => {
                InterfaceBodyChannel::Canonical(InterfaceCanonicalBody::new(template, device_mode))
            }
        },
    }
}

/// Preserve target and reason options for an availability gate without evaluating the gate.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_unavailable_to_wire(
    gate: &InterfaceUnavailable,
) -> radix_hir_fhir::UnavailableWire {
    radix_hir_fhir::UnavailableWire {
        target: gate.target.clone(),
        reason: gate.reason.clone(),
    }
}

/// Restore a gate as metadata; callers still decide whether a use is allowed.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_unavailable_from_wire(
    gate: radix_hir_fhir::UnavailableWire,
) -> InterfaceUnavailable {
    InterfaceUnavailable {
        target: gate.target,
        reason: gate.reason,
    }
}

/// Encode folded values recursively; integer halves preserve all signed 128-bit payload bits.
#[cfg(feature = "hir-fhir")]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) fn interface_const_value_to_wire(
    value: &InterfaceConstValue,
) -> radix_hir_fhir::ConstValueWire {
    use radix_hir_fhir::ConstValueWire;
    match value {
        InterfaceConstValue::Int(int) => ConstValueWire::Int {
            high: (*int >> 64) as i64,
            low: *int as u64,
        },
        InterfaceConstValue::Float(float) => ConstValueWire::Float(*float),
        InterfaceConstValue::Bool(flag) => ConstValueWire::Bool(*flag),
        InterfaceConstValue::Text(text) => ConstValueWire::Text(text.clone()),
        InterfaceConstValue::List(items) => {
            ConstValueWire::List(items.iter().map(interface_const_value_to_wire).collect())
        }
    }
}

/// Reassemble signed integer halves and recursively restore owned folded values.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_const_value_from_wire(
    value: radix_hir_fhir::ConstValueWire,
) -> InterfaceConstValue {
    use radix_hir_fhir::ConstValueWire;
    match value {
        ConstValueWire::Int { high, low } => {
            InterfaceConstValue::Int((i128::from(high) << 64) | i128::from(low))
        }
        ConstValueWire::Float(float) => InterfaceConstValue::Float(float),
        ConstValueWire::Bool(flag) => InterfaceConstValue::Bool(flag),
        ConstValueWire::Text(text) => InterfaceConstValue::Text(text),
        ConstValueWire::List(items) => InterfaceConstValue::List(
            items
                .into_iter()
                .map(interface_const_value_from_wire)
                .collect(),
        ),
    }
}

/// Translate the wire nominal category without resolving any identity.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_nominal_kind_from_wire(
    kind: radix_hir_fhir::NominalKind,
) -> InterfaceNominalKind {
    match kind {
        radix_hir_fhir::NominalKind::Struct => InterfaceNominalKind::Struct,
        radix_hir_fhir::NominalKind::Enum => InterfaceNominalKind::Enum,
        radix_hir_fhir::NominalKind::Interface => InterfaceNominalKind::Interface,
        radix_hir_fhir::NominalKind::Space => InterfaceNominalKind::Space,
    }
}

/// Translate a semantic nominal category without serializing arena-local metadata.
#[cfg(feature = "hir-fhir")]
pub(super) fn interface_nominal_kind_to_wire(
    kind: InterfaceNominalKind,
) -> radix_hir_fhir::NominalKind {
    match kind {
        InterfaceNominalKind::Struct => radix_hir_fhir::NominalKind::Struct,
        InterfaceNominalKind::Enum => radix_hir_fhir::NominalKind::Enum,
        InterfaceNominalKind::Interface => radix_hir_fhir::NominalKind::Interface,
        InterfaceNominalKind::Space => radix_hir_fhir::NominalKind::Space,
    }
}

/// Order nominal categories explicitly so snapshot order does not depend on enum layout.
#[cfg(feature = "hir-fhir")]
pub(super) fn nominal_kind_wire_sort_key(kind: radix_hir_fhir::NominalKind) -> u8 {
    match kind {
        radix_hir_fhir::NominalKind::Struct => 0,
        radix_hir_fhir::NominalKind::Enum => 1,
        radix_hir_fhir::NominalKind::Interface => 2,
        radix_hir_fhir::NominalKind::Space => 3,
    }
}
