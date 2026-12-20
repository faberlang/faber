use super::*;
use radix_hir::HirId;

pub(in crate::sexp) fn encode_conversion_policy_verdicts(rows: &[(HirId, u16)]) -> Sexp {
    node(
        "conversion-policy-verdicts",
        rows.iter()
            .map(|&(id, mask)| node("verdict", [hir_id(id), encode_u64(u64::from(mask))])),
    )
}

pub(in crate::sexp) fn decode_conversion_policy_verdicts(
    value: &Sexp,
) -> Result<Vec<(HirId, u16)>, HirArtifactError> {
    let (tag, rows) = index_tag(value)?;
    if tag != "conversion-policy-verdicts" {
        return Err(invalid("expected conversion-policy-verdicts node"));
    }
    rows.iter()
        .map(|row| {
            let fields = children(row, "verdict", 2)?;
            let mask = u16::try_from(decode_u64(&fields[1])?)
                .map_err(|_| invalid("conversion policy verdict overflow"))?;
            Ok((read_hir_id(&fields[0])?, mask))
        })
        .collect()
}
