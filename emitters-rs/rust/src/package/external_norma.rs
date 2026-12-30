//! Stage-1 provider mounts for the separately compiled generated Norma crate.

use super::*;

pub(super) type Plan = BTreeMap<Vec<String>, Vec<String>>;

#[derive(Clone)]
struct Mount {
    output: Vec<String>,
    provider: String,
    canonical: Vec<String>,
}

fn valid_segment(segment: &str) -> bool {
    let mut chars = segment.chars();
    chars
        .next()
        .is_some_and(|c| c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
        && crate::ident::rust_ident(segment) == segment
}

fn collect_mounts(
    provider: &LoadedProvider,
    output: Vec<String>,
    owner: &str,
    canonical: Vec<String>,
    relocations: &NormaModuleRelocations,
    mounts: &mut Vec<Mount>,
) -> Result<(), CodegenError> {
    let owner = canonical_provider(owner);
    if owner == "norma"
        && (output.is_empty()
            || canonical.is_empty()
            || !output
                .iter()
                .chain(&canonical)
                .all(|segment| valid_segment(segment)))
    {
        return Err(CodegenError::not_yet(
            "invalid provider module identity for external Norma",
            vec![],
        ));
    }
    if provider_generates_rust_module(provider) {
        mounts.push(Mount {
            output,
            provider: owner.to_owned(),
            canonical,
        });
    }
    // The consumer can name types from transitive providers directly, even
    // when the parent module itself comes from the compiled Norma crate.
    for (key, entry) in &provider.nested {
        let LoadedProviderEntry::Unit(nested) = entry else {
            continue;
        };
        let (nested_owner, path) = key.split_once(':').unwrap_or(("", key.as_str()));
        let nested_path: Vec<_> = path.split([':', '/']).map(str::to_owned).collect();
        let nested_output = nested_provider_module_segments(key, relocations);
        collect_mounts(
            nested,
            nested_output,
            nested_owner,
            nested_path,
            relocations,
            mounts,
        )?;
    }
    Ok(())
}

pub(super) fn plan(
    package: &EmitterPackage,
    units: &[LoadedUnit],
    relocations: &NormaModuleRelocations,
) -> Result<Plan, CodegenError> {
    let mut mounts = Vec::new();
    for (module, unit) in package.modules.iter().zip(units) {
        for spec in &module.providers {
            let Some(carried) = find_carried_provider(&unit.provider_units, spec) else {
                // Even an unavailable foreign provider must not be replaced by
                // a different provider occupying the same output path.
                if canonical_provider(&spec.provider) != "norma" {
                    mounts.push(Mount {
                        output: provider_module_segments(spec, relocations),
                        provider: spec.provider.clone(),
                        canonical: spec.module.clone(),
                    });
                }
                continue;
            };
            collect_mounts(
                carried,
                provider_module_segments(spec, relocations),
                &spec.provider,
                spec.module.clone(),
                relocations,
                &mut mounts,
            )?;
        }
    }

    let local_modules: Vec<_> = package
        .modules
        .iter()
        .filter(|module| package.entry.as_deref() != Some(module.source.as_str()))
        .map(|module| module.segments.clone())
        .filter(|segments| !segments.is_empty())
        .collect();
    validate_mounts(&mounts, &local_modules)
}

fn validate_mounts(mounts: &[Mount], local_modules: &[Vec<String>]) -> Result<Plan, CodegenError> {
    let mut plan = Plan::new();
    for mount in mounts {
        if canonical_provider(&mount.provider) != "norma" {
            continue;
        }
        if local_modules
            .iter()
            .any(|module| module.starts_with(&mount.output) || mount.output.starts_with(module))
        {
            return Err(CodegenError::not_yet(
                format!(
                    "external Norma module `{}` conflicts with a package module",
                    mount.output.join("::")
                ),
                vec![],
            ));
        }
        for other in mounts {
            let other_is_norma = canonical_provider(&other.provider) == "norma";
            if other_is_norma && other.output == mount.output && other.canonical == mount.canonical
            {
                continue;
            }
            if other.output.starts_with(&mount.output) || mount.output.starts_with(&other.output) {
                let compatible = other_is_norma
                    && ((other.output.starts_with(&mount.output)
                        && other.canonical.starts_with(&mount.canonical)
                        && other.output[mount.output.len()..]
                            == other.canonical[mount.canonical.len()..])
                        || (mount.output.starts_with(&other.output)
                            && mount.canonical.starts_with(&other.canonical)
                            && mount.output[other.output.len()..]
                                == mount.canonical[other.canonical.len()..]));
                if !compatible {
                    return Err(CodegenError::not_yet(
                        format!(
                            "external Norma module `{}` conflicts with provider `{}`",
                            mount.output.join("::"),
                            other.provider
                        ),
                        vec![],
                    ));
                }
            }
        }
        if let Some(previous) = plan.insert(mount.output.clone(), mount.canonical.clone())
            && previous != mount.canonical
        {
            return Err(CodegenError::not_yet(
                "conflicting external Norma module identities",
                vec![],
            ));
        }
    }
    Ok(plan)
}

#[cfg(test)]
#[path = "external_norma_test.rs"]
mod tests;
