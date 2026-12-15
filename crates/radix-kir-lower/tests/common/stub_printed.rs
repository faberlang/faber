//! Minimal [`Printed`] stub for `DispatchRecord::new` tests that verify KIR
//! dispatch metadata without invoking a target printer.
use radix_kir::printer::{Artifact, Binding, BindingSource, Printed, PrintedStage};
use radix_kir::{BoundParam, Param, Program};

pub fn stub_printed(program: &Program) -> Printed {
    let stages = program
        .stages
        .iter()
        .map(|stage| {
            let bindings = stage
                .kernel()
                .map(|kernel| {
                    kernel
                        .params
                        .iter()
                        .filter_map(|param| match param {
                            Param::Buffer {
                                name,
                                elem,
                                access,
                                align,
                            } => Some(BindingSource::Param(BoundParam::Buffer {
                                name: name.clone(),
                                elem: elem.clone(),
                                access: *access,
                                align: *align,
                            })),
                            _ => None,
                        })
                        .enumerate()
                        .map(|(slot, source)| Binding {
                            slot: slot as u32,
                            source,
                        })
                        .collect()
                })
                .unwrap_or_default();
            PrintedStage {
                entry: stage.name().to_owned(),
                launch: stage.launch.clone(),
                bindings,
            }
        })
        .collect();
    Printed {
        artifact: Artifact::Text(String::new()),
        stages,
        extent_map: program.extent_map.clone(),
        scratch: program.scratch.clone(),
    }
}
