//! Device-session bridge for `faber run --target clif-jit` on kernel packages (K4).
//!
//! The Cranelift JIT compiles the host half of a kernel package against the
//! [`radix_mir_clif::abi::device`] symbol family; this module installs the
//! implementations behind those symbols before the image runs and removes them
//! after. The bridge owns two things for the image's lifetime: the CPU device
//! session's kernel dispatcher (the exact [`SessionKernelDispatcher`] the
//! interpreted `--device cpu` route drives, so launches, publication and fault
//! delivery follow one proven path) and a registry mapping nonzero `i64`
//! handles to host tensor values (the same `TensorValue` cells the runner
//! marshals, so element encoding, residency and shape failures are the
//! oracle's own behavior).
//!
//! Every symbol runs on the thread that runs the program entry; the state is
//! thread-local and the dispatcher is single-threaded (`Rc`), matching the
//! interpreter's ownership. Failures terminate the process through the
//! runtime's trap with the interpreter's message, mirroring how an internal
//! runner error ends an interpreted run; there is no recovery back into JIT
//! code.
//!
//! The default engine (no `--target`) prepares a kernel package once and builds its device image
//! and dispatcher once. If the JIT then refuses the host half at compile time, nothing has run,
//! and the interpreter runs the entry over that same preparation and dispatcher
//! ([`run_default_kernel_package`]); the package is never analyzed and lowered a second time to
//! interpret what was just prepared. The explicit target never falls back.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use faber_rt_clif::{Arena, List};
use radix::module::Diagnostic;
use radix::module::lexer::Span;
use radix_mir::{
    MirFunctionId, MirShapeBinding, MirShapeCheck, MirShapeExpr, MirShapeRelation, MirType,
};
use radix_mir_clif::abi::{self, device};
use radix_mir_values::dense::{DenseKind, DenseStorage, RecordLayout};
use radix_mir_values::tensor_edge::{
    BuiltinEdgePolicy, RunnerTensorEdgeDescriptor, TensorEdgeResolution,
};
use radix_mir_values::value::TensorValue;
use radix_mir_values::{
    DenseDecodeError, Value, decode_dense_tensor, exact_f64_sum,
    recoverable_shape_expression_value, tensor_value_filled, tensor_value_kind,
};
use radix_runtime_contract::tensor::{
    ERR_ACCIPE_INVALID_INDEX, ERR_BROADCAST_SHAPE, ERR_CREA_INVALID_SHAPE,
    ERR_ELEMENT_COUNT_OVERFLOW, ERR_INDEX_OUT_OF_BOUNDS, ERR_PONDE_INVALID_INDEX,
    ERR_SECTIO_WINDOW_BOUNDS, ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH, ERR_TENSOR_EDGE_NOT_SHIFTED,
    ERR_TENSOR_EDGE_POLICY_INVALID, ERR_TENSOR_EDGE_RANK_MISMATCH, tensor_flat_offset,
    tensor_shape_element_count, tensor_window_offset_and_capacity,
};

#[cfg(test)]
mod store_trap_test;

use super::clif_jit::{
    FailureRendering, print_accepted_diagnostics, run_device_image, run_host_image,
};
use super::clif_registry::{RootStack, Tensor, TensorRegistry};

#[path = "clif_tensor_rows.rs"]
mod tensor_rows;
#[path = "clif_tensor_topk.rs"]
mod tensor_topk;

#[path = "clif_tensor_indexed.rs"]
mod tensor_indexed;
#[path = "clif_tensor_loop.rs"]
mod tensor_loop;

#[path = "clif_device_cells.rs"]
mod cells;

#[path = "clif_device_packed_bytes.rs"]
mod packed_bytes;

#[path = "clif_device_packed_image.rs"]
mod packed_image;

#[path = "clif_device_routed.rs"]
mod routed;
use routed::tensor_routed_contraction;

#[path = "clif_device_lift.rs"]
mod lift;

#[path = "clif_device_views.rs"]
mod views;

// The `cells`, `lift` and `views` re-imports are read only by the in-crate
// device test modules, so a shipping (non-test) build sees them as unused.
#[allow(unused_imports)]
use cells::{
    byte_view_tensor, cell_value, collect_if_due, encode_struct_from_spec, frame_enter,
    frame_leave, genus_struct_value, integer_cell_value, kind_from_code, list_cells, lookup_tensor,
    push_cell, read_text_cell, shape_argument_value, shape_from_list, sparse_nonzero_count,
    tensor_copy_into, tensor_create, tensor_create_lanes, tensor_empty, tensor_extremum,
    tensor_fill, tensor_fill_row, tensor_flat_failure, tensor_flatten, tensor_from_bytes,
    tensor_from_flat, tensor_from_flat_lanes, tensor_from_flat_record, tensor_from_record_bytes,
    tensor_get, tensor_get_opt, tensor_get_rank1, tensor_handle, tensor_index,
    tensor_index_unchecked, tensor_kind_from_code, tensor_length, tensor_pin, tensor_rank,
    tensor_set, tensor_set_index_unchecked, tensor_slice_view_copy_into, tensor_sum,
    tensor_to_bytes, tensor_to_packed_bytes, text_cell, value_cell,
};
#[allow(unused_imports)]
use lift::{
    lift_result_tensor, lift_result_value, lift_values, narrow_f64, tensor_arithmetic,
    tensor_float_extremum, tensor_fma, tensor_ldexp_scalar, tensor_ldexp_tensor, tensor_lift,
    tensor_map, tensor_map2, tensor_matmul, tensor_method, tensor_narrow_checked,
    tensor_narrow_failure, tensor_scaled_contraction, tensor_select, tensor_store, value_as_float,
};
use packed_bytes::bridge_symbols as packed_byte_bridge_symbols;
use packed_image::{
    packed_tensor_from_bytes, packed_tensor_from_words, packed_tensor_to_bytes,
    packed_tensor_to_words,
};
#[allow(unused_imports)]
use views::{
    duplicate_tensor_value, reshape_tensor_view, slice_tensor_view, tensor_duplicate,
    tensor_expand, tensor_extent, tensor_limes_builtin, tensor_limes_custom, tensor_materialize,
    tensor_mean, tensor_permute, tensor_reshape, tensor_shape, tensor_shape_check,
    tensor_shape_size, tensor_shaped_compare, tensor_shift, tensor_slice, tensor_slice_nd,
    tensor_transpose, tensor_whole_eq,
};

/// Host-only route selector for kernel-free tensor and `@ cli` package-prep programs.
#[derive(Clone)]
pub(super) enum HostRoute<'a> {
    /// `--target clif-jit`: a claimed failure prints and exits; kernel programs require a plugin.
    Explicit {
        rendering: &'a FailureRendering,
        diagnostic_policy: &'a radix::module::driver::DiagnosticPolicy,
        no_package: bool,
        stats: bool,
        route_timing: &'a std::cell::Cell<Option<radix::program::mir::MirPreparationTiming>>,
    },
    /// The default engine: kernel-free host-tensor and `@ cli` programs run natively on CLIF JIT;
    /// programs with reachable compute kernels request handoff to an external device plugin.
    Default {
        debug_note: bool,
        banner: super::clif_jit::EngineBanner,
        pre_exec_cleanup: Option<super::clif_jit::PreExecCleanup>,
        rendering: &'a FailureRendering,
        allow_direct_host: bool,
    },
}

impl HostRoute<'_> {
    fn rendering(&self) -> &FailureRendering {
        match self {
            Self::Explicit { rendering, .. } | Self::Default { rendering, .. } => rendering,
        }
    }

    fn allow_direct_host(&self) -> bool {
        match self {
            Self::Explicit {
                stats, no_package, ..
            } => !stats && !no_package,
            Self::Default {
                allow_direct_host, ..
            } => *allow_direct_host,
        }
    }

    fn release_staged_cleanup(&self) {
        if let Self::Default {
            pre_exec_cleanup: Some(cleanup),
            ..
        } = self
        {
            drop(cleanup.borrow_mut().take());
        }
    }
}

/// Outcome of attempting to execute a prepared unit on the public host CLIF JIT bridge.
pub(super) enum HostJitOutcome {
    /// Unit declares no reachable compute kernels and needs neither host tensors nor package prep.
    KernelFree,
    /// Unit declares reachable compute kernels and must be executed by a device-runtime plugin.
    RequiresDevicePlugin,
    /// Unit failed to prepare before claiming.
    PrepareFailed(Vec<Diagnostic>),
    /// Unit failed before execution (e.g. missing entry or interner).
    Failed(Vec<Diagnostic>),
    /// Explicit stats refusal on unmetered host-tensor bridge.
    Refused(Vec<Diagnostic>),
    /// JIT declined the host half of a kernel-free host-tensor or `@ cli` package.
    HostDeclined(Vec<Diagnostic>),
}

/// Public host-only half of `faber run --target clif-jit` for kernel-free host-tensor and `@ cli`
/// packages. Returns `true` if the unit requires an external device plugin (reachable kernels).
#[allow(clippy::too_many_arguments)]
pub(super) fn run_host_package_explicit(
    analysis: Option<(
        radix::module::driver::Config,
        Option<radix::module::locale::LocalePack>,
    )>,
    input: &Path,
    program_args: &[String],
    diagnostic_mode: radix::services::DiagnosticMode,
    package_prep: bool,
    no_package: bool,
    stats: bool,
    route_timing: &std::cell::Cell<Option<radix::program::mir::MirPreparationTiming>>,
) -> bool {
    let Some((config, pack)) = analysis else {
        return false;
    };
    let rendering = FailureRendering {
        mode: diagnostic_mode,
        pack: pack.clone(),
    };
    let outcome = run_clif_jit_host_only(
        &config,
        input,
        program_args,
        HostRoute::Explicit {
            rendering: &rendering,
            diagnostic_policy: &config.diagnostic_policy,
            no_package,
            stats,
            route_timing,
        },
        package_prep,
    );
    if stats && let HostJitOutcome::Refused(ref diagnostics) = outcome {
        crate::postprocess::print_diagnostics(diagnostics, diagnostic_mode, pack.as_ref());
        crate::exit_status::exit_for_run_diagnostic(&diagnostics[0]);
    }
    match outcome {
        HostJitOutcome::KernelFree => false,
        HostJitOutcome::RequiresDevicePlugin => true,
        HostJitOutcome::PrepareFailed(diagnostics)
        | HostJitOutcome::Failed(diagnostics)
        | HostJitOutcome::HostDeclined(diagnostics)
        | HostJitOutcome::Refused(diagnostics) => {
            eprintln!("engine: clif-jit");
            if diagnostic_mode == radix::services::DiagnosticMode::Normal
                && diagnostics
                    .iter()
                    .all(|d| d.issue() == Some("cli_argument_error"))
                && !diagnostics.is_empty()
            {
                for diagnostic in &diagnostics {
                    eprintln!("{}", diagnostic.message);
                }
            } else {
                crate::postprocess::print_diagnostics(&diagnostics, diagnostic_mode, pack.as_ref());
                eprintln!("compilation failed");
            }
            crate::exit_status::exit_for_compile_failure(&diagnostics);
        }
    }
}

/// Prepare a package once on the host-only bridge: host-tensor and `@ cli` packages run natively
/// on CLIF JIT, while programs with reachable compute kernels signal [`HostJitOutcome::RequiresDevicePlugin`].
pub(super) fn run_clif_jit_host_only(
    config: &radix::module::driver::Config,
    input: &Path,
    program_args: &[String],
    route: HostRoute<'_>,
    package_prep: bool,
) -> HostJitOutcome {
    let input_path = crate::package::absolutize_path(input);
    let mut host = radix_mir_values::StdioHost::with_argumenta(program_args.to_vec());
    let args = program_args.to_vec();
    let outcome = radix::program::mir::with_prepared_host_package_mir_with_timing(
        config,
        &input_path,
        &mut host,
        &crate::package::mir::faber_mir_seams(),
        |prepared, lowered, _host| {
            let validated = &lowered.validated;
            let interner = &lowered.interner;
            if let HostRoute::Explicit { route_timing, .. } = &route {
                route_timing.set(Some(prepared.timing));
            }
            let has_kernels = crate::package::mir::lowered_declares_kernels(lowered)
                && has_reachable_kernels(validated, lowered);
            if matches!(&route, HostRoute::Explicit { stats: true, .. })
                && (has_kernels || has_host_tensors(validated))
            {
                return Ok(HostJitOutcome::Refused(vec![
                    crate::engine_route::host_interpreter_diagnostic(
                        &crate::engine_route::HostFallback::Stats,
                    ),
                ]));
            }
            if has_kernels {
                return Ok(HostJitOutcome::RequiresDevicePlugin);
            }
            let host_tensors = has_host_tensors(validated);
            if !package_prep && !host_tensors {
                if !route.allow_direct_host() {
                    return Ok(HostJitOutcome::KernelFree);
                }
                return Ok(run_bound_plain_host(
                    &input_path,
                    validated,
                    interner,
                    &prepared.analysis_diagnostics,
                    prepared.cli_exit_code,
                    &args,
                    &route,
                ));
            }
            if host_tensors {
                return Ok(run_bound_host_tensors(
                    &input_path,
                    validated,
                    interner,
                    prepared.cli_exit_code,
                    &args,
                    &route,
                ));
            }
            Ok(run_bound_cli_host(
                &input_path,
                validated,
                interner,
                prepared.cli_exit_code,
                &args,
                &route,
            ))
        },
    );
    match outcome {
        Ok(outcome) => outcome,
        Err(diagnostics) => HostJitOutcome::PrepareFailed(diagnostics),
    }
}

/// Name a whole-tensor method when the host-only emitter reports its unsupported runtime call.
/// The capability pre-pass records the intrinsic in the refusal shape, so unrelated CLIF subset
/// failures retain their original diagnostic.
pub fn clif_jit_host_tensor_emission_refusal(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    error: &radix_mir_clif::ClifError,
) -> Diagnostic {
    let method_shape = match error.shape.as_str() {
        shape if shape.contains("TensorMatMul") => Some("TensorMatMul"),
        shape if shape.contains("TensorMean") => Some("TensorMean"),
        _ => None,
    };
    let named_not_yet = error.category == radix_mir_clif::capability::SLUG_CLIF_SUBSET
        || (error.category.starts_with("clif_") && error.category.ends_with("_not_yet"));
    if named_not_yet
        && let Some(method_shape) = method_shape
        && let Some(diagnostic) =
            clif_jit_tensor_method_diagnostic(input, validated, Some(method_shape))
    {
        return diagnostic;
    }
    clif_refusal_diagnostic(input, error)
}

/// Build a target-specific diagnostic for an unsupported whole-tensor operation. When
/// `expected_shape` is set, only the operation named by the emitter's refusal is considered.
pub fn clif_jit_tensor_method_diagnostic(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    expected_shape: Option<&str>,
) -> Option<Diagnostic> {
    let types = validated.validation().types.as_table();
    let operation = validated
        .program()
        .functions
        .iter()
        .flat_map(|function| &function.blocks)
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            match call.intrinsic {
                radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMatMul)
                    if expected_shape.is_none_or(|shape| shape == "TensorMatMul")
                        && matches!(
                            types.get(call.return_ty.semantic_id()),
                            radix_types::Type::Tensor(element, _)
                                if matches!(
                                    types.get(*element),
                                    radix_types::Type::SizedNumeric(
                                        radix_types::Primitive::Float,
                                        radix_types::NumericWidth::F32,
                                    )
                                )
                        ) =>
                {
                    Some((
                        "matmul",
                        "TensorMatMul",
                        "clif_jit_tensor_matmul_unsupported",
                    ))
                }
                radix_mir::MirIntrinsic::Collection(radix_mir::MirCollectionOp::TensorMean)
                    if expected_shape.is_none_or(|shape| shape == "TensorMean")
                        && matches!(
                            types.get(call.return_ty.semantic_id()),
                            radix_types::Type::SizedNumeric(
                                radix_types::Primitive::Float,
                                radix_types::NumericWidth::F32,
                            )
                        ) =>
                {
                    Some(("mean", "TensorMean", "clif_jit_tensor_mean_unsupported"))
                }
                _ => None,
            }
        })?;
    let (method, shape, issue) = operation;
    Some(
        Diagnostic::codegen_error(&format!(
            "clif-jit does not support tensor {method} on its current execution route"
        ))
        .with_arg("issue", issue.to_owned())
        .with_arg("category", format!("tensor {method}"))
        .with_arg("shape", shape.to_owned())
        .with_arg(
            "detail",
            format!("the selected clif-jit image has no tensor {method} facility"),
        )
        .with_file(input.display().to_string()),
    )
}

/// A constant CLI status is only expressible when the entry itself returns the status; otherwise
/// the JIT's zero return would drop it silently, so a nonzero status with a non-integer entry is
/// refused by name.
pub fn constant_status_refusal(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    exit_code: Option<i32>,
) -> Option<Diagnostic> {
    exit_code.filter(|code| *code != 0).and_then(|_| {
        let types = validated.validation().types.as_table();
        let entry_returns_status =
            radix_mir::names::MirNames::new(validated.program(), types, interner)
                .explicit_entry_function()
                .is_some_and(|function| {
                    matches!(
                        types.get(function.return_ty.semantic_id()),
                        radix_types::Type::Primitive(
                            radix_types::Primitive::Int | radix_types::Primitive::Signed
                        ) | radix_types::Type::SizedNumeric(radix_types::Primitive::Int, _)
                    )
                });
        (!entry_returns_status).then(|| {
            radix::program::mir::mir_diag(
                input,
                "a constant CLI exit status with a non-integer entry is not carried by the \
                 clif-jit device route",
            )
        })
    })
}

/// Uncalled compute declarations need neither a session nor a native executor. Use the same
/// conservative static call edges as host capability checking, including function constants.
///
/// A unit with no entry has no call edges to follow: a kernel there is reachable only as a
/// device candidate, one the metadata admits as a public entry. A library whose kernels are all
/// private helpers has nothing for a device to launch.
pub fn has_reachable_kernels(
    validated: &radix_mir::ValidatedMir<'_>,
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
) -> bool {
    let interner = validated
        .validation()
        .interner
        .as_interner()
        .unwrap_or(&lowered.interner);
    let types = validated.validation().types.as_table();
    let names = radix_mir::names::MirNames::new(validated.program(), types, interner);
    let Some(entry) = names.explicit_entry_function() else {
        return validated.program().functions.iter().any(|function| {
            function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                && lowered
                    .device_function_metadata
                    .get(&function.id)
                    .is_some_and(|row| row.entry_role() == Some(radix_mir::MirDeviceRole::Kernel))
        });
    };
    let reachable = radix_mir_clif::capability::reachable_from(validated.program(), Some(entry.id));
    validated.program().functions.iter().any(|function| {
        reachable.contains(&function.id)
            && function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
    })
}

/// Whether kernel-free MIR constructs a tensor that needs the host bridge.
pub fn has_host_tensors(validated: &radix_mir::ValidatedMir<'_>) -> bool {
    has_host_tensors_in(validated, None)
}

/// [`has_host_tensors`] restricted to the functions in `reachable`, or the whole program for
/// `None`: a test case needs the bridge only for tensors its own body can reach.
pub fn has_host_tensors_in(
    validated: &radix_mir::ValidatedMir<'_>,
    reachable: Option<&handroll::FxHashSet<MirFunctionId>>,
) -> bool {
    let types = validated.validation().types.as_table();
    validated.program().functions.iter().any(|function| {
        if reachable.is_some_and(|set| !set.contains(&function.id)) {
            return false;
        }
        let tensor_parameter = function.params.iter().any(|parameter| {
            matches!(
                types.get(parameter.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        let tensor_local = function.locals.iter().any(|local| {
            matches!(
                types.get(local.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        let tensor_temp = function.temps.iter().any(|temp| {
            matches!(
                types.get(temp.ty.semantic_id()),
                radix_types::Type::Tensor(..) | radix_types::Type::Sparse(..)
            )
        });
        tensor_parameter
            || tensor_local
            || tensor_temp
            || function.blocks.iter().any(|block| {
                block
                    .statements
                    .iter()
                    .any(|statement| match &statement.kind {
                        radix_mir::MirStatementKind::Construct { aggregate, .. } => {
                            matches!(
                                aggregate.kind,
                                radix_mir::MirAggregateKind::Tensor
                                    | radix_mir::MirAggregateKind::SparseTensor
                            )
                        }
                        radix_mir::MirStatementKind::RuntimeCall { call, .. } => matches!(
                            call.intrinsic,
                            radix_mir::MirIntrinsic::TensorShapeCheck(_)
                                | radix_mir::MirIntrinsic::TensorShapeSize(_)
                                | radix_mir::MirIntrinsic::Collection(
                                    radix_mir::MirCollectionOp::TensorCreate
                                        | radix_mir::MirCollectionOp::TensorFlatten
                                        | radix_mir::MirCollectionOp::TensorFromFlat
                                        | radix_mir::MirCollectionOp::TensorGet
                                        | radix_mir::MirCollectionOp::TensorSet
                                        | radix_mir::MirCollectionOp::TensorShape
                                )
                        ),
                        _ => false,
                    })
            })
    })
}

/// Whether the unit has no explicit entry function.
pub fn has_no_entry(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) -> bool {
    radix_mir::names::MirNames::new(
        validated.program(),
        validated.validation().types.as_table(),
        interner,
    )
    .explicit_entry_function()
    .is_none()
}

/// Compile and run a kernel-free, tensor-free host program directly from its
/// already-validated MIR in one pass, avoiding a second package analysis and
/// second MIR lowering.
fn run_bound_plain_host(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    analysis_diagnostics: &[Diagnostic],
    exit_code: Option<i32>,
    args: &[String],
    route: &HostRoute<'_>,
) -> HostJitOutcome {
    if let Some(refusal) = constant_status_refusal(input, validated, interner, exit_code) {
        return HostJitOutcome::HostDeclined(vec![refusal]);
    }
    let program = match radix_mir_clif::emit_jit(
        validated,
        interner,
        &crate::package::clif_std::runtime_symbols(),
    ) {
        Ok(program) => program,
        Err(error) => {
            return HostJitOutcome::HostDeclined(vec![clif_refusal_diagnostic(input, &error)]);
        }
    };
    let image = radix::module::ClifJitOutput { program };
    if matches!(
        route,
        HostRoute::Explicit { .. }
            | HostRoute::Default {
                banner: super::clif_jit::EngineBanner::Show,
                ..
            }
    ) {
        eprintln!("engine: clif-jit");
    }
    if let HostRoute::Explicit {
        rendering,
        diagnostic_policy,
        ..
    } = route
    {
        print_accepted_diagnostics(
            analysis_diagnostics.to_vec(),
            diagnostic_policy,
            rendering.mode,
            rendering.pack.as_ref(),
        );
    }
    if let HostRoute::Default {
        debug_note: true, ..
    } = route
    {
        eprintln!("debug: engine: clif-jit (default)");
    }
    route.release_staged_cleanup();
    run_host_image(&image, args)
}

/// Compile and run a kernel-free tensor program against the host tensor bridge.
fn run_bound_host_tensors(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    exit_code: Option<i32>,
    args: &[String],
    route: &HostRoute<'_>,
) -> HostJitOutcome {
    if let Some(refusal) = constant_status_refusal(input, validated, interner, exit_code) {
        return HostJitOutcome::HostDeclined(vec![refusal]);
    }
    if matches!(route, HostRoute::Default { .. }) && has_no_entry(validated, interner) {
        return HostJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]);
    }
    let mut symbols = crate::package::clif_std::runtime_symbols();
    symbols.extend(bridge_symbols());
    let device_route = radix_mir_clif::capability::DeviceRoute::default();
    let program =
        match radix_mir_clif::emit_jit_with_device(validated, interner, &symbols, &device_route) {
            Ok(program) => program,
            Err(error) => {
                return HostJitOutcome::HostDeclined(vec![clif_jit_host_tensor_emission_refusal(
                    input, validated, &error,
                )]);
            }
        };
    if matches!(
        route,
        HostRoute::Explicit { .. }
            | HostRoute::Default {
                banner: super::clif_jit::EngineBanner::Show,
                ..
            }
    ) {
        eprintln!("engine: clif-jit");
    }
    if let HostRoute::Default {
        debug_note: true, ..
    } = route
    {
        eprintln!("debug: engine: clif-jit (default, host tensor bridge)");
    }
    install_host_tensors_with_record_specs(
        validated,
        interner,
        args.to_vec(),
        input.to_path_buf(),
        route.rendering().clone(),
    );
    route.release_staged_cleanup();
    run_device_image(&radix::module::ClifJitOutput { program }, args)
}

/// The host-only half of a kernel-free program that needs package preparation (`@ cli` or sibling
/// imports), JIT-compiled with no device session.
fn run_bound_cli_host(
    input: &Path,
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    exit_code: Option<i32>,
    args: &[String],
    route: &HostRoute<'_>,
) -> HostJitOutcome {
    if let Some(refusal) = constant_status_refusal(input, validated, interner, exit_code) {
        return HostJitOutcome::HostDeclined(vec![refusal]);
    }
    if matches!(&route, HostRoute::Default { .. }) && has_no_entry(validated, interner) {
        return HostJitOutcome::Failed(vec![radix::program::mir::mir_diag(
            input,
            radix_mir::names::NO_ENTRY_FUNCTION,
        )]);
    }
    let program = match radix_mir_clif::emit_jit(
        validated,
        interner,
        &crate::package::clif_std::runtime_symbols(),
    ) {
        Ok(program) => program,
        Err(error) => {
            return HostJitOutcome::HostDeclined(vec![clif_refusal_diagnostic(input, &error)]);
        }
    };
    let image = radix::module::ClifJitOutput { program };
    if matches!(
        &route,
        HostRoute::Explicit { .. }
            | HostRoute::Default {
                banner: super::clif_jit::EngineBanner::Show,
                ..
            }
    ) {
        eprintln!("engine: clif-jit");
    }
    if let HostRoute::Default {
        debug_note: true, ..
    } = &route
    {
        eprintln!("debug: engine: clif-jit (default)");
    }
    route.release_staged_cleanup();
    run_device_image(&image, args)
}

/// Render one Cranelift emission refusal with the driver's codegen envelope.
pub fn clif_refusal_diagnostic(input: &Path, error: &radix_mir_clif::ClifError) -> Diagnostic {
    Diagnostic::codegen_error(&error.message)
        .with_arg("issue", error.category.clone())
        .with_arg("category", error.category.clone())
        .with_arg("shape", error.shape.clone())
        .with_arg("detail", error.detail.clone())
        .with_file(input.display().to_string())
}

/// Optional lifecycle hooks supplied by an external device-session bridge (`faber-device-cli`).
pub trait DeviceBridgeHooks {
    /// Invoked inside `fail_run` before tearing down the host tensor registry and exiting.
    fn on_fail(&mut self, arena: *const Arena, exit_status: i32);
    /// Invoked inside `trap` before tearing down the bridge.
    fn on_trap(&mut self, arena: *const Arena);
    /// Invoked when the thread-local bridge is torn down before process exit.
    fn on_teardown(&mut self);
}

/// Bridge state for one JIT run: the host tensor registry, root stack, and optional device hooks.
struct BridgeState {
    /// The tensors generated code holds by handle. A handle is freed once no root frame names it
    /// and it is not pinned, so the registry follows the tensors the program still uses.
    tensors: TensorRegistry,
    /// The frames generated code publishes its handles in.
    roots: RootStack,
    /// Program arguments captured for the `processus::argv` provider symbol.
    args: Vec<String>,
    /// Print the registry's counters when the session finishes (`--debug`).
    report: bool,
    /// The entry the run executes, which a device failure diagnostic names.
    input: PathBuf,
    /// How a device failure is rendered.
    rendering: FailureRendering,
    /// The `(expected, actual)` element counts of the latest flat list that did not fill its
    /// tensor shape, read back by generated code to word the conversion failure.
    flat_failure: Option<(usize, usize)>,
    /// The latest compact field view validation failure, read back on the zero-handle branch.
    compact_field_failure: Option<&'static str>,
    /// The latest masked field view validation failure, read back on the zero-status branch.
    masked_field_failure: Option<&'static str>,
    /// The message of the latest checked integer narrowing's out-of-range cell, read back by
    /// generated code to word the conversion failure.
    narrow_failure: Option<String>,
    /// Dispatch-value metadata for genus and register-vector arguments.
    value_specs: DispatchValueSpecs,
    /// Optional device-session lifecycle hooks installed by `faber-device-cli`.
    device_hooks: Option<Box<dyn DeviceBridgeHooks>>,
}

#[derive(Clone, PartialEq, Eq)]
pub(super) enum GenusFieldKind {
    Scalar {
        cell_tag: i32,
    },
    Vector {
        lane_tag: i32,
        lanes: usize,
    },
    Array {
        lane_tag: i32,
        len: usize,
    },
    Struct(radix_types::TypeId),
    Optional {
        tag: i32,
        inner: Box<GenusFieldKind>,
    },
}

/// One dispatch target's by-value struct parameter: its definition and declaration-ordered
/// fields with the ABI cell tag and structural carrier each field carries, so the bridge can
/// rebuild the runner struct value from a runtime record handle and encode mutable structs back.
#[derive(Clone, PartialEq, Eq)]
struct GenusCellSpec {
    /// The struct definition the rebuilt value names.
    def: radix::module::hir::DefId,
    /// Struct display name for writing back records across the bridge.
    name: String,
    /// Declaration-ordered `(field, cell tag)` pairs.
    fields: Vec<(radix::module::lexer::Symbol, i32)>,
    /// Declaration-ordered resolved field names matching `fields`.
    field_names: Vec<String>,
    /// Declaration-ordered structural field kinds matching `fields`.
    field_kinds: Vec<GenusFieldKind>,
}

/// The scalar lane tag and fixed width of a by-value vector dispatch parameter.
struct VectorParamSpec {
    /// Runtime tag carried by each packed lane cell.
    lane_tag: i32,
    /// Declared lane count.
    lanes: usize,
}

#[derive(Default)]
pub struct DispatchValueSpecs {
    /// By-value struct parameters keyed by function id and non-lane parameter position.
    genus: std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>>,
    /// Unambiguous schemas keyed by definition for struct-valued results.
    genus_defs: handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    /// Specialized schemas for nested values.
    genus_schemas: handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    /// By-value register-vector parameters keyed by function id and non-lane parameter position.
    vectors: std::collections::BTreeMap<u32, Vec<Option<VectorParamSpec>>>,
    /// Fixed record layouts keyed by semantic type id, plus cell schemas keyed by definition.
    record_layouts: handroll::FxHashMap<radix_types::TypeId, Arc<RecordLayout>>,
    record_cells: handroll::FxHashMap<radix::module::hir::DefId, RecordCellSpec>,
}

#[derive(Clone)]
struct RecordCellSpec {
    def: radix::module::hir::DefId,
    name: String,
    fields: Vec<(radix::module::lexer::Symbol, String, FieldCell)>,
}

#[derive(Clone, Copy)]
enum FieldCell {
    Scalar(i32),
    Array { lane_tag: i32, len: usize },
}

/// The ABI cell tag a scalar/tensor struct field's carrier uses, mirroring the generator's
/// `cell_tag`: narrow floats carry the width-preserving tag, every scalar integer width the
/// widened int tag, and tensors `TAG_TENSOR`.
fn genus_field_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let ty = peel_genus_aliases(table, ty.semantic_id());
    let tag = match table.get(ty) {
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32) => abi::TAG_FLOAT32,
        Type::SizedNumeric(Primitive::Float, NumericWidth::F64)
        | Type::Primitive(Primitive::Float) => abi::TAG_FLOAT,
        Type::Primitive(Primitive::Int | Primitive::Signed)
        | Type::SizedNumeric(Primitive::Int, _)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_) => abi::TAG_INT,
        Type::Primitive(Primitive::Bool) => abi::TAG_BOOL,
        Type::Primitive(Primitive::String) => abi::TAG_TEXT,
        Type::Tensor(..) => abi::TAG_TENSOR,
        _ => return None,
    };
    i32::try_from(tag).ok()
}

/// Record-tensor cells use the CLIF value carrier: floats narrower than binary64 arrive as
/// binary32, while all other fields keep the ordinary genus field tag.
fn record_field_cell_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    let narrow_float = matches!(
        table.get(resolved),
        Type::SizedNumeric(Primitive::Float, width)
            | Type::PolicyFloat(_, width)
            | Type::RangedFloat { width, .. }
            if *width != NumericWidth::F64
    );
    if narrow_float {
        i32::try_from(abi::TAG_FLOAT32).ok()
    } else {
        genus_field_tag(ty, table)
    }
}

/// Exact runtime cell carrier tag for bridge value decoding/writeback (distinguishing `u64`
/// unsigned carriers via `TAG_U64`).
fn genus_carrier_tag(ty: MirType, table: &radix_types::TypeTable) -> Option<i32> {
    use radix_types::{NumericWidth, Primitive, Type};
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    if matches!(
        table.get(resolved),
        Type::SizedNumeric(Primitive::Int, NumericWidth::U64)
            | Type::ModularWord(NumericWidth::U64)
            | Type::SaturatingWord(NumericWidth::U64)
    ) {
        return i32::try_from(abi::TAG_U64).ok();
    }
    genus_field_tag(ty, table)
}

fn peel_genus_aliases(
    table: &radix_types::TypeTable,
    mut ty: radix_types::TypeId,
) -> radix_types::TypeId {
    while let radix_types::Type::Alias(_, inner) = table.get(ty) {
        ty = *inner;
    }
    ty
}

fn genus_field_tag_and_kind(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    ty: MirType,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    visiting: &mut handroll::FxHashSet<radix::module::hir::DefId>,
) -> Option<(i32, GenusFieldKind)> {
    use radix_types::{IndexExpr, Type};
    let table = validated.validation().types.as_table();
    if let Some(tag) = genus_field_tag(ty, table) {
        let cell_tag = genus_carrier_tag(ty, table)?;
        return Some((tag, GenusFieldKind::Scalar { cell_tag }));
    }
    let resolved = peel_genus_aliases(table, ty.semantic_id());
    match table.get(resolved) {
        Type::Vector(element, width) => {
            let lanes = match table.get_index(*width) {
                IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                _ => None,
            }?;
            let lane_tag = genus_carrier_tag(MirType::semantic(*element), table)?;
            let list_tag = i32::try_from(abi::TAG_LIST).ok()?;
            Some((list_tag, GenusFieldKind::Vector { lane_tag, lanes }))
        }
        Type::BoundedArray { element, capacity } => {
            let len = match table.get_index(*capacity) {
                IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                _ => None,
            }?;
            let lane_tag = genus_carrier_tag(MirType::semantic(*element), table)?;
            let list_tag = i32::try_from(abi::TAG_LIST).ok()?;
            Some((list_tag, GenusFieldKind::Array { lane_tag, len }))
        }
        Type::Struct(_) | Type::Applied(..) => {
            build_struct_genus_spec(validated, interner, ty, genus_defs, genus_schemas, visiting)?;
            let struct_tag = i32::try_from(abi::TAG_STRUCT).ok()?;
            Some((struct_tag, GenusFieldKind::Struct(resolved)))
        }
        Type::Option(inner) => {
            let (tag, inner_kind) = genus_field_tag_and_kind(
                validated,
                interner,
                MirType::semantic(*inner),
                genus_defs,
                genus_schemas,
                visiting,
            )?;
            let opt_tag = i32::try_from(abi::TAG_OPT).ok()?;
            Some((
                opt_tag,
                GenusFieldKind::Optional {
                    tag,
                    inner: Box::new(inner_kind),
                },
            ))
        }
        _ => None,
    }
}

fn build_struct_genus_spec(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    ty: MirType,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
    visiting: &mut handroll::FxHashSet<radix::module::hir::DefId>,
) -> Option<GenusCellSpec> {
    let applied = radix_mir::class_param::applied_class_of_type(ty, validated.validation())?;
    let def = applied.def_id;
    if !visiting.insert(def) {
        return None;
    }
    let context = validated.validation();
    let Some(instantiated_fields) =
        radix_mir::class_param::applied_class_field_types(applied, context)
    else {
        visiting.remove(&def);
        return None;
    };
    let mut fields = Vec::with_capacity(instantiated_fields.len());
    let mut field_names = Vec::with_capacity(instantiated_fields.len());
    let mut field_kinds = Vec::with_capacity(instantiated_fields.len());
    for (field, ty) in instantiated_fields {
        let Some((tag, kind)) =
            genus_field_tag_and_kind(validated, interner, ty, genus_defs, genus_schemas, visiting)
        else {
            visiting.remove(&def);
            return None;
        };
        fields.push((field, tag));
        field_names.push(
            interner
                .map(|interner| interner.resolve(field).to_owned())
                .unwrap_or_default(),
        );
        field_kinds.push(kind);
    }
    visiting.remove(&def);
    let name = context
        .display_names
        .get(&def)
        .cloned()
        .unwrap_or_else(|| format!("def{}", def.0));
    let spec = GenusCellSpec {
        def,
        name,
        fields,
        field_names,
        field_kinds,
    };
    let key = peel_genus_aliases(context.types.as_table(), ty.semantic_id());
    genus_schemas.insert(key, spec.clone());
    // Once specializations disagree, never restore a definition-only fallback merely
    // because a later parameter happens to match one of them.
    if genus_schemas
        .values()
        .any(|other| other.def == def && other != &spec)
    {
        genus_defs.remove(&def);
    } else {
        genus_defs.insert(def, spec.clone());
    }
    Some(spec)
}

/// Collect packed dense row layouts and host cell schemas for every struct element type of a
/// tensor in the program. Structs with `f16`/`bf16` fields register a [`RecordCellSpec`] using
/// the binary32 carrier; vector/bits fields still omit the cell spec. Each resolved struct keeps
/// its [`RecordLayout`] so `raw -> tensor<Struct, [...]>` byte reinterpretation works.
fn record_tensor_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) -> (
    handroll::FxHashMap<radix_types::TypeId, Arc<RecordLayout>>,
    handroll::FxHashMap<radix::module::hir::DefId, RecordCellSpec>,
) {
    use radix_types::{IndexExpr, Type};
    let context = validated.validation();
    let table = context.types.as_table();
    let mut layouts = handroll::FxHashMap::default();
    let mut cells = handroll::FxHashMap::default();
    for ty in table.types() {
        let Type::Tensor(element, _) = ty else {
            continue;
        };
        let resolved = peel_genus_aliases(table, *element);
        if !matches!(table.get(resolved), Type::Struct(_)) {
            continue;
        }
        let Ok(layout) = RecordLayout::resolve(*element, context) else {
            continue;
        };
        let def = layout.def();
        layouts.insert(*element, Arc::new(layout));
        let Some(order) = context.struct_field_order.get(&def) else {
            continue;
        };
        let Some(fields) = context.struct_fields.get(&def) else {
            continue;
        };
        let mut cell_fields = Vec::with_capacity(order.len());
        let mut valid = true;
        for &field in order {
            let Some(&field_ty) = fields.get(&field) else {
                valid = false;
                break;
            };
            let value_ty = peel_genus_aliases(table, field_ty.semantic_id());
            let field_cell = match table.get(value_ty) {
                Type::BoundedArray { element, capacity } => {
                    let len = match table.get_index(*capacity) {
                        IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                        _ => None,
                    };
                    len.zip(record_field_cell_tag(MirType::semantic(*element), table))
                        .map(|(len, lane_tag)| FieldCell::Array { lane_tag, len })
                }
                _ => record_field_cell_tag(field_ty, table).map(FieldCell::Scalar),
            };
            let Some(field_cell) = field_cell else {
                valid = false;
                break;
            };
            cell_fields.push((field, interner.resolve(field).to_owned(), field_cell));
        }
        if !valid || cell_fields.len() != order.len() {
            continue;
        }
        let name = context
            .display_names
            .get(&def)
            .cloned()
            .unwrap_or_else(|| format!("def{}", def.0));
        cells.insert(
            def,
            RecordCellSpec {
                def,
                name,
                fields: cell_fields,
            },
        );
    }
    (layouts, cells)
}

pub fn build_dispatch_value_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> DispatchValueSpecs {
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    let mut genus_defs = handroll::FxHashMap::default();
    let mut genus_schemas = handroll::FxHashMap::default();
    let genus = genus_cell_specs_with_defs(
        validated,
        Some(interner),
        targets,
        &mut genus_defs,
        &mut genus_schemas,
    );
    DispatchValueSpecs {
        genus,
        genus_defs,
        genus_schemas,
        vectors: vector_param_specs(validated, targets),
        record_layouts,
        record_cells,
    }
}

#[allow(dead_code)]
fn genus_cell_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>> {
    let mut genus_defs = handroll::FxHashMap::default();
    genus_cell_specs_with_defs(
        validated,
        None,
        targets,
        &mut genus_defs,
        &mut handroll::FxHashMap::default(),
    )
}

fn genus_cell_specs_with_defs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: Option<&radix::module::lexer::Interner>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
    genus_defs: &mut handroll::FxHashMap<radix::module::hir::DefId, GenusCellSpec>,
    genus_schemas: &mut handroll::FxHashMap<radix_types::TypeId, GenusCellSpec>,
) -> std::collections::BTreeMap<u32, Vec<Option<GenusCellSpec>>> {
    use radix_mir::MirParamMode;
    let mut specs = std::collections::BTreeMap::new();
    let mut visiting = handroll::FxHashSet::default();
    for function in &validated.program().functions {
        if !targets.contains(&function.id) {
            continue;
        }
        let params = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        let mut row = Vec::with_capacity(params.len());
        let mut any = false;
        for param in &params {
            visiting.clear();
            // A failed outer schema may already have registered nested schemas. Do not let
            // those partial registrations reject a later, otherwise valid specialization.
            let mut candidate_defs = genus_defs.clone();
            let mut candidate_schemas = genus_schemas.clone();
            let spec = build_struct_genus_spec(
                validated,
                interner,
                param.ty,
                &mut candidate_defs,
                &mut candidate_schemas,
                &mut visiting,
            );
            if spec.is_some() {
                *genus_defs = candidate_defs;
                *genus_schemas = candidate_schemas;
            }
            any |= spec.is_some();
            row.push(spec);
        }
        if any {
            specs.insert(function.id.0, row);
        }
    }
    specs
}

/// Collect by-value vector parameter layouts for dispatch targets. Unsupported lane types or
/// dynamic widths have no metadata, so a matching list-tag call fails closed at the bridge.
fn vector_param_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    targets: &handroll::FxHashSet<radix_mir::MirFunctionId>,
) -> std::collections::BTreeMap<u32, Vec<Option<VectorParamSpec>>> {
    use radix_mir::MirParamMode;
    use radix_types::{IndexExpr, Type};
    let table = validated.validation().types.as_table();
    let mut specs = std::collections::BTreeMap::new();
    for function in &validated.program().functions {
        if !targets.contains(&function.id) {
            continue;
        }
        let params = function
            .params
            .iter()
            .filter(|param| param.mode != MirParamMode::Lane)
            .collect::<Vec<_>>();
        let mut row = Vec::with_capacity(params.len());
        let mut any = false;
        for param in params {
            let spec = match table.get(param.ty.semantic_id()) {
                Type::Vector(element, width) => {
                    let lanes = match table.get_index(*width) {
                        IndexExpr::Literal(count) => usize::try_from(*count).ok(),
                        _ => None,
                    };
                    lanes
                        .zip(genus_field_tag(MirType::semantic(*element), table))
                        .map(|(lanes, lane_tag)| VectorParamSpec { lane_tag, lanes })
                }
                _ => None,
            };
            any |= spec.is_some();
            row.push(spec);
        }
        if any {
            specs.insert(function.id.0, row);
        }
    }
    specs
}

thread_local! {
    /// Installed by [`install`] before the JIT image runs; taken back by [`clear`].
    static BRIDGE: RefCell<Option<BridgeState>> = const { RefCell::new(None) };
}

/// Install the host tensor bridge with optional device-session lifecycle hooks (`faber-device-cli`).
pub fn install_device_host_bridge(
    args: Vec<String>,
    report: bool,
    input: PathBuf,
    rendering: FailureRendering,
    specs: DispatchValueSpecs,
    device_hooks: Option<Box<dyn DeviceBridgeHooks>>,
) {
    BRIDGE.with(|bridge| {
        *bridge.borrow_mut() = Some(BridgeState {
            tensors: TensorRegistry::new(),
            roots: RootStack::new(),
            args,
            report,
            input,
            rendering,
            flat_failure: None,
            compact_field_failure: None,
            masked_field_failure: None,
            narrow_failure: None,
            value_specs: specs,
            device_hooks,
        });
    });
}

/// Install the host tensor bridge with record tensor specs for kernel-free tensor programs.
pub fn install_host_tensors_with_record_specs(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
    args: Vec<String>,
    input: PathBuf,
    rendering: FailureRendering,
) {
    let (record_layouts, record_cells) = record_tensor_specs(validated, interner);
    install_device_host_bridge(
        args,
        false,
        input,
        rendering,
        DispatchValueSpecs {
            record_layouts,
            record_cells,
            ..DispatchValueSpecs::default()
        },
        None,
    );
}

/// Install the host tensor bridge without a device session.
pub(super) fn install_public_host_tensors(
    validated: &radix_mir::ValidatedMir<'_>,
    interner: &radix::module::lexer::Interner,
) {
    install_host_tensors_with_record_specs(
        validated,
        interner,
        Vec::new(),
        PathBuf::new(),
        FailureRendering {
            mode: radix::services::DiagnosticMode::Diagnostics,
            pack: None,
        },
    );
}

#[cfg(test)]
fn install_host_tensors(args: Vec<String>, input: PathBuf, rendering: FailureRendering) {
    install_device_host_bridge(
        args,
        false,
        input,
        rendering,
        DispatchValueSpecs::default(),
        None,
    );
}

/// Core host-tensor and root-frame bridge symbols (without `STEP_ENTRY`, `DEVICE_FLUSH`,
/// `DEVICE_FINISH`, `DEVICE_CALL`, `DEVICE_TRY_CALL`, or `DEVICE_BLOCK_*`).
///
/// External device runtimes (`faber-device-cli`) extend this slice with their own session-aware
/// dispatch, flush, finish, step-count, and handled-block symbols.
pub fn host_tensor_bridge_symbols() -> Vec<(&'static str, *const u8)> {
    let mut symbols = vec![
        (device::TENSOR_CREATE.name, tensor_create as *const u8),
        (device::TENSOR_STORE.name, tensor_store as *const u8),
        (
            device::TENSOR_CREATE_LANES.name,
            tensor_create_lanes as *const u8,
        ),
        (device::TENSOR_EMPTY.name, tensor_empty as *const u8),
        (device::BYTE_VIEW_TENSOR.name, byte_view_tensor as *const u8),
        (
            device::TENSOR_FROM_BYTES.name,
            tensor_from_bytes as *const u8,
        ),
        (
            device::TENSOR_FROM_RECORD_BYTES.name,
            tensor_from_record_bytes as *const u8,
        ),
        (device::TENSOR_FROM_FLAT.name, tensor_from_flat as *const u8),
        (
            device::TENSOR_FROM_FLAT_RECORD.name,
            tensor_from_flat_record as *const u8,
        ),
        (
            device::TENSOR_FROM_FLAT_LANES.name,
            tensor_from_flat_lanes as *const u8,
        ),
        (
            device::TENSOR_FLAT_FAILURE.name,
            tensor_flat_failure as *const u8,
        ),
        (
            device::TENSOR_NARROW_CHECKED.name,
            tensor_narrow_checked as *const u8,
        ),
        (
            device::TENSOR_NARROW_FAILURE.name,
            tensor_narrow_failure as *const u8,
        ),
        (device::TENSOR_FLATTEN.name, tensor_flatten as *const u8),
        (device::TENSOR_TO_BYTES.name, tensor_to_bytes as *const u8),
        (
            device::TENSOR_TO_PACKED_BYTES.name,
            tensor_to_packed_bytes as *const u8,
        ),
        (
            device::PACKED_TENSOR_TO_WORDS.name,
            packed_tensor_to_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_WORDS.name,
            packed_tensor_from_words as *const u8,
        ),
        (
            device::PACKED_TENSOR_TO_BYTES.name,
            packed_tensor_to_bytes as *const u8,
        ),
        (
            device::PACKED_TENSOR_FROM_BYTES.name,
            packed_tensor_from_bytes as *const u8,
        ),
        (device::TENSOR_LENGTH.name, tensor_length as *const u8),
        (device::TENSOR_GET.name, tensor_get as *const u8),
        (device::TENSOR_GET_RANK1.name, tensor_get_rank1 as *const u8),
        (device::TENSOR_INDEX.name, tensor_index as *const u8),
        (
            device::TENSOR_INDEX_UNCHECKED.name,
            tensor_index_unchecked as *const u8,
        ),
        (
            device::TENSOR_UNBACKED_SEED.name,
            cells::tensor_unbacked_seed as *const u8,
        ),
        (device::TENSOR_GET_OPT.name, tensor_get_opt as *const u8),
        (device::TENSOR_SET.name, tensor_set as *const u8),
        (
            device::TENSOR_SET_INDEX_UNCHECKED.name,
            tensor_set_index_unchecked as *const u8,
        ),
        (device::TENSOR_FILL.name, tensor_fill as *const u8),
        (device::TENSOR_FILL_ROW.name, tensor_fill_row as *const u8),
        (device::TENSOR_COPY_INTO.name, tensor_copy_into as *const u8),
        (
            device::TENSOR_SLICE_VIEW_COPY_INTO.name,
            tensor_slice_view_copy_into as *const u8,
        ),
        (device::TENSOR_RESHAPE.name, tensor_reshape as *const u8),
        (device::TENSOR_EXPAND.name, tensor_expand as *const u8),
        (device::TENSOR_SHIFT.name, tensor_shift as *const u8),
        (
            device::TENSOR_LIMES_BUILTIN.name,
            tensor_limes_builtin as *const u8,
        ),
        (
            device::TENSOR_LIMES_CUSTOM.name,
            tensor_limes_custom as *const u8,
        ),
        (device::TENSOR_TRANSPOSE.name, tensor_transpose as *const u8),
        (device::TENSOR_PERMUTE.name, tensor_permute as *const u8),
        (device::TENSOR_MEAN.name, tensor_mean as *const u8),
        (
            device::TENSOR_MATERIALIZE.name,
            tensor_materialize as *const u8,
        ),
        (device::TENSOR_SUM.name, tensor_sum as *const u8),
        (device::TENSOR_EXTREMUM.name, tensor_extremum as *const u8),
        (
            device::SPARSE_NONZERO_COUNT.name,
            sparse_nonzero_count as *const u8,
        ),
        (device::TENSOR_EXTENT.name, tensor_extent as *const u8),
        (device::TENSOR_RANK.name, tensor_rank as *const u8),
        (device::TENSOR_SHAPE.name, tensor_shape as *const u8),
        (device::TENSOR_SLICE_ND.name, tensor_slice_nd as *const u8),
        (device::TENSOR_CONCAT.name, tensor_concat as *const u8),
        (
            device::TENSOR_SLICE_AXIS.name,
            tensor_slice_axis as *const u8,
        ),
        (device::TENSOR_SLICE.name, tensor_slice as *const u8),
        (
            device::TENSOR_SHAPE_CHECK.name,
            tensor_shape_check as *const u8,
        ),
        (
            device::TENSOR_SHAPE_SIZE.name,
            tensor_shape_size as *const u8,
        ),
        (device::FRAME_ENTER.name, frame_enter as *const u8),
        (device::FRAME_LEAVE.name, frame_leave as *const u8),
        (device::TENSOR_LIFT.name, tensor_lift as *const u8),
        (
            device::TENSOR_ARITHMETIC.name,
            tensor_arithmetic as *const u8,
        ),
        (device::TENSOR_SELECT.name, tensor_select as *const u8),
        (device::TENSOR_MATMUL.name, tensor_matmul as *const u8),
        (
            device::TENSOR_SCALED_CONTRACTION.name,
            tensor_scaled_contraction as *const u8,
        ),
        (
            device::TENSOR_ROUTED_CONTRACTION.name,
            tensor_routed_contraction as *const u8,
        ),
        (device::TENSOR_MAP.name, tensor_map as *const u8),
        (device::TENSOR_MAP2.name, tensor_map2 as *const u8),
        (
            device::TENSOR_LDEXP_SCALAR.name,
            tensor_ldexp_scalar as *const u8,
        ),
        (
            device::TENSOR_LDEXP_TENSOR.name,
            tensor_ldexp_tensor as *const u8,
        ),
        (device::TENSOR_FMA.name, tensor_fma as *const u8),
        (device::TENSOR_METHOD.name, tensor_method as *const u8),
        (
            device::TENSOR_ROWS.name,
            tensor_rows::tensor_rows as *const u8,
        ),
        (
            device::TENSOR_TOPK.name,
            tensor_topk::tensor_topk as *const u8,
        ),
        (device::TENSOR_WHOLE_EQ.name, tensor_whole_eq as *const u8),
        (
            device::TENSOR_SHAPED_COMPARE.name,
            tensor_shaped_compare as *const u8,
        ),
        (device::TENSOR_DUPLICATE.name, tensor_duplicate as *const u8),
        (device::TENSOR_PIN.name, tensor_pin as *const u8),
        (device::ENTRY_ARGS.name, entry_args as *const u8),
    ];
    symbols.extend(packed_byte_bridge_symbols());
    symbols.extend(tensor_loop::symbols());
    symbols
}

/// The public host-only bridge symbol family as a JIT runtime-table slice, paired with
/// [`radix_mir_clif::abi::device`] names.
pub(crate) fn bridge_symbols() -> Vec<(&'static str, *const u8)> {
    let mut symbols = host_tensor_bridge_symbols();
    symbols.push((device::STEP_ENTRY.name, step_entry as *const u8));
    symbols.push((device::DEVICE_FLUSH.name, device_flush as *const u8));
    symbols.push((device::DEVICE_FINISH.name, device_finish as *const u8));
    symbols
}

/// Drop the thread-local device bridge (and any installed device-session hooks) before process exit.
pub fn teardown_device_bridge() {
    if BRIDGE
        .try_with(|bridge| {
            if let Ok(mut slot) = bridge.try_borrow_mut()
                && let Some(mut state) = slot.take()
                && let Some(mut hooks) = state.device_hooks.take()
            {
                hooks.on_teardown();
            }
        })
        .is_err()
    {}
}

/// End the run through the runtime trap with the interpreter's own message text.
fn trap(arena: &Arena, message: &str) -> ! {
    if BRIDGE
        .try_with(|bridge| {
            if let Ok(mut slot) = bridge.try_borrow_mut()
                && let Some(state) = slot.as_mut()
                && let Some(hooks) = state.device_hooks.as_mut()
            {
                hooks.on_trap(arena as *const Arena);
            }
        })
        .is_err()
    {}
    teardown_device_bridge();
    let bytes = message.as_bytes();
    // SAFETY: the trap entry point takes readable bytes and never returns.
    unsafe {
        faber_rt_clif::__faber_clif_v1_trap(
            arena as *const Arena,
            bytes.as_ptr(),
            bytes.len() as i64,
        );
    }
}

/// End the run for a runner error the dispatcher or a residency read raised.
#[cfg(test)]
static EDGE_TEST_DIAGNOSTIC: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

fn fail_run(arena: &Arena, state: &mut BridgeState, error: &radix_mir_values::RunnerError) -> ! {
    #[cfg(test)]
    if EDGE_TEST_DIAGNOSTIC.load(std::sync::atomic::Ordering::Relaxed) {
        eprintln!("bridge diagnostic identity: {} {}", error.code, error.issue);
    }
    let is_device_error = error.issue.starts_with("E_DEVICE_");
    if let Some(mut hooks) = state.device_hooks.take() {
        hooks.on_fail(arena as *const Arena, error.exit_status());
    }
    state.tensors = TensorRegistry::new();
    if !is_device_error {
        trap(arena, &error.message);
    }
    let diagnostic = radix::program::mir::mir_diag(&state.input, error.message.clone())
        .with_arg("issue", error.issue.clone())
        .with_arg("code", error.issue.clone())
        .with_arg("detail", error.message.clone())
        .with_arg("exit_status", error.exit_status().to_string())
        .with_arg("runtime_facts", serde_json::json!(error.args).to_string());
    faber_rt_clif::flush_output();
    crate::postprocess::print_diagnostics_or_compact(
        &[diagnostic],
        state.rendering.mode,
        state.rendering.pack.as_ref(),
        |diagnostics| {
            for diagnostic in diagnostics {
                eprintln!("error: {}: {}", error.issue, diagnostic.message);
            }
        },
    );
    std::process::exit(error.exit_status());
}

/// Run one closure against the installed bridge state, or trap when absent.
fn with_bridge<R>(arena: &Arena, body: impl FnOnce(&mut BridgeState) -> R) -> R {
    BRIDGE.with(|bridge| {
        let mut state = bridge.borrow_mut();
        let Some(state) = state.as_mut() else {
            trap(arena, "device bridge is not installed");
        };
        body(state)
    })
}

fn dispatch_argument_value(
    arena: &Arena,
    state: &BridgeState,
    function: MirFunctionId,
    index: usize,
    tag: i32,
    bits: i64,
) -> Value {
    if i64::from(tag) == abi::TAG_STRUCT {
        let spec = state
            .value_specs
            .genus
            .get(&function.0)
            .and_then(|row| row.get(index))
            .and_then(|slot| slot.as_ref())
            .unwrap_or_else(|| trap(arena, "device bridge is missing record cell metadata"));
        return genus_struct_value(arena, state, spec, bits);
    }
    if i64::from(tag) == abi::TAG_LIST
        && let Some(spec) = state
            .value_specs
            .vectors
            .get(&function.0)
            .and_then(|row| row.get(index))
            .and_then(|slot| slot.as_ref())
    {
        // SAFETY: the call's argument list owns this vector lane list for the dispatch.
        let cells = unsafe { list_cells(arena, bits as *mut List) };
        if cells.len() != spec.lanes {
            trap(arena, "device bridge vector lane count");
        }
        let lanes = cells
            .into_iter()
            .map(|(lane_tag, lane_bits)| {
                if lane_tag != spec.lane_tag {
                    trap(arena, "device bridge vector lane tag");
                }
                cell_value(arena, state, lane_tag, lane_bits)
            })
            .collect();
        return Value::Vector(Rc::new(RefCell::new(lanes)));
    }
    cell_value(arena, state, tag, bits)
}

/// A host-only bridge has no queued device work to flush or finish.
unsafe extern "C" fn device_flush(_arena: *const Arena) {}

unsafe extern "C" fn device_finish(_arena: *const Arena) {}

/// Host-only builds do not track device step entries.
unsafe extern "C" fn step_entry(_arena: *const Arena, _function: i64) {}

/// The process argument vector as one fresh list of text cells.
#[unsafe(no_mangle)]
unsafe extern "C" fn entry_args(arena: *const Arena) -> *mut List {
    // SAFETY: the run's root arena pointer, live for the whole call.
    let arena = unsafe { &*arena };
    with_bridge(arena, |state| {
        // A fresh runtime list from the live run arena.
        let list = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
        for argument in &state.args {
            let handle = text_cell(argument.as_bytes());
            // SAFETY: fresh live list handle.
            unsafe { push_cell(arena, list, abi::TAG_TEXT as i32, handle) };
        }
        list
    })
}

#[cfg(test)]
#[path = "clif_device_ad_companion_test.rs"]
mod ad_companion_test;

#[cfg(test)]
#[path = "clif_space_size_witness_test.rs"]
mod space_size_witness_test;

#[cfg(test)]
#[path = "clif_device_fill_jit_test.rs"]
mod fill_jit_test;

#[cfg(test)]
#[path = "clif_device_fill_test.rs"]
mod fill_test;

#[cfg(test)]
#[path = "clif_device_edge_test.rs"]
mod edge_test;

#[cfg(test)]
#[path = "clif_device_edge_jit_test.rs"]
mod clif_device_edge_jit_test;

#[cfg(test)]
#[path = "clif_tensor_rows_test.rs"]
mod tensor_rows_test;

#[cfg(test)]
#[path = "clif_device_narrow_test.rs"]
mod narrow_test;

#[cfg(test)]
#[path = "clif_device_packed_test.rs"]
mod packed_test;

#[cfg(test)]
#[path = "clif_device_matmul_test.rs"]
mod matmul_test;

#[cfg(test)]
#[path = "clif_device_permute_test.rs"]
mod permute_test;

#[cfg(test)]
#[path = "clif_device_log_test.rs"]
mod log_test;

#[cfg(test)]
#[path = "clif_device_test.rs"]
mod tests;

unsafe extern "C" fn tensor_concat(
    arena: *const Arena,
    axis: i64,
    peers_ptr: *const i64,
    peer_count: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena and a valid stack array of peer handles.
    let arena = unsafe { &*arena };
    let Ok(axis) = usize::try_from(axis) else {
        trap(arena, "tensor concat axis must be non-negative");
    };
    let Ok(count) = usize::try_from(peer_count) else {
        trap(arena, "tensor concat peer count must be non-negative");
    };
    let handles = if count == 0 {
        &[]
    } else {
        // SAFETY: `peers_ptr` points to `count` i64 handles in the caller's stack slot.
        unsafe { std::slice::from_raw_parts(peers_ptr, count) }
    };
    with_bridge(arena, |state| {
        collect_if_due(arena, state, handles);
        let peer_rcs: Vec<_> = handles
            .iter()
            .map(|&h| lookup_tensor(arena, state, h))
            .collect();
        let peer_borrows: Vec<_> = peer_rcs.iter().map(|rc| rc.borrow()).collect();
        let peer_refs: Vec<_> = peer_borrows.iter().map(|b| &**b).collect();
        let result = radix_mir_values::tensor_concat::concat_axis(&peer_refs, axis)
            .unwrap_or_else(|err| trap(arena, &err.message()));
        tensor_handle(state, &Rc::new(RefCell::new(result)))
    })
}

unsafe extern "C" fn tensor_slice_axis(
    arena: *const Arena,
    axis: i64,
    index: i64,
    source_handle: i64,
    witnesses_ptr: *const i64,
    witness_count: i64,
) -> i64 {
    // SAFETY: generated code passes its live root arena and a valid stack array of witness handles.
    let arena = unsafe { &*arena };
    let Ok(axis) = usize::try_from(axis) else {
        trap(arena, "tensor slice axis must be non-negative");
    };
    let Ok(index) = usize::try_from(index) else {
        trap(arena, "tensor slice index must be non-negative");
    };
    let Ok(count) = usize::try_from(witness_count) else {
        trap(arena, "tensor slice witness count must be non-negative");
    };
    let witness_handles = if count == 0 {
        &[]
    } else {
        // SAFETY: `witnesses_ptr` points to `count` i64 handles in the caller's stack slot.
        unsafe { std::slice::from_raw_parts(witnesses_ptr, count) }
    };
    with_bridge(arena, |state| {
        let mut all_handles = Vec::with_capacity(1 + witness_handles.len());
        all_handles.push(source_handle);
        all_handles.extend_from_slice(witness_handles);
        collect_if_due(arena, state, &all_handles);
        let source_rc = lookup_tensor(arena, state, source_handle);
        let source_borrow = source_rc.borrow();
        let witness_rcs: Vec<_> = witness_handles
            .iter()
            .map(|&h| lookup_tensor(arena, state, h))
            .collect();
        let witness_borrows: Vec<_> = witness_rcs.iter().map(|rc| rc.borrow()).collect();
        let witness_refs: Vec<_> = witness_borrows.iter().map(|b| &**b).collect();
        let result =
            radix_mir_values::tensor_concat::slice_axis(&source_borrow, &witness_refs, axis, index)
                .unwrap_or_else(|err| trap(arena, &err.message()));
        tensor_handle(state, &Rc::new(RefCell::new(result)))
    })
}

/// Host-tensor bridge primitives exported to external device-runtime plugins (`faber-device-cli`)
/// so kernel dispatch shares the exact host tensor registry, ABI encoding, and failure rendering.
#[doc(hidden)]
pub mod host_bridge {
    use super::{
        Arena, DeviceBridgeHooks, DispatchValueSpecs, List, MirFunctionId, Value, abi,
        collect_if_due, dispatch_argument_value, encode_struct_from_spec, fail_run, list_cells,
        push_cell, text_cell, trap, value_cell, with_bridge,
    };

    pub use super::DeviceBridgeHooks as BridgeHooks;
    pub use super::DispatchValueSpecs as ValueSpecs;
    pub use super::{
        build_dispatch_value_specs, clif_jit_host_tensor_emission_refusal,
        clif_jit_tensor_method_diagnostic, clif_refusal_diagnostic, constant_status_refusal,
        has_host_tensors, has_host_tensors_in, has_no_entry, has_reachable_kernels,
        host_tensor_bridge_symbols, install_device_host_bridge,
        install_host_tensors_with_record_specs, teardown_device_bridge,
    };

    /// Decode JIT call arguments from `arguments`, running tensor root-set collection first.
    ///
    /// # Safety
    ///
    /// `arena` and `arguments` must be live runtime handles for the active call.
    pub unsafe fn prepare_dispatch_arguments(
        arena: &Arena,
        function: MirFunctionId,
        arguments: *mut List,
    ) -> Vec<Value> {
        with_bridge(arena, |state| {
            // SAFETY: caller holds `arguments` live for the call.
            let cells = unsafe { list_cells(arena, arguments) };
            let named = cells
                .iter()
                .filter(|(tag, _)| *tag == abi::TAG_TENSOR as i32)
                .map(|(_, bits)| *bits)
                .collect::<Vec<_>>();
            collect_if_due(arena, state, &named);
            cells
                .into_iter()
                .enumerate()
                .map(|(index, (tag, bits))| {
                    dispatch_argument_value(arena, state, function, index, tag, bits)
                })
                .collect()
        })
    }

    /// Encode mutable argument write-backs and optional return value into a fresh runtime list.
    pub fn encode_dispatch_results(
        arena: &Arena,
        function: MirFunctionId,
        mutable_mask: i64,
        values: &[Value],
        result: Option<&Value>,
    ) -> *mut List {
        with_bridge(arena, |state| {
            let results = faber_rt_clif::__faber_clif_v1_list_new(arena as *const Arena);
            for (index, value) in values.iter().enumerate() {
                if mutable_mask >> index & 1 == 1 {
                    let spec = state
                        .value_specs
                        .genus
                        .get(&function.0)
                        .and_then(|row| row.get(index))
                        .and_then(Option::as_ref)
                        .cloned();
                    let (tag, bits) = match spec {
                        Some(spec) => encode_struct_from_spec(arena, state, &spec, value),
                        None => value_cell(arena, state, value),
                    };
                    // SAFETY: fresh live list handle.
                    unsafe { push_cell(arena, results, tag, bits) };
                }
            }
            if let Some(result) = result {
                let (tag, bits) = value_cell(arena, state, result);
                // SAFETY: fresh live list handle.
                unsafe { push_cell(arena, results, tag, bits) };
            }
            results
        })
    }

    /// Allocate a runtime text cell handle for a UTF-8 fault message.
    pub fn encode_text_cell(bytes: &[u8]) -> i64 {
        text_cell(bytes)
    }

    /// Append one `(tag, bits)` cell to a live runtime list handle.
    ///
    /// # Safety
    ///
    /// `list` must be a live runtime list handle allocated in `arena`.
    pub unsafe fn push_result_cell(arena: &Arena, list: *mut List, tag: i32, bits: i64) {
        // SAFETY: caller guarantees `list` is live in `arena`.
        unsafe { push_cell(arena, list, tag, bits) };
    }

    /// Terminate the run with a runner/device error, running installed failure hooks first.
    pub fn fail_bridge_run(arena: &Arena, error: &radix_mir_values::RunnerError) -> ! {
        with_bridge(arena, |state| fail_run(arena, state, error))
    }

    /// Terminate the run through the runtime trap with `message`.
    pub fn trap_bridge(arena: &Arena, message: &str) -> ! {
        trap(arena, message)
    }

    /// Emit optional `--debug` tensor registry stats if reporting is enabled on the host bridge.
    pub fn report_bridge_tensor_stats(arena: &Arena) {
        with_bridge(arena, |state| {
            if state.report {
                let stats = state.tensors.stats();
                eprintln!(
                    "debug: device bridge tensors: created {}, freed {}, peak {}, live {}, collections {}",
                    stats.created, stats.freed, stats.peak, stats.live, stats.collections
                );
            }
        });
    }

    /// Clear all live tensor handles in the host bridge registry so device residency buffers drop.
    pub fn clear_bridge_tensors(arena: &Arena) {
        with_bridge(arena, |state| {
            state.tensors = super::TensorRegistry::new();
        });
    }

    /// Install the host bridge with explicit device hooks.
    pub fn install_with_hooks(
        args: Vec<String>,
        report: bool,
        input: std::path::PathBuf,
        rendering: super::FailureRendering,
        specs: DispatchValueSpecs,
        hooks: Box<dyn DeviceBridgeHooks>,
    ) {
        install_device_host_bridge(args, report, input, rendering, specs, Some(hooks));
    }
}

#[cfg(test)]
#[path = "clif_device_axis_concat_jit_test.rs"]
mod axis_concat_jit_test;

#[cfg(test)]
#[path = "clif_device_packed_residency_test.rs"]
mod packed_residency_test;

#[cfg(test)]
#[path = "clif_device/test_support.rs"]
pub(crate) mod test_support;

#[cfg(test)]
#[path = "clif_device/direct_host_test.rs"]
mod direct_host_test;
