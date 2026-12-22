//! Python lane-loop lowering and the isolated chunk launcher.
//!
//! TARGET: parallel results are byte-identical to `--device cpu` only for
//! disjoint-write programs. A lane fault is delivered when the launch returns,
//! not at the next host read; all `FaberError` values are treated as recoverable
//! chunk faults, including runtime traps.

use crate::PythonCodegen;
use crate::expr::generate_expr;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirFunction, HirModule,
};
use radix_types::{Primitive, Type, TypeId};

#[derive(Clone)]
pub(crate) struct LaneWritable {
    pub(crate) def_id: DefId,
    pub(crate) bytes: usize,
    pub(crate) element: TypeId,
    pub(crate) rank_one: bool,
}

#[derive(Clone)]
pub(crate) struct LaneKernel {
    pub(crate) writable: Vec<LaneWritable>,
}

pub(crate) struct LaneLoopInput<'a> {
    pub(crate) expression: &'a HirExpression,
    pub(crate) mode: HirForMode,
    pub(crate) coordinates: &'a [(DefId, radix_lexer::Symbol)],
    pub(crate) binding: DefId,
    pub(crate) source: &'a HirExpression,
    pub(crate) body: &'a HirBlock,
}

impl PythonCodegen<'_> {
    pub(crate) fn lane_kernel(&self) -> Option<LaneKernel> {
        self.lane_kernel.borrow().clone()
    }

    pub(crate) fn set_lane_kernel(&self, kernel: Option<LaneKernel>) {
        *self.lane_kernel.borrow_mut() = kernel;
    }

    /// Hold one lane kernel body for module-level emission. A process worker
    /// unpickles the body by module attribute name, so the def cannot stay
    /// nested inside the kernel function.
    pub(crate) fn push_lane_def(&self, text: String) {
        self.lane_defs.borrow_mut().push(text);
    }

    /// Drain every held lane kernel body for module-level emission.
    pub(crate) fn take_lane_defs(&self) -> Vec<String> {
        std::mem::take(&mut *self.lane_defs.borrow_mut())
    }
}

/// Whether a kernel contains a lane loop and therefore needs the launcher.
pub(crate) fn module_uses(hir: &HirModule) -> bool {
    struct Finder(bool);
    impl HirVisitor for Finder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            self.0 |= matches!(expr.kind, HirExpressionKind::For { filum: Some(_), .. });
            walk_expr(self, expr);
        }
    }
    struct Kernels(Finder);
    impl HirVisitor for Kernels {
        fn visit_function(&mut self, function: &HirFunction) {
            if function.is_kernel
                && let Some(body) = &function.body
            {
                self.0.visit_block(body);
            }
        }
    }
    let mut visitor = Kernels(Finder(false));
    visitor.visit_program(hir);
    visitor.0.0
}

/// Emit the chunk executor only for modules which have a lane loop.
///
/// A GIL-build interpreter lowers launches onto a ProcessPoolExecutor over
/// `multiprocessing.shared_memory` blocks: fixed-width tensors copy in as
/// typed `array` buffers, each process gets its own launch-snapshot copies and
/// returns a write log, and the parent publishes logs in chunk order exactly
/// as the thread backend does. A free-threaded interpreter (or a writable
/// without a fixed width) keeps the ThreadPoolExecutor.
pub(crate) fn write_helpers(writer: &mut CodeWriter, used: bool) {
    if !used {
        return;
    }
    writer.writeln("class _FaberTrackedList(list):");
    writer.indented(|writer| {
        writer.writeln("def __init__(self, values):");
        writer.indented(|writer| {
            writer.writeln("super().__init__(values)");
            writer.writeln("self.writes = []");
        });
        writer.writeln("def __setitem__(self, index, value):");
        writer.indented(|writer| {
            writer.writeln("super().__setitem__(index, value)");
            writer.writeln("if isinstance(index, slice):");
            writer.indented(|writer| {
                writer.writeln("self.writes.extend(range(*index.indices(len(self))))")
            });
            writer.writeln("else:");
            writer.indented(|writer| {
                writer.writeln("self.writes.append(index % len(self) if index < 0 else index)")
            });
        });
    });
    writer.newline();
    writer.writeln("def _faber_chunk_changes(copies):");
    writer.indented(|writer| {
        // Same-value stores are still writes for cross-chunk overlap checks.
        writer.writeln("changes = []");
        writer.writeln("for copy in copies:");
        writer.indented(|writer| {
            writer.writeln("data = copy.data if hasattr(copy, \"data\") else copy");
            writer.writeln(
                "changes.append([(index, data[index]) for index in dict.fromkeys(data.writes)])",
            );
        });
        writer.writeln("return changes");
    });
    writer.newline();
    writer.writeln("def _faber_lane_process_error(mark):");
    writer.indented(|writer| {
        writer.writeln("if mark is None:");
        writer.indented(|writer| writer.writeln("return None"));
        writer.writeln("if mark[0] == \"trap\":");
        writer.indented(|writer| writer.writeln("return FaberTrap(mark[1], mark[2], mark[3])"));
        writer.writeln("return FaberError(mark[1])");
    });
    writer.newline();
    writer.writeln("def _faber_lane_process_chunk(job):");
    writer.indented(|writer| {
        writer.writeln("_shm = __import__(\"multiprocessing.shared_memory\", fromlist=[\"SharedMemory\"])");
        writer.writeln("_array = __import__(\"array\")");
        writer.writeln("names, codes, counts, metas, bools, lo, hi, body, captures = job");
        writer.writeln("blocks = []");
        writer.writeln("copies = []");
        writer.writeln("for pos in range(len(names)):");
        writer.indented(|writer| {
            writer.writeln("block = _shm.SharedMemory(names[pos])");
            writer.writeln("blocks.append(block)");
            writer.writeln("count = counts[pos]");
            writer.writeln("code = codes[pos]");
            writer.writeln("if count:");
            writer.indented(|writer| {
                writer.writeln("data = list(_array.array(code, block.buf[: count * _array.array(code).itemsize]))");
                // The `b` typecode carries booleans as 0/1 ints; the body must
                // read the True/False values the thread backend reads.
                writer.writeln("if bools[pos]:");
                writer.indented(|writer| {
                    writer.writeln("data = [value != 0 for value in data]");
                });
            });
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("data = []"));
            writer.writeln("meta = metas[pos]");
            writer.writeln("if meta[0]:");
            writer.indented(|writer| {
                writer.writeln("copy = _FaberTensor(data, meta[1], meta[2])");
                writer.writeln("copy.edgeShift = meta[3]");
                writer.writeln("copy.edgePolicy = meta[4]");
            });
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("copy = data"));
            writer.writeln("if meta[0]:");
            writer.indented(|writer| writer.writeln("copy.data = _FaberTrackedList(copy.data)"));
            writer.writeln("else:");
            writer.indented(|writer| writer.writeln("copy = _FaberTrackedList(copy)"));
            writer.writeln("copies.append(copy)");
        });
        writer.writeln("error = None");
        writer.writeln("try:");
        writer.indented(|writer| writer.writeln("body(*copies, lo, hi, *captures)"));
        // FaberTrap is not a FaberError subclass, so a lane trap carries its
        // own mark across the pool instead of crashing the worker.
        writer.writeln("except FaberTrap as err:");
        writer.indented(|writer| writer.writeln("error = (\"trap\", err.text, err.cls, err.abort)"));
        writer.writeln("except FaberError as err:");
        writer.indented(|writer| writer.writeln("error = (\"error\", err.value)"));
        writer.writeln("for block in blocks:");
        writer.indented(|writer| writer.writeln("block.close()"));
        writer.writeln("changes = _faber_chunk_changes(copies)");
        writer.writeln("return (error, changes)");
    });
    writer.newline();
    writer.writeln("def _faber_lane_process_run(body, writable, typecodes, captures, ranges, worker_count, policies, boolmarks):");
    writer.indented(|writer| {
        writer.writeln("_multiprocessing = __import__(\"multiprocessing\")");
        writer.writeln("_shm = __import__(\"multiprocessing.shared_memory\", fromlist=[\"SharedMemory\"])");
        writer.writeln("_array = __import__(\"array\")");
        writer.writeln("blocks = []");
        writer.writeln("names = []");
        writer.writeln("codes = []");
        writer.writeln("counts = []");
        writer.writeln("metas = []");
        writer.writeln("bools = []");
        writer.writeln("try:");
        writer.indented(|writer| {
            writer.writeln("for pos, tensor in enumerate(writable):");
            writer.indented(|writer| {
                writer.writeln("data = tensor.data if hasattr(tensor, \"data\") else tensor");
                writer.writeln("buf = _array.array(typecodes[pos], list(data))");
                writer.writeln("count = len(buf)");
                writer.writeln("block = _shm.SharedMemory(create=True, size=max(1, buf.itemsize * count))");
                writer.writeln("if count:");
                writer.indented(|writer| {
                    writer.writeln("block.buf[: count * buf.itemsize] = buf.tobytes()");
                });
                writer.writeln("blocks.append(block)");
                writer.writeln("names.append(block.name)");
                writer.writeln("codes.append(typecodes[pos])");
                writer.writeln("counts.append(count)");
                writer.writeln("bools.append(boolmarks[pos])");
                writer.writeln("if hasattr(tensor, \"data\"):");
                writer.indented(|writer| {
                    writer.writeln("metas.append((True, list(tensor.shape), policies[pos], tensor.edgeShift, tensor.edgePolicy))");
                });
                writer.writeln("else:");
                writer.indented(|writer| {
                    writer.writeln("metas.append((False, None, None, None, None))");
                });
            });
            writer.writeln("if \"fork\" in _multiprocessing.get_all_start_methods():");
            writer.indented(|writer| {
                writer.writeln("context = _multiprocessing.get_context(\"fork\")");
            });
            writer.writeln("else:");
            writer.indented(|writer| {
                writer.writeln("context = _multiprocessing.get_context(\"spawn\")");
            });
            writer.writeln("jobs = [(names, codes, counts, metas, bools, lo, hi, body, captures) for lo, hi in ranges]");
            writer.writeln("with __import__(\"concurrent.futures\").futures.ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as pool:");
            writer.indented(|writer| {
                writer.writeln("futures = [pool.submit(_faber_lane_process_chunk, job) for job in jobs]");
                writer.writeln("marks = [future.result() for future in futures]");
            });
            writer.writeln("results = []");
            writer.writeln("for chunk in range(len(ranges)):");
            writer.indented(|writer| {
                writer.writeln("results.append((marks[chunk][1], _faber_lane_process_error(marks[chunk][0])))");
            });
            writer.writeln("return results");
        });
        writer.writeln("finally:");
        writer.indented(|writer| {
            writer.writeln("for block in blocks:");
            writer.indented(|writer| {
                writer.writeln("block.close()");
                writer.writeln("block.unlink()");
            });
        });
    });
    writer.newline();
    writer.writeln("def _faber_lane_launch(lanes, body, writable, elem_sizes, captures=(), typecodes=None, policies=None, boolmarks=None):");
    writer.indented(|writer| {
        writer.writeln("worker_count = globals().get(\"_FABER_WORKER_COUNT\")");
        writer.writeln("if worker_count is None:");
        writer.indented(|writer| {
            writer.writeln("worker_count = max(1, (__import__(\"os\").cpu_count() or 1) // 2)");
        });
        writer.writeln("count = max(1, min(lanes, 4 * worker_count))");
        writer.writeln("base, extra = divmod(lanes, count)");
        writer.writeln("ranges = []");
        writer.writeln("for chunk in range(count):");
        writer.indented(|writer| {
            writer.writeln("lo = chunk * base + min(chunk, extra)");
            writer.writeln("hi = lo + base + (chunk < extra)");
            writer.writeln("ranges.append((lo, hi))");
        });
        writer.writeln("use_processes = globals().get(\"_FABER_FORCE_PROCESSES\")");
        writer.writeln("forced = use_processes is not None");
        writer.writeln("if use_processes is None:");
        writer.indented(|writer| {
            writer.writeln("use_processes = getattr(__import__(\"sys\"), \"_is_gil_enabled\", lambda: True)()");
        });
        writer.writeln("missing = typecodes is None or None in typecodes or policies is None or boolmarks is None");
        writer.writeln("if use_processes and missing:");
        writer.indented(|writer| {
            writer.writeln("if forced:");
            writer.indented(|writer| {
                writer.writeln("raise RuntimeError(\"the forced process backend needs a fixed-width writable element\")");
            });
            writer.writeln("use_processes = False");
        });
        // A capture that cannot pickle (a tensor whose store policy is an
        // inline lambda) would crash the pool submit; such a launch keeps the
        // thread backend, which publishes byte-identical output.
        writer.writeln("if use_processes:");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| {
                writer.writeln("work = [(getattr(tensor, \"shape\", None), getattr(tensor, \"edgeShift\", None), getattr(tensor, \"edgePolicy\", None)) for tensor in writable]");
                writer.writeln("__import__(\"pickle\").dumps((body, tuple(captures), tuple(policies), work))");
            });
            writer.writeln("except Exception:");
            writer.indented(|writer| {
                writer.writeln("if forced:");
                writer.indented(|writer| {
                    writer.writeln("raise RuntimeError(\"the forced process backend cannot pickle a lane work item\")");
                });
                writer.writeln("use_processes = False");
            });
        });
        writer.writeln("if use_processes:");
        writer.indented(|writer| {
            writer.writeln("results = _faber_lane_process_run(body, writable, typecodes, captures, ranges, worker_count, policies, boolmarks or [False] * len(writable))");
        });
        writer.writeln("else:");
        writer.indented(|writer| {
            writer.writeln("jobs = []");
            writer.writeln("for lo, hi in ranges:");
            writer.indented(|writer| {
                writer.writeln("copies = []");
                writer.writeln("for tensor in writable:");
                writer.indented(|writer| {
                    writer.writeln("if hasattr(tensor, \"data\"):");
                    writer.indented(|writer| {
                        writer.writeln("copy = _FaberTensor(list(tensor.data), tensor.shape, tensor._store_policy)");
                        writer.writeln("copy.data = _FaberTrackedList(copy.data)");
                        writer.writeln("copy.edgeShift = tensor.edgeShift");
                        writer.writeln("copy.edgePolicy = tensor.edgePolicy");
                    });
                    writer.writeln("else:");
                    writer.indented(|writer| writer.writeln("copy = _FaberTrackedList(tensor)"));
                    writer.writeln("copies.append(copy)");
                });
                writer.writeln("jobs.append((lo, hi, copies))");
            });
            writer.writeln("def run(job):");
            writer.indented(|writer| {
                writer.writeln("lo, hi, copies = job");
                writer.writeln("try:");
                writer.indented(|writer| writer.writeln("body(*copies, lo, hi, *captures)"));
                writer.writeln("except FaberError as error:");
                writer.indented(|writer| writer.writeln("return _faber_chunk_changes(copies), error"));
                writer.writeln("return _faber_chunk_changes(copies), None");
            });
            writer.writeln("with __import__(\"concurrent.futures\").futures.ThreadPoolExecutor(max_workers=worker_count) as pool:");
            writer.indented(|writer| {
                writer.writeln("futures = [pool.submit(run, job) for job in jobs]");
                writer.writeln("results = [future.result() for future in futures]");
            });
        });
        writer.writeln("stopped = next((index for index, result in enumerate(results) if result[1] is not None), None)");
        // A lane trap is fatal: the thread path raises it before any chunk
        // publishes, so the process path re-raises the mark without publishing
        // either. Recoverable faults keep the prefix below.
        writer.writeln("if stopped is not None and type(results[stopped][1]).__name__ == \"FaberTrap\":");
        writer.indented(|writer| writer.writeln("raise results[stopped][1]"));
        writer.writeln("limit = len(results) if stopped is None else stopped + 1");
        writer.writeln("changes = []");
        writer.writeln("for pos in range(len(writable)):");
        writer.indented(|writer| {
            writer.writeln("by_chunk = []");
            writer.writeln("for chunk in range(limit):");
            writer.indented(|writer| {
                writer.writeln("by_chunk.append(results[chunk][0][pos])");
            });
            writer.writeln("for index in range(len(writable[pos].data if hasattr(writable[pos], \"data\") else writable[pos])):");
            writer.indented(|writer| {
                writer.writeln("writers = [chunk for chunk, pairs in enumerate(by_chunk) if any(pair[0] == index for pair in pairs)]");
                writer.writeln("if len(writers) > 1:");
                writer.indented(|writer| {
                    writer.writeln("a, b = writers[0], writers[1]");
                    writer.writeln("start = index * elem_sizes[pos]");
                    writer.writeln("end = start + elem_sizes[pos]");
                    writer.writeln("raise RuntimeError(f\"buffer {pos}: chunks {a} and {b} both write bytes {start}..{end} (lanes must write disjoint ranges)\")");
                });
            });
            writer.writeln("changes.append(by_chunk)");
        });
        writer.writeln("for chunk in range(limit):");
        writer.indented(|writer| {
            writer.writeln("for pos, tensor in enumerate(writable):");
            writer.indented(|writer| {
                writer.writeln("target = tensor.data if hasattr(tensor, \"data\") else tensor");
                writer.writeln("for index, value in changes[pos][chunk]:");
                writer.indented(|writer| writer.writeln("target[index] = value"));
            });
        });
        writer.writeln("if stopped is not None:");
        writer.indented(|writer| writer.writeln("raise results[stopped][1]"));
    });
    writer.newline();
}

/// Emit one rank-one lane loop as a nested body plus a chunk-launch call.
pub(crate) fn write_lane_loop(
    codegen: &PythonCodegen<'_>,
    input: LaneLoopInput<'_>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let LaneLoopInput {
        expression: expr,
        mode,
        coordinates,
        binding,
        source,
        body,
    } = input;
    let kernel = codegen
        .lane_kernel()
        .ok_or_else(|| crate::error::not_yet("kernel", "lane region outside a kernel"))?;
    if mode != HirForMode::From
        || coordinates.len() != 1
        || !crate::expr::is_rank_one_tensor(codegen, source)
    {
        return Err(crate::error::not_yet("kernel", "rank-N lane region"));
    }
    if assigns_enclosing_local(body, &kernel, coordinates, binding) {
        return Err(crate::error::not_yet(
            "kernel",
            "lane body assigns an enclosing local",
        ));
    }
    let name = format!("__faber_lanes_{}", expr.id.0);
    let (coordinate, _) = coordinates[0];
    let captures = free_captures(codegen, source, body, coordinate, binding, &kernel);
    // The body is emitted at module level so a process worker can unpickle it
    // by attribute name; every value it reads from the enclosing kernel is
    // passed explicitly through the launch call.
    let mut def_writer = CodeWriter::new();
    def_writer.write(&format!("def {name}("));
    for (index, writable) in kernel.writable.iter().enumerate() {
        if index > 0 {
            def_writer.write(", ");
        }
        def_writer.write(codegen.resolve_def(writable.def_id)?);
    }
    def_writer.write(", __lo, __hi");
    for capture in &captures {
        def_writer.write(", ");
        def_writer.write(capture);
    }
    def_writer.writeln("):");
    def_writer.indent();
    def_writer.writeln(&format!(
        "for {} in range(__lo, __hi):",
        codegen.resolve_def(coordinate)?
    ));
    def_writer.indent();
    def_writer.write(codegen.resolve_def(binding)?);
    def_writer.write(" = ");
    generate_expr(codegen, source, &mut def_writer)?;
    def_writer.write("[");
    def_writer.write(codegen.resolve_def(coordinate)?);
    def_writer.writeln("]");
    let outer_boxes = codegen.mut_boxes_snapshot();
    codegen.set_mut_boxes(handroll::FxHashMap::default());
    let result = crate::stmt::generate_block(codegen, body, &mut def_writer);
    codegen.set_mut_boxes(outer_boxes);
    def_writer.dedent();
    def_writer.dedent();
    result?;
    codegen.push_lane_def(def_writer.finish());

    let wrapper_names: Vec<_> = kernel
        .writable
        .iter()
        .enumerate()
        .filter(|(_, item)| item.rank_one)
        .map(|(index, _)| format!("__faber_lane_tensor_{}_{}", expr.id.0, index))
        .collect();
    // A tensor store policy is an inline lambda on the runtime tensor, which
    // a process worker cannot pickle; the same policy text lifts to a named
    // module function that the launch passes into shared-memory metadata.
    let mut policies: Vec<Option<String>> = Vec::new();
    for (index, writable) in kernel.writable.iter().enumerate() {
        if !writable.rank_one {
            policies.push(None);
            continue;
        }
        let policy = crate::store::tensor_store_policy(codegen, writable.element);
        let Some(policy) = policy else {
            policies.push(None);
            continue;
        };
        if let Some(body) = policy.strip_prefix("lambda value: ") {
            let name = format!("__faber_lane_policy_{}_{}", expr.id.0, index);
            codegen.push_lane_def(format!("def {name}(value):\n    return {body}\n\n"));
            policies.push(Some(name));
        } else {
            policies.push(Some(policy));
        }
    }
    for (index, writable) in kernel
        .writable
        .iter()
        .enumerate()
        .filter(|(_, item)| item.rank_one)
    {
        let target = codegen.resolve_def(writable.def_id)?;
        let wrapper = format!("__faber_lane_tensor_{}_{}", expr.id.0, index);
        let policy = policies[index].clone().unwrap_or_else(|| "None".to_owned());
        writer.writeln(&format!(
            "{wrapper} = _FaberTensor(list({target}), [len({target})], {policy})"
        ));
    }
    if !wrapper_names.is_empty() {
        writer.writeln("try:");
        writer.indent();
    }
    writer.write("_faber_lane_launch(len(");
    generate_expr(codegen, source, writer)?;
    writer.write("), ");
    writer.write(&name);
    writer.write(", [");
    for (index, writable) in kernel.writable.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        if writable.rank_one {
            writer.write(&format!("__faber_lane_tensor_{}_{}", expr.id.0, index));
        } else {
            writer.write(codegen.resolve_def(writable.def_id)?);
        }
    }
    writer.write("], [");
    for (index, writable) in kernel.writable.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(&writable.bytes.to_string());
    }
    writer.write("], [");
    for (index, capture) in captures.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(capture);
    }
    writer.write("], [");
    for (index, writable) in kernel.writable.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        match element_typecode(codegen, writable.element) {
            Some(code) => writer.write(&format!("'{code}'")),
            None => writer.write("None"),
        };
    }
    writer.write("], [");
    for (index, policy) in policies.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        match policy {
            Some(name) => writer.write(name),
            None => writer.write("None"),
        };
    }
    // Boolean writables round-trip the shared-memory `b` typecode as 0/1;
    // the process run converts them back to True/False on both reads.
    writer.write("], [");
    for (index, writable) in kernel.writable.iter().enumerate() {
        if index > 0 {
            writer.write(", ");
        }
        writer.write(if element_is_bool(codegen, writable.element) {
            "True"
        } else {
            "False"
        });
    }
    writer.writeln("])");
    if !wrapper_names.is_empty() {
        writer.dedent();
        writer.writeln("finally:");
        writer.indent();
        for (index, writable) in kernel
            .writable
            .iter()
            .enumerate()
            .filter(|(_, item)| item.rank_one)
        {
            let target = codegen.resolve_def(writable.def_id)?;
            let wrapper = format!("__faber_lane_tensor_{}_{}", expr.id.0, index);
            // The host value may already be a carrier object (a mut argument
            // created by a conversion), so publish into its data list.
            writer.writeln(&format!(
                "({target}.data if hasattr({target}, \"data\") else {target})[:] = {wrapper}.data"
            ));
        }
        writer.dedent();
    }
    Ok(())
}

/// Whether a lane body assigns a path that belongs to its enclosing kernel.
fn assigns_enclosing_local(
    body: &HirBlock,
    kernel: &LaneKernel,
    coordinates: &[(DefId, radix_lexer::Symbol)],
    binding: DefId,
) -> bool {
    struct Locals(handroll::FxHashSet<DefId>);
    impl HirVisitor for Locals {
        fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
            self.0.insert(def_id);
        }
    }
    let mut locals = Locals(handroll::FxHashSet::default());
    locals.visit_block(body);
    locals.0.insert(binding);
    locals
        .0
        .extend(coordinates.iter().map(|(def_id, _)| *def_id));
    locals
        .0
        .extend(kernel.writable.iter().map(|item| item.def_id));

    struct Assigns<'a> {
        allowed: &'a handroll::FxHashSet<DefId>,
        found: bool,
    }
    impl HirVisitor for Assigns<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Assign(target, _) = &expr.kind
                && root_path(target).is_some_and(|def_id| !self.allowed.contains(&def_id))
            {
                self.found = true;
            }
            walk_expr(self, expr);
        }
    }
    let mut assignments = Assigns {
        allowed: &locals.0,
        found: false,
    };
    assignments.visit_block(body);
    assignments.found
}

fn root_path(expr: &HirExpression) -> Option<DefId> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => Some(*def_id),
        HirExpressionKind::Index(receiver, _) | HirExpressionKind::Field(receiver, _) => {
            root_path(receiver)
        }
        HirExpressionKind::NonNull(inner, _) => root_path(inner),
        _ => None,
    }
}

/// The enclosing-scope names a lane body reads, in first-use order.
///
/// The body is emitted at module level, so each free name becomes an explicit
/// parameter passed through the launch call. Names the body defines itself,
/// the lane coordinate and binding, and the writable parameters are excluded;
/// module-level names resolve identically at the call site, so over-capture
/// is safe and only names the resolver cannot render are skipped.
fn free_captures(
    codegen: &PythonCodegen<'_>,
    source: &HirExpression,
    body: &HirBlock,
    coordinate: DefId,
    binding: DefId,
    kernel: &LaneKernel,
) -> Vec<String> {
    struct Paths<'a> {
        found: &'a mut Vec<DefId>,
        seen: &'a mut handroll::FxHashSet<DefId>,
    }
    impl HirVisitor for Paths<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Path(def_id) = &expr.kind
                && self.seen.insert(*def_id)
            {
                self.found.push(*def_id);
            }
            walk_expr(self, expr);
        }
    }
    let locals = body_locals(body);
    let mut paths = Vec::new();
    let mut seen = handroll::FxHashSet::default();
    let mut visitor = Paths {
        found: &mut paths,
        seen: &mut seen,
    };
    visitor.visit_block(body);
    visitor.visit_expr(source);
    let mut captures = Vec::new();
    for def_id in paths {
        if def_id == coordinate
            || def_id == binding
            || kernel.writable.iter().any(|item| item.def_id == def_id)
            || locals.contains(&def_id)
        {
            continue;
        }
        if let Ok(name) = codegen.resolve_def(def_id)
            && !captures.iter().any(|existing: &String| existing == name)
        {
            captures.push(name.to_owned());
        }
    }
    captures
}

/// Locals the body itself defines, so they are never treated as captures.
fn body_locals(body: &HirBlock) -> handroll::FxHashSet<DefId> {
    struct Locals(handroll::FxHashSet<DefId>);
    impl HirVisitor for Locals {
        fn visit_def(&mut self, def_id: DefId, _name: radix_lexer::Symbol) {
            self.0.insert(def_id);
        }
    }
    let mut locals = Locals(handroll::FxHashSet::default());
    locals.visit_block(body);
    locals.0
}

/// Whether one writable element carries a boolean value, whose `array`
/// typecode round-trip must convert the 0/1 bytes back to True/False.
fn element_is_bool(codegen: &PythonCodegen<'_>, ty: TypeId) -> bool {
    matches!(
        codegen.types.get(crate::arith::peel(codegen, ty)),
        Type::Primitive(Primitive::Bool)
    )
}

/// The `array` typecode carrying one writable element, when it has a fixed
/// width a shared-memory buffer can hold; `None` keeps the thread backend.
fn element_typecode(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<&'static str> {
    match codegen.types.get(crate::arith::peel(codegen, ty)) {
        Type::Primitive(Primitive::Int) => Some("q"),
        Type::Primitive(Primitive::Float) => Some("d"),
        Type::Primitive(Primitive::Bool) => Some("b"),
        Type::SizedNumeric(_, width) => match width {
            radix_types::NumericWidth::I8 => Some("b"),
            radix_types::NumericWidth::U8 => Some("B"),
            radix_types::NumericWidth::I16 => Some("h"),
            radix_types::NumericWidth::U16 => Some("H"),
            radix_types::NumericWidth::I32 => Some("i"),
            radix_types::NumericWidth::U32 => Some("I"),
            radix_types::NumericWidth::I64 => Some("q"),
            radix_types::NumericWidth::U64 => Some("Q"),
            radix_types::NumericWidth::F32 => Some("f"),
            radix_types::NumericWidth::F64 => Some("d"),
            _ => None,
        },
        _ => None,
    }
}

/// Element storage width accepted by the lane capture contract.
pub(crate) fn element_bytes(codegen: &PythonCodegen<'_>, ty: TypeId) -> Option<usize> {
    let ty = crate::arith::peel(codegen, ty);
    match codegen.types.get(ty) {
        Type::Primitive(Primitive::Int | Primitive::Float) => Some(8),
        Type::Primitive(Primitive::Bool) => Some(1),
        Type::SizedNumeric(_, width) => match width {
            radix_types::NumericWidth::I8 | radix_types::NumericWidth::U8 => Some(1),
            radix_types::NumericWidth::I16
            | radix_types::NumericWidth::U16
            | radix_types::NumericWidth::F16
            | radix_types::NumericWidth::BF16 => Some(2),
            radix_types::NumericWidth::I32
            | radix_types::NumericWidth::U32
            | radix_types::NumericWidth::F32 => Some(4),
            radix_types::NumericWidth::I64
            | radix_types::NumericWidth::U64
            | radix_types::NumericWidth::F64
            | radix_types::NumericWidth::D64 => Some(8),
            radix_types::NumericWidth::SignedBits(_)
            | radix_types::NumericWidth::UnsignedBits(_)
            | radix_types::NumericWidth::FloatBits(_)
            | radix_types::NumericWidth::DecimalBits(_)
            | radix_types::NumericWidth::Inf => None,
        },
        _ => None,
    }
}
