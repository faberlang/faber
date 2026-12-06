//! Bind straight-line repeating host call sites without cloning kernel declarations.

use super::{BufferName, KernelBuilder, ProgramBuffer, ResourceBuild, merge_buffer_roles};
use crate::device_program::host_wiring::{HostBase, HostLoop, HostValue, LoopCall};
use crate::device_program::{
    BufferId, BufferRole, DeviceProgram, DeviceResource, LaunchId, LaunchUnit, LoopLaunch,
    LoopLaunchPhase, LoopTracePosition,
};
use crate::device_semantics::SemanticValueOrigin;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::{MirBlockId, MirFunctionId};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct LoopLaunchBuild {
    kernel_index: usize,
    caller: MirFunctionId,
    block: MirBlockId,
    statement: usize,
    trace: Option<LoopTracePosition>,
    pub(super) resources: Vec<ResourceBuild>,
}

struct BoundCall {
    caller: MirFunctionId,
    block: MirBlockId,
    statement: usize,
    trace: Option<LoopTracePosition>,
    kernel_index: usize,
    values: Vec<HostValue>,
}

impl KernelBuilder<'_> {
    /// Rebind traces with concrete, closed storage, including ordered calls at their
    /// boundaries. Opaque, decomposed or overlapping unmodeled calls keep the conservative
    /// declaration-based graph; their uncertain edges must not be mistaken for loop carries.
    pub(super) fn bind_loop_launches(&mut self) -> Vec<LoopLaunchBuild> {
        let mut launches = Vec::new();
        let mut replaced = BTreeSet::new();
        for trace in &self.wiring.loops {
            let Some(bindings) = self.loop_bindings(trace) else {
                continue;
            };
            let mut host_buffers = BTreeMap::new();
            let mut written = BTreeSet::new();
            let mut entry_writes = BTreeSet::new();
            let mut exit_writes = BTreeSet::new();
            let mut boundary_reads = BTreeSet::new();
            for BoundCall {
                caller,
                block,
                statement,
                trace,
                kernel_index,
                values,
            } in bindings
            {
                let phase = trace.map(|site| site.phase);
                let mut resources = self.builds[kernel_index].resources.clone();
                for (resource, value) in resources.iter_mut().zip(values) {
                    replaced.insert(resource.buffer_id);
                    let returned_view = writes(resource.access)
                        && self
                            .buffers
                            .iter()
                            .any(|buffer| buffer.id == resource.buffer_id && buffer.returned_view);
                    let buffer_index = *host_buffers.entry(value).or_insert_with(|| {
                        let id = BufferId(self.next_buffer_id);
                        self.next_buffer_id = self.next_buffer_id.saturating_add(1);
                        let name = match value.base {
                            HostBase::Local(local) => self
                                .program
                                .functions
                                .iter()
                                .find(|function| function.id == caller)
                                .and_then(|function| {
                                    function
                                        .locals
                                        .iter()
                                        .find(|candidate| candidate.id == local)?
                                        .name
                                }),
                            HostBase::Temp(_) => None,
                        }
                        .map_or_else(
                            || BufferName(format!("buffer_{}", id.0)),
                            |symbol| BufferName(self.interner.resolve(symbol).to_owned()),
                        );
                        let origin = match value.base {
                            HostBase::Local(local) => SemanticValueOrigin::MirLocal {
                                function: value.function,
                                local: local.0,
                            },
                            HostBase::Temp(temp) => SemanticValueOrigin::Synthetic {
                                label: format!("host-temp-{}-{}", value.function.0, temp.0),
                            },
                        };
                        let index = self.buffers.len();
                        self.buffers.push(ProgramBuffer {
                            id,
                            name,
                            element_ty: resource.element_ty,
                            element_count: resource.element_count,
                            shape: resource.shape.clone(),
                            role: access_role(resource.access),
                            written: false,
                            consumed: false,
                            returned_view,
                            readwrite: false,
                            loop_carried: false,
                            param: false,
                            source: false,
                            gradient: false,
                            origin,
                            host_slot: None,
                        });
                        index
                    });
                    let buffer = &mut self.buffers[buffer_index];
                    buffer.role = merge_buffer_roles(buffer.role, access_role(resource.access));
                    buffer.written |= writes(resource.access);
                    buffer.consumed |= reads(resource.access);
                    buffer.readwrite |= resource.access == MirKernelResourceAccess::ReadWrite;
                    buffer.returned_view |= returned_view;
                    resource.buffer_id = buffer.id;
                    if reads(resource.access) {
                        match phase {
                            Some(LoopLaunchPhase::Iteration) if !written.contains(&buffer.id) => {
                                boundary_reads.insert(buffer_index);
                            }
                            Some(LoopLaunchPhase::After) if !exit_writes.contains(&buffer.id) => {
                                boundary_reads.insert(buffer_index);
                            }
                            _ => {}
                        }
                    }
                }
                // All reads of a call see its incoming state, including aliased bindings.
                for resource in &resources {
                    if writes(resource.access) {
                        match phase {
                            Some(LoopLaunchPhase::Before) => &mut entry_writes,
                            Some(LoopLaunchPhase::Iteration) => &mut written,
                            Some(LoopLaunchPhase::After) => &mut exit_writes,
                            None => continue,
                        }
                        .insert(resource.buffer_id);
                    }
                }
                launches.push(LoopLaunchBuild {
                    kernel_index,
                    caller,
                    block,
                    statement,
                    trace,
                    resources,
                });
            }
            for index in boundary_reads {
                let buffer = &mut self.buffers[index];
                buffer.loop_carried =
                    written.contains(&buffer.id) || entry_writes.contains(&buffer.id);
            }
        }
        if !launches.is_empty() {
            // Keep the original slot metadata available while binding every call. Only
            // now promote each kernel's first concrete binding as its representative row.
            let mut first_calls = BTreeSet::new();
            for launch in &launches {
                if first_calls.insert(launch.kernel_index) {
                    self.builds[launch.kernel_index]
                        .resources
                        .clone_from(&launch.resources);
                }
            }
            let live: BTreeSet<_> = self
                .builds
                .iter()
                .flat_map(|build| &build.resources)
                .chain(launches.iter().flat_map(|launch| &launch.resources))
                .map(|resource| resource.buffer_id)
                .collect();
            self.buffers
                .retain(|buffer| !replaced.contains(&buffer.id) || live.contains(&buffer.id));
        }
        launches
    }

    fn loop_bindings(&self, trace: &HostLoop) -> Option<Vec<BoundCall>> {
        let mut bindings = Vec::new();
        let mut span = BTreeMap::<_, (usize, usize)>::new();
        for (position, call) in trace.calls.iter().enumerate() {
            let (kernel_index, values) = self.call_bindings(trace, call)?;
            for &value in &values {
                if trace.unmodeled.contains(&value) {
                    return None;
                }
                span.entry(value).or_insert((position, position)).1 = position;
            }
            let phase = if position < trace.iteration.start {
                LoopLaunchPhase::Before
            } else if trace.iteration.contains(&position) {
                LoopLaunchPhase::Iteration
            } else {
                LoopLaunchPhase::After
            };
            bindings.push(BoundCall {
                caller: trace.caller,
                block: call.block,
                statement: call.statement,
                trace: Some(LoopTracePosition {
                    header: trace.header,
                    phase,
                    position,
                }),
                kernel_index,
                values,
            });
        }
        if trace.boundary_uses.iter().any(|(position, value)| {
            span.get(value)
                .is_some_and(|(first, last)| first < position && position <= last)
        }) {
            return None;
        }

        // Other single-visit calls can have distinct launches even when the CFG does not
        // place them on the entry/exit trace. They need no generation order if none of their
        // storage is shared. Never manufacture an ordering from block-vector order.
        let canonical = |value| self.wiring.canonical_storage(value);
        let mut used: BTreeSet<_> = span.keys().copied().map(canonical).collect();
        for (caller, call) in self.wiring.other_calls(trace)? {
            let (kernel_index, values) = self.call_bindings(trace, call)?;
            let storage: BTreeSet<_> = values.iter().copied().map(canonical).collect();
            if !call.single_visit || !used.is_disjoint(&storage) {
                return None;
            }
            used.extend(storage);
            bindings.push(BoundCall {
                caller,
                block: call.block,
                statement: call.statement,
                trace: None,
                kernel_index,
                values,
            });
        }
        Some(bindings)
    }

    fn call_bindings(&self, trace: &HostLoop, call: &LoopCall) -> Option<(usize, Vec<HostValue>)> {
        let mut kernels = self
            .builds
            .iter()
            .enumerate()
            .filter(|(_, build)| build.function == call.kernel);
        let (index, kernel) = kernels.next()?;
        if kernels.next().is_some() {
            return None;
        }
        let values = kernel
            .resources
            .iter()
            .map(|resource| {
                let value = call.value(resource.host_slot?.key)?;
                (!self.wiring.used_by_other_kernels(trace, value)).then_some(value)
            })
            .collect::<Option<_>>()?;
        Some((index, values))
    }
}

pub(super) fn attach_launches(
    program: &mut DeviceProgram,
    builds: Vec<LoopLaunchBuild>,
    materialize: impl Fn(&ResourceBuild) -> DeviceResource,
) {
    let mut first_calls = BTreeSet::new();
    for build in builds {
        let id = if first_calls.insert(build.kernel_index) {
            program.launches[build.kernel_index].id
        } else {
            let id = LaunchId(u32::try_from(program.launches.len() + 1).unwrap_or(u32::MAX));
            program.launches.push(LaunchUnit {
                id,
                kernel_index: build.kernel_index,
            });
            id
        };
        program.loop_launches.insert(
            id,
            LoopLaunch {
                caller: build.caller,
                block: build.block,
                statement: build.statement,
                trace: build.trace,
                resources: build.resources.iter().map(&materialize).collect(),
            },
        );
    }
}

fn access_role(access: MirKernelResourceAccess) -> BufferRole {
    match access {
        MirKernelResourceAccess::Read => BufferRole::Input,
        MirKernelResourceAccess::Write => BufferRole::Output,
        MirKernelResourceAccess::ReadWrite => BufferRole::InOut,
    }
}

fn reads(access: MirKernelResourceAccess) -> bool {
    access != MirKernelResourceAccess::Write
}

fn writes(access: MirKernelResourceAccess) -> bool {
    access != MirKernelResourceAccess::Read
}

pub(super) fn trace_positions(first: &LoopLaunch, second: &LoopLaunch) -> Option<(usize, usize)> {
    let (left, right) = first.trace.zip(second.trace)?;
    (first.caller == second.caller && left.header == right.header)
        .then_some((left.position, right.position))
}
