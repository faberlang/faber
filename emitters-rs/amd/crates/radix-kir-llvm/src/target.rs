//! The GPU target facts of the KIR LLVM printer.
//!
//! The printer lowers one device kernel; the target decides the handful of
//! lines that are not portable LLVM: the module preamble, the kernel entry
//! convention, the work-item and barrier intrinsics, and private (stack)
//! memory. Each of those is one method here, so the printer never asks which
//! GPU it is writing for.
//!
//! * [`GpuTarget::Nvptx`] is the default and writes NVPTX IR.
//! * [`GpuTarget::Amdgcn`] writes `amdgcn-amd-amdhsa` IR for one `gfx` arch.
//!   Global memory is `addrspace(1)`, shared (LDS) memory `addrspace(3)`, and
//!   private memory `addrspace(5)`.

use std::fmt::Write as _;

pub use radix_kir::target::AmdgcnArch;

/// Local invocation dimensions of one workgroup, in lanes per axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct WorkgroupSize {
    /// Lanes along the local x axis.
    pub x: u32,
    /// Lanes along the local y axis.
    pub y: u32,
    /// Lanes along the local z axis.
    pub z: u32,
}

/// The `target-features` pinned on every kernel. `gfx942` is wave64 only;
/// the pin keeps a toolchain that defaults otherwise from changing the
/// lockstep width the shuffles assume. Every other feature follows
/// `target-cpu`.
const fn amdgcn_target_features(arch: AmdgcnArch) -> &'static str {
    match arch {
        AmdgcnArch::Gfx942 => "+wavefrontsize64",
    }
}

/// The GPU an emission writes device code for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum GpuTarget {
    /// NVIDIA, through the NVPTX backend (the CUDA path).
    #[default]
    Nvptx,
    /// AMD, through the AMDGPU backend (`amdgcn-amd-amdhsa`).
    Amdgcn(AmdgcnArch),
}

/// A work-item register: the thread index in its workgroup, the workgroup
/// size, or the workgroup index in the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WorkItem {
    ThreadId,
    WorkgroupSize,
    WorkgroupId,
}

/// A grid axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Axis {
    X,
    Y,
    Z,
}

impl Axis {
    const fn letter(self) -> char {
        match self {
            Self::X => 'x',
            Self::Y => 'y',
            Self::Z => 'z',
        }
    }

    /// Byte offset of `workgroup_size_{x,y,z}` (u16) in the HSA kernel
    /// dispatch packet.
    const fn dispatch_packet_offset(self) -> u32 {
        match self {
            Self::X => 4,
            Self::Y => 6,
            Self::Z => 8,
        }
    }
}

/// The module-level attribute group every AMDGPU kernel carries.
const AMDGCN_KERNEL_ATTRIBUTES: &str = "#0";

impl GpuTarget {
    /// The module preamble lines (`target datalayout` / `target triple`).
    /// NVPTX modules carry none: the compiler's `--target` supplies them.
    pub(crate) fn module_preamble(self) -> Option<String> {
        match self {
            Self::Nvptx => None,
            Self::Amdgcn(_) => Some(
                "target datalayout = \"e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1\"\ntarget triple = \"amdgcn-amd-amdhsa\"\n".to_owned(),
            ),
        }
    }

    /// The intrinsic declarations of the work-item registers and the
    /// workgroup barrier, written to the module header of a device module.
    pub(crate) fn register_declarations(self) -> Vec<String> {
        let mut lines = Vec::new();
        match self {
            Self::Nvptx => {
                for axis in [Axis::X, Axis::Y, Axis::Z] {
                    for item in [
                        WorkItem::ThreadId,
                        WorkItem::WorkgroupSize,
                        WorkItem::WorkgroupId,
                    ] {
                        lines.push(format!("declare i32 @{}()", Self::nvptx_symbol(item, axis)));
                    }
                }
                lines.push("declare void @llvm.nvvm.barrier0()".to_owned());
            }
            Self::Amdgcn(_) => {
                for axis in [Axis::X, Axis::Y, Axis::Z] {
                    lines.push(format!(
                        "declare i32 @llvm.amdgcn.workitem.id.{}()",
                        axis.letter()
                    ));
                }
                for axis in [Axis::X, Axis::Y, Axis::Z] {
                    lines.push(format!(
                        "declare i32 @llvm.amdgcn.workgroup.id.{}()",
                        axis.letter()
                    ));
                }
                lines.push("declare ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()".to_owned());
                lines.push("declare void @llvm.amdgcn.s.barrier()".to_owned());
                lines.push("declare i32 @llvm.amdgcn.mbcnt.lo(i32, i32)".to_owned());
                lines.push("declare i32 @llvm.amdgcn.mbcnt.hi(i32, i32)".to_owned());
                lines.push("declare i32 @llvm.amdgcn.ds.bpermute(i32, i32)".to_owned());
            }
        }
        lines
    }

    fn nvptx_symbol(item: WorkItem, axis: Axis) -> String {
        let register = match item {
            WorkItem::ThreadId => "tid",
            WorkItem::WorkgroupSize => "ntid",
            WorkItem::WorkgroupId => "ctaid",
        };
        format!("llvm.nvvm.read.ptx.sreg.{register}.{}", axis.letter())
    }

    /// The instruction(s) that bind `ssa` (a `%name`) to a work-item register
    /// as an `i32`. The text has no indentation and no trailing newline;
    /// continuation lines are separated by `"\n  "`, so a caller that indents
    /// the first line by two spaces indents them all.
    pub(crate) fn work_item(self, ssa: &str, item: WorkItem, axis: Axis) -> String {
        match self {
            Self::Nvptx => format!("{ssa} = call i32 @{}()", Self::nvptx_symbol(item, axis)),
            Self::Amdgcn(_) => match item {
                WorkItem::ThreadId => format!(
                    "{ssa} = call i32 @llvm.amdgcn.workitem.id.{}()",
                    axis.letter()
                ),
                WorkItem::WorkgroupId => format!(
                    "{ssa} = call i32 @llvm.amdgcn.workgroup.id.{}()",
                    axis.letter()
                ),
                // The workgroup size is a launch fact the hardware does not
                // put in a register: it is the dispatch packet's
                // `workgroup_size_{x,y,z}` (u16).
                WorkItem::WorkgroupSize => {
                    let offset = axis.dispatch_packet_offset();
                    format!(
                        "{ssa}.dispatch = call ptr addrspace(4) @llvm.amdgcn.dispatch.ptr()\n  \
                         {ssa}.field = getelementptr inbounds i8, ptr addrspace(4) {ssa}.dispatch, i64 {offset}\n  \
                         {ssa}.narrow = load i16, ptr addrspace(4) {ssa}.field, align 2\n  \
                         {ssa} = zext i16 {ssa}.narrow to i32"
                    )
                }
            },
        }
    }

    /// The workgroup barrier: every thread of the workgroup must reach it, and
    /// shared (and global) writes before it are visible to the workgroup after
    /// it. Same line discipline as [`Self::work_item`].
    pub(crate) fn barrier(self) -> String {
        match self {
            Self::Nvptx => "call void @llvm.nvvm.barrier0()".to_owned(),
            // `s_barrier` orders execution only, so the fences carry the
            // memory ordering `bar.sync` gives CUDA code.
            Self::Amdgcn(_) => "fence syncscope(\"workgroup\") release\n  \
                 call void @llvm.amdgcn.s.barrier()\n  \
                 fence syncscope(\"workgroup\") acquire"
                .to_owned(),
        }
    }

    /// The opening line of a kernel entry definition (up to and including
    /// `{`). Sizes are launch-plan bounds: run-time generic bodies may use fewer
    /// threads for a one-element or very large call. A future KIR LLVM printer
    /// must preserve these bounds, and the signature-derived access attributes.
    pub(crate) fn kernel_define(
        self,
        symbol: &str,
        params: &str,
        workgroup: WorkgroupSize,
    ) -> String {
        let threads = u64::from(workgroup.x) * u64::from(workgroup.y) * u64::from(workgroup.z);
        match self {
            Self::Nvptx => format!("define void @{symbol}({params}) {{"),
            Self::Amdgcn(_) => format!(
                "define amdgpu_kernel void @{symbol}({params}) {AMDGCN_KERNEL_ATTRIBUTES} \"amdgpu-flat-work-group-size\"=\"1,{threads}\" {{"
            ),
        }
    }

    /// The module-tail kernel marking for the entry symbols `kernels`: the
    /// `!nvvm.annotations` node set NVPTX reads to select kernel entries, or
    /// the attribute group the AMDGPU kernels share (their entry convention is
    /// on the `define`). `None` when there is no kernel.
    pub(crate) fn kernel_marking(self, kernels: &[(String, WorkgroupSize)]) -> Option<String> {
        if kernels.is_empty() {
            return None;
        }
        let mut text = String::new();
        match self {
            Self::Nvptx => {
                let kernel_references = (0..kernels.len())
                    .map(|index| format!("!{index}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                let references = (0..kernels.len() * 4)
                    .map(|index| format!("!{index}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(text, "!faber.kernel.annotations = !{{{kernel_references}}}").ok();
                // NVVM kernels carry the same compiler-owned
                // `!{ptr @<entry>, !"kernel", i32 1}` node set; the NVPTX
                // backend reads `!nvvm.annotations` to select kernel entries.
                // This is metadata, not the host-unsupported `"kernel"`
                // function attribute.
                writeln!(text, "!nvvm.annotations = !{{{references}}}").ok();
                for (index, (kernel, workgroup)) in kernels.iter().enumerate() {
                    writeln!(text, "!{index} = !{{ptr @{kernel}, !\"kernel\", i32 1}}").ok();
                    for (axis, size) in [('x', workgroup.x), ('y', workgroup.y), ('z', workgroup.z)]
                    {
                        let node = kernels.len()
                            + index * 3
                            + match axis {
                                'x' => 0,
                                'y' => 1,
                                _ => 2,
                            };
                        writeln!(
                            text,
                            "!{node} = !{{ptr @{kernel}, !\"maxntid{axis}\", i32 {size}}}"
                        )
                        .ok();
                    }
                }
            }
            Self::Amdgcn(arch) => {
                writeln!(
                    text,
                    "attributes {AMDGCN_KERNEL_ATTRIBUTES} = {{ nounwind \"denormal-fp-math-f32\"=\"ieee,ieee\" \"target-cpu\"=\"{}\" \"target-features\"=\"{}\" }}",
                    arch.name(),
                    amdgcn_target_features(arch)
                ).ok();
            }
        }
        Some(text)
    }

    /// One private (per-thread stack) slot: the instruction(s) that bind
    /// `name` to a pointer to a fresh `allocation` (the text after `alloca `,
    /// e.g. `float` or `[3 x i64], align 8`). NVPTX allocas are ordinary. The
    /// AMDGPU data layout puts allocas in `addrspace(5)`, so the slot is
    /// allocated there and `name` is its flat-pointer cast: every load and
    /// store through `ptr name` is unchanged. Same line discipline as
    /// [`Self::work_item`].
    pub(crate) fn private_alloca(self, name: &str, allocation: &str) -> String {
        match self {
            Self::Nvptx => format!("{name} = alloca {allocation}"),
            Self::Amdgcn(_) => {
                let slot = match name.strip_suffix('"') {
                    Some(quoted) => format!("{quoted}.private\""),
                    None => format!("{name}.private"),
                };
                format!(
                    "{slot} = alloca {allocation}, addrspace(5)\n  \
                     {name} = addrspacecast ptr addrspace(5) {slot} to ptr"
                )
            }
        }
    }

    /// Rewrite every `alloca` line of emitted IR into the target's private
    /// memory form ([`Self::private_alloca`]). Every function body the emitter
    /// writes passes through here once, after allocas are hoisted into the
    /// entry block, so no `alloca` site can write the wrong address space. The
    /// identity on NVPTX.
    pub(crate) fn lower_private_memory(self, ir: &str) -> String {
        if self == Self::Nvptx || !ir.contains(" = alloca ") {
            return ir.to_owned();
        }
        let mut output = String::with_capacity(ir.len() + ir.len() / 8);
        for line in ir.split_inclusive('\n') {
            let (body, newline) = match line.strip_suffix('\n') {
                Some(body) => (body, "\n"),
                None => (line, ""),
            };
            let trimmed = body.trim_start();
            if let Some((name, allocation)) = trimmed.split_once(" = alloca ")
                && name.starts_with('%')
                && !name.contains(char::is_whitespace)
            {
                let indent = &body[..body.len() - trimmed.len()];
                output.push_str(indent);
                output.push_str(&self.private_alloca(name, allocation));
            } else {
                output.push_str(body);
            }
            output.push_str(newline);
        }
        output
    }

    /// The first `alloca` of finished IR that is not in this target's private
    /// memory, or `None`. [`Self::lower_private_memory`] leaves none behind when
    /// every function body passed through it; this proves it for the module, so
    /// an emission path that bypasses the funnel fails by name instead of
    /// producing IR the backend rejects.
    pub(crate) fn unlowered_private_memory(self, ir: &str) -> Option<String> {
        match self {
            Self::Nvptx => None,
            Self::Amdgcn(_) => ir
                .lines()
                .find(|line| line.contains(" = alloca ") && !line.contains("addrspace(5)"))
                .map(|line| line.trim().to_owned()),
        }
    }
}
