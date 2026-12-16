//! Cranelift KIR stage attachment for the CPU engine (feature `mir-clif`).
//!
//! Packages the native chunk executors the Cranelift KIR printer produced with
//! the launch-binding signature `run_native_chunk` needs, and names the KIR
//! stages a CPU image runs. A kernel with no executor is refused by the run
//! route by name (`ENGINE002`) before the session runs. There is no interpreted
//! lane fallback.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use radix_device_cpu::{GatherRows, GatherSite, NativeSignature};
use radix_mir_clif::kernel::LaneKernelJit;

use crate::device::cpu_kir::KirWriteStripes;

/// One compiled kernel entry: the executor image plus its launch ABI facts.
pub struct NativeChunk {
    /// The executor image; dropping it releases the code, so it stays here.
    jit: Arc<LaneKernelJit>,
    /// Launch-binding signature for `run_native_chunk`.
    signature: NativeSignature,
}

impl std::fmt::Debug for NativeChunk {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NativeChunk")
            .field("signature", &self.signature)
            .finish_non_exhaustive()
    }
}

impl NativeChunk {
    /// The compiled entry pointer; the image keeps it alive.
    pub fn entry(&self) -> radix_mir_clif::kernel::ChunkEntry {
        self.jit.entry()
    }

    /// The launch-binding signature for `run_native_chunk`.
    pub fn signature(&self) -> &NativeSignature {
        &self.signature
    }
}

/// One compiled KIR stage of a CPU image: the native chunk executor the
/// Cranelift KIR printer produced and the launch-binding signature
/// `run_native_chunk` needs. Its binding rows are the stage's own, in slot
/// order, so a KIR launch binds them as it binds any KIR stage.
pub struct KirChunk {
    stage: radix_kir_clif::kir::KirLaneStage,
    signature: NativeSignature,
    /// The proven lane-write stripes this stage's chunks may restrict their seeding and diffing
    /// to, or `None` when the stage keeps whole views.
    stripes: Option<KirWriteStripes>,
    /// Whether this stage was lowered with a `SplitLanes` window and slab origins, so it may run
    /// inside a private-window chunked stream launch.
    windowed: bool,
    /// The logical kernel the stage serves: faults name it, as they name a native kernel, not
    /// the printed stage symbol.
    kernel: String,
}

impl KirChunk {
    pub fn new(
        stage: radix_kir_clif::kir::KirLaneStage,
        signature: NativeSignature,
        kernel: &str,
        stripes: Option<KirWriteStripes>,
        windowed: bool,
    ) -> Self {
        Self {
            stage,
            signature,
            stripes,
            windowed,
            kernel: kernel.to_owned(),
        }
    }

    /// Name the logical kernel this stage serves.
    pub fn set_kernel(&mut self, kernel: &str) {
        kernel.clone_into(&mut self.kernel);
    }

    /// Record where this stage's gather fault keeps its ids and row extent.
    pub fn set_gather_site(&mut self, site: super::kir_target::KirGatherSite) {
        use super::kir_target::KirGatherRows;
        self.signature.gather = vec![GatherSite {
            ids: site.ids,
            rows: match site.rows {
                KirGatherRows::Binding { binding, offset } => {
                    GatherRows::Constants { binding, offset }
                }
                KirGatherRows::Literal(rows) => GatherRows::Literal(rows),
            },
            id_width: site.id_width,
            id_signed: site.id_signed,
        }];
    }

    /// The logical kernel entry this stage serves.
    pub fn kernel(&self) -> &str {
        &self.kernel
    }

    /// The compiled entry pointer; the stage keeps it alive.
    pub fn entry(&self) -> radix_kir_clif::kir::KirChunkEntry {
        self.stage.entry()
    }

    pub fn signature(&self) -> &NativeSignature {
        &self.signature
    }

    /// The lane-write stripe plan a chunk of this stage resolves to its own lanes, when the
    /// stage is a proven linear lane launch.
    pub fn write_stripes(&self) -> Option<&KirWriteStripes> {
        self.stripes.as_ref()
    }

    /// Whether this stage was lowered for split-lane private-window execution.
    pub fn is_windowed(&self) -> bool {
        self.windowed
    }
}

/// The KIR stages a CPU image runs: each stage by its printed entry symbol,
/// and the logical kernel entries they serve. A served kernel has no other
/// executor and needs none.
#[derive(Default)]
pub struct KirTable {
    pub stages: BTreeMap<String, Arc<KirChunk>>,
    pub served: BTreeSet<String>,
}
