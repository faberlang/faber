/// Target-neutral worker-count policy for generated host programs.
///
/// A fixed value is baked as a literal by the selected source emitter. The runtime default asks
/// that emitter to calculate half of the available cores at startup, with a floor of one.
#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum HostWorkerCount {
    /// Resolve half of the available cores in the generated program at runtime.
    RuntimeDefault,
    /// Use exactly this positive number of workers in the generated program.
    Fixed(std::num::NonZeroU32),
}
