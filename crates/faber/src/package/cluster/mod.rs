//! Product-owned cluster configuration and prepared-entry worker service.

pub(crate) mod client;
pub(crate) mod config;
pub(crate) mod local;
mod open;
pub(crate) mod runtime;
pub(crate) mod worker;

/// Start a native prepared-entry worker from an explicit job configuration.
///
/// # Errors
/// Returns an error when the configuration cannot be read or validated, or the worker cannot
/// initialize its runtime, credentials, or endpoint.
pub fn run_worker_file(path: &std::path::Path) -> Result<(), String> {
    worker::run_worker(config::ClusterWorkerConfig::read(path)?)
}

/// Admit explicit worker placement without changing the package's device class.
///
/// # Errors
/// Returns a failure when the cluster configuration cannot be read or shaped, requested
/// placement differs from its topology, the cluster cannot be opened, or package execution fails.
pub fn run_package<H: radix_mir_runner::Host + ?Sized>(
    compiler: &radix::module::driver::Config,
    input: &std::path::Path,
    path: &std::path::Path,
    partitions: Option<u32>,
    threads: Option<u32>,
    host: &mut H,
    collect_stats: bool,
) -> Result<super::mir::DeviceSessionRun, super::mir::DeviceSessionFailure> {
    let error = |detail: String| {
        super::mir::DeviceSessionFailure::from(vec![
            super::mir::mir_issue_diag(input, "cluster_configuration_invalid", detail.clone())
                .with_arg("detail", detail),
        ])
    };
    let config = client::ClusterConfig::read(path).map_err(&error)?;
    let (count, workers) = config.shape().map_err(&error)?;
    if partitions.is_some_and(|n| n != count) || threads.is_some_and(|n| n != workers) {
        return Err(error(
            "requested partition/thread count differs from topology".into(),
        ));
    }
    let started = std::time::Instant::now();
    let (opened, receipt) = open::open(config).map_err(|error| {
        super::mir::DeviceSessionFailure::from(vec![super::host_factory::host_error_diagnostic(
            &error,
        )])
    })?;
    super::mir::run_package_on_opened_cluster(
        compiler,
        input,
        opened,
        receipt,
        started,
        host,
        collect_stats,
    )
}
