//! Device, GPU, spanning, and mock-driver integration suite.
//!
//! Built as a single test binary (`--test device_suite`) so the compiler,
//! Cranelift JIT, and device runtimes link once across all hardware and
//! fake-driver test modules.

#![allow(clippy::result_large_err)]

pub(crate) mod exit_status {
    #[allow(unused_imports)]
    pub(crate) use faber_cli::exit_status::*;
}

#[path = "."]
pub(crate) mod package {
    #[allow(unused_imports)]
    pub(crate) use faber_cli::package::{
        FailureRendering, config_with_locale, with_lowered_package_mir,
    };

    pub(crate) mod clif_jit {
        #[allow(unused_imports)]
        pub(crate) use faber_cli::package::EngineBanner;
    }

    #[path = "."]
    pub(crate) mod clif_device {
        #[allow(unused_imports)]
        pub(crate) use faber_cli::device_cli::device_test_hooks::DefaultKernelRoute;

        #[allow(dead_code, clippy::too_many_arguments)]
        pub(crate) fn run_default_kernel_package(
            config: &radix::module::driver::Config,
            input: &std::path::Path,
            program_args: &[String],
            selection: radix::program::mir::DeviceSelection,
            shape: super::mir::CpuDeviceShape,
            debug_note: bool,
            banner: super::clif_jit::EngineBanner,
            _pre_exec_cleanup: Option<()>,
            rendering: &super::FailureRendering,
            package_prep: bool,
            _stats_reporter: Option<()>,
            _cluster: Option<()>,
        ) -> DefaultKernelRoute {
            faber_cli::device_cli::device_test_hooks::run_default_kernel_package_simple(
                config,
                input,
                program_args,
                selection,
                shape,
                debug_note,
                banner,
                rendering,
                package_prep,
            )
        }

        #[path = "device_test_support.rs"]
        pub(crate) mod test_support;
    }

    #[path = "."]
    pub(crate) mod device_kernels {
        #[allow(unused_imports)]
        pub(crate) use faber_cli::device_cli::device_kernels::*;

        #[path = "device/device_kernels_test.rs"]
        mod tests;
    }

    pub(crate) mod device_kernels_amd {
        #[allow(unused_imports)]
        pub(crate) use faber_device_runtime::device_kernels_amd::*;
    }

    pub(crate) mod device_kernels_cuda {
        #[allow(unused_imports)]
        pub(crate) use faber_device_runtime::device_kernels_cuda::*;
    }

    pub(crate) mod device_kernels_metal {
        #[allow(unused_imports)]
        pub(crate) use faber_device_runtime::device_kernels_metal::*;
    }

    pub(crate) mod kir_document {
        #[allow(unused_imports)]
        pub(crate) use faber_cli::package::kir_document::*;
    }

    pub(crate) mod mir {
        #[allow(unused_imports)]
        pub(crate) use faber_cli::device_cli::cpu_proba;
        #[allow(unused_imports)]
        pub(crate) use faber_cli::device_cli::mir_session::*;
        #[allow(unused_imports)]
        pub(crate) use faber_device_runtime::session::{
            AdmittedDeviceSession, open_device_session,
        };
    }

    pub(crate) mod test_support {
        use radix::module::diagnostics::{Diagnostic, DiagnosticArg};
        use std::ops::Deref;
        use std::path::{Path, PathBuf};
        use tempfile::TempDir;

        #[allow(dead_code)]
        pub(crate) fn stdout_section(fab: &Path) -> String {
            let source = std::fs::read_to_string(fab)
                .unwrap_or_else(|error| panic!("read {}: {error}", fab.display()));
            radix::module::driver::stream_section_text(
                &source,
                radix::module::driver::SectionStream::Stdout,
            )
            .unwrap_or_else(|| panic!("{} has no +++ stdout section", fab.display()))
        }

        #[allow(dead_code)]
        pub(crate) fn stdout_section_lines(fab: &Path) -> Vec<String> {
            stdout_section(fab).lines().map(str::to_owned).collect()
        }

        #[allow(dead_code)]
        pub(crate) fn diagnostic_has_arg(
            diag: &Diagnostic,
            name: &'static str,
            value: impl Into<String>,
        ) -> bool {
            diag.args.contains(&DiagnosticArg::new(name, value))
        }

        pub(crate) struct TestDir {
            inner: TempDir,
        }

        impl TestDir {
            #[allow(dead_code)]
            pub(crate) fn path(&self) -> &Path {
                self.inner.path()
            }
        }

        impl Deref for TestDir {
            type Target = Path;

            fn deref(&self) -> &Path {
                self.inner.path()
            }
        }

        impl AsRef<Path> for TestDir {
            fn as_ref(&self) -> &Path {
                self.inner.path()
            }
        }

        impl From<&TestDir> for PathBuf {
            fn from(dir: &TestDir) -> PathBuf {
                dir.path().to_path_buf()
            }
        }

        #[allow(dead_code)]
        pub(crate) fn test_temp_dir(label: &str) -> TestDir {
            let inner = tempfile::Builder::new()
                .prefix(&format!("faber-{label}-"))
                .tempdir()
                .expect("create temp dir");
            TestDir { inner }
        }
    }

    #[path = "device/device_test.rs"]
    pub(crate) mod device;

    #[cfg(all(
        test,
        feature = "run",
        feature = "device",
        feature = "device-runtime",
        feature = "mir-clif",
        feature = "mir-metal"
    ))]
    #[path = "device/space_opt_hw_test.rs"]
    pub(crate) mod space_opt_hw_test;

    #[cfg(all(
        test,
        feature = "run",
        feature = "device",
        feature = "device-runtime",
        feature = "mir-clif",
        feature = "mir-metal"
    ))]
    #[path = "device/space_opt_diff_test.rs"]
    pub(crate) mod space_opt_diff_test;

    #[cfg(all(
        test,
        feature = "run",
        feature = "device",
        feature = "device-runtime",
        feature = "mir-clif",
        feature = "mir-metal"
    ))]
    #[path = "device/space_opt_walkthrough_test.rs"]
    pub(crate) mod space_opt_walkthrough_test;
}
