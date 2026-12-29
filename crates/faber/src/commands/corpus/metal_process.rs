//! Process-backed resident Metal workers. A failed or timed-out child is replaced by the scheduler.
use super::metal_scheduler::{
    CaseExecutionOutput, CaseVerdict, DevicePlacement, LaunchReceipt, MetalCaseSpec,
    MetalWorkerHandle, MetalWorkerRequest, MetalWorkerResponse, MetalWorkerRuntime,
    WorkerResourceState,
};
use std::io::{self, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const FRAME_LIMIT: usize = 1024 * 1024;
// A worker's output capture is a regular file. Limit writes in the child before any fixture runs;
// exceeding the bound terminates the worker and is reported as WorkerExit by the supervisor.
pub(super) const CAPTURE_LIMIT: libc::rlim_t = 1024 * 1024;

pub(super) struct ProcessRuntime;

pub(super) struct ProcessWorker {
    child: Option<Child>,
    state: WorkerResourceState,
    error: Option<String>,
    _temp: Option<tempfile::TempDir>,
}

fn empty_state() -> WorkerResourceState {
    WorkerResourceState {
        context_id: 0,
        pipeline_cache_id: 0,
        cached_pipelines: 0,
        pipeline_cache_hits: 0,
        retained_case_buffers: 0,
    }
}

fn read_frame<T: serde::de::DeserializeOwned>(
    child: &mut Child,
    timeout: Duration,
) -> Result<T, String> {
    let output = child.stdout.as_mut().ok_or("missing worker control pipe")?;
    let deadline = Instant::now() + timeout;
    let mut bytes = Vec::new();
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err("worker deadline exceeded".into());
        }
        let mut fd = libc::pollfd {
            fd: output.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = remaining.as_millis().clamp(1, i32::MAX as u128) as i32;
        // SAFETY: the descriptor is owned by this worker and remains live throughout poll.
        let ready = unsafe { libc::poll(&mut fd, 1, ms) };
        if ready == 0 {
            return Err("worker deadline exceeded".into());
        }
        if ready < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err.to_string());
        }
        let mut chunk = [0; 4096];
        let read = output.read(&mut chunk).map_err(|e| e.to_string())?;
        if read == 0 {
            return Err("worker closed its control pipe".into());
        }
        if let Some(end) = chunk[..read].iter().position(|&byte| byte == b'\n') {
            if end + 1 != read {
                return Err("unexpected data after worker frame".into());
            }
            bytes.extend_from_slice(&chunk[..end]);
            if bytes.len() > FRAME_LIMIT {
                return Err("worker frame exceeds limit".into());
            }
            break;
        }
        bytes.extend_from_slice(&chunk[..read]);
        if bytes.len() > FRAME_LIMIT {
            return Err("worker frame exceeds limit".into());
        }
    }
    serde_json::from_slice(&bytes).map_err(|e| format!("invalid worker frame: {e}"))
}

fn limit_capture(command: &mut Command) {
    // SAFETY: the closure calls only async-signal-safe libc functions after fork.
    unsafe {
        command.pre_exec(|| {
            let mut limits = std::mem::MaybeUninit::<libc::rlimit>::uninit();
            if libc::getrlimit(libc::RLIMIT_FSIZE, limits.as_mut_ptr()) != 0 {
                return Err(io::Error::last_os_error());
            }
            let mut limits = limits.assume_init();
            limits.rlim_cur = limits.rlim_cur.min(CAPTURE_LIMIT);
            if libc::setrlimit(libc::RLIMIT_FSIZE, &limits) != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }
}

impl MetalWorkerRuntime for ProcessRuntime {
    type Handle = ProcessWorker;
    fn open_worker(&self, _worker_id: usize, _generation: u64) -> Self::Handle {
        let temp = tempfile::tempdir().map_err(|e| e.to_string());
        let result = temp.as_ref().map_err(Clone::clone).and_then(|dir| {
            std::env::current_exe()
                .map_err(|e| e.to_string())
                .and_then(|exe| {
                    let mut command = Command::new(exe);
                    command
                        .arg("--internal-metal-worker")
                        .process_group(0)
                        .env("TMPDIR", dir.path())
                        .stdin(Stdio::piped())
                        .stdout(Stdio::piped())
                        .stderr(Stdio::inherit());
                    limit_capture(&mut command);
                    command.spawn().map_err(|e| e.to_string())
                })
        });
        let (child, error) = match result {
            Ok(child) => (Some(child), None),
            Err(error) => (None, Some(error)),
        };
        let mut worker = ProcessWorker {
            child,
            state: empty_state(),
            error,
            _temp: temp.ok(),
        };
        if let Some(child) = worker.child.as_mut() {
            match read_frame(child, Duration::from_secs(30)) {
                Ok(state) => worker.state = state,
                Err(e) => worker.error = Some(e),
            }
        }
        worker
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_file_limit_bounds_oversized_capture() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("capture");
        let file = std::fs::File::create(&path).unwrap();
        let mut command = Command::new("/bin/dd");
        command
            .args(["if=/dev/zero", "bs=1048576", "count=2"])
            .stdout(Stdio::from(file))
            .stderr(Stdio::null());
        limit_capture(&mut command);
        assert!(!command.status().unwrap().success());
        assert!(std::fs::metadata(path).unwrap().len() <= CAPTURE_LIMIT);
    }
}

impl MetalWorkerHandle for ProcessWorker {
    fn resource_state(&self) -> WorkerResourceState {
        self.state.clone()
    }
    fn execute_case(&mut self, spec: &MetalCaseSpec) -> CaseExecutionOutput {
        let result = if let Some(error) = self.error.take() {
            Err(error)
        } else {
            let child = self
                .child
                .as_mut()
                .expect("worker exists after successful startup");
            let request = MetalWorkerRequest {
                path: spec.path.clone(),
                reps: spec.reps,
            };
            serde_json::to_vec(&request)
                .map_err(|e| e.to_string())
                .and_then(|mut frame| {
                    frame.push(b'\n');
                    let input = child.stdin.as_mut().ok_or("missing worker input")?;
                    input
                        .write_all(&frame)
                        .and_then(|()| input.flush())
                        .map_err(|e| e.to_string())?;
                    read_frame::<MetalWorkerResponse>(child, spec.timeout)
                })
        };
        match result {
            Ok(response) => {
                self.state = response.state;
                response.output
            }
            Err(error) => {
                if let Some(child) = &mut self.child {
                    terminate(child);
                }
                self.child = None;
                CaseExecutionOutput {
                    verdict: CaseVerdict::WorkerExit,
                    actual_device: DevicePlacement::None,
                    launch: LaunchReceipt::default(),
                    peak_case_buffers: 0,
                    retained_buffers_after: 0,
                    session_released: false,
                    detail: Some(error),
                }
            }
        }
    }
}

impl Drop for ProcessWorker {
    fn drop(&mut self) {
        if let Some(child) = &mut self.child {
            // A failed/hung worker must never keep the corpus command alive at shutdown.
            terminate(child);
        }
    }
}

fn terminate(child: &mut Child) {
    // SAFETY: each worker starts in its own process group. Negative PID addresses that group.
    unsafe {
        libc::kill(-(child.id() as libc::pid_t), libc::SIGKILL);
    }
    let _ = child.wait();
}
