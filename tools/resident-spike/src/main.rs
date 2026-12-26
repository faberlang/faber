// Local macOS/arm64 experiment. Only run trusted fixtures from prepare.
mod image;
use std::{
    fs,
    io::{ErrorKind, Read, Write},
    os::{fd::AsRawFd, unix::net::UnixStream},
    time::Instant,
};
struct Case {
    path: String,
    entry: faber_rt_clif::Incipit,
    out: String,
    err: Vec<String>,
    diagnostics: String,
    exit: Option<i32>,
}
impl Case {
    fn load(path: &str, imports: &image::Symbols, bytes: &[u8]) -> Result<Self, String> {
        let entry = image::load(bytes, imports)?;
        let src = fs::read_to_string(path).unwrap();
        let (meta, body) = src
            .strip_prefix("+++ toml\n")
            .unwrap()
            .split_once("+++ faber\n")
            .unwrap();
        let doc = toml::from_str::<toml::Table>(meta).unwrap();
        let expect = doc.get("case").and_then(|c| c.get("expect"));
        let get = |key: &str| expect.and_then(|e| e.get(key));
        let exit = if get("exit_nonzero").and_then(|e| e.as_bool()) == Some(true) {
            None
        } else {
            Some(get("exit").and_then(|e| e.as_integer()).unwrap_or(0) as i32)
        };
        let err = match get("stderr_contains") {
            None => vec![],
            Some(toml::Value::String(s)) => vec![s.clone()],
            Some(toml::Value::Array(a)) => {
                a.iter().map(|s| s.as_str().unwrap().to_owned()).collect()
            }
            _ => return Err("unsupported stderr predicate".into()),
        };
        let out = body.split_once("+++ text stdout\n").unwrap().1.to_owned();
        Ok(Self {
            path: path.into(),
            entry,
            out,
            err,
            diagnostics: String::new(),
            exit,
        })
    }
    fn matches(&self, status: i32, out: &str, err: &str) -> bool {
        status >= 0
            && self.exit.map_or(status != 0, |x| x == status)
            && radix::module::driver::normalize_section_text(&self.out)
                == radix::module::driver::normalize_section_text(out)
            && self.err.iter().all(|s| {
                if radix::module::diagnostics::is_flat_diagnostic_code(s) {
                    self.diagnostics
                        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                        .any(|w| w == s)
                } else {
                    err.contains(s) || self.diagnostics.contains(s)
                }
            })
    }
}
struct Worker {
    pid: i32,
    control: UnixStream,
    out: UnixStream,
    err: UnixStream,
    task: usize,
    start: Instant,
}
fn drain(stream: &mut UnixStream) -> String {
    let mut bytes = vec![];
    if let Err(e) = stream.read_to_end(&mut bytes) {
        assert_eq!(e.kind(), ErrorKind::WouldBlock);
    }
    String::from_utf8(bytes).unwrap()
}
impl Worker {
    fn spawn(cases: &[Case]) -> Self {
        let (control, mut child) = UnixStream::pair().unwrap();
        let (out, o) = UnixStream::pair().unwrap();
        let (err, e) = UnixStream::pair().unwrap();
        // Parent stays single threaded and never enters the Faber runtime.
        let pid = unsafe { libc::fork() };
        assert!(pid >= 0);
        if pid == 0 {
            drop(control);
            unsafe {
                assert_eq!(libc::dup2(o.as_raw_fd(), 1), 1);
                assert_eq!(libc::dup2(e.as_raw_fd(), 2), 2);
            }
            let mut req = [0; 4];
            while child.read_exact(&mut req).is_ok() {
                let id = u32::from_ne_bytes(req);
                if id == u32::MAX {
                    break;
                }
                let code = unsafe { faber_rt_clif::run_program(vec![], cases[id as usize].entry) };
                child.write_all(&code.to_ne_bytes()).unwrap();
            }
            unsafe { libc::_exit(0) }
        }
        out.set_nonblocking(true).unwrap();
        err.set_nonblocking(true).unwrap();
        Self {
            pid,
            control,
            out,
            err,
            task: 0,
            start: Instant::now(),
        }
    }
    fn submit(&mut self, i: usize, n: usize) {
        self.task = i;
        self.start = Instant::now();
        self.control
            .write_all(&((i % n) as u32).to_ne_bytes())
            .unwrap();
    }
    fn wait(&self) -> i32 {
        let mut s = 0;
        assert_eq!(unsafe { libc::waitpid(self.pid, &mut s, 0) }, self.pid);
        if libc::WIFEXITED(s) {
            libc::WEXITSTATUS(s)
        } else {
            -libc::WTERMSIG(s)
        }
    }
}
fn main() {
    let start = Instant::now();
    let args: Vec<_> = std::env::args().collect();
    let count: usize = args[1].parse().unwrap();
    let jobs: usize = args[2].parse().unwrap();
    assert!(jobs > 0 && jobs <= 64 && count > 0);
    let imports = faber_rt_clif::runtime_symbols().into_iter().collect();
    let mut cases = vec![];
    let mut missing = 0;
    let resident = args.iter().any(|v| v == "--pipe");
    let mut ingest = std::time::Duration::ZERO;
    for path in fs::read_to_string(&args[3]).unwrap().lines() {
        let mut diagnostics = Vec::new();
        let bytes = if resident {
            let mut size = [0; 8];
            std::io::stdin()
                .read_exact(&mut size)
                .expect("compiler stopped early");
            let len = u64::from_le_bytes(size) as usize;
            assert!(len <= 64 * 1024 * 1024);
            if len == 0 {
                missing += 1;
                continue;
            }
            let mut bytes = vec![0; len];
            std::io::stdin().read_exact(&mut bytes).unwrap();
            std::io::stdin().read_exact(&mut size).unwrap();
            let len = u64::from_le_bytes(size) as usize;
            assert!(len < 16 * 1024 * 1024);
            diagnostics.resize(len, 0);
            std::io::stdin().read_exact(&mut diagnostics).unwrap();
            bytes
        } else {
            let file = format!("target/spike/obj/{}.o", path.replace('/', "_"));
            fs::read(file).unwrap_or_default()
        };
        let t = Instant::now();
        match std::panic::catch_unwind(|| Case::load(path, &imports, &bytes))
            .unwrap_or_else(|_| Err("loader panic".into()))
        {
            Ok(mut c) => {
                c.diagnostics = String::from_utf8(diagnostics).unwrap();
                cases.push(c)
            }
            Err(e) => {
                eprintln!("UNAVAILABLE {path}: {e}");
                missing += 1;
            }
        }
        ingest += t.elapsed();
    }
    if resident {
        eprintln!("ingest={ingest:?}");
    }
    if args.iter().any(|v| v == "--inject-failures") {
        unsafe extern "C" fn hang(_: *const std::ffi::c_void) -> i32 {
            loop {
                libc::pause();
            }
        }
        assert!(cases.len() >= 3);
        cases[0].entry = hang;
        cases[1].out.push_str("deliberate mismatch");
    }
    let n = cases.len();
    assert!(n > 0);
    let total = n.checked_mul(count).expect("invocation count overflow");
    let loaded = start.elapsed();
    let mut pool = vec![];
    let mut next = 0;
    for _ in 0..jobs.min(total) {
        let mut w = Worker::spawn(&cases);
        w.submit(next, n);
        pool.push(w);
        next += 1;
    }
    let mut failed = 0;
    let mut lost = 0;
    let mut seen = vec![false; total];
    while !pool.is_empty() {
        let mut fds: Vec<_> = pool
            .iter()
            .map(|w| libc::pollfd {
                fd: w.control.as_raw_fd(),
                events: libc::POLLIN,
                revents: 0,
            })
            .collect();
        let r = unsafe { libc::poll(fds.as_mut_ptr(), fds.len() as _, 100) };
        if r < 0 {
            assert_eq!(
                std::io::Error::last_os_error().kind(),
                ErrorKind::Interrupted
            );
            continue;
        }
        for i in (0..pool.len()).rev() {
            let w = &mut pool[i];
            if fds[i].revents == 0 {
                if w.start.elapsed().as_secs() < 2 {
                    continue;
                }
                unsafe {
                    libc::kill(w.pid, libc::SIGKILL);
                }
            }
            let mut reply = [0; 4];
            let dead = w.control.read_exact(&mut reply).is_err();
            let status = if dead {
                lost += 1;
                w.wait()
            } else {
                i32::from_ne_bytes(reply)
            };
            let out = drain(&mut w.out);
            let err = drain(&mut w.err);
            let c = &cases[w.task % n];
            assert!(!seen[w.task]);
            seen[w.task] = true;
            if (dead && status == 0) || !c.matches(status, &out, &err) {
                if resident || failed < 12 {
                    eprintln!(
                        "FAIL {} status={status} out={out:?} want={:?} err={err:?}",
                        c.path, c.out
                    );
                }
                failed += 1;
            }
            if next < total {
                if dead {
                    *w = Worker::spawn(&cases);
                }
                w.submit(next, n);
                next += 1;
            } else {
                if !dead {
                    w.control.write_all(&u32::MAX.to_ne_bytes()).unwrap();
                    assert_eq!(w.wait(), 0);
                }
                pool.swap_remove(i);
            }
        }
    }
    assert!(seen.iter().all(|x| *x));
    println!("images={n} unavailable={missing} workers={jobs} cases={total} failed={failed} worker_exits={lost} load={loaded:?} execute={:?}",start.elapsed()-loaded);
    if failed + missing > 0 {
        std::process::exit(1)
    }
}
