//! Subprocess-free lifecycle and isolation tests for restricted native startup.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Mutex;

use faber_leaf::registry::{ENTROPY_SERVICE, ServiceDescriptor, ServiceFamily};
use faber_leaf::{Arg, Reply};

use super::{RestrictedRunHooks, run_program_restricted, with_run_arena_restricted};
use crate::services::{ProcessContextHooks, ServiceBinding, active};
use crate::{
    __faber_clif_v1_cli_help, __faber_clif_v1_entry_args, __faber_clif_v1_print_bool,
    __faber_clif_v1_set_display_tokens, __faber_clif_v1_text_from_bool, Arena, OUT, arguments,
    cli_command, cli_usage, emit, set_cli_command, set_cli_usage, text_str, text_string,
    with_arguments,
};

// Serialize tests that inspect crate-global `OUT` or `CONTEXT` or global `ENTROPY_SERVICE`.
static GLOBAL_TEST_LOCK: Mutex<()> = Mutex::new(());

thread_local! {
    static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static STATEFUL_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static DISABLED_RESET_COUNT: Cell<usize> = const { Cell::new(0) };
    static OBSERVED_ARENA: Cell<usize> = const { Cell::new(0) };
}

fn record(event: impl Into<String>) {
    EVENTS.with(|events| events.borrow_mut().push(event.into()));
}

fn take_events() -> Vec<String> {
    EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
}

fn reset_conv_hook() {
    let arena_live = OBSERVED_ARENA.with(Cell::get) != 0;
    let binding_live = active().is_some();
    record(format!("conv:arena={arena_live}:binding={binding_live}"));
}

fn reset_prod_hook() {
    record("prod");
}

fn reset_db_hook() {
    record("svc:db");
}

fn reset_entropy_custom_hook() {
    let was_active = STATEFUL_ACTIVE.replace(false);
    record(format!("svc:entropy:was_active={was_active}"));
}

fn reset_disabled_hook() {
    DISABLED_RESET_COUNT.with(|c| c.set(c.get() + 1));
    record("svc:disabled");
}

fn record_argv(args: Vec<String>) {
    record(format!("argv:{}", args.join(",")));
}

fn record_script(path: Option<String>) {
    record(format!("script:{}", path.unwrap_or_default()));
}

fn norm_id(route: &str) -> Cow<'_, str> {
    Cow::Borrowed(route)
}

const CUSTOM_LIFECYCLE_SERVICES: &[ServiceDescriptor] = &[
    ServiceDescriptor {
        family: ServiceFamily::Db,
        dispatch_rank: ServiceFamily::Db.dispatch_rank(),
        teardown_rank: ServiceFamily::Db.teardown_rank(),
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_id,
        is_route: |_| false,
        serve: |_, _| None,
        reset: Some(reset_db_hook),
    },
    ServiceDescriptor {
        family: ServiceFamily::Entropy,
        dispatch_rank: ServiceFamily::Entropy.dispatch_rank(),
        teardown_rank: ServiceFamily::Entropy.teardown_rank(),
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_id,
        is_route: |_| false,
        serve: |_, _| None,
        reset: Some(reset_entropy_custom_hook),
    },
];

// Defined only to verify an unreferenced descriptor is never invoked.
#[allow(dead_code)]
const DISABLED_SERVICES: &[ServiceDescriptor] = &[ServiceDescriptor {
    family: ServiceFamily::Fs,
    dispatch_rank: ServiceFamily::Fs.dispatch_rank(),
    teardown_rank: ServiceFamily::Fs.teardown_rank(),
    canonical_families: &[],
    legacy_prefixes: &[],
    normalize_route: norm_id,
    is_route: |_| false,
    serve: |_, _| None,
    reset: Some(reset_disabled_hook),
}];

const ENTROPY_CUSTOM_ONLY_SERVICES: &[ServiceDescriptor] = &[ServiceDescriptor {
    family: ServiceFamily::Entropy,
    dispatch_rank: ServiceFamily::Entropy.dispatch_rank(),
    teardown_rank: ServiceFamily::Entropy.teardown_rank(),
    canonical_families: &[],
    legacy_prefixes: &[],
    normalize_route: norm_id,
    is_route: |route| route == "aleator:fractum",
    serve: |_, _| None,
    reset: Some(reset_entropy_custom_hook),
}];

const ENTROPY_ONLY_SERVICES: &[ServiceDescriptor] = &[ENTROPY_SERVICE];

unsafe fn list_texts(list: *const crate::List) -> Vec<String> {
    let slice = unsafe { (*list).items.as_slice() };
    slice
        .iter()
        .map(|cell| unsafe { text_string(cell.1 as *const u8) })
        .collect()
}

unsafe extern "C" fn return_exit_seven(arena: *const c_void) -> i32 {
    let arena_ptr = arena.cast::<Arena>();
    let list = __faber_clif_v1_entry_args(arena_ptr);
    let captured = unsafe { list_texts(list) };
    assert_eq!(captured, vec!["flag", "val"]);
    7
}

#[test]
fn consecutive_runs_update_arguments_and_respect_process_context_binding() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(take_events());

    // Run 1: minimal (no ProcessContextHooks).
    let minimal = RestrictedRunHooks::minimal();
    let seen1 = unsafe {
        with_run_arena_restricted(
            minimal,
            vec!["alpha".to_owned(), "beta".to_owned()],
            Some("ignored.fab".to_owned()),
            |arena| {
                assert!(active().is_some_and(|b| !b.has_process_context()));
                assert_eq!(with_arguments(<[String]>::to_vec), vec!["alpha", "beta"]);
                let list = __faber_clif_v1_entry_args(arena.cast::<Arena>());
                list_texts(list)
            },
        )
    };
    assert_eq!(seen1, vec!["alpha", "beta"]);
    assert!(take_events().is_empty());
    // After exit, no stale arguments remain in thread-local or global storage.
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(arguments().is_empty());

    // Run 2: distinct arguments with bound ProcessContextHooks.
    let with_proc = RestrictedRunHooks::from_binding(ServiceBinding::empty().with_process_context(
        ProcessContextHooks {
            install_argv: record_argv,
            install_script_path: record_script,
        },
    ));
    let seen2 = unsafe {
        with_run_arena_restricted(
            with_proc,
            vec!["gamma".to_owned()],
            Some("app.fab".to_owned()),
            |arena| {
                assert!(active().is_some_and(|b| b.has_process_context()));
                assert_eq!(with_arguments(<[String]>::to_vec), vec!["gamma"]);
                let list = __faber_clif_v1_entry_args(arena.cast::<Arena>());
                list_texts(list)
            },
        )
    };
    assert_eq!(seen2, vec!["gamma"]);
    assert_eq!(take_events(), vec!["argv:gamma", "script:app.fab"]);
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(arguments().is_empty());

    // Run 3: empty arguments clear prior state.
    let seen3 = unsafe {
        with_run_arena_restricted(minimal, Vec::new(), None, |arena| {
            assert!(with_arguments(<[String]>::to_vec).is_empty());
            let list = __faber_clif_v1_entry_args(arena.cast::<Arena>());
            list_texts(list)
        })
    };
    assert!(seen3.is_empty());
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(arguments().is_empty());
    assert!(active().is_none());

    // Alternating runs keep per-run arguments isolated and clean after every exit.
    for round in 0..8 {
        let expected = if round % 2 == 0 {
            vec![format!("even-{round}")]
        } else {
            vec![format!("odd-{round}"), "tail".to_owned()]
        };
        let observed = unsafe {
            with_run_arena_restricted(minimal, expected.clone(), None, |arena| {
                let list = __faber_clif_v1_entry_args(arena.cast::<Arena>());
                list_texts(list)
            })
        };
        assert_eq!(observed, expected);
        assert!(with_arguments(<[String]>::to_vec).is_empty());
        assert!(arguments().is_empty());
    }
}

#[test]
fn canonical_hook_order_arena_liveness_and_stateful_cleanup() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(take_events());
    DISABLED_RESET_COUNT.with(|c| c.set(0));
    STATEFUL_ACTIVE.with(|c| c.set(false));
    OBSERVED_ARENA.with(|c| c.set(0));

    let hooks = RestrictedRunHooks::from_services(CUSTOM_LIFECYCLE_SERVICES)
        .with_conversations(reset_conv_hook)
        .with_producers(reset_prod_hook);

    // Pre-seed stale CLI usage so startup reset is observable.
    set_cli_usage("stale-usage");
    set_cli_command("stale-cmd");

    let exit_code = unsafe {
        with_run_arena_restricted(hooks, vec!["x".to_owned()], None, |arena| {
            assert_eq!(cli_usage(), None);
            assert_eq!(cli_command(), None);
            set_cli_usage("run-usage");
            set_cli_command("run-cmd");
            STATEFUL_ACTIVE.with(|c| c.set(true));
            OBSERVED_ARENA.with(|c| c.set(arena.addr()));
            // Verify startup sequence already ran before the body.
            let startup = take_events();
            assert_eq!(
                startup,
                vec![
                    "conv:arena=false:binding=true",
                    "prod",
                    "svc:entropy:was_active=false",
                    "svc:db",
                ]
            );
            0
        })
    };
    assert_eq!(exit_code, 0);
    assert_eq!(cli_usage(), None);
    assert_eq!(cli_command(), None);
    assert!(!STATEFUL_ACTIVE.with(Cell::get));
    assert_eq!(DISABLED_RESET_COUNT.with(Cell::get), 0);
    assert_eq!(
        take_events(),
        vec![
            "conv:arena=true:binding=true",
            "prod",
            "svc:entropy:was_active=true",
            "svc:db",
        ]
    );
    assert!(active().is_none());
}

fn draw_float(binding: &ServiceBinding) -> f64 {
    match binding.serve_leaf("aleator:fractum", &[]) {
        Some(Ok(Reply::Float(v))) => v,
        other => panic!("expected Float reply from aleator:fractum, got {other:?}"),
    }
}

#[test]
fn entropy_service_resets_seed_between_restricted_runs() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hooks = RestrictedRunHooks::from_services(ENTROPY_ONLY_SERVICES);

    let (first_seeded, second_seeded) = unsafe {
        with_run_arena_restricted(hooks, Vec::new(), None, |_arena| {
            let binding = active().expect("active binding must be installed");
            assert!(binding.is_leaf_route("aleator:semina"));
            assert!(!binding.is_leaf_route("faber:db/open"));
            let seeded = binding.serve_leaf("aleator:semina", &[Arg::Int(42)]);
            assert!(matches!(seeded, Some(Ok(Reply::Unit))));
            let d1 = draw_float(&binding);
            let d2 = draw_float(&binding);
            (d1, d2)
        })
    };

    // After teardown reset, an unseeded draw must not continue the seed-42 stream.
    let unseeded_after = unsafe {
        with_run_arena_restricted(hooks, Vec::new(), None, |_arena| {
            let binding = active().expect("active binding must be installed");
            draw_float(&binding)
        })
    };
    assert_ne!(unseeded_after.to_bits(), second_seeded.to_bits());

    // Re-seeding 42 in a later run must reproduce the exact first draw.
    let reseeded = unsafe {
        with_run_arena_restricted(hooks, Vec::new(), None, |_arena| {
            let binding = active().expect("active binding must be installed");
            let seeded = binding.serve_leaf("aleator:semina", &[Arg::Int(42)]);
            assert!(matches!(seeded, Some(Ok(Reply::Unit))));
            draw_float(&binding)
        })
    };
    assert_eq!(reseeded.to_bits(), first_seeded.to_bits());
}

#[test]
fn unwind_preserves_teardown_flush_binding_and_arguments() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(take_events());
    STATEFUL_ACTIVE.with(|c| c.set(false));

    let hooks = RestrictedRunHooks::from_services(ENTROPY_CUSTOM_ONLY_SERVICES)
        .with_conversations(reset_conv_hook)
        .with_producers(reset_prod_hook);

    let outer = RestrictedRunHooks::minimal();
    let result = unsafe {
        with_run_arena_restricted(outer, vec!["outer".to_owned()], None, |_outer_arena| {
            let panic_res = catch_unwind(AssertUnwindSafe(|| {
                with_run_arena_restricted(hooks, vec!["inner".to_owned()], None, |arena| {
                    assert_eq!(with_arguments(<[String]>::to_vec), vec!["inner"]);
                    assert!(active().is_some_and(|b| {
                        b.is_leaf_route("aleator:fractum")
                            && b.family_of("faber:db/open").is_none()
                            && !b.recognizes_route("faber:db/open")
                            && b.serve_leaf("faber:db/open", &[]).is_none()
                    }));
                    set_cli_usage("panic-usage");
                    emit(0, "flush-before-unwind");
                    STATEFUL_ACTIVE.with(|c| c.set(true));
                    OBSERVED_ARENA.with(|c| c.set(arena.addr()));
                    drop(take_events());
                    panic!("simulated failure");
                });
            }));
            assert!(panic_res.is_err());
            // Outer binding and arguments must be restored after inner unwind.
            assert_eq!(with_arguments(<[String]>::to_vec), vec!["outer"]);
            assert!(active().is_some_and(|b| !b.has_process_context()));
            assert_eq!(cli_usage(), None);
            assert!(
                OUT.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty()
            );
            assert!(!STATEFUL_ACTIVE.with(Cell::get));
            true
        })
    };
    assert!(result);
    assert_eq!(
        take_events(),
        vec![
            "conv:arena=true:binding=true",
            "prod",
            "svc:entropy:was_active=true",
        ]
    );
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(active().is_none());
}

#[test]
fn display_tokens_and_buffered_output_stay_isolated_per_run() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hooks = RestrictedRunHooks::minimal();

    let first_word = unsafe {
        with_run_arena_restricted(hooks, Vec::new(), None, |arena| {
            let arena_ptr = arena.cast::<Arena>();
            let t = b"verum";
            let f = b"falsum";
            let n = b"nihil";
            let tup = b"par";
            __faber_clif_v1_set_display_tokens(
                arena_ptr,
                t.as_ptr(),
                i64::try_from(t.len()).unwrap_or(0),
                f.as_ptr(),
                i64::try_from(f.len()).unwrap_or(0),
                n.as_ptr(),
                i64::try_from(n.len()).unwrap_or(0),
                tup.as_ptr(),
                i64::try_from(tup.len()).unwrap_or(0),
            );
            __faber_clif_v1_print_bool(arena_ptr, 0, 1);
            assert!(
                !OUT.lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .is_empty()
            );
            let h = __faber_clif_v1_text_from_bool(arena_ptr, 1);
            text_str(crate::text_bytes(h)).into_owned()
        })
    };
    assert_eq!(first_word, "verum");
    assert!(
        OUT.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_empty()
    );

    let second_word = unsafe {
        with_run_arena_restricted(hooks, Vec::new(), None, |arena| {
            let arena_ptr = arena.cast::<Arena>();
            let h = __faber_clif_v1_text_from_bool(arena_ptr, 1);
            text_str(crate::text_bytes(h)).into_owned()
        })
    };
    assert_eq!(second_word, "true");
}

#[test]
fn run_program_restricted_returns_status_and_drives_cli_help() {
    let _lock = GLOBAL_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let hooks = RestrictedRunHooks::minimal();

    let status = unsafe {
        run_program_restricted(
            hooks,
            vec!["flag".to_owned(), "val".to_owned()],
            None,
            return_exit_seven,
        )
    };
    assert_eq!(status, 7);
    assert!(with_arguments(<[String]>::to_vec).is_empty());

    let asked = unsafe {
        with_run_arena_restricted(hooks, vec!["--help".to_owned()], None, |arena| {
            let msg = b"usage: demo";
            __faber_clif_v1_cli_help(
                arena.cast::<Arena>(),
                msg.as_ptr(),
                i64::try_from(msg.len()).unwrap_or(0),
            )
        })
    };
    assert_eq!(asked, 1);
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(active().is_none());

    let not_asked = unsafe {
        with_run_arena_restricted(
            hooks,
            vec!["--".to_owned(), "--help".to_owned()],
            None,
            |arena| {
                let msg = b"usage: demo";
                __faber_clif_v1_cli_help(
                    arena.cast::<Arena>(),
                    msg.as_ptr(),
                    i64::try_from(msg.len()).unwrap_or(0),
                )
            },
        )
    };
    assert_eq!(not_asked, 0);
    assert!(with_arguments(<[String]>::to_vec).is_empty());
    assert!(active().is_none());
}
