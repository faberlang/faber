//! Tests for the `runtime/clif` per-run service binding and lifecycle boundary.

use std::borrow::Cow;
use std::cell::RefCell;

use faber_leaf::registry::{STDIO_SERVICE, ServiceDescriptor, ServiceFamily};
use faber_leaf::{Arg, Reply};

use super::{
    CORE_BUILTINS, ProcessContextHooks, ServiceBinding, ServiceRunGuard, active, full_binding,
    is_builtin_route, with_binding,
};

thread_local! {
    static EVENTS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn record(event: impl Into<String>) {
    EVENTS.with(|events| events.borrow_mut().push(event.into()));
}

fn take_events() -> Vec<String> {
    EVENTS.with(|events| std::mem::take(&mut *events.borrow_mut()))
}

fn record_argv(args: Vec<String>) {
    record(format!("argv:{}", args.join(",")));
}

fn record_script_path(path: Option<String>) {
    record(format!("script:{}", path.unwrap_or_default()));
}

fn reset_entropy() {
    record("reset:entropy");
}

fn reset_db() {
    record("reset:db");
}

fn norm_id(route: &str) -> Cow<'_, str> {
    Cow::Borrowed(route)
}

const CONSOLE_SERVICES: &[ServiceDescriptor] = &[STDIO_SERVICE];
const LIFECYCLE_SERVICES: &[ServiceDescriptor] = &[
    ServiceDescriptor {
        family: ServiceFamily::Db,
        dispatch_rank: ServiceFamily::Db.dispatch_rank(),
        teardown_rank: ServiceFamily::Db.teardown_rank(),
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_id,
        is_route: |_| false,
        serve: |_, _| None,
        reset: Some(reset_db),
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
        reset: Some(reset_entropy),
    },
];

#[test]
fn core_builtins_are_recognized_even_with_empty_binding() {
    let empty = ServiceBinding::empty();
    assert!(!empty.has_process_context());
    assert!(!empty.allows_scoped_external());
    assert!(!empty.wire_stream_enabled());

    for &route in CORE_BUILTINS {
        assert!(is_builtin_route(route), "expected builtin: {route}");
        assert!(empty.recognizes_route(route), "expected openable: {route}");
        assert!(!empty.is_leaf_route(route), "not a leaf: {route}");
    }
    assert!(!empty.recognizes_route("faber:console/dic"));
    assert!(!empty.recognizes_route("faber:fs/lege"));
    assert!(!empty.recognizes_route("@owner/pkg:op"));
    assert!(!empty.has_external_fallback("@owner/pkg:op"));
    assert!(
        empty
            .serve_external_fallback("@owner/pkg:op", &[])
            .is_none()
    );
}

#[test]
fn console_only_binding_restricts_leaf_and_external_surfaces() {
    let console = ServiceBinding::from_services(CONSOLE_SERVICES);
    assert!(console.recognizes_route("faber:echo"));
    assert!(console.recognizes_route("faber:console/dic"));
    assert!(console.recognizes_route("faber:stdio/dic"));
    assert!(console.recognizes_route("consolum:dic"));
    assert_eq!(console.normalize_route("faber:console/dic"), "consolum:dic");
    assert_eq!(
        console.family_of("faber:console/dic"),
        Some(ServiceFamily::Stdio)
    );
    assert!(!console.recognizes_route("faber:fs/lege"));
    assert!(!console.recognizes_route("db:open"));
    assert!(!console.recognizes_route("@owner/pkg:op"));
    assert!(!console.allows_scoped_external());
    assert!(!console.wire_stream_enabled());
    assert!(console.serve_leaf("faber:db/open", &[]).is_none());
    assert!(matches!(
        console.serve_leaf("faber:console/dic", &[] as &[Arg]),
        Some(Err(_))
    ));
}

#[test]
fn guard_lifecycle_installs_survives_nesting_and_orders_teardown() {
    drop(take_events());

    assert!(active().is_none());
    let binding = ServiceBinding::from_services(LIFECYCLE_SERVICES).with_process_context(
        ProcessContextHooks {
            install_argv: record_argv,
            install_script_path: record_script_path,
        },
    );

    with_binding(binding, |outer| {
        assert!(active().is_some());
        outer.reset_services();
        outer.install_process_context(
            vec!["a".to_owned(), "b".to_owned()],
            Some("app.fab".to_owned()),
        );

        let inner = ServiceRunGuard::enter(ServiceBinding::from_services(CONSOLE_SERVICES));
        let current = active();
        assert!(current.is_some_and(|b| b.is_leaf_route("faber:console/dic")));
        assert!(current.is_some_and(|b| !b.has_process_context()));
        inner.install_process_context(vec!["ignored".to_owned()], Some("ignored.fab".to_owned()));
        inner.reset_services();
        drop(inner);

        assert!(active().is_some_and(|b| b.has_process_context()));
        outer.reset_services();
    });

    assert!(active().is_none());
    assert_eq!(
        take_events(),
        vec![
            "reset:entropy",
            "reset:db",
            "argv:a,b",
            "script:app.fab",
            "reset:entropy",
            "reset:db",
        ]
    );
}

#[test]
fn full_binding_keeps_reference_capabilities_and_with_run_arena_installs_it() {
    let full = full_binding();
    assert!(full.has_process_context());
    assert!(full.allows_scoped_external());
    assert!(full.wire_stream_enabled());
    assert!(full.recognizes_route("faber:fs/lege"));
    assert!(full.recognizes_route("faber:db/open"));
    assert!(full.recognizes_route("@owner/pkg:op"));
    assert!(matches!(
        full.serve_leaf("faber:entropy/uuid", &[]),
        Some(Ok(Reply::Str(s))) if s.len() == 36
    ));

    assert!(active().is_none());
    let observed = unsafe {
        crate::with_run_arena_with_script_path(vec![], None, |_arena| {
            active().is_some_and(|b| {
                b.has_process_context()
                    && b.allows_scoped_external()
                    && b.wire_stream_enabled()
                    && b.is_leaf_route("faber:console/dic")
            })
        })
    };
    assert!(observed);
    assert!(active().is_none());
}

#[test]
fn capability_provider_scoped_per_run_and_cleared_on_unwind() {
    use faber_leaf::machine_capability::{
        CapabilityBackend, CapabilityDevice, CapabilityProvider, CapabilityReport,
        install_capability_provider,
    };
    use std::sync::Arc;

    fn make_provider(model: &str) -> CapabilityProvider {
        let model = model.to_owned();
        Arc::new(move || CapabilityReport {
            cpu: CapabilityBackend::Unavailable("not sampled".into()),
            metal: CapabilityBackend::Devices(vec![CapabilityDevice {
                ordinal: 0,
                device_model: Some(model.clone()),
                unified_memory: true,
                api_total_bytes: 2048,
                available_bytes: Some(1024),
                degraded: None,
                active: Some(true),
                compute_major: 0,
                compute_minor: 0,
                sm_count: 0,
                max_threads_per_workgroup: 64,
                workgroup_shared_memory_min_bytes: 0,
                workgroup_shared_memory_max_bytes: 0,
                collective_width: 32,
                dtype_surface: vec!["f32".into()],
                probe: "test".into(),
                tool_versions: "test".into(),
            }]),
            cuda: CapabilityBackend::Unavailable("not sampled".into()),
            amd: CapabilityBackend::Unavailable("not sampled".into()),
        })
    }

    fn current_metal_model() -> (Option<String>, Option<String>) {
        let Reply::Map(fields) = faber_leaf::serve("faber:machine/capability", &[])
            .expect("route exists")
            .expect("serve succeeds")
        else {
            panic!("expected capability map");
        };
        let (_, backends) = fields
            .iter()
            .find(|(k, _)| k == "backends")
            .expect("backends field");
        let Reply::List(rows) = backends else {
            panic!("expected backends list");
        };
        let Reply::Map(metal) = &rows[1] else {
            panic!("expected metal row");
        };
        let (_, devices) = metal
            .iter()
            .find(|(k, _)| k == "devices")
            .expect("devices field");
        let (_, unavailable) = metal
            .iter()
            .find(|(k, _)| k == "unavailable")
            .expect("unavailable field");
        let model = match devices {
            Reply::List(items) if !items.is_empty() => {
                let Reply::Map(device) = &items[0] else {
                    panic!("expected device map");
                };
                match &device
                    .iter()
                    .find(|(k, _)| k == "device_model")
                    .expect("device_model")
                    .1
                {
                    Reply::Str(s) => Some(s.clone()),
                    _ => None,
                }
            }
            _ => None,
        };
        let reason = match unavailable {
            Reply::Str(s) => Some(s.clone()),
            _ => None,
        };
        (model, reason)
    }

    thread_local! {
        static OBSERVED_MODEL: RefCell<Option<(Option<String>, Option<String>)>> =
            const { RefCell::new(None) };
    }

    unsafe extern "C" fn record_capability(_arena: *const std::ffi::c_void) -> i32 {
        OBSERVED_MODEL.with(|slot| *slot.borrow_mut() = Some(current_metal_model()));
        0
    }

    // Two successive selections must never leak stale capability facts.
    let status1 = unsafe {
        crate::run_program_with_capability_provider(
            vec![],
            None,
            Some(make_provider("selection-one")),
            record_capability,
        )
    };
    assert_eq!(status1, 0);
    assert_eq!(
        OBSERVED_MODEL.with(|slot| slot.borrow_mut().take()),
        Some((Some("selection-one".into()), None))
    );
    assert_eq!(
        current_metal_model(),
        (None, Some("no capability provider installed".into()))
    );

    let status2 = unsafe {
        crate::run_program_with_capability_provider(
            vec![],
            None,
            Some(make_provider("selection-two")),
            record_capability,
        )
    };
    assert_eq!(status2, 0);
    assert_eq!(
        OBSERVED_MODEL.with(|slot| slot.borrow_mut().take()),
        Some((Some("selection-two".into()), None))
    );
    assert_eq!(
        current_metal_model(),
        (None, Some("no capability provider installed".into()))
    );

    // Failed/unadmitted run (None) wipes any pre-existing stale provider on startup.
    install_capability_provider(make_provider("stale-before-unadmitted"));
    let status3 = unsafe {
        crate::run_program_with_capability_provider(vec![], None, None, record_capability)
    };
    assert_eq!(status3, 0);
    assert_eq!(
        OBSERVED_MODEL.with(|slot| slot.borrow_mut().take()),
        Some((None, Some("no capability provider installed".into())))
    );
    assert_eq!(
        current_metal_model(),
        (None, Some("no capability provider installed".into()))
    );

    // Panic/unwind inside body clears the installed provider unconditionally.
    let panicked = std::panic::catch_unwind(|| unsafe {
        crate::with_run_arena_with_capability_provider(
            vec![],
            None,
            Some(make_provider("panic-selection")),
            |_arena| -> i32 {
                OBSERVED_MODEL.with(|slot| *slot.borrow_mut() = Some(current_metal_model()));
                panic!("simulated body panic");
            },
        )
    });
    assert!(panicked.is_err());
    assert_eq!(
        OBSERVED_MODEL.with(|slot| slot.borrow_mut().take()),
        Some((Some("panic-selection".into()), None))
    );
    assert_eq!(
        current_metal_model(),
        (None, Some("no capability provider installed".into()))
    );

    // Minimal restricted startup continues to run cleanly without any provider.
    let restricted_status = unsafe {
        crate::run_program_restricted(
            crate::RestrictedRunHooks::minimal(),
            vec![],
            None,
            record_capability,
        )
    };
    assert_eq!(restricted_status, 0);
    assert_eq!(
        OBSERVED_MODEL.with(|slot| slot.borrow_mut().take()),
        Some((None, Some("no capability provider installed".into())))
    );
}
