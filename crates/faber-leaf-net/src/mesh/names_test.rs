use super::{
    MAX_ALIASES, MAX_LABEL_LEN, MachineNames, NameError, NameIndex, NameLookup, NameUpdate,
    NameVersion, NameWithdraw, normalize_label,
};
use std::collections::BTreeSet;

#[test]
fn normalize_label_accepts_case_folds_and_strips_single_trailing_dot() {
    assert_eq!(normalize_label("Worker-7").unwrap(), "worker-7");
    assert_eq!(normalize_label("WORKER-7.").unwrap(), "worker-7");
    assert_eq!(normalize_label("a").unwrap(), "a");
    assert_eq!(normalize_label("0.").unwrap(), "0");
    assert_eq!(normalize_label("node-01-A").unwrap(), "node-01-a");

    let max_len = "A".repeat(MAX_LABEL_LEN);
    assert_eq!(normalize_label(&max_len).unwrap(), "a".repeat(63));
    assert_eq!(
        normalize_label(&format!("{max_len}.")).unwrap(),
        "a".repeat(63)
    );
}

#[test]
fn normalize_label_rejects_invalid_forms() {
    assert_eq!(normalize_label(""), Err(NameError::EmptyLabel));
    assert_eq!(normalize_label("."), Err(NameError::EmptyLabel));
    assert_eq!(normalize_label("a.."), Err(NameError::EmbeddedDot));
    assert_eq!(normalize_label(".."), Err(NameError::EmbeddedDot));
    assert_eq!(normalize_label("foo.local"), Err(NameError::EmbeddedDot));
    assert_eq!(normalize_label("foo.local."), Err(NameError::EmbeddedDot));
    assert_eq!(normalize_label("a.b"), Err(NameError::EmbeddedDot));
    assert_eq!(normalize_label(".a"), Err(NameError::EmbeddedDot));

    assert_eq!(normalize_label("-worker"), Err(NameError::InvalidHyphen));
    assert_eq!(normalize_label("worker-"), Err(NameError::InvalidHyphen));
    assert_eq!(normalize_label("-"), Err(NameError::InvalidHyphen));
    assert_eq!(normalize_label("-."), Err(NameError::InvalidHyphen));

    assert_eq!(normalize_label("a_b"), Err(NameError::InvalidCharacter));
    assert_eq!(normalize_label("a b"), Err(NameError::InvalidCharacter));
    assert_eq!(normalize_label(" a"), Err(NameError::InvalidCharacter));
    assert_eq!(normalize_label("a\n"), Err(NameError::InvalidCharacter));
    assert_eq!(normalize_label("café"), Err(NameError::InvalidCharacter));
    assert_eq!(normalize_label("node🚀"), Err(NameError::InvalidCharacter));

    let too_long = "a".repeat(MAX_LABEL_LEN + 1);
    assert_eq!(
        normalize_label(&too_long),
        Err(NameError::LabelTooLong { len: 64 })
    );
    assert_eq!(
        normalize_label(&format!("{too_long}.")),
        Err(NameError::LabelTooLong { len: 64 })
    );
}

#[test]
fn machine_names_deduplicates_sorts_excludes_primary_and_bounds_raw_aliases() {
    let names = MachineNames::new(
        "Worker-7.",
        &[
            "compile", "BUILDER.", "worker-7", "builder", "alpha", "COMPILE.", "zeta", "alpha",
            "mid", "mid-2", "mid-3", "mid-4", "mid-5", "mid-6", "mid-7", "mid-8",
        ],
    )
    .unwrap();

    assert_eq!(names.primary(), "worker-7");
    assert_eq!(
        names.aliases(),
        &[
            "alpha", "builder", "compile", "mid", "mid-2", "mid-3", "mid-4", "mid-5", "mid-6",
            "mid-7", "mid-8", "zeta",
        ]
    );
    let keys: Vec<&str> = names.keys().collect();
    assert_eq!(keys.first().copied(), Some("worker-7"));
    assert_eq!(keys.len(), 13);

    // 16 distinct aliases is accepted.
    let sixteen: Vec<String> = (0..MAX_ALIASES).map(|i| format!("alias-{i:02}")).collect();
    let max_names = MachineNames::new("primary-node", &sixteen).unwrap();
    assert_eq!(max_names.aliases().len(), MAX_ALIASES);
    assert_eq!(max_names.keys().count(), MAX_ALIASES + 1);

    // 17 raw aliases must fail BEFORE deduplication even when all 17 are identical.
    let seventeen_dups = vec!["dup"; MAX_ALIASES + 1];
    assert_eq!(
        MachineNames::new("worker-7", &seventeen_dups),
        Err(NameError::TooManyAliases { count: 17 })
    );

    // Invalid alias fails even if primary is valid.
    assert_eq!(
        MachineNames::new("worker-7", &["good", "bad.local"]),
        Err(NameError::EmbeddedDot)
    );
}

#[test]
fn origin_zero_and_max_self_lookup_and_invalid_queries() {
    let mut index = NameIndex::new();
    let zero_res = index
        .upsert(0, 1, 1, 100, 10, "Worker-0.", &["edge-0"])
        .unwrap();
    assert_eq!(zero_res, NameUpdate::Inserted);

    let max_res = index
        .upsert(u16::MAX, 1, 1, 100, 10, "Worker-Max", &["edge-max."])
        .unwrap();
    assert_eq!(max_res, NameUpdate::Inserted);

    assert_eq!(index.active_len(), 2);

    // Self-lookup when caller marks self (0 or 65535) reachable.
    let found_zero = index.lookup("worker-0", 10, |id| id == 0);
    let NameLookup::Found(rec0) = found_zero else {
        panic!("expected Found for origin 0, got {found_zero:?}");
    };
    assert_eq!(rec0.origin, 0);
    assert_eq!(rec0.names.primary(), "worker-0");

    let found_max = index.lookup("EDGE-MAX.", 10, |id| id == u16::MAX);
    let NameLookup::Found(rec_max) = found_max else {
        panic!("expected Found for origin 65535, got {found_max:?}");
    };
    assert_eq!(rec_max.origin, u16::MAX);

    // Invalid query labels return NameLookup::Invalid.
    assert_eq!(
        index.lookup("bad.local", 10, |_| true),
        NameLookup::Invalid(NameError::EmbeddedDot)
    );
    assert_eq!(
        index.lookup("", 10, |_| true),
        NameLookup::Invalid(NameError::EmptyLabel)
    );
}

#[test]
fn invalid_replacement_rolls_back_without_mutating_record_keys_or_version() {
    let mut index = NameIndex::new();
    assert_eq!(
        index
            .upsert(7, 2, 10, 500, 50, "worker-7", &["builder", "compile"])
            .unwrap(),
        NameUpdate::Inserted
    );

    // Invalid primary leaves existing record, keys, and version untouched.
    assert_eq!(
        index.upsert(7, 2, 11, 600, 50, "bad.local", &["new-alias"]),
        Err(NameError::EmbeddedDot)
    );
    // Invalid alias leaves existing record, keys, and version untouched.
    assert_eq!(
        index.upsert(7, 2, 11, 600, 50, "worker-7", &["good", "-bad"]),
        Err(NameError::InvalidHyphen)
    );
    // Too many aliases (>16) leaves existing record, keys, and version untouched.
    let too_many = vec!["dup"; MAX_ALIASES + 1];
    assert_eq!(
        index.upsert(7, 2, 11, 600, 50, "worker-7", &too_many),
        Err(NameError::TooManyAliases { count: 17 })
    );

    assert_eq!(index.active_len(), 1);
    assert_eq!(index.latest_version(7), Some(NameVersion::new(2, 10)));
    let stored = index.get(7).unwrap();
    assert_eq!(stored.seq, 10);
    assert_eq!(stored.expires_at, 500);
    assert_eq!(stored.names.aliases(), &["builder", "compile"]);

    assert!(matches!(
        index.lookup("builder", 50, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 7
    ));
    assert_eq!(index.lookup("new-alias", 50, |_| true), NameLookup::Missing);
    assert_eq!(index.lookup("good", 50, |_| true), NameLookup::Missing);
}

#[test]
fn independent_tables_reuse_identical_labels_without_interference() {
    let mut table_a = NameIndex::new();
    let mut table_b = NameIndex::new();

    assert_eq!(
        table_a
            .upsert(1, 1, 1, 100, 10, "worker", &["shared"])
            .unwrap(),
        NameUpdate::Inserted
    );
    assert_eq!(
        table_b
            .upsert(9, 4, 2, 200, 10, "worker", &["shared"])
            .unwrap(),
        NameUpdate::Inserted
    );

    assert!(matches!(
        table_a.lookup("worker", 10, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 1
    ));
    assert!(matches!(
        table_b.lookup("worker", 10, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 9
    ));

    assert_eq!(table_a.withdraw(1, 1, 2), NameWithdraw::Withdrawn);
    assert_eq!(table_a.lookup("worker", 10, |_| true), NameLookup::Missing);
    assert!(matches!(
        table_b.lookup("shared", 10, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 9
    ));
}

#[test]
fn colliding_key_conflicts_while_non_colliding_keys_resolve_and_recover() {
    let mut index = NameIndex::new();
    assert_eq!(
        index
            .upsert(20, 1, 1, 100, 10, "alpha", &["shared", "only-20"])
            .unwrap(),
        NameUpdate::Inserted
    );
    assert_eq!(
        index
            .upsert(5, 1, 1, 200, 10, "beta", &["shared", "only-5"])
            .unwrap(),
        NameUpdate::Inserted
    );

    // Colliding key reports sorted owners; non-colliding keys resolve cleanly.
    assert_eq!(
        index.lookup("shared", 10, |_| true),
        NameLookup::Conflict(vec![5, 20])
    );
    assert!(matches!(
        index.lookup("alpha", 10, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 20
    ));
    assert!(matches!(
        index.lookup("only-5", 10, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 5
    ));

    // Unreachable owner drops out of conflict, leaving the reachable owner Found.
    assert!(matches!(
        index.lookup("shared", 10, |id| id == 20),
        NameLookup::Found(ref rec) if rec.origin == 20
    ));

    // Expiry of origin 20 (expires_at = 100) at now = 100 resolves origin 5 cleanly.
    assert!(matches!(
        index.lookup("shared", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 5
    ));

    // Re-register origin 20 at higher seq, then test rename-away resolution.
    assert_eq!(
        index
            .upsert(20, 1, 2, 300, 100, "alpha", &["shared", "only-20"])
            .unwrap(),
        NameUpdate::Replaced
    );
    assert_eq!(
        index.lookup("shared", 100, |_| true),
        NameLookup::Conflict(vec![5, 20])
    );
    assert_eq!(
        index
            .upsert(20, 1, 3, 300, 100, "alpha", &["only-20"])
            .unwrap(),
        NameUpdate::Replaced
    );
    assert!(matches!(
        index.lookup("shared", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 5
    ));

    // Re-add collision on origin 20, then withdraw origin 5.
    assert_eq!(
        index
            .upsert(20, 1, 4, 300, 100, "alpha", &["shared"])
            .unwrap(),
        NameUpdate::Replaced
    );
    assert_eq!(
        index.lookup("shared", 100, |_| true),
        NameLookup::Conflict(vec![5, 20])
    );
    assert_eq!(index.withdraw(5, 1, 2), NameWithdraw::Withdrawn);
    assert!(matches!(
        index.lookup("shared", 100, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 20
    ));
}

#[test]
fn reachability_toggle_preserves_machine_id() {
    let mut index = NameIndex::new();
    assert_eq!(
        index
            .upsert(42, 1, 1, 500, 10, "worker-42", &["render"])
            .unwrap(),
        NameUpdate::Inserted
    );

    let mut reachable = BTreeSet::from([42_u16]);
    assert!(matches!(
        index.lookup("render", 20, |id| reachable.contains(&id)),
        NameLookup::Found(ref rec) if rec.origin == 42
    ));

    // Link outage / next-hop loss makes origin 42 unreachable -> Missing.
    reachable.remove(&42);
    assert_eq!(
        index.lookup("render", 20, |id| reachable.contains(&id)),
        NameLookup::Missing
    );

    // Reroute / next-hop recovery while still unexpired -> Found with same machine ID.
    reachable.insert(42);
    let recovered = index.lookup("worker-42", 20, |id| reachable.contains(&id));
    let NameLookup::Found(rec) = recovered else {
        panic!("expected Found after reachability restored, got {recovered:?}");
    };
    assert_eq!(rec.origin, 42);
    assert_eq!(rec.incarnation, 1);
    assert_eq!(rec.seq, 1);
}

#[test]
fn replacement_expiry_prune_withdrawal_stale_versions_and_incarnation_bump() {
    let mut index = NameIndex::new();

    // Initial registration.
    assert_eq!(
        index
            .upsert(7, 1, 5, 100, 10, "worker-7", &["builder", "compile"])
            .unwrap(),
        NameUpdate::Inserted
    );

    // Idempotent identical replay at same (incarnation, seq) while live.
    assert_eq!(
        index
            .upsert(7, 1, 5, 100, 10, "WORKER-7.", &["COMPILE", "builder"])
            .unwrap(),
        NameUpdate::Unchanged
    );

    // Conflicting payload or expires_at at same (incarnation, seq) is rejected without mutating.
    assert_eq!(
        index
            .upsert(7, 1, 5, 100, 10, "worker-7", &["other"])
            .unwrap(),
        NameUpdate::ConflictingVersion
    );
    assert_eq!(
        index
            .upsert(7, 1, 5, 101, 10, "worker-7", &["builder", "compile"])
            .unwrap(),
        NameUpdate::ConflictingVersion
    );

    // Older seq and older incarnation rejected.
    assert_eq!(
        index
            .upsert(7, 1, 4, 200, 10, "worker-7", &["other"])
            .unwrap(),
        NameUpdate::Stale
    );
    assert_eq!(
        index
            .upsert(7, 0, 99, 200, 10, "worker-7", &["other"])
            .unwrap(),
        NameUpdate::Stale
    );

    // Replacement atomically invalidates old alias "builder".
    assert_eq!(
        index
            .upsert(7, 1, 6, 150, 20, "worker-7", &["compile", "linker"])
            .unwrap(),
        NameUpdate::Replaced
    );
    assert_eq!(index.lookup("builder", 20, |_| true), NameLookup::Missing);
    assert!(matches!(
        index.lookup("linker", 20, |_| true),
        NameLookup::Found(ref rec) if rec.origin == 7 && rec.seq == 6
    ));

    // Boundary: now == expires_at is expired.
    assert_eq!(index.lookup("worker-7", 150, |_| true), NameLookup::Missing);
    // Replay of the unpruned expired version at now >= expires_at is rejected as stale.
    assert_eq!(
        index
            .upsert(7, 1, 6, 150, 150, "worker-7", &["compile", "linker"])
            .unwrap(),
        NameUpdate::Stale
    );

    // Prune removes expired record & keys while preserving latest_version.
    assert_eq!(index.prune(150), 1);
    assert_eq!(index.active_len(), 0);
    assert_eq!(index.get(7), None);
    assert_eq!(index.latest_version(7), Some(NameVersion::new(1, 6)));

    // Replay after prune (same or older version) is rejected as stale.
    assert_eq!(
        index
            .upsert(7, 1, 6, 300, 150, "worker-7", &["compile"])
            .unwrap(),
        NameUpdate::Stale
    );
    assert_eq!(
        index
            .upsert(7, 1, 5, 300, 150, "worker-7", &["compile"])
            .unwrap(),
        NameUpdate::Stale
    );

    // Already-expired newer update advances latest without leaving an active record.
    assert_eq!(
        index
            .upsert(7, 1, 7, 140, 150, "worker-7", &["ghost"])
            .unwrap(),
        NameUpdate::Expired
    );
    assert_eq!(index.active_len(), 0);
    assert_eq!(index.latest_version(7), Some(NameVersion::new(1, 7)));
    assert_eq!(index.lookup("ghost", 150, |_| true), NameLookup::Missing);
    assert_eq!(
        index
            .upsert(7, 1, 7, 400, 150, "worker-7", &["ghost"])
            .unwrap(),
        NameUpdate::Stale
    );

    // Incarnation bump allows fresh registration (even with seq reset to 0).
    assert_eq!(
        index
            .upsert(7, 2, 0, 500, 160, "worker-7", &["fresh"])
            .unwrap(),
        NameUpdate::Inserted
    );
    assert!(matches!(
        index.lookup("fresh", 160, |_| true),
        NameLookup::Found(ref rec) if rec.incarnation == 2 && rec.seq == 0
    ));

    // Withdraw at older/equal version fails; withdraw at newer version succeeds.
    assert_eq!(index.withdraw(7, 2, 0), NameWithdraw::Stale);
    assert_eq!(index.withdraw(7, 1, 99), NameWithdraw::Stale);
    assert_eq!(index.withdraw(7, 2, 1), NameWithdraw::Withdrawn);
    assert!(index.is_withdrawn(7));
    assert_eq!(index.active_len(), 0);
    assert_eq!(index.lookup("worker-7", 160, |_| true), NameLookup::Missing);
    assert_eq!(index.lookup("fresh", 160, |_| true), NameLookup::Missing);

    // Replay at or below withdrawn version is rejected forever.
    assert_eq!(
        index
            .upsert(7, 2, 1, 500, 160, "worker-7", &["fresh"])
            .unwrap(),
        NameUpdate::Stale
    );
    assert_eq!(
        index
            .upsert(7, 2, 0, 500, 160, "worker-7", &["fresh"])
            .unwrap(),
        NameUpdate::Stale
    );
    assert_eq!(index.withdraw(7, 2, 1), NameWithdraw::Stale);

    // Incarnation bump after withdrawal allows fresh registration.
    assert_eq!(
        index
            .upsert(7, 3, 0, 600, 170, "worker-7", &["reborn"])
            .unwrap(),
        NameUpdate::Inserted
    );
    assert!(!index.is_withdrawn(7));
    assert!(matches!(
        index.lookup("reborn", 170, |_| true),
        NameLookup::Found(ref rec) if rec.incarnation == 3 && rec.seq == 0
    ));
}

#[test]
fn withdraw_never_seen_origin_and_clear_resets_history() {
    let mut index = NameIndex::new();

    // Withdrawal for an unseen origin is accepted and blocks that version or older.
    assert_eq!(index.withdraw(99, 1, 0), NameWithdraw::Withdrawn);
    assert!(index.is_withdrawn(99));
    assert_eq!(index.latest_version(99), Some(NameVersion::new(1, 0)));
    assert_eq!(
        index
            .upsert(99, 1, 0, 500, 10, "node-99", &[] as &[&str])
            .unwrap(),
        NameUpdate::Stale
    );

    // Higher version after unseen-origin withdrawal succeeds.
    assert_eq!(
        index
            .upsert(99, 1, 1, 500, 10, "node-99", &[] as &[&str])
            .unwrap(),
        NameUpdate::Inserted
    );
    assert_eq!(index.active_len(), 1);

    // clear() removes active records, keys, and version history.
    index.clear();
    assert_eq!(index.active_len(), 0);
    assert_eq!(index.get(99), None);
    assert_eq!(index.latest_version(99), None);
    assert!(!index.is_withdrawn(99));
    assert_eq!(index.lookup("node-99", 10, |_| true), NameLookup::Missing);

    // After clear(), version (1, 0) can register again.
    assert_eq!(
        index
            .upsert(99, 1, 0, 500, 10, "node-99", &[] as &[&str])
            .unwrap(),
        NameUpdate::Inserted
    );
}
