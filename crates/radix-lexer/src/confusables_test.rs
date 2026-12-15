use super::confusable_skeleton;
use crate::confusables_table::{CONFUSABLE_ENTRIES, PROTOTYPE_POOL, UNICODE_SECURITY_VERSION};

#[test]
fn confusable_table_is_complete_sorted_and_well_formed() {
    assert_eq!(UNICODE_SECURITY_VERSION, "16.0.0");
    assert_eq!(CONFUSABLE_ENTRIES.len(), 6355);

    for pair in CONFUSABLE_ENTRIES.windows(2) {
        assert!(
            pair[0].0 < pair[1].0,
            "CONFUSABLE_ENTRIES out of order or duplicate: U+{:04X} before U+{:04X}",
            pair[0].0,
            pair[1].0
        );
    }

    for &(source, packed) in CONFUSABLE_ENTRIES {
        assert!(
            char::from_u32(source).is_some(),
            "non-scalar key U+{source:04X}"
        );
        let offset = (packed >> 8) as usize;
        let len = (packed & 0xFF) as usize;
        let slice = PROTOTYPE_POOL
            .get(offset..offset + len)
            .unwrap_or_else(|| panic!("invalid pool slice for U+{source:04X}"));
        assert!(
            !slice.is_empty(),
            "empty prototype slice for U+{source:04X}"
        );
    }
}

#[test]
fn confusable_skeleton_is_idempotent_for_every_table_entry() {
    for &(source, _) in CONFUSABLE_ENTRIES {
        let ch = char::from_u32(source).expect("valid Unicode scalar in CONFUSABLE_ENTRIES");
        let mut buf = [0u8; 4];
        let src = ch.encode_utf8(&mut buf);
        let first = confusable_skeleton(src);
        let second = confusable_skeleton(&first);
        assert_eq!(
            first, second,
            "skeleton not idempotent for U+{source:04X}: first={first:?}, second={second:?}"
        );
    }
}

#[test]
fn cross_script_and_same_script_confusables_share_skeletons() {
    let pairs = [
        // Cyrillic `в` (U+0432) vs Latin small-cap `ʙ` (U+0299) and Cyrillic `т` (U+0442) vs `ᴛ` (U+1D1B).
        ("\u{0432}", "\u{0299}"),
        ("\u{0432}ar", "\u{0299}ar"),
        ("\u{0442}", "\u{1D1B}"),
        // Pure-Cyrillic vs pure-Latin (single-script each; W0003 does not catch these).
        ("cope", "\u{0441}\u{043E}\u{0440}\u{0435}"), // соре
        ("pay", "\u{0440}\u{0430}\u{0443}"),          // рау
        ("scope", "s\u{0441}\u{043E}\u{0440}\u{0435}"),
        // Pure-Greek vs pure-Latin.
        ("ABE", "\u{0391}\u{0392}\u{0395}"),
        ("alpha", "\u{03B1}lpha"),
        ("vo", "\u{03BD}\u{03BF}"),
        // Same-script ASCII & multi-char mappings.
        ("fool", "fooI"),
        ("fool", "foo1"),
        ("xO", "x0"),
        ("rn", "m"),
        ("ay", "\u{A73D}"),        // Latin small letter ay (not folded by NFKC)
        ("D\u{017D}", "\u{01C4}"), // Precomposed-target closure: DŽ vs Ǆ
        // Arabic / Persian confusables.
        (
            "\u{0643}\u{0644}\u{0627}\u{0645}",
            "\u{06A9}\u{0644}\u{0627}\u{0645}",
        ), // كلام vs کلام
        (
            "\u{0645}\u{0639}\u{0646}\u{0649}",
            "\u{0645}\u{0639}\u{0646}\u{06CC}",
        ), // معنى vs معنی
        ("\u{0647}\u{062F}\u{0649}", "\u{06C1}\u{062F}\u{06CC}"), // هدى vs ہدی
        // Additional scripts from the full Unicode 16.0.0 table.
        ("ho", "\u{0570}\u{0585}"), // Armenian հօ vs Latin ho
        ("DATA", "\u{13A0}\u{13AA}\u{13A2}\u{13AA}"), // Cherokee ᎠᎪᎢᎪ vs Latin DATA
        ("S", "\u{10420}"),         // Deseret 𐐠 vs Latin S
        ("\u{0E02}", "\u{0E03}"),   // Thai ข vs ฃ
        ("o", "\u{1040}"),          // Myanmar zero ၀ vs Latin o
        ("x", "\u{1D431}"),         // Mathematical bold italic small x vs ASCII x
        ("\u{53E3}", "\u{30ED}"),   // CJK 口 vs Katakana ロ
        ("oI", "\u{FF4F}\u{FF29}"), // Fullwidth ｏＩ vs ASCII oI (in UTS #39 MA table)
    ];

    for (left, right) in pairs {
        assert_ne!(left, right, "test pair must have distinct spellings");
        assert_eq!(
            confusable_skeleton(left),
            confusable_skeleton(right),
            "expected identical UTS #39 skeletons for {left:?} and {right:?}"
        );
    }
}

#[test]
fn non_confusable_identifiers_keep_distinct_skeletons() {
    let pairs = [
        ("alpha", "beta"),
        ("count", "counts"),
        ("foo", "bar"),
        (
            "\u{0645}\u{062A}\u{063A}\u{064A}\u{0631}",
            "\u{062B}\u{0627}\u{0628}\u{062A}",
        ), // متغير vs ثابت
        ("x0", "x1"),
    ];

    for (left, right) in pairs {
        assert_ne!(
            confusable_skeleton(left),
            confusable_skeleton(right),
            "expected distinct skeletons for {left:?} and {right:?}"
        );
    }
}
