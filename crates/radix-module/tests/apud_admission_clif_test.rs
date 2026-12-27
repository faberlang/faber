#![cfg(feature = "mir-clif")]

//! End-to-end CLIF-JIT execution proofs for `#177a` `at [...]` coordinate admission:
//! nonzero/stepped/reverse/unbounded/comma-head ranges, `ref` iteration sources
//! (list, tensor, matrix, scalar/tuple map), and unindexed iterables (set, string,
//! queue, stack, bounded list, enum) including `continue` advancing dense 0-based ordinals.

use radix_module::driver::{Config, ModuleCompileRequest, Session, compile};
use radix_module::{ClifEngine, Output, Target};

const SOURCE: &str = r#"
enum Color { Red, Green, Blue }

fn range_nonzero() → signed {
    mut signed sum ← 0
    for range 5 ‥ 10 at [i] {
        sum ← sum + i
    }
    return sum
}

fn range_stepped_with_binder() → signed {
    mut signed sum ← 0
    for range 2 … 10 step 3 at [i] let x {
        sum ← sum + i * 10 + x
    }
    return sum
}

fn range_reverse_stepped() → signed {
    mut signed sum ← 0
    for reverse 0 … 6 step 2 at [i] {
        sum ← sum * 10 + i
    }
    return sum
}

fn range_unbounded() → signed {
    mut signed sum ← 0
    for ∞ step 2 at [i] {
        if i ≽ 6 { break }
        sum ← sum + i
    }
    return sum
}

fn range_comma_head() → signed {
    mut signed sum ← 0
    for range 1 ‥ 3, range 10 ‥ 12 at [i, j] {
        sum ← sum + i * 100 + j
    }
    return sum
}

fn range_mutable_binder_keeps_coord() → signed {
    mut signed sum ← 0
    for range 5 ‥ 8 at [i] mut x {
        x ← x + 100
        sum ← sum + i
    }
    return sum
}

fn ref_list() → signed {
    let list<signed> xs ← [10, 20, 30]
    mut signed sum ← 0
    for ref xs at [i] let idx {
        if i ≡ 1 { continue }
        sum ← sum + i * 10 + idx
    }
    return sum
}

fn ref_tensor() → signed {
    let tensor<f32, [2, 3]> g ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] ↦ tensor<f32, [2, 3]>
    mut signed sum ← 0
    for ref g at [r, c] let flat {
        sum ← sum + (r * 100 + c * 10 + flat)
    }
    return sum
}

fn ref_matrix() → signed {
    let matrix<f32, [2, 2]> m ← empty
    mut signed sum ← 0
    for ref m at [r, c] let flat {
        sum ← sum + (r * 100 + c * 10 + flat)
    }
    return sum
}

fn ref_map_scalar() → signed {
    let map<string, signed> m ← { "a": 1, "b": 2, "c": 3 }
    mut signed matched ← 0
    for ref m at [k] let key {
        if k ≡ key { matched ← matched + 1 }
    }
    return matched
}

fn ref_map_tuple() → signed {
    mut map<tuple<string, signed>, signed> m ← empty
    m[["a", 4]] ← 10
    m[["b", 7]] ← 20
    mut signed sum ← 0
    for ref m at [label, n] let key {
        if label ≡ key[0] and n ≡ key[1] {
            sum ← sum + n
        }
    }
    return sum
}

fn set_ordinal_with_continue() → signed {
    mut set<signed> s ← empty
    s.add(10)
    s.add(20)
    s.add(30)
    s.add(40)
    mut signed ord_sum ← 0
    mut signed val_sum ← 0
    mut signed count ← 0
    for from s at [i] let x {
        ord_sum ← ord_sum + i
        count ← count + 1
        if i ≡ 1 { continue }
        val_sum ← val_sum + x
    }
    return count * 1000 + ord_sum * 100 + (val_sum ≻ 0 ✓ 1 ✗ 0)
}

fn string_ordinal_with_continue() → signed {
    let string s ← "abcd"
    mut signed ord_sum ← 0
    mut signed kept ← 0
    for from s at [i] let ch {
        ord_sum ← ord_sum + i
        if i ≡ 2 { continue }
        kept ← kept + i
    }
    return ord_sum * 10 + kept
}

fn queue_ordinal_with_continue() → signed {
    mut queue<signed> q ← empty
    q.append(10)
    q.append(20)
    q.append(30)
    mut signed acc ← 0
    for from q at [i] let x {
        if i ≡ 1 { continue }
        acc ← acc + i * 100 + x
    }
    return acc
}

fn stack_ordinal_with_continue() → signed {
    mut stack<signed> st ← empty
    st.append(10)
    st.append(20)
    st.append(30)
    mut signed acc ← 0
    for from st at [i] let x {
        if i ≡ 1 { continue }
        acc ← acc + i * 100 + x
    }
    return acc
}

fn bounded_list_ordinal_with_continue() → signed {
    let list<signed, size 4> xs ← [5, 6, 7]
    mut signed acc ← 0
    for from xs at [i] let x {
        if i ≡ 1 { continue }
        acc ← acc + i * 10 + x
    }
    return acc
}

fn enum_ordinal() → signed {
    mut signed sum ← 0
    for from Color at [i] let c {
        sum ← sum + i
    }
    return sum
}

main {
    assert range_nonzero() ≡ 35
    assert range_stepped_with_binder() ≡ 165
    assert range_reverse_stepped() ≡ 6420
    assert range_unbounded() ≡ 6
    assert range_comma_head() ≡ 642
    assert range_mutable_binder_keeps_coord() ≡ 18
    assert ref_list() ≡ 22
    assert ref_tensor() ≡ 375
    assert ref_matrix() ≡ 226
    assert ref_map_scalar() ≡ 3
    assert ref_map_tuple() ≡ 11
    assert set_ordinal_with_continue() ≡ 4601
    assert string_ordinal_with_continue() ≡ 64
    assert queue_ordinal_with_continue() ≡ 240
    assert stack_ordinal_with_continue() ≡ 240
    assert bounded_list_ordinal_with_continue() ≡ 32
    assert enum_ordinal() ≡ 3
}
"#;

#[test]
fn apud_admission_executes_clif_jit() {
    const CHILD: &str = "RADIX_APUD_ADMISSION_CLIF_CHILD";
    if std::env::var_os(CHILD).is_some() {
        faber_cli::package::register_clif_runtime();
        let en =
            radix_module::locale::LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("en"))
                .expect("en locale pack");
        let session = Session::new(
            Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(en)
                .with_dev_locale_root()
                .with_clif_engine(ClifEngine::Jit(radix_module::installed_clif_runtime().unwrap().clone())),
        );
        let result = compile(&session, "apud_admission.fab", SOURCE, ModuleCompileRequest::default());
        assert!(result.success(), "compile failed: {:?}", result.diagnostics);
        let Some(Output::ClifJit(output)) = result.output else {
            panic!("JIT compilation failed: {:?}", result.diagnostics);
        };
        faber_cli::package::run_image_or_refuse(|| Ok(output.program));
    }

    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "apud_admission_clif_test::apud_admission_executes_clif_jit",
            "--nocapture",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&child.stdout);
    let stderr = String::from_utf8_lossy(&child.stderr);
    assert!(child.status.success(), "child failed:\nstdout:\n{stdout}\nstderr:\n{stderr}");
}
