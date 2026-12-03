use super::*;

/// A `do device … catch` whose region body cannot fault is a dead handler. Its failable
/// call used to lower a second block no terminator could reach, so MIR validation rejected
/// the function with "block bbN is not reachable from entry". The handler is now sealed.
#[test]
fn dead_device_catch_with_a_failable_call_lowers_to_valid_mir() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel bump(tensor<f32, [4]> dom, mut tensor<f32, [4]> t, i32 step) → void {
    for from dom at [i] thread lane let v {
        t[[i]] ← v + (step ↦ f32)
    }
}

fn fail() → void ⇥ string {
    throw "boom"
}

main {
    mut tensor<f32, [4]> t ← tf32[4] {}
    let tensor<f32, [4]> z ← tf32[4] {}
    do device {
        bump(z, mut t, 1)
    } catch err {
        fail()
    }
    for exclusive 4 let i {
        print t[[i]]
    }
}
"#;
    let session = crate::test_support::test_session(Target::MirClif);
    let analysis = crate::driver::analyze_source(&session, "dead-catch.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("a dead catch with a failable call lowers to valid MIR");
}

/// A `do device` whose kernel declares an error channel enters its `catch` by fault
/// delivery, not by a terminator. The handler's failable call must still lower to valid
/// MIR: the device-block `Enter` marker is its entry edge.
#[test]
fn delivery_entered_device_catch_with_a_failable_call_lowers_to_valid_mir() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
kernel probe(tensor<f32, [4]> src, mut tensor<f32, [4]> dst) → void ⇥ string {
    for from src at [i] thread lane let v {
        if v ≺ 0.0 {
            throw "negative lane"
        }
        dst[[i]] ← v + 1.0
    }
}

fn fail() → void ⇥ string {
    throw "boom"
}

main {
    mut tensor<f32, [4]> src ← tf32[4] {}
    mut tensor<f32, [4]> dst ← tf32[4] {}
    src[[1]] ← -1.0
    do device {
        probe(src, mut dst)
    } catch err {
        fail()
    }
    print "done"
}
"#;
    let session = crate::test_support::test_session(Target::MirClif);
    let analysis = crate::driver::analyze_source(&session, "delivery-catch.fab", source, AnalyzeRequest::default())
        .expect("analysis succeeds");
    lower_analyzed_unit(analysis.application_view(), MirLoweringOptions::default())
        .expect("a delivery-entered catch with a failable call lowers to valid MIR");
}
