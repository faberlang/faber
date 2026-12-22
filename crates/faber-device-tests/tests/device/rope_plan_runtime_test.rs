//! Runtime RoPE intrinsic coverage through the real CPU/Metal session dispatcher.
//! Source is lowered, never interpreted; Rust binds the kernel's launch arguments.

use super::*;
use crate::package::mir::{
    CpuDeviceShape, cpu_device_registry, open_device_session, session_dispatcher,
    system_device_registry, with_lowered_package_mir,
};
use radix::module::driver::Config;
use radix::program::mir::DeviceSelection;
use std::path::Path;

const KERNEL: &str = r#"const size D = 4

@ public
kernel rope<size T, size N, size R, size P>(i32 pos, tensor<f32, [T, N]> x, tensor<f32, [R, P, 3]> table) → tensor<f32, [T, N]> {
    return x.rope<size D>(pos, table)
}

fn runtime(signed value) → signed {
    return value
}

main {
    let size T ← runtime(2)
    let size N ← runtime(4)
    let size R ← runtime(2)
    let size P ← runtime(2)
    let tensor<f32, [T, N]> x ← tf32[T, N] {}
    let tensor<f32, [R, P, 3]> table ← tf32[R, P, 3] {}
    print rope<size T, size N, size R, size P>(runtime(1), x, table)
}
"#;

fn package_of(half: bool) -> tempfile::TempDir {
    let root = tempfile::tempdir().expect("create fixture package");
    std::fs::create_dir(root.path().join("src")).expect("create src");
    std::fs::write(
        root.path().join("faber.toml"),
        "[package]\nname = \"rope-plan-runtime\"\nversion = \"0.1.0\"\nedition = \"balbus\"\n\n[paths]\nsource = \"src\"\nentry = \"main.fab\"\n\n[locale]\nlocale = \"en\"\n",
    )
    .expect("write manifest");
    let source = if half {
        KERNEL.replace(".rope<size D>", ".rope<size D, via half>")
    } else {
        KERNEL.to_owned()
    };
    std::fs::write(root.path().join("src/main.fab"), source).expect("write source");
    root
}

/// Construct the same session/image/dispatcher as the JIT launch path, without
/// executing a host program or entering the MIR interpreter.
fn with_dispatcher<R>(
    package: &Path,
    device: DeviceSelection,
    run: impl FnOnce(Rc<RefCell<SessionKernelDispatcher>>, MirFunctionId) -> R,
) -> Option<R> {
    let mut registry = match device {
        DeviceSelection::Cpu => cpu_device_registry(std::num::NonZeroU32::new(2)),
        DeviceSelection::Metal => system_device_registry(),
        _ => unreachable!("fixture only selects CPU or Metal"),
    };
    let admitted =
        match open_device_session(package, device, &mut registry, CpuDeviceShape::default()) {
            Ok(admitted) => admitted,
            Err(diagnostics)
                if device == DeviceSelection::Metal
                    && diagnostics.iter().any(|diagnostic| {
                        matches!(
                            diagnostic.diagnostic_id,
                            Some(
                                radix::module::diagnostics::DiagnosticId::DeviceNoneAdmitted
                                    | radix::module::diagnostics::DiagnosticId::DeviceUnavailable
                            )
                        )
                    }) =>
            {
                eprintln!("no Metal device: skipped");
                return None;
            }
            Err(diagnostics) => panic!("device admission failed: {diagnostics:?}"),
        };
    Some(
        with_lowered_package_mir(&Config::default(), package, |lowered| {
            let function = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| {
                    function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                })
                .expect("source kernel")
                .id;
            let session = session_dispatcher(package, admitted, lowered, &lowered.validated)
                .unwrap_or_else(|diagnostics| panic!("device image failed: {diagnostics:?}"));
            let result = run(Rc::clone(&session.dispatcher), function);
            session
                .dispatcher
                .borrow_mut()
                .finish()
                .expect("finish session");
            result
        })
        .unwrap_or_else(|diagnostics| panic!("source lowering failed: {diagnostics:?}")),
    )
}

fn tensor(values: Vec<f32>, shape: Vec<i64>) -> Value {
    let data = DenseStorage::F32(values);
    Value::Tensor(Rc::new(RefCell::new(
        TensorValue::try_contiguous_typed(data, shape).expect("tensor"),
    )))
}

fn arguments(rows: usize, width: usize, dim: i64, table_rows: usize, pos: i64) -> Vec<Value> {
    let input = (0..rows * width)
        .map(|index| (index as f32 + 1.0) / 3.0)
        .collect();
    let pairs = usize::try_from(dim.max(0) / 2).expect("pair count");
    let mut table = Vec::new();
    for row in 0..table_rows {
        for pair in 0..pairs {
            let angle = pos as f32 * (-2.0 * pair as f32 / dim as f32).exp() + row as f32 * 0.1;
            table.extend([angle, angle.cos(), angle.sin()]);
        }
    }
    vec![
        Value::Int(pos),
        tensor(input, vec![rows as i64, width as i64]),
        tensor(table, vec![table_rows as i64, pairs as i64, 3]),
    ]
}

/// Mirrors tensor_rope: position is validated but the table supplies the
/// cosine/sine; cells beyond dim pass through, with either pairing mode.
fn oracle(args: &[Value], half: bool) -> Vec<f64> {
    let [_, Value::Tensor(input), Value::Tensor(table)] = args else {
        panic!("fixture arguments")
    };
    let input = input.borrow();
    let table = table.borrow();
    let width = input.shape[1] as usize;
    let pairs = 2;
    let mut output: Vec<f64> = (0..input.data.len())
        .map(|i| match input.data.get(i) {
            Some(Value::Float(value)) => value,
            other => panic!("input float: {other:?}"),
        })
        .collect();
    for row in 0..input.shape[0] as usize {
        for pair in 0..pairs {
            let table_base = (row * pairs + pair) * 3;
            let Some(Value::Float(cos)) = table.data.get(table_base + 1) else {
                panic!("cosine")
            };
            let Some(Value::Float(sin)) = table.data.get(table_base + 2) else {
                panic!("sine")
            };
            let (i0, i1) = if half {
                (pair, pair + pairs)
            } else {
                (2 * pair, 2 * pair + 1)
            };
            let (i0, i1) = (row * width + i0, row * width + i1);
            let (x0, x1) = (output[i0], output[i1]);
            output[i0] = x0 * cos - x1 * sin;
            output[i1] = x0 * sin + x1 * cos;
        }
    }
    output
}

fn assert_launch(
    dispatcher: &Rc<RefCell<SessionKernelDispatcher>>,
    function: MirFunctionId,
    rows: usize,
    width: usize,
    pos: i64,
    half: bool,
) {
    let mut args = arguments(rows, width, 4, rows, pos);
    let want = oracle(&args, half);
    let result = dispatcher
        .borrow_mut()
        .dispatch(function, &mut args, Span::default())
        .expect("RoPE dispatch")
        .expect("tensor output");
    let Value::Tensor(result) = result else {
        panic!("tensor output")
    };
    let result = result.borrow();
    assert_eq!(result.shape, [rows as i64, width as i64]);
    for (index, want) in want.into_iter().enumerate() {
        let got = result
            .value_at_coordinates(&[index / width, index % width])
            .expect("host read downloads device result");
        let Value::Float(got) = got else {
            panic!("float output")
        };
        assert!(
            (got - want).abs() <= 1e-5 + 1e-4 * want.abs(),
            "element {index}: {got} vs {want}"
        );
    }
    let receipt = dispatcher.borrow().receipt();
    assert!(
        receipt
            .kir_launches
            .iter()
            .any(|(_, _, _, calls)| *calls >= 1)
    );
    assert!(receipt.old_path.is_empty());
}

#[test]
fn runtime_rope_intrinsic_runs_two_shapes_and_positions_on_cpu_kir() {
    let package = package_of(false);
    with_dispatcher(
        package.path(),
        DeviceSelection::Cpu,
        |dispatcher, function| {
            for (rows, width) in [(2, 4), (3, 6)] {
                for pos in [1, 3] {
                    assert_launch(&dispatcher, function, rows, width, pos, false);
                }
            }
        },
    )
    .expect("CPU session");
}

#[test]
fn runtime_rope_half_intrinsic_preserves_the_unrotated_tail_on_cpu_kir() {
    let package = package_of(true);
    with_dispatcher(
        package.path(),
        DeviceSelection::Cpu,
        |dispatcher, function| {
            assert_launch(&dispatcher, function, 3, 6, -2, true);
        },
    )
    .expect("CPU session");
}

#[test]
fn runtime_rope_invalid_launches_have_stable_diagnostic_identity() {
    let package = package_of(false);
    with_dispatcher(
        package.path(),
        DeviceSelection::Cpu,
        |dispatcher, function| {
            for (dim, table_rows) in [(4, 1), (2, 2), (0, 2), (6, 2)] {
                let mut args = arguments(2, 4, dim, table_rows, 1);
                let error = dispatcher
                    .borrow_mut()
                    .dispatch(function, &mut args, Span::default())
                    .expect_err("invalid launch must be rejected");
                assert_eq!(error.issue, E_INVALID_ARGS);
                assert_eq!(error.arg("code"), Some(E_INVALID_ARGS));
                assert_eq!(error.arg("shape_issue"), Some("rope_invalid_runtime_shape"));
                assert!(dispatcher.borrow().receipt().kir_launches.is_empty());
                assert!(dispatcher.borrow().receipt().old_path.is_empty());
            }
        },
    )
    .expect("CPU session");
}

#[test]
fn runtime_rope_intrinsic_launches_a_kir_program_on_metal_when_available() {
    let package = package_of(false);
    with_dispatcher(
        package.path(),
        DeviceSelection::Metal,
        |dispatcher, function| {
            assert_launch(&dispatcher, function, 2, 4, 2, false);
        },
    );
}

#[test]
fn runtime_rope_dimension_and_table_extent_guards() {
    for dim in [-2, 0, 3, 6] {
        assert!(super::runtime_rope::check_shapes(dim, &[2, 4], &[2, 2, 3]).is_err());
    }
    for table in [vec![1, 2, 3], vec![2, 1, 3], vec![2, 2, 4], vec![2, 6]] {
        assert!(super::runtime_rope::check_shapes(4, &[2, 4], &table).is_err());
    }
    assert!(super::runtime_rope::check_shapes(4, &[2, 6], &[2, 2, 3]).is_ok());
    assert!(super::runtime_rope::check_shapes(4, &[6], &[1, 2, 3]).is_ok());
}

#[test]
fn runtime_empty_rope_skips_cpu_launch() {
    let package = package_of(false);
    with_dispatcher(
        package.path(),
        DeviceSelection::Cpu,
        |dispatcher, function| {
            let result = dispatcher
                .borrow_mut()
                .dispatch(function, &mut arguments(0, 6, 4, 0, 0), Span::default())
                .expect("empty dispatch")
                .expect("output");
            let Value::Tensor(tensor) = result else {
                panic!("tensor output")
            };
            assert_eq!(tensor.borrow().shape, [0, 6]);
            assert_eq!(tensor.borrow().data.len(), 0);
            let dispatcher = dispatcher.borrow();
            assert!(dispatcher.receipt().kir_launches.is_empty());
            assert!(dispatcher.receipt().old_path.is_empty());
            assert!(dispatcher.launch_log().is_empty());
            assert!(
                dispatcher
                    .kir_modules
                    .iter()
                    .all(|module| module.compiled.is_none())
            );
        },
    )
    .expect("CPU session");
}
