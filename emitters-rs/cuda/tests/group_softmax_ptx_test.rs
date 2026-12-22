#[path = "common/group_softmax.rs"]
mod fixture;

use faber_emit_cuda::PtxPrinter;
use radix_kir::printer::Printer;

// Split emitted instructions without assuming register allocation.
fn operands<'a>(line: &'a str, opcode: &str) -> Option<Vec<&'a str>> {
    line.trim()
        .strip_prefix(opcode)?
        .strip_suffix(';')
        .map(|args| args.trim().split(',').map(str::trim).collect())
}

fn instruction<'a>(
    lines: &'a [&str],
    opcode: &str,
    predicate: impl Fn(&[&str]) -> bool,
    invariant: &str,
) -> (usize, Vec<&'a str>) {
    lines
        .iter()
        .enumerate()
        .find_map(|(i, line)| {
            let args = operands(line, opcode)?;
            predicate(&args).then_some((i, args))
        })
        .unwrap_or_else(|| panic!("missing {invariant}:\n{}", lines.join("\n")))
}

#[test]
fn group_softmax_ptx_shape() {
    fixture::with_softmax_kernel(
        fixture::CASE,
        |validated, _, metadata, kernels, emissions, _| {
            let target = radix_kir::Target::nvptx_sm80();
            let width = radix_kir_lower::kernel_plan::GRID_REDUCE_WORKGROUP;
            let launch = &kernels[0].launch;
            assert_eq!(
                (launch.workgroup.x, launch.workgroup.y, launch.workgroup.z),
                (width, 1, 1)
            );
            let geometry = radix_kir_lower::device_program::launch_geometry::geometry_for_call(
                &kernels[0],
                &[vec![2, 4], vec![2, 4], vec![2], vec![2]],
            )
            .unwrap();
            assert_eq!((geometry.grid, geometry.block), ([2, 1, 1], [width, 1, 1]));
            let classes = radix_kir_lower::profile::lower_kernel(
                validated,
                metadata,
                &kernels[0],
                &emissions[0],
                &target,
                radix_kir::Determinism::Bounded,
            )
            .unwrap();
            assert_eq!(classes.len(), 1, "one launch class");
            radix_kir::validate(&classes[0], &target).expect("CUDA KIR validates");
            let printed = PtxPrinter::nvptx()
                .print(&classes[0], &target)
                .expect("PTX prints");
            let text = printed.artifact.text().expect("PTX text");
            crate::common::lint::lint(text).unwrap_or_else(|e| panic!("PTX lint: {e}\n{text}"));
            assert!(
                text.contains(&format!(".maxntid {width}, 1, 1")),
                "launch width:\n{text}"
            );
            assert!(
                text.lines()
                    .any(|line| line.contains(".shared .align 4 .b8")
                        && line.contains("fold_v_f32")
                        && line.contains(&format!("[{}];", width * 4))),
                "fold storage:\n{text}"
            );
            let lines: Vec<_> = text.lines().collect();
            let (_, group) = instruction(
                &lines,
                "mov.u32 ",
                |a| a.len() == 2 && a[1] == "%ctaid.x",
                "workgroup index",
            );
            let (_, lane) = instruction(
                &lines,
                "mov.u32 ",
                |a| a.len() == 2 && a[1] == "%tid.x",
                "thread index",
            );
            let (_, group64) = instruction(
                &lines,
                "cvt.u64.u32 ",
                |a| a.len() == 2 && a[1] == group[0],
                "row index conversion",
            );
            let (_, bound) = instruction(
                &lines,
                "mov.u64 ",
                |a| a.len() == 2 && a[1] == "2",
                "two-row bound",
            );
            instruction(
                &lines,
                "setp.ge.u64 ",
                |a| a.len() == 3 && a[1] == group64[0] && a[2] == bound[0],
                "workgroup row bound",
            );
            // The row index also feeds the address calculation, not just the guard.
            assert!(
                lines
                    .iter()
                    .filter(|line| operands(line, "cvt.u64.u32 ")
                        .is_some_and(|a| a.len() == 2 && a[1] == group[0]))
                    .count()
                    >= 2,
                "row selection uses workgroup index:\n{text}"
            );
            let width_text = width.to_string();
            let strides: Vec<_> = lines
                .iter()
                .enumerate()
                .filter_map(|(i, line)| {
                    let a = operands(line, "add.u32 ")?;
                    (a.len() == 3 && a[0] == a[1] && a[2] == width_text).then_some(i)
                })
                .collect();
            assert_eq!(strides.len(), 2, "max and sum fold chunk strides:\n{text}");
            // Each stride is in a separate fold, preceding its shared reduction.
            for (n, &at) in strides.iter().enumerate() {
                let end = strides.get(n + 1).copied().unwrap_or(lines.len());
                assert!(
                    lines[at..end]
                        .iter()
                        .any(|line| line.contains("st.shared.f32")),
                    "fold {n} stride precedes shared reduction:\n{text}"
                );
            }
            let (_, lane64) = instruction(
                &lines,
                "cvt.s64.u32 ",
                |a| a.len() == 2 && a[1] == lane[0],
                "pass starts at local thread index",
            );
            let (width_at, pass_width) = instruction(
                &lines,
                "mov.u32 ",
                |a| a.len() == 2 && a[1] == width_text,
                "pass stride constant",
            );
            let (convert_at, stride64) = instruction(
                &lines[width_at + 1..],
                "cvt.s64.u32 ",
                |a| a.len() == 2 && a[1] == pass_width[0],
                "pass stride conversion",
            );
            let start = width_at + 1 + convert_at;
            let (init_at, counter) = instruction(
                &lines[start + 1..],
                "mov.s64 ",
                |a| a.len() == 2 && a[1] == lane64[0],
                "pass counter initialization",
            );
            let start = start + 1 + init_at;
            let (store_at, _) = instruction(
                &lines[start + 1..],
                "st.global.f32 ",
                |_| true,
                "normalized pass store",
            );
            let store = start + 1 + store_at;
            assert!(
                lines[start..store]
                    .iter()
                    .any(|line| line.contains("div.rn.f32")),
                "normalized store follows division:\n{text}"
            );
            let (step_at, _) = instruction(
                &lines[store + 1..],
                "add.s64 ",
                |a| a.len() == 3 && a[0] == counter[0] && a[1] == counter[0] && a[2] == stride64[0],
                "pass advances by width",
            );
            let step = store + 1 + step_at;
            assert!(
                lines[step + 1..]
                    .iter()
                    .take_while(|line| !line.contains("bar.sync 0;"))
                    .any(|line| line.trim().starts_with("bra $L__BB")),
                "pass loops before barrier:\n{text}"
            );
            let barrier_positions: Vec<_> = lines
                .iter()
                .enumerate()
                .filter_map(|(i, line)| (line.trim() == "bar.sync 0;").then_some(i))
                .collect();
            let mut shared_step = width / 2;
            let mut tree_barriers = 0;
            while shared_step > target.subgroup_width {
                tree_barriers += 1;
                shared_step /= 2;
            }
            let per_fold = 3 + tree_barriers;
            assert_eq!(
                barrier_positions.len(),
                2 * per_fold + 1,
                "two folds and pass barrier:\n{text}"
            );
            assert!(
                barrier_positions[per_fold - 1] < strides[1]
                    && barrier_positions[2 * per_fold - 1] < start
                    && barrier_positions[2 * per_fold] > step,
                "barriers belong to both folds and follow the pass:\n{text}"
            );
        },
    );
}
