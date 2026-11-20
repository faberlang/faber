//! `output ⇇ value` on a Metal kernel against closed-form expectations: the device lowers the
//! copy to the output-buffer store the recipes already write, and the values equal the copy of
//! the source cells.
//! Requires a Metal device (macOS).

#![cfg(target_os = "macos")]

use crate::mir::test_support::compile_metal_text_output;
use metal::{CompileOptions, Device, MTLResourceOptions, MTLSize};

/// Compile the kernel to Metal, bind `inputs` then a zeroed output of
/// `output_len` floats, dispatch one thread per output element, and read the
/// output back.
fn device_values(kernel_source: &str, inputs: &[&[f32]], output_len: usize) -> Vec<f32> {
    let output = compile_metal_text_output(kernel_source).expect("the ⇇ kernel emits Metal");
    let device = Device::system_default().expect("a Metal device");
    let library = device
        .new_library_with_source(&output.code, &CompileOptions::new())
        .expect("the emitted Metal compiles on device");
    // ca2499dc-3.1: the compiler names the entry `k<function id>`; take it
    // from the emitted reflection instead of the author's `k` (decoration only).
    let entry = output
        .reflection
        .as_ref()
        .and_then(|reflection| reflection.kernels.first())
        .map(|kernel| kernel.entry_name.as_str())
        .expect("the Metal reflection names the kernel entry");
    let function = library
        .get_function(entry, None)
        .expect("the reflected kernel entry");
    let pipeline = device
        .new_compute_pipeline_state_with_function(&function)
        .expect("pipeline builds");

    let buffers: Vec<_> = inputs
        .iter()
        .map(|values| {
            device.new_buffer_with_data(
                values.as_ptr().cast(),
                std::mem::size_of_val(*values) as u64,
                MTLResourceOptions::StorageModeShared,
            )
        })
        .collect();
    let out = device.new_buffer((output_len * 4) as u64, MTLResourceOptions::StorageModeShared);
    let queue = device.new_command_queue();
    let command_buffer = queue.new_command_buffer();
    let encoder = command_buffer.new_compute_command_encoder();
    encoder.set_compute_pipeline_state(&pipeline);
    for (index, buffer) in buffers.iter().enumerate() {
        encoder.set_buffer(index as u64, Some(buffer), 0);
    }
    encoder.set_buffer(buffers.len() as u64, Some(&out), 0);
    encoder.dispatch_threads(MTLSize::new(output_len as u64, 1, 1), MTLSize::new(1, 1, 1));
    encoder.end_encoding();
    command_buffer.commit();
    command_buffer.wait_until_completed();
    unsafe { std::slice::from_raw_parts(out.contents().cast::<f32>(), output_len) }.to_vec()
}

fn kernel(signature_and_body: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\n@ kernel\n@ public\n{signature_and_body}\n")
}

const A: [f32; 12] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
const B: [f32; 12] = [0.5, -1.0, 2.5, -3.0, 4.5, -5.0, 6.5, -7.0, 8.5, -9.0, 10.5, -11.0];

/// A view source (`input.transpose()`) written through into the output buffer.
#[test]
fn a_transpose_view_copied_into_the_output_writes_the_transposed_cells() {
    let device = device_values(
        &kernel("fn k(tf32[3, 4] input, mut tf32[4, 3] output, u32 id) → void {\n    output ⇇ input.transpose()\n}"),
        &[&A],
        12,
    );
    // Output cell (row, column) of the 4 x 3 result is input cell (column, row) of the 3 x 4 source.
    let expected: Vec<f32> = (0..12).map(|cell| A[(cell % 3) * 4 + cell / 3]).collect();
    assert_eq!(device, expected);
    assert_eq!(device[1], 5.0, "the transpose actually moved values");
}

/// A plain buffer source becomes an elementwise copy body.
#[test]
fn a_plain_buffer_copied_into_the_output_writes_the_source_cells() {
    let device = device_values(
        &kernel("fn k(tf32[3, 4] input, mut tf32[3, 4] output, u32 id) → void {\n    output ⇇ input\n}"),
        &[&A],
        12,
    );
    assert_eq!(device, A.to_vec());
}

/// An elementwise result fuses into the output store.
#[test]
fn an_elementwise_result_copied_into_the_output_writes_the_sum() {
    let device = device_values(
        &kernel(
            "fn k(tf32[3, 4] input, tf32[3, 4] right, mut tf32[3, 4] output, u32 id) → void {\n    output ⇇ input + right\n}",
        ),
        &[&A, &B],
        12,
    );
    let expected: Vec<f32> = A.iter().zip(&B).map(|(left, right)| left + right).collect();
    assert_eq!(device, expected);
}
