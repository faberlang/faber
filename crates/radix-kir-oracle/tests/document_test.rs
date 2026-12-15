//! Standalone KIR documents execute without a MIR lowering or a builder.

use radix_kir::{ScalarType, Target, program_codec::decode_program};
use radix_kir_oracle::{Buffer, Memory, run};

#[test]
fn decoded_documents_drive_oracle_output() {
    let legacy = include_str!("fixtures/guarded_tail.kir");
    assert!(legacy.contains("(\"schema\" (number 1))"));
    let unexpected = legacy.replace(
        "(\"Store\" (object (\"policy\"",
        "(\"Store\" (object (\"unexpected\" (bool true)) (\"policy\"",
    );
    assert_ne!(unexpected, legacy);
    assert!(decode_program(&unexpected).is_err());
    let (program, target) = decode_program(legacy).expect("decode schema-1 guarded copy");
    let upgraded = radix_kir::program_codec::encode_program(&program, &target).unwrap();
    assert!(
        upgraded.matches("(\"align\" (string \"Element\"))").count()
            > legacy.matches("(\"align\" (string \"Element\"))").count()
    );
    assert_eq!(target, Target::metal());
    let data = [0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, 9.5];
    let mut memory = Memory::new()
        .with_buffer("in", Buffer::from_f32(&data))
        .with_buffer("out", Buffer::from_bytes(ScalarType::F32, vec![0xaa; 40]))
        .with_extent("out", 0, 10);
    let execution = run(&program, &mut memory).expect("run guarded copy");
    assert_eq!(execution.lanes, 12);
    assert_eq!(execution.fault, None);
    assert_eq!(memory.buffer("out").unwrap().f32s(), data);

    let (program, target) =
        decode_program(include_str!("fixtures/loop_break.kir")).expect("decode loop");
    assert_eq!(target, Target::metal());
    let mut memory = Memory::new().with_buffer("out", Buffer::zeroed(ScalarType::U32, 1));
    let execution = run(&program, &mut memory).expect("run loop");
    assert_eq!(execution.fault, None);
    assert_eq!(memory.buffer("out").unwrap().u32s(), vec![128]);
}
