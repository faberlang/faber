use super::{MirConstant, MirOperand, positive_power_of_two_shift};

#[test]
fn positive_power_of_two_literals_select_shift_division() {
    for (divisor, shift) in [(1, 0), (2, 1), (4, 2), (1i64 << 62, 62)] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_power_of_two_shift(&operand), Some(shift));
    }
}

#[test]
fn other_divisors_keep_checked_floor_division() {
    for divisor in [i64::MIN, -2, -1, 0, 3, i64::MAX] {
        let operand = MirOperand::Constant(MirConstant::Int(divisor));
        assert_eq!(positive_power_of_two_shift(&operand), None);
    }
    let variable = MirOperand::Temp(radix_mir::MirTempId(0));
    assert_eq!(positive_power_of_two_shift(&variable), None);
}
