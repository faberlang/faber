use super::float_shape_extent;

#[test]
fn float_shape_extent_checks_exact_u64_range() {
    assert_eq!(float_shape_extent(0.0), Some(0));
    assert_eq!(float_shape_extent(42.0), Some(42));
    assert_eq!(float_shape_extent(f64::from_bits(0x43ef_ffff_ffff_ffff)), Some(u64::MAX - 2047));
    assert_eq!(float_shape_extent(18_446_744_073_709_551_616.0), None);
    assert_eq!(float_shape_extent(1.5), None);
    assert_eq!(float_shape_extent(-1.0), None);
    assert_eq!(float_shape_extent(f64::INFINITY), None);
}
