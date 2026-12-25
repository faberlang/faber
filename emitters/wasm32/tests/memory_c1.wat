(module
  (memory 1)
  (data (i32.const 0) "A")
  (func (export "raw_zero") (result i32) i32.const 0 i32.load8_u)
  (func (export "memarg_carry") (result i32) i32.const -1 i32.load8_u offset=1)
  (func (export "wrapped_carry") (result i32) i32.const -1 i32.const 1 i32.add i32.load8_u))
