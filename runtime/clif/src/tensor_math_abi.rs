use super::*;

/// Lift op codes: elementwise add, subtract, multiply.
pub(super) const LIFT_ADD: i64 = 0;
const LIFT_SUB: i64 = 1;
const LIFT_MUL: i64 = 2;
const LIFT_DIV: i64 = 3;

/// One lift operand as the run sees it: a scalar in a domain, or a live tensor's
/// cells borrowed in place.
enum Series<'a> {
    /// A binary64 scalar, repeated across the result shape.
    Float(f64),
    /// An integer scalar, repeated; it converts by value in the float domain.
    Int(i128),
    /// A registered tensor, borrowed for the operation.
    Tensor(&'a Tensor, Ref<'a, Cells>),
    /// A registered packed integer tensor, borrowed for the operation.
    Packed(&'a PackedTensor),
}

impl Series<'_> {
    /// Whether the operand carries float values, which selects the domain.
    fn is_float(&self) -> bool {
        match self {
            Self::Float(_) => true,
            Self::Int(_) | Self::Packed(_) => false,
            Self::Tensor(_, cells) => DenseKind::is_float(cells.kind()),
        }
    }

    fn shape(&self) -> Option<&[i64]> {
        match self {
            Self::Float(_) | Self::Int(_) => None,
            Self::Tensor(tensor, _) => Some(&tensor.shape[..]),
            Self::Packed(tensor) => Some(&tensor.shape[..]),
        }
    }
}

impl Read<f64> for &PackedTensor {
    #[inline]
    fn read(&self, index: usize) -> f64 {
        let value = self
            .get(index)
            .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
        value as f64
    }
}

impl Read<i128> for &PackedTensor {
    #[inline]
    fn read(&self, index: usize) -> i128 {
        let value = self
            .get(index)
            .unwrap_or_else(|| exit_trap(ERR_ACCIPE_INVALID_INDEX, TrapKind::ProgramLogic));
        i128::from(value)
    }
}

/// Strided logical reader over a borrowed typed slice.
#[derive(Clone, Copy)]
struct StridedSlice<'a, T> {
    data: &'a [T],
    shape: &'a [i64],
    strides: &'a [isize],
    offset: isize,
}

impl<T> StridedSlice<'_, T> {
    #[inline]
    fn physical(&self, mut logical: usize) -> usize {
        let mut physical = self.offset;
        for axis in (0..self.shape.len()).rev() {
            let dim = self.shape[axis] as usize;
            let coord = (logical % dim) as isize;
            logical /= dim;
            physical += coord * self.strides[axis];
        }
        physical as usize
    }
}

/// Contiguous or strided reader over a typed backing slice.
#[derive(Clone, Copy)]
enum SliceRead<'a, T> {
    Contiguous(&'a [T]),
    Strided(StridedSlice<'a, T>),
}

impl<'a, T> SliceRead<'a, T> {
    fn from_tensor(tensor: &'a Tensor, data: &'a [T]) -> Self {
        if tensor.is_contiguous() {
            Self::Contiguous(data)
        } else {
            Self::Strided(StridedSlice {
                data,
                shape: &tensor.shape,
                strides: &tensor.strides,
                offset: tensor.offset,
            })
        }
    }
}

impl<T> Read<f64> for SliceRead<'_, T>
where
    [T]: Read<f64>,
{
    #[inline]
    fn read(&self, index: usize) -> f64 {
        match self {
            Self::Contiguous(data) => data.read(index),
            Self::Strided(strided) => strided.data.read(strided.physical(index)),
        }
    }
}

impl<T> Read<i128> for SliceRead<'_, T>
where
    [T]: Read<i128>,
{
    #[inline]
    fn read(&self, index: usize) -> i128 {
        match self {
            Self::Contiguous(data) => data.read(index),
            Self::Strided(strided) => strided.data.read(strided.physical(index)),
        }
    }
}

/// Read one operand cell in a domain. A broadcast scalar ignores the index; a
/// typed slice reads its stored width and widens by value, so no operand copy
/// stands between the registry's storage and the loop.
pub(super) trait Read<T> {
    fn read(&self, index: usize) -> T;
}

/// A broadcast scalar, repeated at every index.
#[derive(Clone, Copy)]
struct Repeated<T>(T);

impl Read<f64> for Repeated<f64> {
    fn read(&self, _index: usize) -> f64 {
        self.0
    }
}

impl Read<f64> for Repeated<i128> {
    fn read(&self, _index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self.0 as f64;
        widened
    }
}

impl Read<i128> for Repeated<i128> {
    fn read(&self, _index: usize) -> i128 {
        self.0
    }
}

impl Read<f64> for [f32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [f64] {
    fn read(&self, index: usize) -> f64 {
        self[index]
    }
}

impl Read<f64> for [i32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [i64] {
    fn read(&self, index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self[index] as f64;
        widened
    }
}

impl Read<f64> for [u8] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [u32] {
    fn read(&self, index: usize) -> f64 {
        f64::from(self[index])
    }
}

impl Read<f64> for [u64] {
    fn read(&self, index: usize) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let widened = self[index] as f64;
        widened
    }
}

impl Read<i128> for [i32] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [i64] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u8] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u32] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<i128> for [u64] {
    fn read(&self, index: usize) -> i128 {
        i128::from(self[index])
    }
}

impl Read<u128> for [u64] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

impl Read<u128> for [i64] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index] as u64)
    }
}

impl Read<u128> for [i32] {
    fn read(&self, index: usize) -> u128 {
        u128::from(u64::from(self[index] as u32))
    }
}

impl Read<u128> for [u32] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

impl Read<u128> for [u8] {
    fn read(&self, index: usize) -> u128 {
        u128::from(self[index])
    }
}

/// Store one lifted float under a result kind's width; binary32 rounds once here.
pub(super) trait StoreFloat {
    fn store_float(&mut self, value: f64);
}

impl StoreFloat for f32 {
    fn store_float(&mut self, value: f64) {
        *self = value as f32;
    }
}

impl StoreFloat for f64 {
    fn store_float(&mut self, value: f64) {
        *self = value;
    }
}

/// Round a lift operand to its binary32 element width and widen it back to the
/// binary64 carrier, so the operation sees the interpreter's operand value.
fn round_binary32_operand(value: f64) -> f64 {
    f64::from(value as f32)
}

/// Store one exact integer under a result kind's width; the store is where a
/// width applies, as the replaced cell store narrowed a finished element.
pub(super) trait StoreInt {
    fn store_int(&mut self, value: i128);
}

impl StoreInt for i64 {
    fn store_int(&mut self, value: i128) {
        *self = value as i64;
    }
}

impl StoreInt for u64 {
    fn store_int(&mut self, value: i128) {
        *self = u64::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for i32 {
    fn store_int(&mut self, value: i128) {
        *self = i32::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for u32 {
    fn store_int(&mut self, value: i128) {
        *self = u32::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

impl StoreInt for u8 {
    fn store_int(&mut self, value: i128) {
        *self = u8::try_from(value)
            .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    }
}

/// Read one lift operand cell of a scalar or tensor operand.
///
/// # Safety
///
/// A tensor tag names a live registry tensor for the call.
unsafe fn series(host: &TensorHost, tag: i32, bits: i64) -> Series<'_> {
    match tag {
        TAG_TENSOR => match host.slot(bits) {
            TensorSlot::Dense(tensor) => Series::Tensor(tensor, tensor.cells.borrow()),
            TensorSlot::Packed(tensor) => Series::Packed(tensor),
        },
        TAG_FLOAT | TAG_FLOAT32 => Series::Float(f64::from_bits(bits as u64)),
        TAG_INT => Series::Int(i128::from(bits)),
        TAG_U64 => Series::Int(i128::from(bits.cast_unsigned())),
        _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
    }
}

/// Lift two float-domain operand series into the output cells in one loop.
fn lift_into<L, R, O>(left: &L, right: &R, out: &mut [O], operator: fn(f64, f64) -> f64)
where
    L: Read<f64> + ?Sized,
    R: Read<f64> + ?Sized,
    O: StoreFloat,
{
    for (index, cell) in out.iter_mut().enumerate() {
        cell.store_float(operator(left.read(index), right.read(index)));
    }
}

/// Lift two integer-domain operand series into the output cells in one loop.
fn lift_into_ints<L, R, O>(
    left: &L,
    right: &R,
    out: &mut [O],
    operator: fn(i128, i128) -> Option<i128>,
) where
    L: Read<i128> + ?Sized,
    R: Read<i128> + ?Sized,
    O: StoreInt,
{
    for (index, cell) in out.iter_mut().enumerate() {
        let product = operator(left.read(index), right.read(index));
        let value = product.unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
        cell.store_int(value);
    }
}

/// Apply one operator over a float-domain operand pair, choosing each operand's
/// typed slice once per call.
fn lift_float_series<O: StoreFloat>(
    left: &Series<'_>,
    right: &Series<'_>,
    out: &mut [O],
    operator: fn(f64, f64) -> f64,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                Series::Float(value) => lift_into($left, &Repeated(*value), out, operator),
                Series::Int(value) => lift_into($left, &Repeated(*value), out, operator),
                Series::Packed(tensor) => lift_into($left, tensor, out, operator),
                Series::Tensor(tensor, cells) => match cells.view() {
                    CellsView::F32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::F64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U8(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U32(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U64(values) => lift_into(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::Bool => {
                        exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                    }
                },
            }
        };
    }
    match left {
        Series::Float(value) => against_right!(&Repeated(*value)),
        Series::Int(value) => against_right!(&Repeated(*value)),
        Series::Packed(tensor) => against_right!(tensor),
        Series::Tensor(tensor, cells) => match cells.view() {
            CellsView::F32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::Bool => {
                exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
            }
        },
    }
}

/// Apply one of the exact integer operators over an integer-domain pair; a float
/// operand ends the run, as the integer domain was chosen and a float arrived.
fn lift_int_series<O: StoreInt>(
    left: &Series<'_>,
    right: &Series<'_>,
    out: &mut [O],
    operator: fn(i128, i128) -> Option<i128>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                Series::Float(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
                Series::Int(value) => lift_into_ints($left, &Repeated(*value), out, operator),
                Series::Packed(tensor) => lift_into_ints($left, tensor, out, operator),
                Series::Tensor(tensor, cells) => match cells.view() {
                    CellsView::I32(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::I64(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U8(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U32(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::U64(values) => lift_into_ints(
                        $left,
                        &SliceRead::from_tensor(tensor, values),
                        out,
                        operator,
                    ),
                    CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => {
                        exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                    }
                },
            }
        };
    }
    match left {
        Series::Float(_) => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        Series::Int(value) => against_right!(&Repeated(*value)),
        Series::Packed(tensor) => against_right!(tensor),
        Series::Tensor(tensor, cells) => match cells.view() {
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => {
                exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
            }
        },
    }
}

/// Apply one elementwise operator over a tensor and a tensor or broadcast scalar.
///
/// Two tensors must share one shape, as the interpreter's lift requires; a
/// scalar broadcasts over the tensor's shape. Each element follows the scalar
/// operator in the wider domain (float when the result is float or either
/// operand is). A binary32 result rounds every operand to binary32 before the
/// operator, as the interpreter's numeric law does, then stores under the
/// result kind, where the width applies again.
///
/// # Safety
///
/// Operand cells carrying tensor handles name live registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_lift(
    arena: *const Arena,
    op: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
    kind: i64,
) -> i64 {
    let kind = kind_from_code(kind);
    if !matches!(op, LIFT_ADD | LIFT_SUB | LIFT_MUL | LIFT_DIV)
        || (op == LIFT_DIV && !DenseKind::is_float(kind))
    {
        exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic);
    }
    let alloc = unsafe { allocator(arena) };
    let (shape, cells, roots) = {
        // SAFETY: live arena; operand cells name live tensors for the call.
        let host = unsafe { host(arena) };
        // SAFETY: operand cells name live tensors for the call.
        let left = unsafe { series(host, left_tag, left_bits) };
        let right = unsafe { series(host, right_tag, right_bits) };
        let (shape, roots) = match (left.shape(), right.shape()) {
            (Some(left_shape), Some(right_shape)) => {
                if left_shape != right_shape {
                    exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
                }
                (left_shape, vec![left_bits, right_bits])
            }
            (Some(shape), None) => (shape, vec![left_bits]),
            (None, Some(shape)) => (shape, vec![right_bits]),
            (None, None) => exit_trap(trap_text::TENSOR_LIFT_OPERANDS, TrapKind::ProgramLogic),
        };
        let count = tensor_shape_element_count(shape)
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let shape = collect(alloc, shape.iter().copied());
        let float_domain = DenseKind::is_float(kind) || left.is_float() || right.is_float();
        let mut cells = Cells::filled(kind, alloc, count, 0);
        if float_domain {
            let operator: fn(f64, f64) -> f64 = match op {
                LIFT_ADD => |a, b| a + b,
                LIFT_SUB => |a, b| a - b,
                LIFT_MUL => |a, b| a * b,
                _ => |a, b| a / b,
            };
            // WHY: a binary32 result rounds each operand before the operation,
            // not only the stored result, so a wider scalar cannot carry extra
            // precision into arithmetic the interpreter performs at element width.
            let operator: fn(f64, f64) -> f64 = if kind == DenseKind::F32 {
                match op {
                    LIFT_ADD => |a, b| round_binary32_operand(a) + round_binary32_operand(b),
                    LIFT_SUB => |a, b| round_binary32_operand(a) - round_binary32_operand(b),
                    LIFT_MUL => |a, b| round_binary32_operand(a) * round_binary32_operand(b),
                    _ => |a, b| round_binary32_operand(a) / round_binary32_operand(b),
                }
            } else {
                operator
            };
            match &mut cells {
                Cells::F32(values, _) => {
                    lift_float_series(&left, &right, &mut values[..], operator);
                }
                Cells::F64(values, _) => {
                    lift_float_series(&left, &right, &mut values[..], operator);
                }
                _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
            }
        } else {
            let operator: fn(i128, i128) -> Option<i128> = match op {
                LIFT_ADD => i128::checked_add,
                LIFT_SUB => i128::checked_sub,
                _ => i128::checked_mul,
            };
            match &mut cells {
                Cells::I64(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U64(values) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::I32(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U32(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                Cells::U8(values, _) => {
                    lift_int_series(&left, &right, &mut values[..], operator);
                }
                _ => exit_trap(trap_text::TENSOR_LIFT_RESULT_KIND, TrapKind::ProgramLogic),
            }
        }
        (shape, cells, roots)
    };
    // SAFETY: live arena; the operand handles are extra roots for the collection.
    unsafe { register(arena, Tensor::contiguous(alloc, shape, cells, None), &roots) }
}

/// Decoded operand for fused whole-tensor comparison reduction.
enum CompareOperand<'a> {
    Tensor(&'a Tensor, Ref<'a, Cells>),
    Float(f64),
    Int(i128),
}

/// Decode one operand cell for fused shaped comparison, preserving unsigned 64-bit values.
///
/// # Safety
///
/// A `TAG_TENSOR` cell must name a live registry tensor in `host`.
unsafe fn compare_operand(host: &TensorHost, tag: i32, bits: i64) -> CompareOperand<'_> {
    match tag {
        TAG_TENSOR => {
            let tensor = host.get(bits);
            CompareOperand::Tensor(tensor, tensor.cells.borrow())
        }
        TAG_FLOAT | TAG_FLOAT32 => CompareOperand::Float(f64::from_bits(bits.cast_unsigned())),
        TAG_INT => CompareOperand::Int(i128::from(bits)),
        TAG_U64 => CompareOperand::Int(i128::from(bits.cast_unsigned())),
        _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
    }
}

fn compare_ordered<T: PartialOrd>(op: i64, a: T, b: T) -> bool {
    match op {
        0 => a < b,
        1 => a <= b,
        2 => a > b,
        3 => a >= b,
        _ => exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic),
    }
}

fn compare_float_all<L: Read<f64> + ?Sized, R: Read<f64> + ?Sized>(
    op: i64,
    left: &L,
    right: &R,
    count: usize,
) -> bool {
    for index in 0..count {
        if !compare_ordered(op, left.read(index), right.read(index)) {
            return false;
        }
    }
    true
}

fn compare_int_all<L: Read<i128> + ?Sized, R: Read<i128> + ?Sized>(
    op: i64,
    left: &L,
    right: &R,
    count: usize,
) -> bool {
    for index in 0..count {
        if !compare_ordered(op, left.read(index), right.read(index)) {
            return false;
        }
    }
    true
}

fn compare_float_operands(
    op: i64,
    left: &CompareOperand<'_>,
    right: &CompareOperand<'_>,
    count: usize,
) -> bool {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CompareOperand::Float(value) => {
                    compare_float_all(op, $left, &Repeated(*value), count)
                }
                CompareOperand::Tensor(tensor, cells) => match cells.view() {
                    CellsView::F32(values) => {
                        compare_float_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::F64(values) => {
                        compare_float_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                },
                CompareOperand::Int(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
            }
        };
    }
    match left {
        CompareOperand::Float(value) => against_right!(&Repeated(*value)),
        CompareOperand::Tensor(tensor, cells) => match cells.view() {
            CellsView::F32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::F64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        },
        CompareOperand::Int(_) => {
            exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
        }
    }
}

fn compare_int_operands(
    op: i64,
    left: &CompareOperand<'_>,
    right: &CompareOperand<'_>,
    count: usize,
) -> bool {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CompareOperand::Int(value) => compare_int_all(op, $left, &Repeated(*value), count),
                CompareOperand::Tensor(tensor, cells) => match cells.view() {
                    CellsView::I32(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::I64(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U8(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U32(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    CellsView::U64(values) => {
                        compare_int_all(op, $left, &SliceRead::from_tensor(tensor, values), count)
                    }
                    _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
                },
                CompareOperand::Float(_) => {
                    exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
                }
            }
        };
    }
    match left {
        CompareOperand::Int(value) => against_right!(&Repeated(*value)),
        CompareOperand::Tensor(tensor, cells) => match cells.view() {
            CellsView::I32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::I64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U8(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U32(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            CellsView::U64(values) => against_right!(&SliceRead::from_tensor(tensor, values)),
            _ => exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic),
        },
        CompareOperand::Float(_) => {
            exit_trap(trap_text::TENSOR_LIFT_ELEMENT_TYPE, TrapKind::ProgramLogic)
        }
    }
}

/// Fused whole-tensor comparison reduction returning `1` when every element satisfies
/// `op_code` (`0`: `<`, `1`: `<=`, `2`: `>`, `3`: `>=`), or `0` otherwise.
///
/// Short-circuits on the first failing element without allocating any mask buffer.
/// Empty shapes evaluate vacuously to `1`; any float `NaN` evaluates to `0`.
///
/// # Safety
///
/// `arena` is the run's live root arena; any `TAG_TENSOR` cell names a live tensor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_shaped_compare(
    arena: *const Arena,
    op_code: i64,
    left_tag: i32,
    left_bits: i64,
    right_tag: i32,
    right_bits: i64,
) -> i8 {
    if !(0..=3).contains(&op_code) {
        exit_trap(trap_text::TENSOR_LIFT_OPERATOR, TrapKind::ProgramLogic);
    }
    // SAFETY: live arena; operand cells name live tensors for the call.
    let host = unsafe { host(arena) };
    // SAFETY: operand cells name live tensors for the call.
    let left = unsafe { compare_operand(host, left_tag, left_bits) };
    // SAFETY: operand cells name live tensors for the call.
    let right = unsafe { compare_operand(host, right_tag, right_bits) };
    let (shape, is_float) = match (&left, &right) {
        (CompareOperand::Tensor(l, lc), CompareOperand::Tensor(r, _)) => {
            if l.shape != r.shape {
                exit_trap(trap_text::TENSOR_LIFT_SHAPE, TrapKind::ProgramLogic);
            }
            let float = matches!(lc.view(), CellsView::F32(_) | CellsView::F64(_));
            (&l.shape[..], float)
        }
        (CompareOperand::Tensor(t, tc), other) | (other, CompareOperand::Tensor(t, tc)) => {
            let float = matches!(tc.view(), CellsView::F32(_) | CellsView::F64(_))
                || matches!(other, CompareOperand::Float(_));
            (&t.shape[..], float)
        }
        _ => exit_trap(trap_text::TENSOR_LIFT_OPERANDS, TrapKind::ProgramLogic),
    };
    let count = tensor_shape_element_count(shape)
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
    let verdict = if is_float {
        compare_float_operands(op_code, &left, &right, count)
    } else {
        compare_int_operands(op_code, &left, &right, count)
    };
    i8::from(verdict)
}

/// Multiply a rank-two tensor by a rank-two tensor or a vector, in the
/// interpreter's accumulation order: for every output cell its contracted terms
/// are added ascending in `k`.
///
/// # Safety
///
/// Both handles name live registry tensors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_tensor_matmul(
    arena: *const Arena,
    left: i64,
    right: i64,
    kind: i64,
) -> i64 {
    // WHY: the narrow widths arrive under their own checked bridge codes with
    // widened `i64` backing; the backing kind computes, the declared width
    // stores, so each finished cell is checked where it lands.
    let narrow = narrow_store(kind);
    let kind = if narrow.is_some() {
        DenseKind::I64
    } else {
        kind_from_code(kind)
    };
    let alloc = unsafe { allocator(arena) };
    let (shape, cells) = {
        // SAFETY: live arena; both handles name registry tensors.
        let host = unsafe { host(arena) };
        let left_tensor = host.get(left);
        let right_tensor = host.get(right);
        let left_shape = &left_tensor.shape[..];
        let right_shape = &right_tensor.shape[..];
        // The interpreter's batched rules: rank-two-to-four operands whose batch
        // axes share the shorter prefix (a vector only beside rank two), and
        // agreeing contracted extents.
        if !(2..=4).contains(&left_shape.len()) {
            exit_trap(ERR_MATMUL_RECEIVER_RANK, TrapKind::ProgramLogic);
        }
        let vector_rhs = right_shape.len() == 1 && left_shape.len() == 2;
        if !vector_rhs && !(2..=4).contains(&right_shape.len()) {
            exit_trap(ERR_MATMUL_ARGUMENT_RANK, TrapKind::ProgramLogic);
        }
        let left_batch = &left_shape[..left_shape.len() - 2];
        let right_batch: &[i64] = if vector_rhs {
            &[]
        } else {
            &right_shape[..right_shape.len() - 2]
        };
        let shared = left_batch.len().min(right_batch.len());
        if left_batch[..shared] != right_batch[..shared] {
            exit_trap(ERR_MATMUL_BATCH_DIMENSION, TrapKind::ProgramLogic);
        }
        let rows = left_shape[left_shape.len() - 2];
        let inner = left_shape[left_shape.len() - 1];
        let inner_right = if vector_rhs {
            right_shape[0]
        } else {
            right_shape[right_shape.len() - 2]
        };
        if inner != inner_right {
            exit_trap(ERR_MATMUL_INNER_DIMENSION, TrapKind::ProgramLogic);
        }
        let columns = if vector_rhs {
            1
        } else {
            right_shape[right_shape.len() - 1]
        };
        let matrices = if left_batch.len() >= right_batch.len() {
            left_batch
        } else {
            right_batch
        }
        .iter()
        .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
        .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        // The shorter batch prefix is shared and its matrices broadcast across the
        // longer operand's remaining trailing axes: one right matrix serves a block of
        // `trailing_repeat` left batches, and one left matrix serves a block of
        // `leading_repeat` right batches.
        let trailing_repeat = left_batch[shared..]
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let leading_repeat = right_batch[shared..]
            .iter()
            .try_fold(1_i64, |count, extent| count.checked_mul(*extent))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let (rows, inner, columns) = (rows.max(0), inner.max(0), columns.max(0));
        let plan = BatchPlan {
            trailing_repeat,
            leading_repeat,
            rows,
            inner,
            columns,
            vector_rhs,
            left: MatrixLayout::for_matrix(left_tensor),
            right: if vector_rhs {
                MatrixLayout::for_vector(right_tensor)
            } else {
                MatrixLayout::for_matrix(right_tensor)
            },
        };
        let total = rows
            .checked_mul(columns)
            .and_then(|cells| cells.checked_mul(matrices))
            .unwrap_or_else(|| exit_trap(ERR_ELEMENT_COUNT_OVERFLOW, TrapKind::ProgramLogic));
        let mut cells = Cells::filled(kind, alloc, total as usize, 0);
        let left_cells = left_tensor.cells.borrow();
        let right_cells = right_tensor.cells.borrow();
        let left_kind = left_cells.kind();
        let right_kind = right_cells.kind();
        if DenseKind::is_float(kind) {
            match &mut cells {
                Cells::F32(values, _) => matmul_float_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::F64(values, _) => matmul_float_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        } else if kind == DenseKind::U64
            || (left_kind == DenseKind::U64 && right_kind == DenseKind::U64)
        {
            match &mut cells {
                Cells::U64(values) => matmul_unsigned_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        } else if left_kind.is_float()
            || right_kind.is_float()
            || left_kind == DenseKind::U64
            || right_kind == DenseKind::U64
        {
            // A float operand beside an integer one, or one unsigned operand
            // beside a signed one, has no single domain to multiply in.
            exit_trap(
                trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                TrapKind::ProgramLogic,
            )
        } else {
            match &mut cells {
                Cells::I64(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::I32(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::U32(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                Cells::U8(values, _) => matmul_signed_series(
                    &left_cells.view(),
                    &right_cells.view(),
                    &mut values[..],
                    &plan,
                ),
                _ => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        }
        let result_batch = if left_batch.len() >= right_batch.len() {
            left_batch
        } else {
            right_batch
        };
        let mut shape = collect(alloc, result_batch.iter().copied());
        if vector_rhs {
            shape.push(rows);
        } else {
            shape.push(rows);
            shape.push(columns);
        }
        (shape, cells)
    };
    if let Some(narrow) = narrow {
        // EDGE: the exact dot is checked only at its store, never per partial, so
        // an intermediate past the width stays exact until the finished cell lands.
        let Cells::I64(values, _) = &cells else {
            exit_trap(
                trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                TrapKind::ProgramLogic,
            );
        };
        for &cell in values.iter() {
            let value = i128::from(cell);
            if !(narrow.low..=narrow.high).contains(&value) {
                exit_trap(
                    &trap_text::tensor_element_does_not_fit(value, narrow.name),
                    TrapKind::ProgramLogic,
                );
            }
        }
    }
    // SAFETY: live arena; the operand handles are extra roots for the collection.
    unsafe {
        register(
            arena,
            Tensor::contiguous(alloc, shape, cells, None),
            &[left, right],
        )
    }
}

/// One dense tensor's cells borrowed at the width its kind stores.
pub(super) enum CellsView<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
    I32(&'a [i32]),
    I64(&'a [i64]),
    U8(&'a [u8]),
    U32(&'a [u32]),
    U64(&'a [u64]),
    Bool,
}

/// Strided layout of one matmul operand: batch axes plus the trailing matrix/vector strides.
struct MatrixLayout<'a> {
    batch_shape: &'a [i64],
    batch_strides: &'a [isize],
    offset: isize,
    row_stride: isize,
    col_stride: isize,
}

impl<'a> MatrixLayout<'a> {
    fn for_matrix(tensor: &'a Tensor) -> Self {
        let rank = tensor.shape.len();
        Self {
            batch_shape: &tensor.shape[..rank - 2],
            batch_strides: &tensor.strides[..rank - 2],
            offset: tensor.offset,
            row_stride: tensor.strides[rank - 2],
            col_stride: tensor.strides[rank - 1],
        }
    }

    fn for_vector(tensor: &'a Tensor) -> Self {
        Self {
            batch_shape: &[],
            batch_strides: &[],
            offset: tensor.offset,
            row_stride: tensor.strides[0],
            col_stride: 0,
        }
    }

    fn slice<'b, T>(
        &self,
        data: &'b [T],
        mut batch_index: usize,
        rows: usize,
        cols: usize,
    ) -> MatrixSlice<'b, T> {
        let mut base = self.offset;
        for axis in (0..self.batch_shape.len()).rev() {
            let extent = self.batch_shape[axis] as usize;
            let coord = (batch_index % extent) as isize;
            batch_index /= extent;
            base += coord * self.batch_strides[axis];
        }
        if !matrix_bounds_fit(
            data.len(),
            base,
            rows,
            self.row_stride,
            cols,
            self.col_stride,
        ) {
            exit_trap(ERR_MATMUL_INNER_DIMENSION, TrapKind::ProgramLogic);
        }
        MatrixSlice {
            data,
            base,
            row_stride: self.row_stride,
            col_stride: self.col_stride,
        }
    }
}

/// One strided 2D matrix (or 1D vector) slice into a backing typed buffer.
pub(super) struct MatrixSlice<'a, T> {
    data: &'a [T],
    base: isize,
    row_stride: isize,
    col_stride: isize,
}

impl<'a, T> MatrixSlice<'a, T> {
    #[cfg(test)]
    pub(super) fn contiguous(data: &'a [T], cols: usize) -> Self {
        Self {
            data,
            base: 0,
            row_stride: cols as isize,
            col_stride: 1,
        }
    }

    #[inline]
    fn at(&self, row: usize, col: usize) -> usize {
        (self.base + row as isize * self.row_stride + col as isize * self.col_stride) as usize
    }

    #[inline]
    fn at_vec(&self, step: usize) -> usize {
        (self.base + step as isize * self.row_stride) as usize
    }
}

fn matrix_bounds_fit(
    data_len: usize,
    base: isize,
    rows: usize,
    row_stride: isize,
    cols: usize,
    col_stride: isize,
) -> bool {
    if rows == 0 || cols == 0 {
        return true;
    }
    let Some(row_span) = (rows as isize - 1).checked_mul(row_stride) else {
        return false;
    };
    let Some(col_span) = (cols as isize - 1).checked_mul(col_stride) else {
        return false;
    };
    let mut low = base;
    let mut high = base;
    for span in [row_span, col_span] {
        if span < 0 {
            let Some(next) = low.checked_add(span) else {
                return false;
            };
            low = next;
        } else {
            let Some(next) = high.checked_add(span) else {
                return false;
            };
            high = next;
        }
    }
    low >= 0 && usize::try_from(high).is_ok_and(|high| high < data_len)
}

/// The batch geometry one product runs over: the matrix count, how the right
/// operand's matrices broadcast across the left's trailing batch axes, the
/// matrix extents, and each operand's strided layout.
struct BatchPlan<'a> {
    /// Left batches served by one right matrix.
    trailing_repeat: i64,
    /// Right batches served by one left matrix.
    leading_repeat: i64,
    /// Receiver rows.
    rows: i64,
    /// Contracted extent.
    inner: i64,
    /// Argument columns.
    columns: i64,
    /// A vector argument contributes one column.
    vector_rhs: bool,
    /// Strided left operand layout.
    left: MatrixLayout<'a>,
    /// Strided right operand layout.
    right: MatrixLayout<'a>,
}

/// Both operands' borrowed strided slices for one batch matrix, with per-matrix bound checks.
fn batch_slices<'a, L, R>(
    left: &'a [L],
    right: &'a [R],
    plan: &BatchPlan<'_>,
    matrix: usize,
) -> (MatrixSlice<'a, L>, MatrixSlice<'a, R>) {
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let right_matrix = matrix / plan.trailing_repeat.max(1) as usize;
    let left_matrix = matrix / plan.leading_repeat.max(1) as usize;
    let left_slice = plan.left.slice(left, left_matrix, rows, inner);
    let right_slice = if plan.vector_rhs {
        plan.right.slice(right, right_matrix, inner, 1)
    } else {
        plan.right.slice(right, right_matrix, inner, columns)
    };
    (left_slice, right_slice)
}

/// Run one float product over each batch, writing that batch's chunk of the
/// single output buffer.
fn batched_float<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_float_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_float_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run one signed product over each batch, writing that batch's chunk.
fn batched_signed<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_signed_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_signed_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run one unsigned product over each batch, writing that batch's chunk.
fn batched_unsigned<L, R, O>(left: &[L], right: &[R], out: &mut [O], plan: &BatchPlan<'_>)
where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    let rows = plan.rows as usize;
    let inner = plan.inner as usize;
    let columns = plan.columns as usize;
    let chunk = rows * columns;
    if chunk == 0 {
        return;
    }
    for (matrix, out_chunk) in out.chunks_mut(chunk).enumerate() {
        let (left_slice, right_slice) = batch_slices(left, right, plan, matrix);
        if plan.vector_rhs {
            matmul_unsigned_vector(&left_slice, &right_slice, out_chunk, rows, inner);
        } else {
            matmul_unsigned_matrix(&left_slice, &right_slice, out_chunk, rows, inner, columns);
        }
    }
}

/// Run a float product over the operands' stored widths and the output kind,
/// choosing each typed slice once per call.
fn matmul_float_series<O: StoreFloat>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::F32(values) => batched_float($left, values, out, plan),
                CellsView::F64(values) => batched_float($left, values, out, plan),
                CellsView::I32(values) => batched_float($left, values, out, plan),
                CellsView::I64(values) => batched_float($left, values, out, plan),
                CellsView::U8(values) => batched_float($left, values, out, plan),
                CellsView::U32(values) => batched_float($left, values, out, plan),
                CellsView::U64(values) => batched_float($left, values, out, plan),
                CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::F32(values) => against_right!(values),
        CellsView::F64(values) => against_right!(values),
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Run a signed product over the operands' stored widths.
fn matmul_signed_series<O: StoreInt>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::I32(values) => batched_signed($left, values, out, plan),
                CellsView::I64(values) => batched_signed($left, values, out, plan),
                CellsView::U8(values) => batched_signed($left, values, out, plan),
                CellsView::U32(values) => batched_signed($left, values, out, plan),
                CellsView::U64(values) => batched_signed($left, values, out, plan),
                CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Run an unsigned product over the operands' stored widths.
fn matmul_unsigned_series<O: StoreInt>(
    left: &CellsView<'_>,
    right: &CellsView<'_>,
    out: &mut [O],
    plan: &BatchPlan<'_>,
) {
    macro_rules! against_right {
        ($left:expr) => {
            match right {
                CellsView::I32(values) => batched_unsigned($left, values, out, plan),
                CellsView::I64(values) => batched_unsigned($left, values, out, plan),
                CellsView::U8(values) => batched_unsigned($left, values, out, plan),
                CellsView::U32(values) => batched_unsigned($left, values, out, plan),
                CellsView::U64(values) => batched_unsigned($left, values, out, plan),
                CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
                    trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
                    TrapKind::ProgramLogic,
                ),
            }
        };
    }
    match left {
        CellsView::I32(values) => against_right!(values),
        CellsView::I64(values) => against_right!(values),
        CellsView::U8(values) => against_right!(values),
        CellsView::U32(values) => against_right!(values),
        CellsView::U64(values) => against_right!(values),
        CellsView::F32(_) | CellsView::F64(_) | CellsView::Bool => exit_trap(
            trap_text::TENSOR_MATMUL_ELEMENT_TYPE,
            TrapKind::ProgramLogic,
        ),
    }
}

/// Row and column block width: one block of finished output cells at a time
/// while its rows' and columns' terms stream past.
const MATMUL_TILE: usize = 64;

/// Float matrix product: for every output cell its terms are added ascending in
/// `k` as `acc += a * b` (no fused multiply-add, no reassociation), and a
/// binary32 result rounds once at its store.
pub(super) fn matmul_float_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_f64; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        acc[slot] += a * right.data.read(right.at(step, column));
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    out[row * columns + column].store_float(acc[slot]);
                }
            }
        }
    }
}

/// Float matrix-vector product, ascending in `k` with no column loop.
fn matmul_float_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<f64>,
    [R]: Read<f64>,
    O: StoreFloat,
{
    for row in 0..rows {
        let mut acc = 0.0_f64;
        for step in 0..inner {
            acc += left.data.read(left.at(row, step)) * right.data.read(right.at_vec(step));
        }
        out[row].store_float(acc);
    }
}

/// Check one signed partial against the 64-bit intermediate range (ruling 17).
fn checked_signed_partial(acc: i128, product: i128) -> i128 {
    let next = acc
        .checked_add(product)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    if !(i128::from(i64::MIN)..=i128::from(i64::MAX)).contains(&next) {
        exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
    }
    next
}

/// One exact signed product term, checked in the 128-bit intermediate.
fn checked_signed_product(a: i128, b: i128) -> i128 {
    a.checked_mul(b)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
}

/// Check one unsigned partial against the `u64` range.
fn checked_unsigned_partial(acc: u128, product: u128) -> u128 {
    let next = acc
        .checked_add(product)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    if next > u128::from(u64::MAX) {
        exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic);
    }
    next
}

/// One exact unsigned product term, checked in the 128-bit intermediate.
fn checked_unsigned_product(a: u128, b: u128) -> u128 {
    a.checked_mul(b)
        .unwrap_or_else(|| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic))
}

/// Signed exact matrix product; every partial checks the 64-bit intermediate
/// range before the finished cell's store applies the result width.
pub(super) fn matmul_signed_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_i128; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        let product =
                            checked_signed_product(a, right.data.read(right.at(step, column)));
                        acc[slot] = checked_signed_partial(acc[slot], product);
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    out[row * columns + column].store_int(acc[slot]);
                }
            }
        }
    }
}

/// Signed exact matrix-vector product with no column loop.
fn matmul_signed_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<i128>,
    [R]: Read<i128>,
    O: StoreInt,
{
    for row in 0..rows {
        let mut acc = 0_i128;
        for step in 0..inner {
            let product = checked_signed_product(
                left.data.read(left.at(row, step)),
                right.data.read(right.at_vec(step)),
            );
            acc = checked_signed_partial(acc, product);
        }
        out[row].store_int(acc);
    }
}

/// Unsigned exact matrix product over the `u64` range.
pub(super) fn matmul_unsigned_matrix<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
    columns: usize,
) where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    for row_start in (0..rows).step_by(MATMUL_TILE) {
        for column_start in (0..columns).step_by(MATMUL_TILE) {
            let row_end = (row_start + MATMUL_TILE).min(rows);
            let column_end = (column_start + MATMUL_TILE).min(columns);
            let mut acc = [0_u128; MATMUL_TILE * MATMUL_TILE];
            for step in 0..inner {
                for row in row_start..row_end {
                    let a = left.data.read(left.at(row, step));
                    for column in column_start..column_end {
                        let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                        let product =
                            checked_unsigned_product(a, right.data.read(right.at(step, column)));
                        acc[slot] = checked_unsigned_partial(acc[slot], product);
                    }
                }
            }
            for row in row_start..row_end {
                for column in column_start..column_end {
                    let slot = (row - row_start) * MATMUL_TILE + column - column_start;
                    store_unsigned(out, row * columns + column, acc[slot]);
                }
            }
        }
    }
}

/// Unsigned exact matrix-vector product with no column loop.
fn matmul_unsigned_vector<L, R, O>(
    left: &MatrixSlice<'_, L>,
    right: &MatrixSlice<'_, R>,
    out: &mut [O],
    rows: usize,
    inner: usize,
) where
    [L]: Read<u128>,
    [R]: Read<u128>,
    O: StoreInt,
{
    for row in 0..rows {
        let mut acc = 0_u128;
        for step in 0..inner {
            let product = checked_unsigned_product(
                left.data.read(left.at(row, step)),
                right.data.read(right.at_vec(step)),
            );
            acc = checked_unsigned_partial(acc, product);
        }
        store_unsigned(out, row, acc);
    }
}

/// Store one finished unsigned cell, which the `u64` bound keeps inside `i128`.
fn store_unsigned<O: StoreInt>(out: &mut [O], index: usize, value: u128) {
    let value = i128::try_from(value)
        .unwrap_or_else(|_| exit_trap(NUMERUS_OVERFLOW, TrapKind::ProgramLogic));
    out[index].store_int(value);
}
