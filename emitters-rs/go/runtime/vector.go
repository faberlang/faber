package rt

import "math"

// The Faber `vector` carrier for generated Go programs (codegen-readability
// T1-G7): a fixed-width register-class value.
//
// A vector's width is a compile-time Faber fact; Go has no fixed-size generic
// slice, so the carrier stores a runtime slice and `VectorFromList` enforces
// the declared width at construction. The arithmetic kernels are generic over
// the `num` union constraint shared with the tensor carrier, so `l + r`
// compiles monomorphically; the `any`-typed entry points hoist one type switch
// per op, in the `tensorMean` shape. The carrier type and constructor are
// spelled by the compiler's canonical helper table (`rt.VectorVector`,
// `rt.VectorFromList`); the operations are methods carrying the Latin names
// the call sites use.
//
// No operation here is a store: arithmetic computes in the element type, and a
// width limit applies only where a result leaves into a bounded cell.

// VectorVector is the fixed-width vector carrier.
type VectorVector[T any] struct {
	data []T
}

// VectorFromList builds a vector from a list, trapping unless the list has the
// declared width.
func VectorFromList[T any](data []T, width int) VectorVector[T] {
	if len(data) != width {
		panic("vector width mismatch")
	}
	return VectorVector[T]{data: append([]T{}, data...)}
}

// Duplicata is the value copy a store makes (operator ruling 7b25889f R1: a
// vector is a silent value, so `b ← a` copies). A Go assignment copies the
// carrier's words but shares its `data` slice, so a lane write through the new
// binding would reach the source; this rebuilds the slice, and the lanes are
// numeric scalars, so the rebuilt slice is the whole copy.
func (v VectorVector[T]) Duplicata() VectorVector[T] {
	return VectorVector[T]{data: append([]T{}, v.data...)}
}

// AdLista is the exported flat-data accessor, the vector's twin of
// TensorTensor.Planata: it lets the dynamic DisplayValor renderer read the
// carrier through reflection without reaching into the unexported `data`
// field.
func (v VectorVector[T]) AdLista() []T { return append([]T{}, v.data...) }

// VectorReple fills `width` lanes with one scalar: the broadcast lane value
// of a register-against-scalar lift.
func VectorReple[T any](value T, width int) VectorVector[T] {
	data := make([]T, width)
	for i := range data {
		data[i] = value
	}
	return VectorVector[T]{data: data}
}

// Modula is the lane-wise remainder (`%`): the remainder takes the divisor's
// sign — the integer lanes correct a mismatched sign by adding the divisor
// back, the float lanes correct math.Mod the same way.
func (a VectorVector[T]) Modula(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	vectorModWise(data, a.data, b.data)
	return VectorVector[T]{data: data}
}

// Eq and Neq are the exact per-lane equality masks behind `.eq(peer)` and
// `.neq(peer)`. The boxed comparison keeps the unconstrained carrier and never
// rounds an integer lane through float64.
func (a VectorVector[T]) Eq(b VectorVector[T]) VectorVector[bool] {
	return a.equalityWise(b, false)
}

func (a VectorVector[T]) Neq(b VectorVector[T]) VectorVector[bool] {
	return a.equalityWise(b, true)
}

func (a VectorVector[T]) equalityWise(b VectorVector[T], negated bool) VectorVector[bool] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]bool, len(a.data))
	for i := range data {
		equal := any(a.data[i]) == any(b.data[i])
		if negated {
			equal = !equal
		}
		data[i] = equal
	}
	return VectorVector[bool]{data: data}
}

func vectorModWise[T any](dst []T, a []T, b []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipNumMod(any(dst).([]int8), any(a).([]int8), any(b).([]int8))
	case []int16:
		zipNumMod(any(dst).([]int16), any(a).([]int16), any(b).([]int16))
	case []int:
		zipNumMod(any(dst).([]int), any(a).([]int), any(b).([]int))
	case []uint8:
		zipNumMod(any(dst).([]uint8), any(a).([]uint8), any(b).([]uint8))
	case []uint16:
		zipNumMod(any(dst).([]uint16), any(a).([]uint16), any(b).([]uint16))

	case []int32:
		zipNumMod(any(dst).([]int32), any(a).([]int32), any(b).([]int32))
	case []int64:
		zipNumMod(any(dst).([]int64), any(a).([]int64), any(b).([]int64))
	case []uint:
		zipNumMod(any(dst).([]uint), any(a).([]uint), any(b).([]uint))
	case []uint32:
		zipNumMod(any(dst).([]uint32), any(a).([]uint32), any(b).([]uint32))
	case []uint64:
		zipNumMod(any(dst).([]uint64), any(a).([]uint64), any(b).([]uint64))
	case []float32:
		ds, fs, bs := any(dst).([]float32), any(a).([]float32), any(b).([]float32)
		for i := range ds {
			r := math.Mod(float64(fs[i]), float64(bs[i]))
			if r != 0 && (r < 0) != (bs[i] < 0) {
				r += float64(bs[i])
			}
			ds[i] = float32(r)
		}
	case []float64:
		ds, fs, bs := any(dst).([]float64), any(a).([]float64), any(b).([]float64)
		for i := range ds {
			r := math.Mod(fs[i], bs[i])
			if r != 0 && (r < 0) != (bs[i] < 0) {
				r += bs[i]
			}
			ds[i] = r
		}
	default:
		panic("integer remainder requires numeric elements")
	}
}

// Maxima and Minima are the lane-wise extrema (`maximus` / `minimus`),
// compared on the widened lanes.
func (a VectorVector[T]) Maxima(b VectorVector[T]) VectorVector[T] {
	return a.pickWise(b, func(l, r any) bool { return laneAsF64Boxed(l) < laneAsF64Boxed(r) })
}

func (a VectorVector[T]) Minima(b VectorVector[T]) VectorVector[T] {
	return a.pickWise(b, func(l, r any) bool { return laneAsF64Boxed(l) > laneAsF64Boxed(r) })
}

func (a VectorVector[T]) pickWise(b VectorVector[T], smaller func(l, r any) bool) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	for i := range data {
		if smaller(a.data[i], b.data[i]) {
			data[i] = b.data[i]
		} else {
			data[i] = a.data[i]
		}
	}
	return VectorVector[T]{data: data}
}

// Negata is the lane-wise negation (`-v`) over the signed and float lane
// kinds; an unsigned lane set has no negation.
func (v VectorVector[T]) Negata() VectorVector[T] {
	data := make([]T, len(v.data))
	vectorNegWise(data, v.data)
	return VectorVector[T]{data: data}
}

func zipNumNeg[T num](dst []T, a []T) {
	for i := range dst {
		dst[i] = -a[i]
	}
}

func vectorNegWise[T any](dst []T, a []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipCheckedNegint8(any(dst).([]int8), any(a).([]int8))
	case []int16:
		zipCheckedNegint16(any(dst).([]int16), any(a).([]int16))
	case []int:
		zipNumNeg(any(dst).([]int), any(a).([]int))
	case []uint8:
		panic("tensor negation requires signed numeric elements")
	case []int32:
		zipCheckedNegint32(any(dst).([]int32), any(a).([]int32))
	case []int64:
		zipNumNeg(any(dst).([]int64), any(a).([]int64))
	case []float32:
		zipNumNeg(any(dst).([]float32), any(a).([]float32))
	case []float64:
		zipNumNeg(any(dst).([]float64), any(a).([]float64))
	default:
		panic("vector negation requires signed numeric lanes")
	}
}

// Longitudo is the lane count, the vector's `longitudo()` method row.
func (v VectorVector[T]) Longitudo() int { return len(v.data) }

// Norm is the Euclidean norm `norm()`; the lanes widen to float64 for the
// square root, whatever their numeric carrier width. The registry spells the
// method identity `norm`, and the Go carrier keeps it.
func (v VectorVector[T]) Norm() float64 {
	var total float64
	for _, lane := range v.data {
		laneF64 := laneAsF64(lane)
		total += laneF64 * laneF64
	}
	return math.Sqrt(total)
}

// laneAsF64 widens one numeric lane value to float64 through the boxed
// switch (the carrier is `[T any]`).
func laneAsF64[T any](lane T) float64 {
	switch value := any(lane).(type) {
	case int:
		return float64(value)
	case int32:
		return float64(value)
	case int64:
		return float64(value)
	case uint:
		return float64(value)
	case uint32:
		return float64(value)
	case uint64:
		return float64(value)
	case float32:
		return float64(value)
	case float64:
		return value
	default:
		panic("vector norm requires numeric lanes")
	}
}

// ReadAt is the bracket read `v[i]`: the lane at a run-time position, trapping
// outside `0 <= i < N` exactly like a `lista` index.
func (v VectorVector[T]) ReadAt(i int) T {
	if i < 0 || i >= len(v.data) {
		panic("vector index trap")
	}
	return v.data[i]
}

// WriteAt is the bracket write `v[i] <- x` on a vector place, with the same
// trap as ReadAt.
func (v *VectorVector[T]) WriteAt(i int, x T) {
	if i < 0 || i >= len(v.data) {
		panic("vector index trap")
	}
	v.data[i] = x
}


// laneFitint8 is the lane store of a i8 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFitint8(v int64) int8 {
	if v < -128 || v > 127 {
		panic(TrapFailWith(ExitConversion, "does not fit in `i8` (collection element)"))
	}
	return int8(v)
}

// laneFituint8 is the lane store of a u8 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFituint8(v int64) uint8 {
	if v < 0 || v > 255 {
		panic(TrapFailWith(ExitConversion, "does not fit in `u8` (collection element)"))
	}
	return uint8(v)
}

// laneFitint16 is the lane store of a i16 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFitint16(v int64) int16 {
	if v < -32768 || v > 32767 {
		panic(TrapFailWith(ExitConversion, "does not fit in `i16` (collection element)"))
	}
	return int16(v)
}

// laneFituint16 is the lane store of a u16 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFituint16(v int64) uint16 {
	if v < 0 || v > 65535 {
		panic(TrapFailWith(ExitConversion, "does not fit in `u16` (collection element)"))
	}
	return uint16(v)
}

// laneFitint32 is the lane store of a i32 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFitint32(v int64) int32 {
	if v < -2147483648 || v > 2147483647 {
		panic(TrapFailWith(ExitConversion, "does not fit in `i32` (collection element)"))
	}
	return int32(v)
}

// laneFituint32 is the lane store of a u32 vector lane: the exact value
// (computed wider, in the ether) must fit the width, or the store fails the
// conversion class with the runner's wording.
func laneFituint32(v uint64) uint32 {
	if v < 0 || v > 4294967295 {
		panic(TrapFailWith(ExitConversion, "does not fit in `u32` (collection element)"))
	}
	return uint32(v)
}

func zipCheckedAddint8(dst []int8, a []int8, b []int8) {
	for i := range dst {
		dst[i] = laneFitint8(int64(a[i]) + int64(b[i]))
	}
}

func zipCheckedSubint8(dst []int8, a []int8, b []int8) {
	for i := range dst {
		dst[i] = laneFitint8(int64(a[i]) - int64(b[i]))
	}
}

func zipCheckedMulint8(dst []int8, a []int8, b []int8) {
	for i := range dst {
		dst[i] = laneFitint8(int64(a[i]) * int64(b[i]))
	}
}

func zipCheckedNegint8(dst []int8, a []int8) {
	for i := range dst {
		dst[i] = laneFitint8(-int64(a[i]))
	}
}


func zipCheckedAdduint8(dst []uint8, a []uint8, b []uint8) {
	for i := range dst {
		dst[i] = laneFituint8(int64(a[i]) + int64(b[i]))
	}
}

func zipCheckedSubuint8(dst []uint8, a []uint8, b []uint8) {
	for i := range dst {
		dst[i] = laneFituint8(int64(a[i]) - int64(b[i]))
	}
}

func zipCheckedMuluint8(dst []uint8, a []uint8, b []uint8) {
	for i := range dst {
		dst[i] = laneFituint8(int64(a[i]) * int64(b[i]))
	}
}

func zipCheckedNeguint8(dst []uint8, a []uint8) {
	for i := range dst {
		dst[i] = laneFituint8(-int64(a[i]))
	}
}


func zipCheckedAddint16(dst []int16, a []int16, b []int16) {
	for i := range dst {
		dst[i] = laneFitint16(int64(a[i]) + int64(b[i]))
	}
}

func zipCheckedSubint16(dst []int16, a []int16, b []int16) {
	for i := range dst {
		dst[i] = laneFitint16(int64(a[i]) - int64(b[i]))
	}
}

func zipCheckedMulint16(dst []int16, a []int16, b []int16) {
	for i := range dst {
		dst[i] = laneFitint16(int64(a[i]) * int64(b[i]))
	}
}

func zipCheckedNegint16(dst []int16, a []int16) {
	for i := range dst {
		dst[i] = laneFitint16(-int64(a[i]))
	}
}


func zipCheckedAdduint16(dst []uint16, a []uint16, b []uint16) {
	for i := range dst {
		dst[i] = laneFituint16(int64(a[i]) + int64(b[i]))
	}
}

func zipCheckedSubuint16(dst []uint16, a []uint16, b []uint16) {
	for i := range dst {
		dst[i] = laneFituint16(int64(a[i]) - int64(b[i]))
	}
}

func zipCheckedMuluint16(dst []uint16, a []uint16, b []uint16) {
	for i := range dst {
		dst[i] = laneFituint16(int64(a[i]) * int64(b[i]))
	}
}

func zipCheckedNeguint16(dst []uint16, a []uint16) {
	for i := range dst {
		dst[i] = laneFituint16(-int64(a[i]))
	}
}


func zipCheckedAddint32(dst []int32, a []int32, b []int32) {
	for i := range dst {
		dst[i] = laneFitint32(int64(a[i]) + int64(b[i]))
	}
}

func zipCheckedSubint32(dst []int32, a []int32, b []int32) {
	for i := range dst {
		dst[i] = laneFitint32(int64(a[i]) - int64(b[i]))
	}
}

func zipCheckedMulint32(dst []int32, a []int32, b []int32) {
	for i := range dst {
		dst[i] = laneFitint32(int64(a[i]) * int64(b[i]))
	}
}

func zipCheckedNegint32(dst []int32, a []int32) {
	for i := range dst {
		dst[i] = laneFitint32(-int64(a[i]))
	}
}


func zipCheckedAdduint32(dst []uint32, a []uint32, b []uint32) {
	for i := range dst {
		dst[i] = laneFituint32(uint64(a[i]) + uint64(b[i]))
	}
}

func zipCheckedSubuint32(dst []uint32, a []uint32, b []uint32) {
	for i := range dst {
		dst[i] = laneFituint32(uint64(a[i]) - uint64(b[i]))
	}
}

func zipCheckedMuluint32(dst []uint32, a []uint32, b []uint32) {
	for i := range dst {
		dst[i] = laneFituint32(uint64(a[i]) * uint64(b[i]))
	}
}

func zipCheckedNeguint32(dst []uint32, a []uint32) {
	for i := range dst {
		dst[i] = laneFituint32(-uint64(a[i]))
	}
}

// numDiv is the float lane quotient: Go's `/` is the Faber float division.
func numDiv[T num](l T, r T) T { return l / r }

// numInt bounds the integer lanes, whose quotient floors: Faber integer
// division is floor division, Go's `/` truncates, so a negative remainder
// corrects toward negative infinity (an unsigned pair never satisfies the
// sign test).
type numInt interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64
}

func numFloorDiv[T numInt](l T, r T) T {
	q := l / r
	if r != 0 && l%r != 0 && (l < 0) != (r < 0) {
		q--
	}
	return q
}

func zipNumFloorDiv[T numInt](dst []T, a []T, b []T) {
	for i := range dst {
		dst[i] = numFloorDiv(a[i], b[i])
	}
}

func zipNumDiv[T num](dst []T, a []T, b []T) {
	for i := range dst {
		dst[i] = numDiv(a[i], b[i])
	}
}

// vectorAddWise fills dst with a+b elementwise. The switch runs once per op,
// in the tensorMean shape, and matches exact slice types, exactly as the old
// per-element switches matched exact element types, so the traps and the
// non-numeric fall-through are unchanged. An empty list returns without
// touching the switch, as the old per-element loops never reached the switch.
func vectorAddWise[T any](dst []T, a []T, b []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipCheckedAddint8(any(dst).([]int8), any(a).([]int8), any(b).([]int8))
	case []int16:
		zipCheckedAddint16(any(dst).([]int16), any(a).([]int16), any(b).([]int16))

case []int:
		zipNumAdd(any(dst).([]int), any(a).([]int), any(b).([]int))
case []uint8:
	zipCheckedAdduint8(any(dst).([]uint8), any(a).([]uint8), any(b).([]uint8))
case []uint16:
	zipCheckedAdduint16(any(dst).([]uint16), any(a).([]uint16), any(b).([]uint16))

	case []int32:
		zipCheckedAddint32(any(dst).([]int32), any(a).([]int32), any(b).([]int32))
	case []int64:
		zipNumAdd(any(dst).([]int64), any(a).([]int64), any(b).([]int64))
	case []uint:
		zipNumAdd(any(dst).([]uint), any(a).([]uint), any(b).([]uint))
	case []uint32:
		zipCheckedAdduint32(any(dst).([]uint32), any(a).([]uint32), any(b).([]uint32))
	case []uint64:
		zipNumAdd(any(dst).([]uint64), any(a).([]uint64), any(b).([]uint64))
	case []float32:
		zipNumAdd(any(dst).([]float32), any(a).([]float32), any(b).([]float32))
	case []float64:
		zipNumAdd(any(dst).([]float64), any(a).([]float64), any(b).([]float64))
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

// vectorSubWise is vectorAddWise around numSub.
func vectorSubWise[T any](dst []T, a []T, b []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipCheckedSubint8(any(dst).([]int8), any(a).([]int8), any(b).([]int8))
	case []int16:
		zipCheckedSubint16(any(dst).([]int16), any(a).([]int16), any(b).([]int16))

case []int:
		zipNumSub(any(dst).([]int), any(a).([]int), any(b).([]int))
case []uint8:
	zipCheckedSubuint8(any(dst).([]uint8), any(a).([]uint8), any(b).([]uint8))
case []uint16:
	zipCheckedSubuint16(any(dst).([]uint16), any(a).([]uint16), any(b).([]uint16))

	case []int32:
		zipCheckedSubint32(any(dst).([]int32), any(a).([]int32), any(b).([]int32))
	case []int64:
		zipNumSub(any(dst).([]int64), any(a).([]int64), any(b).([]int64))
	case []uint:
		zipNumSub(any(dst).([]uint), any(a).([]uint), any(b).([]uint))
	case []uint32:
		zipCheckedSubuint32(any(dst).([]uint32), any(a).([]uint32), any(b).([]uint32))
	case []uint64:
		zipNumSub(any(dst).([]uint64), any(a).([]uint64), any(b).([]uint64))
	case []float32:
		zipNumSub(any(dst).([]float32), any(a).([]float32), any(b).([]float32))
	case []float64:
		zipNumSub(any(dst).([]float64), any(a).([]float64), any(b).([]float64))
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

// vectorMulWise is vectorAddWise around numMul.
func vectorMulWise[T any](dst []T, a []T, b []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipCheckedMulint8(any(dst).([]int8), any(a).([]int8), any(b).([]int8))
	case []int16:
		zipCheckedMulint16(any(dst).([]int16), any(a).([]int16), any(b).([]int16))

case []int:
		zipNumMul(any(dst).([]int), any(a).([]int), any(b).([]int))
case []uint8:
	zipCheckedMuluint8(any(dst).([]uint8), any(a).([]uint8), any(b).([]uint8))
case []uint16:
	zipCheckedMuluint16(any(dst).([]uint16), any(a).([]uint16), any(b).([]uint16))

	case []int32:
		zipCheckedMulint32(any(dst).([]int32), any(a).([]int32), any(b).([]int32))
	case []int64:
		zipNumMul(any(dst).([]int64), any(a).([]int64), any(b).([]int64))
	case []uint:
		zipNumMul(any(dst).([]uint), any(a).([]uint), any(b).([]uint))
	case []uint32:
		zipCheckedMuluint32(any(dst).([]uint32), any(a).([]uint32), any(b).([]uint32))
	case []uint64:
		zipNumMul(any(dst).([]uint64), any(a).([]uint64), any(b).([]uint64))
	case []float32:
		zipNumMul(any(dst).([]float32), any(a).([]float32), any(b).([]float32))
	case []float64:
		zipNumMul(any(dst).([]float64), any(a).([]float64), any(b).([]float64))
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

// vectorDivWise is vectorAddWise around numDiv.
func vectorDivWise[T any](dst []T, a []T, b []T) {
	if len(dst) == 0 {
		return
	}
	switch any(a).(type) {
	case []int8:
		zipNumFloorDiv(any(dst).([]int8), any(a).([]int8), any(b).([]int8))
	case []int16:
		zipNumFloorDiv(any(dst).([]int16), any(a).([]int16), any(b).([]int16))

case []int:
		zipNumFloorDiv(any(dst).([]int), any(a).([]int), any(b).([]int))
case []uint8:
	zipNumFloorDiv(any(dst).([]uint8), any(a).([]uint8), any(b).([]uint8))
case []uint16:
	zipNumFloorDiv(any(dst).([]uint16), any(a).([]uint16), any(b).([]uint16))

	case []int32:
		zipNumFloorDiv(any(dst).([]int32), any(a).([]int32), any(b).([]int32))
	case []int64:
		zipNumFloorDiv(any(dst).([]int64), any(a).([]int64), any(b).([]int64))
	case []uint:
		zipNumFloorDiv(any(dst).([]uint), any(a).([]uint), any(b).([]uint))
	case []uint32:
		zipNumFloorDiv(any(dst).([]uint32), any(a).([]uint32), any(b).([]uint32))
	case []uint64:
		zipNumFloorDiv(any(dst).([]uint64), any(a).([]uint64), any(b).([]uint64))
	case []float32:
		zipNumDiv(any(dst).([]float32), any(a).([]float32), any(b).([]float32))
	case []float64:
		zipNumDiv(any(dst).([]float64), any(a).([]float64), any(b).([]float64))
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

func (a VectorVector[T]) Addita(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	vectorAddWise(data, a.data, b.data)
	return VectorVector[T]{data: data}
}

func (a VectorVector[T]) Subtracta(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	vectorSubWise(data, a.data, b.data)
	return VectorVector[T]{data: data}
}

func (a VectorVector[T]) Multiplicata(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	vectorMulWise(data, a.data, b.data)
	return VectorVector[T]{data: data}
}

func (a VectorVector[T]) Divisa(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != len(b.data) {
		panic("vector elementwise arithmetic requires equal widths")
	}
	data := make([]T, len(a.data))
	vectorDivWise(data, a.data, b.data)
	return VectorVector[T]{data: data}
}

func dotNum[N num](a []N, b []N) N {
	var total N
	for i := range a {
		total = numAdd(total, numMul(a[i], b[i]))
	}
	return total
}

// vectorDotWise folds the dot product left to right on the typed slices,
// switching on the element type once.
func vectorDotWise[T any](a []T, b []T) T {
	switch any(a).(type) {
	case []int:
		return any(dotNum(any(a).([]int), any(b).([]int))).(T)
	case []int32:
		return any(dotNum(any(a).([]int32), any(b).([]int32))).(T)
	case []int64:
		return any(dotNum(any(a).([]int64), any(b).([]int64))).(T)
	case []uint:
		return any(dotNum(any(a).([]uint), any(b).([]uint))).(T)
	case []uint32:
		return any(dotNum(any(a).([]uint32), any(b).([]uint32))).(T)
	case []uint64:
		return any(dotNum(any(a).([]uint64), any(b).([]uint64))).(T)
	case []float32:
		return any(dotNum(any(a).([]float32), any(b).([]float32))).(T)
	case []float64:
		return any(dotNum(any(a).([]float64), any(b).([]float64))).(T)
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

func (a VectorVector[T]) Productum(b VectorVector[T]) T {
	if len(a.data) != len(b.data) {
		panic("vector dot product requires equal widths")
	}
	if len(a.data) == 0 {
		var zero T
		return zero
	}
	return vectorDotWise(a.data, b.data)
}

// vectorCrossWise computes the width-3 cross product on the typed slices, in
// the original component order, switching on the element type once.
func vectorCrossWise[T any](a []T, b []T) VectorVector[T] {
	switch x := any(a).(type) {
	case []int:
		y := any(b).([]int)
		return VectorVector[T]{data: any([]int{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []int32:
		y := any(b).([]int32)
		return VectorVector[T]{data: any([]int32{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []int64:
		y := any(b).([]int64)
		return VectorVector[T]{data: any([]int64{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []uint:
		y := any(b).([]uint)
		return VectorVector[T]{data: any([]uint{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []uint32:
		y := any(b).([]uint32)
		return VectorVector[T]{data: any([]uint32{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []uint64:
		y := any(b).([]uint64)
		return VectorVector[T]{data: any([]uint64{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []float32:
		y := any(b).([]float32)
		return VectorVector[T]{data: any([]float32{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	case []float64:
		y := any(b).([]float64)
		return VectorVector[T]{data: any([]float64{
			numSub(numMul(x[1], y[2]), numMul(x[2], y[1])),
			numSub(numMul(x[2], y[0]), numMul(x[0], y[2])),
			numSub(numMul(x[0], y[1]), numMul(x[1], y[0])),
		}).([]T)}
	default:
		panic("vector arithmetic requires numeric elements")
	}
}

func (a VectorVector[T]) Transversum(b VectorVector[T]) VectorVector[T] {
	if len(a.data) != 3 || len(b.data) != 3 {
		panic("vector cross product requires width 3")
	}
	return vectorCrossWise(a.data, b.data)
}

func (v VectorVector[T]) Swizzle(mask string) VectorVector[T] {
	out := make([]T, len(mask))
	for i, ch := range mask {
		var idx int
		switch ch {
		case 'x':
			idx = 0
		case 'y':
			idx = 1
		case 'z':
			idx = 2
		case 'w':
			idx = 3
		default:
			panic("vector swizzle mask out of range")
		}
		if idx >= len(v.data) {
			panic("vector swizzle mask out of range")
		}
		out[i] = v.data[idx]
	}
	return VectorVector[T]{data: out}
}

// Dot4 multiplies four signed or unsigned byte lanes, accumulating in i32.
func (a VectorVector[T]) Dot4(other any) int32 {
	var rhs []int32
	switch b := other.(type) {
	case VectorVector[int8]:
		for _, v := range b.data {
			rhs = append(rhs, int32(v))
		}
	case VectorVector[uint8]:
		for _, v := range b.data {
			rhs = append(rhs, int32(v))
		}
	default:
		panic("dot4 requires byte vectors")
	}
	if len(a.data) != 4 || len(rhs) != 4 {
		panic("dot4 requires four lanes")
	}
	var result int32
	for i, v := range a.data {
		var lane int32
		switch x := any(v).(type) {
		case int8:
			lane = int32(x)
		case uint8:
			lane = int32(x)
		default:
			panic("dot4 requires byte vectors")
		}
		result += lane * rhs[i]
	}
	return result
}
