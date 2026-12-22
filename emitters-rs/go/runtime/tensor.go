package rt

import (
	"errors"
	"math"
	"reflect"
	"strconv"
)

// The Faber `tensor` carrier for generated Go programs (codegen-readability
// T1-G7): a dense row-major n-dimensional array with a runtime shape.
//
// A tensor is a flat data slice plus a shape. The arithmetic kernels are
// generic over the `num` union constraint, so `l + r` compiles monomorphically
// (no interface boxes, no per-element type switch); the `any`-typed entry
// points hoist one type switch per op, in the `tensorMean` shape. Every method
// copies on the way in and out: a tensor value never aliases the slice a
// caller passed or received. The operations are methods carrying the Latin
// names the call sites use (`Crea`, `Addita`, `Matmul`, ...); the exported
// free functions and the carrier type are spelled by the compiler's canonical
// helper table (`rt.TensorTensor`, `rt.TensorElementCount`,
// `rt.TensorToSparsa`).
//
// No operation here is a store: arithmetic computes in the element type, and a
// width limit applies only where a result leaves into a bounded cell.

// ErrTensorCopyIntoShapeMismatch is the copy-into failure text, copied
// byte-for-byte from the runtime contract's ERR_TENSOR_COPY_INTO_SHAPE_MISMATCH.
const ErrTensorCopyIntoShapeMismatch = "tensor copy into shape mismatch"

// ErrTensorEdgeUnresolvedRead and ErrTensorMaterializeUnresolved match the
// runtime contract's unresolved shifted-view fault texts.
const (
	ErrTensorEdgeUnresolvedRead    = "tensor flatten cannot read an unresolved shifted optional element"
	ErrTensorMaterializeUnresolved = "tensor materialize cannot copy unresolved shifted optional elements"
	ErrTensorEdgeReadOnly          = "tensor edge views do not support writes"
)

type tensorShiftLayer struct {
	offsets []int
	policy  any // nil == unresolved Optional; non-nil == TensorEdgeClamp/Reflect/Wrap, tensorEdgeCoalesce, or custom policy
}

type tensorEdgeCoalesce struct {
	fallbackAt func(ordinal int) any
}

type tensorEdgeBase interface {
	evalBoxed(layers []tensorShiftLayer, ordinal int) (any, bool)
	evalUnwrapped(layers []tensorShiftLayer, ordinal int) (any, bool)
}

type tensorEdgeBaseImpl[Base any] struct {
	base    TensorTensor[Base]
	wrapPtr bool // true when created by TensorDisloco (Base -> *Base), false for TensorDislocoPtr (Base -> Base)
}

// TensorTensor is the dense tensor carrier.
type TensorTensor[T any] struct {
	data          []T
	shape         []int
	shiftLayers   []tensorShiftLayer
	edgeBase      tensorEdgeBase
	evalUnwrapped bool
}

// Built-in tensor edge-policy marker types passed to Limes and generic
// edge-policy forwarders.
type (
	TensorEdgeClamp   struct{}
	TensorEdgeReflect struct{}
	TensorEdgeWrap    struct{}
)

// TensorElementCount is the number of elements a shape holds. It traps on a
// negative dimension and on an element count that overflows an int.
func TensorElementCount(shape []int) int {
	const maxInt = int(^uint(0) >> 1)
	total := 1
	for _, dim := range shape {
		if dim < 0 {
			panic("tensor shape dimension must be non-negative")
		}
		if dim > 0 && total > maxInt/dim {
			panic("tensor shape element count overflow")
		}
		total *= dim
	}
	return total
}

// TensorShapeMatchesByteCount reports whether shape holds exactly length whole
// elements of width bytes. A negative or overflowing extent, a misaligned byte
// count, or a different element count is a false: the bytes-to-tensor decode
// reports the same conversion length mismatch for all of them, as the runner
// does.
func TensorShapeMatchesByteCount(shape []int, width, length int) bool {
	if width <= 0 || length%width != 0 {
		return false
	}
	const maxInt = int(^uint(0) >> 1)
	total := 1
	for _, dim := range shape {
		if dim < 0 {
			return false
		}
		if dim > 0 && total > maxInt/dim {
			return false
		}
		total *= dim
	}
	return total == length/width
}

// indexSlice reads a numeric index list of any element width into []int. A
// []int list is borrowed, not copied: callers use the result only within the
// call and never retain or mutate it.
func indexSlice(indices any) []int {
	switch values := indices.(type) {
	case int:
		// A bare flat index: the bulk fill loops address lanes linearly.
		return []int{values}
	case []int:
		return values
	case []uint32:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out
	case []uint64:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out
	case []int32:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out
	case []int64:
		out := make([]int, len(values))
		for i, value := range values {
			out[i] = int(value)
		}
		return out
	default:
		panic("tensor index must be a numeric list")
	}
}

// tensorOffset is the row-major offset of a normalized []int index list, with
// false when the rank differs, an index is out of bounds, or the arithmetic
// overflows. The offset is never negative by construction: it starts at 0 and
// each addend idx*stride has idx >= 0 and stride >= 1 (stride grows only
// through the guarded stride *= dim), and the guard below bounds the running
// sum by maxInt, so callers need no negative re-check.
func tensorOffset(shape []int, indices []int) (int, bool) {
	const maxInt = int(^uint(0) >> 1)
	if len(indices) != len(shape) {
		return 0, false
	}
	offset := 0
	stride := 1
	for axis := len(shape) - 1; axis >= 0; axis-- {
		idx := indices[axis]
		dim := shape[axis]
		if dim < 0 || idx < 0 || idx >= dim {
			return 0, false
		}
		if idx > 0 && stride > (maxInt-offset)/idx {
			return 0, false
		}
		offset += idx * stride
		if dim > 0 && stride > maxInt/dim {
			return 0, false
		}
		stride *= dim
	}
	return offset, true
}

func (t TensorTensor[T]) Crea(fill T, shape []int) TensorTensor[T] {
	data := make([]T, TensorElementCount(shape))
	for i := range data {
		data[i] = fill
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, shape...)}
}

func (t TensorTensor[T]) Strue(data []T, shape []int) TensorTensor[T] {
	if expected := TensorElementCount(shape); expected != len(data) {
		// A failed list-to-tensor conversion is a recoverable conversion
		// failure (exit 65) with the runner's count wording.
		panic(TrapFailWith(ExitConversion, "tensor conversion expected "+
			strconv.Itoa(expected)+" elements, got "+strconv.Itoa(len(data))))
	}
	return TensorTensor[T]{data: append([]T{}, data...), shape: append([]int{}, shape...)}
}

// Divisa is the lane-wise tensor quotient (`÷`): the vector rows' own
// floor-corrected division per element, over the same shape rule.
func (a TensorTensor[T]) Divisa(b TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	tensorDivWise(data, ad, bd)
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

// Negata is the elementwise tensor negation (`-t`) over the signed and
// float element kinds; an unsigned element set has no negation.
func (t TensorTensor[T]) Negata() TensorTensor[T] {
	td := t.liveData()
	data := make([]T, len(td))
	tensorNegWise(data, td)
	return TensorTensor[T]{data: data, shape: append([]int{}, t.shape...)}
}

// Mappa is the elementwise tensor map: `f` is applied to every element and
// the shape is kept. It is the lifted-math carrier behind `radix` and the
// rest of the family.
func (t TensorTensor[T]) Mappa(f func(T) T) TensorTensor[T] {
	return MappaAs(t, f)
}

// MappaAs is the elementwise tensor map whose function may change the element
// carrier (integer `absolutum` returns the unsigned twin its range rule types).
func MappaAs[T any, U any](t TensorTensor[T], f func(T) U) TensorTensor[U] {
	td := t.liveData()
	data := make([]U, len(td))
	for i, v := range td {
		data[i] = f(v)
	}
	return TensorTensor[U]{data: data, shape: append([]int{}, t.shape...)}
}

func tensorNegWise[T any](dst []T, a []T) {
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
		panic("tensor negation requires signed numeric elements")
	}
}

// The lane-wise tensor comparisons (`≺ ≻ ≤ ≥`) and fuzzy tests (`≅ ≇`):
// one bool carrier per element pair. `≅` is the plain `==` of the widened
// lanes, so a NaN lane compares false against itself, exactly the runner's
// lifted fuzzy rows.
func (a TensorTensor[T]) Minora(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) < laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) Maiora(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) > laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) MinoraAequa(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) <= laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) MaioraAequa(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) >= laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) FuzzyAequa(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) == laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) FuzzyNotAequa(b TensorTensor[T]) TensorTensor[bool] {
	return a.compareWise(b, func(l, r any) bool {
		return laneAsF64Boxed(l) != laneAsF64Boxed(r)
	})
}

func (a TensorTensor[T]) compareWise(
	b TensorTensor[T],
	lane func(l any, r any) bool,
) TensorTensor[bool] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]bool, len(ad))
	for i := range data {
		data[i] = lane(ad[i], bd[i])
	}
	return TensorTensor[bool]{data: data, shape: append([]int{}, a.shape...)}
}

// Eq and Neq are the exact per-element equality masks behind `.eq(peer)` and
// `.neq(peer)`. The boxed comparison keeps the unconstrained carrier and never
// rounds an integer lane through float64.
func (a TensorTensor[T]) Eq(b TensorTensor[T]) TensorTensor[bool] {
	return a.equalityWise(b, false)
}

func (a TensorTensor[T]) Neq(b TensorTensor[T]) TensorTensor[bool] {
	return a.equalityWise(b, true)
}

func (a TensorTensor[T]) equalityWise(b TensorTensor[T], negated bool) TensorTensor[bool] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]bool, len(ad))
	for i := range data {
		equal := any(ad[i]) == any(bd[i])
		if negated {
			equal = !equal
		}
		data[i] = equal
	}
	return TensorTensor[bool]{data: data, shape: append([]int{}, a.shape...)}
}

// laneAsF64Boxed widens one numeric element to float64 for a lane test.
func laneAsF64Boxed(lane any) float64 {
	switch value := lane.(type) {
	case int:
		return float64(value)
	case int8:
		return float64(value)
	case int16:
		return float64(value)
	case int32:
		return float64(value)
	case int64:
		return float64(value)
	case uint:
		return float64(value)
	case uint8:
		return float64(value)
	case uint16:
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
		panic("tensor comparison requires numeric elements")
	}
}

// Modula is the elementwise remainder (`%`): the remainder takes the
// divisor's sign, so a mismatched sign adds the divisor back — the same
// correction the scalar rows make.
func (a TensorTensor[T]) Modula(b TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	tensorModWise(data, ad, bd)
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

func tensorModWise[T any](dst []T, a []T, b []T) {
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

func zipNumMod[T numInt](dst []T, a []T, b []T) {
	for i := range dst {
		r := a[i] % b[i]
		if r != 0 && (r < 0) != (b[i] < 0) {
			r += b[i]
		}
		dst[i] = r
	}
}

// Maxima and Minima are the lane-wise extrema (`maximus` / `minimus` over a
// tensor peer), compared on the widened lanes.
func (a TensorTensor[T]) Maxima(b TensorTensor[T]) TensorTensor[T] {
	return a.pickWise(b, func(l, r any) bool { return laneAsF64Boxed(l) < laneAsF64Boxed(r) })
}

func (a TensorTensor[T]) Minima(b TensorTensor[T]) TensorTensor[T] {
	return a.pickWise(b, func(l, r any) bool { return laneAsF64Boxed(l) > laneAsF64Boxed(r) })
}

func (a TensorTensor[T]) pickWise(b TensorTensor[T], smaller func(l, r any) bool) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	for i := range data {
		if smaller(ad[i], bd[i]) {
			data[i] = bd[i]
		} else {
			data[i] = ad[i]
		}
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

// Transpone is the transpose of a rank-2 tensor: rows and columns swap.
func (t TensorTensor[T]) Transpone() TensorTensor[T] {
	td := t.liveData()
	if len(t.shape) != 2 {
		panic("tensor transpose requires a rank-2 shape")
	}
	rows, cols := t.shape[0], t.shape[1]
	data := make([]T, len(td))
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			data[c*rows+r] = td[r*cols+c]
		}
	}
	return TensorTensor[T]{data: data, shape: []int{cols, rows}}
}

// Impone fills the receiver's own storage with the source's elements: the
// copy-into row (`out ⇇ src`). The shapes must agree — the checker pairs
// them — and the receiver's storage identity survives the write, so every
// alias of the carrier reads the new elements.
func (t *TensorTensor[T]) Impone(src TensorTensor[T]) {
	if len(t.shiftLayers) > 0 {
		panic(ErrTensorEdgeReadOnly)
	}
	if !tensorShapeEqual(t.shape, src.shape) {
		panic(TrapFail(ErrTensorCopyIntoShapeMismatch))
	}
	copy(t.data, src.liveData())
}

// Aequa is whole-tensor equality: the shapes and every element pair agree.
// Run-time shape differences are a false verdict, not an error (the runner's
// lifted `≡`).
func (a TensorTensor[T]) Aequa(b TensorTensor[T]) bool {
	if !tensorShapeEqual(a.shape, b.shape) {
		return false
	}
	ad, bd := a.liveData(), b.liveData()
	for i := range ad {
		// The carrier is `[T any]`; a boxed comparison keeps the method on
		// the unconstrained receiver (tensor elements are numerics, always
		// comparable).
		if any(ad[i]) != any(bd[i]) {
			return false
		}
	}
	return true
}

// Longitudo is the element count; the rank is Rank (operator ruling
// 2026-10-15, Q-X1).
func (t TensorTensor[T]) Longitudo() int { return TensorElementCount(t.shape) }

// Rank is the rank: the number of extents.
func (t TensorTensor[T]) Rank() int { return len(t.shape) }

func (t TensorTensor[T]) Magnitudines() []int { return append([]int{}, t.shape...) }

func (t TensorTensor[T]) evalCellAt(ordinal int) (T, bool) {
	var raw any
	var ok bool
	if t.evalUnwrapped {
		raw, ok = t.edgeBase.evalUnwrapped(t.shiftLayers, ordinal)
	} else {
		raw, ok = t.edgeBase.evalBoxed(t.shiftLayers, ordinal)
	}
	if !ok {
		var zero T
		return zero, false
	}
	return raw.(T), true
}

func (t TensorTensor[T]) liveData() []T {
	if t.edgeBase == nil {
		return t.data
	}
	total := TensorElementCount(t.shape)
	out := make([]T, total)
	for ordinal := 0; ordinal < total; ordinal++ {
		val, resolved := t.evalCellAt(ordinal)
		if !resolved {
			panic(ErrTensorEdgeUnresolvedRead)
		}
		out[ordinal] = val
	}
	return out
}

func (t TensorTensor[T]) Planata() []T {
	return append([]T{}, t.liveData()...)
}

func (t TensorTensor[T]) Materialize() TensorTensor[T] {
	if t.edgeBase == nil {
		return TensorTensor[T]{data: append([]T{}, t.data...), shape: append([]int{}, t.shape...)}
	}
	total := TensorElementCount(t.shape)
	out := make([]T, total)
	for ordinal := 0; ordinal < total; ordinal++ {
		val, resolved := t.evalCellAt(ordinal)
		if !resolved {
			panic(ErrTensorMaterializeUnresolved)
		}
		out[ordinal] = val
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

func sharedEdgeBase[T any](t TensorTensor[T], wrapPtr bool) tensorEdgeBase {
	if t.edgeBase != nil {
		return t.edgeBase
	}
	return tensorEdgeBaseImpl[T]{
		base: TensorTensor[T]{
			data:  t.data,
			shape: append([]int{}, t.shape...),
		},
		wrapPtr: wrapPtr,
	}
}

func cloneShiftLayers(layers []tensorShiftLayer) []tensorShiftLayer {
	if len(layers) == 0 {
		return nil
	}
	out := make([]tensorShiftLayer, len(layers))
	for i, layer := range layers {
		out[i] = tensorShiftLayer{
			offsets: append([]int{}, layer.offsets...),
			policy:  layer.policy,
		}
	}
	return out
}

func normalizeEdgePolicy(policy any) any {
	switch policy.(type) {
	case TensorEdgeClamp, TensorEdgeReflect, TensorEdgeWrap, tensorEdgeCoalesce:
		return policy
	default:
		if policy == nil {
			panic("tensor edge policy must not be nil")
		}
		rv := reflect.ValueOf(policy)
		if rv.Kind() == reflect.Ptr && rv.IsNil() {
			policy = reflect.New(rv.Type().Elem()).Interface()
		}
		return policy
	}
}

type pendingEdgeTransform[Base any] struct {
	coord VectorVector[int]
	fn    func(VectorVector[int], Base) Base
}

func evalShiftLayers[Base any](base TensorTensor[Base], layers []tensorShiftLayer, ordinal int) (any, bool, bool) {
	coord := unravelTensorIndex(ordinal, base.shape)
	var transforms []pendingEdgeTransform[Base]

	for i := len(layers) - 1; i >= 0; i-- {
		layer := layers[i]
		if layer.policy == nil {
			shifted := make([]int, len(coord))
			for axis := range coord {
				s, ok := checkedAddInt(coord[axis], layer.offsets[axis])
				if !ok || s < 0 || s >= base.shape[axis] {
					return nil, false, false
				}
				shifted[axis] = s
			}
			coord = shifted
			continue
		}

		switch p := layer.policy.(type) {
		case tensorEdgeCoalesce:
			shifted := make([]int, len(coord))
			inBounds := true
			for axis := range coord {
				s, ok := checkedAddInt(coord[axis], layer.offsets[axis])
				if !ok || s < 0 || s >= base.shape[axis] {
					inBounds = false
					break
				}
				shifted[axis] = s
			}
			if inBounds {
				coord = shifted
				continue
			}
			layerOrd, ok := tensorOffset(base.shape, coord)
			if !ok {
				panic("tensor edge coalesce produced out-of-bounds coordinate")
			}
			fb := p.fallbackAt(layerOrd)
			if len(transforms) == 0 {
				return fb, true, true
			}
			if val, ok := fb.(Base); ok {
				for j := len(transforms) - 1; j >= 0; j-- {
					val = transforms[j].fn(transforms[j].coord, val)
				}
				return val, true, false
			}
			if ptr, ok := fb.(*Base); ok {
				if ptr == nil {
					return nil, false, false
				}
				val := *ptr
				for j := len(transforms) - 1; j >= 0; j-- {
					val = transforms[j].fn(transforms[j].coord, val)
				}
				return val, true, false
			}
			return fb, true, true
		case TensorEdgeClamp, TensorEdgeReflect, TensorEdgeWrap:
			mapped := make([]int, len(coord))
			for axis := range coord {
				m, ok := mapTensorEdgeAxis(layer.policy, coord[axis], layer.offsets[axis], base.shape[axis])
				if !ok {
					panic("tensor edge resolution failed on empty axis")
				}
				mapped[axis] = m
			}
			coord = mapped
		default:
			policy := normalizeEdgePolicy(layer.policy)
			remapper, ok := policy.(interface {
				Remap(VectorVector[int]) VectorVector[int]
			})
			if !ok {
				panic("tensor edge policy does not implement Remap")
			}
			transformer, hasTransform := policy.(interface {
				Transform(VectorVector[int], Base) Base
			})
			shifted := make([]int, len(coord))
			inBounds := true
			for axis := range coord {
				s, ok := checkedAddInt(coord[axis], layer.offsets[axis])
				if !ok {
					panic("tensor edge coordinate arithmetic overflow")
				}
				shifted[axis] = s
				if s < 0 || s >= base.shape[axis] {
					inBounds = false
				}
			}
			if inBounds {
				coord = shifted
				continue
			}
			policyCoord := VectorFromList(shifted, len(shifted))
			mappedVec := remapper.Remap(policyCoord)
			if _, ok := tensorOffset(base.shape, mappedVec.data); !ok {
				panic("tensor custom edge policy mapped coordinate out of bounds")
			}
			coord = append([]int{}, mappedVec.data...)
			if hasTransform {
				transforms = append(transforms, pendingEdgeTransform[Base]{
					coord: policyCoord,
					fn:    transformer.Transform,
				})
			}
		}
	}

	off, ok := tensorOffset(base.shape, coord)
	if !ok {
		panic("tensor edge resolution produced out-of-bounds index")
	}
	val := base.data[off]
	for i := len(transforms) - 1; i >= 0; i-- {
		val = transforms[i].fn(transforms[i].coord, val)
	}
	return val, true, false
}

func (b tensorEdgeBaseImpl[Base]) evalBoxed(layers []tensorShiftLayer, ordinal int) (any, bool) {
	raw, ok, fromCoalesce := evalShiftLayers(b.base, layers, ordinal)
	if !ok {
		if b.wrapPtr {
			return (*Base)(nil), false
		}
		var zero Base
		return zero, false
	}
	if fromCoalesce {
		if b.wrapPtr {
			if val, isBase := raw.(Base); isBase {
				copyVal := val
				return &copyVal, true
			}
		}
		return raw, true
	}
	val := raw.(Base)
	if b.wrapPtr {
		copyVal := val
		return &copyVal, true
	}
	return val, true
}

func (b tensorEdgeBaseImpl[Base]) evalUnwrapped(layers []tensorShiftLayer, ordinal int) (any, bool) {
	raw, ok, fromCoalesce := evalShiftLayers(b.base, layers, ordinal)
	if !ok {
		var zero Base
		return zero, false
	}
	if fromCoalesce {
		if ptr, isPtr := raw.(*Base); isPtr {
			if ptr == nil {
				var zero Base
				return zero, false
			}
			return *ptr, true
		}
		return raw, true
	}
	return raw.(Base), true
}

func (t TensorTensor[T]) hasPendingShiftLayer() bool {
	if t.edgeBase == nil {
		return false
	}
	for _, layer := range t.shiftLayers {
		if layer.policy == nil {
			return true
		}
	}
	return false
}

func evalShiftedCarrier[T any](base tensorEdgeBase, shape []int, layers []tensorShiftLayer, boxed bool) []T {
	total := TensorElementCount(shape)
	data := make([]T, total)
	for ordinal := 0; ordinal < total; ordinal++ {
		var raw any
		var ok bool
		if boxed {
			raw, ok = base.evalBoxed(layers, ordinal)
		} else {
			raw, ok = base.evalUnwrapped(layers, ordinal)
		}
		if !ok {
			continue
		}
		data[ordinal] = raw.(T)
	}
	return data
}

func resolveTopmostShiftLayer(layers []tensorShiftLayer, policy any) ([]tensorShiftLayer, bool) {
	idx := -1
	for i := len(layers) - 1; i >= 0; i-- {
		if layers[i].policy == nil {
			idx = i
			break
		}
	}
	if idx < 0 {
		panic("tensor edge resolution requires an unresolved shifted view")
	}
	out := cloneShiftLayers(layers)
	out[idx].policy = normalizeEdgePolicy(policy)
	hasRemaining := false
	for _, layer := range out {
		if layer.policy == nil {
			hasRemaining = true
			break
		}
	}
	return out, hasRemaining
}

func TensorDisloco[T any](t TensorTensor[T], offsets []int) TensorTensor[*T] {
	if len(offsets) != len(t.shape) {
		panic("tensor edge operation rank mismatch")
	}
	base := sharedEdgeBase(t, true)
	layers := append(cloneShiftLayers(t.shiftLayers), tensorShiftLayer{
		offsets: append([]int{}, offsets...),
		policy:  nil,
	})
	return TensorTensor[*T]{
		shape:       append([]int{}, t.shape...),
		shiftLayers: layers,
		edgeBase:    base,
	}
}

func TensorDislocoPtr[T comparable](t TensorTensor[T], offsets []int) TensorTensor[T] {
	if len(offsets) != len(t.shape) {
		panic("tensor edge operation rank mismatch")
	}
	base := sharedEdgeBase(t, false)
	layers := append(cloneShiftLayers(t.shiftLayers), tensorShiftLayer{
		offsets: append([]int{}, offsets...),
		policy:  nil,
	})
	return TensorTensor[T]{
		shape:       append([]int{}, t.shape...),
		shiftLayers: layers,
		edgeBase:    base,
	}
}

func unravelTensorIndex(ordinal int, shape []int) []int {
	coord := make([]int, len(shape))
	rem := ordinal
	for axis := len(shape) - 1; axis >= 0; axis-- {
		dim := shape[axis]
		if dim == 0 {
			coord[axis] = 0
		} else {
			coord[axis] = rem % dim
			rem /= dim
		}
	}
	return coord
}

func euclidModInt(a int, b int) int {
	r := a % b
	if r < 0 {
		r += b
	}
	return r
}

func checkedAddInt(a int, b int) (int, bool) {
	const maxInt = int(^uint(0) >> 1)
	const minInt = -maxInt - 1
	if b > 0 && a > maxInt-b {
		return 0, false
	}
	if b < 0 && a < minInt-b {
		return 0, false
	}
	return a + b, true
}

func addModPositive(a int, b int, mod int) int {
	ca := euclidModInt(a, mod)
	cb := euclidModInt(b, mod)
	if ca >= mod-cb {
		return ca - (mod - cb)
	}
	return ca + cb
}

func mapTensorEdgeAxis(policy any, coord int, shift int, extent int) (int, bool) {
	if extent <= 0 {
		return 0, false
	}
	if extent == 1 {
		return 0, true
	}
	switch policy.(type) {
	case TensorEdgeClamp:
		shifted, ok := checkedAddInt(coord, shift)
		if !ok {
			if shift > 0 {
				return extent - 1, true
			}
			return 0, true
		}
		if shifted < 0 {
			return 0, true
		}
		if shifted >= extent {
			return extent - 1, true
		}
		return shifted, true
	case TensorEdgeReflect:
		period := (extent - 1) * 2
		folded := addModPositive(coord, shift, period)
		if folded < extent {
			return folded, true
		}
		return period - folded, true
	case TensorEdgeWrap:
		return addModPositive(coord, shift, extent), true
	default:
		return 0, false
	}
}

func evalShiftedTensor[T any](edgeBase tensorEdgeBase, shape []int, layers []tensorShiftLayer, hasRemaining bool, boxed bool, keepView bool) TensorTensor[T] {
	if hasRemaining || keepView {
		return TensorTensor[T]{
			shape:         append([]int{}, shape...),
			shiftLayers:   layers,
			edgeBase:      edgeBase,
			evalUnwrapped: !boxed,
		}
	}
	data := evalShiftedCarrier[T](edgeBase, shape, layers, boxed)
	return TensorTensor[T]{data: data, shape: append([]int{}, shape...)}
}

func TensorLimes[T any](t TensorTensor[*T], policy any) TensorTensor[T] {
	if t.edgeBase == nil || len(t.shiftLayers) == 0 {
		panic("tensor edge resolution requires an unresolved shifted view")
	}
	layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, policy)
	return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, false, true)
}

func TensorLimesPtr[T comparable](t TensorTensor[T], policy any) TensorTensor[T] {
	if t.edgeBase == nil || len(t.shiftLayers) == 0 {
		panic("tensor edge resolution requires an unresolved shifted view")
	}
	layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, policy)
	return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, true, true)
}

// TensorCoalesceOptional resolves an ordinary or shifted optional-element tensor
// (`Tensor<Option<T>>` carried as `TensorTensor[*T]`) with a scalar fallback.
func TensorCoalesceOptional[T any](t TensorTensor[*T], fallback T) TensorTensor[T] {
	if t.hasPendingShiftLayer() {
		layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, tensorEdgeCoalesce{
			fallbackAt: func(int) any { return fallback },
		})
		return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, false, false)
	}
	td := t.liveData()
	out := make([]T, len(td))
	for i, v := range td {
		if v != nil {
			out[i] = *v
		} else {
			out[i] = fallback
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

// TensorCoalesceOptionalTensor resolves an ordinary or shifted optional-element tensor
// (`Tensor<Option<T>>` carried as `TensorTensor[*T]`) with a tensor fallback.
func TensorCoalesceOptionalTensor[T any](t TensorTensor[*T], fallback TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(t.shape, fallback.shape) {
		panic("tensor coalesce shape mismatch")
	}
	fallbackData := fallback.liveData()
	if t.hasPendingShiftLayer() {
		layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, tensorEdgeCoalesce{
			fallbackAt: func(ordinal int) any { return fallbackData[ordinal] },
		})
		return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, false, false)
	}
	td := t.liveData()
	out := make([]T, len(td))
	for i, v := range td {
		if v != nil {
			out[i] = *v
		} else {
			out[i] = fallbackData[i]
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

// TensorCoalesceOptionalPtr resolves an ordinary or shifted optional-pointer tensor
// (`Tensor<Option<*Genus>>` or `Tensor<Option<Option<T>>>` carried as
// `TensorTensor[*E]`) with a scalar fallback. For shifted views, only the
// outermost unresolved layer is coalesced so inner layers retain their
// unresolved state.
func TensorCoalesceOptionalPtr[T comparable](t TensorTensor[T], fallback T) TensorTensor[T] {
	if t.hasPendingShiftLayer() {
		layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, tensorEdgeCoalesce{
			fallbackAt: func(int) any { return fallback },
		})
		return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, true, false)
	}
	var zero T
	td := t.liveData()
	out := make([]T, len(td))
	for i, v := range td {
		if v != zero {
			out[i] = v
		} else {
			out[i] = fallback
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

// TensorCoalesceOptionalPtrTensor resolves an ordinary or shifted optional-pointer tensor
// (`Tensor<Option<*Genus>>` or `Tensor<Option<Option<T>>>` carried as
// `TensorTensor[*E]`) with a tensor fallback. For shifted views, only the
// outermost unresolved layer is coalesced so inner layers retain their
// unresolved state.
func TensorCoalesceOptionalPtrTensor[T comparable](t TensorTensor[T], fallback TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(t.shape, fallback.shape) {
		panic("tensor coalesce shape mismatch")
	}
	fallbackData := fallback.liveData()
	if t.hasPendingShiftLayer() {
		layers, hasRemaining := resolveTopmostShiftLayer(t.shiftLayers, tensorEdgeCoalesce{
			fallbackAt: func(ordinal int) any { return fallbackData[ordinal] },
		})
		return evalShiftedTensor[T](t.edgeBase, t.shape, layers, hasRemaining, true, false)
	}
	var zero T
	td := t.liveData()
	out := make([]T, len(td))
	for i, v := range td {
		if v != zero {
			out[i] = v
		} else {
			out[i] = fallbackData[i]
		}
	}
	return TensorTensor[T]{data: out, shape: append([]int{}, t.shape...)}
}

// num bounds the numeric element set the arithmetic kernels accept. A union
// constraint lets `l + r` compile monomorphically: no interface boxes and no
// per-element type switch.
type num interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 | ~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~float32 | ~float64
}

func numAdd[T num](l T, r T) T { return l + r }

func numSub[T num](l T, r T) T { return l - r }

func numMul[T num](l T, r T) T { return l * r }

func zipNumAdd[T num](dst []T, a []T, b []T) {
	for i := range dst {
		dst[i] = numAdd(a[i], b[i])
	}
}

func zipNumSub[T num](dst []T, a []T, b []T) {
	for i := range dst {
		dst[i] = numSub(a[i], b[i])
	}
}

func zipNumMul[T num](dst []T, a []T, b []T) {
	for i := range dst {
		dst[i] = numMul(a[i], b[i])
	}
}

// tensorAddWise fills dst with a+b elementwise. The switch runs once per op,
// in the tensorMean shape; it matches exact slice types, exactly as the old
// per-element switches matched exact element types, so the traps and the
// non-numeric fall-through are unchanged. An empty list returns without
// touching the switch, as the old per-element loops never reached the switch.
func tensorAddWise[T any](dst []T, a []T, b []T) {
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
		panic("tensor arithmetic requires numeric elements")
	}
}

// tensorSubWise is tensorAddWise around numSub.
func tensorSubWise[T any](dst []T, a []T, b []T) {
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
		panic("tensor arithmetic requires numeric elements")
	}
}

// tensorMulWise is tensorAddWise around numMul.
// tensorDivWise fills dst with a÷b elementwise (the floor-corrected lane
// quotient), through the same numeric type switch as the other rows.
func tensorDivWise[T any](dst []T, a []T, b []T) {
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
		panic("tensor arithmetic requires numeric elements")
	}
}

func tensorMulWise[T any](dst []T, a []T, b []T) {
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
		panic("tensor arithmetic requires numeric elements")
	}
}

func sumNum[N num](data []N) N {
	var total N
	for _, value := range data {
		total = numAdd(total, value)
	}
	return total
}

func sumFloat32(data []float32) float32 {
	var total float64
	for _, value := range data {
		total += float64(value)
	}
	return float32(total)
}

func sumExact[T ExactInt](data []T, signed bool) T {
	var total ExactX
	for _, value := range data {
		if signed {
			total = ExactAdd(total, ExactI(int64(value)))
		} else {
			total = ExactAdd(total, ExactU(uint64(value)))
		}
	}
	return ExactStore[T](total, "collection element")
}

// tensorSumWise folds a numeric element list, switching on the element type
// once. Float32 sums accumulate in float64 and round once at the result; sized
// integer sums accumulate in ExactX until the element store.
func tensorSumWise[T any](data []T) T {
	switch any(data).(type) {
	case []int8:
		return any(sumExact(any(data).([]int8), true)).(T)
	case []int16:
		return any(sumExact(any(data).([]int16), true)).(T)
	case []int32:
		return any(sumExact(any(data).([]int32), true)).(T)
	case []int64:
		return any(sumExact(any(data).([]int64), true)).(T)
	case []uint8:
		return any(sumExact(any(data).([]uint8), false)).(T)
	case []uint16:
		return any(sumExact(any(data).([]uint16), false)).(T)
	case []uint32:
		return any(sumExact(any(data).([]uint32), false)).(T)
	case []uint64:
		return any(sumExact(any(data).([]uint64), false)).(T)
	case []int:
		return any(sumNum(any(data).([]int))).(T)
	case []uint:
		return any(sumNum(any(data).([]uint))).(T)
	case []float32:
		return any(sumFloat32(any(data).([]float32))).(T)
	case []float64:
		return any(sumNum(any(data).([]float64))).(T)
	default:
		panic("tensor arithmetic requires numeric elements")
	}
}

func matmulNum[N num](a []N, b []N, dst []N, batches int, rows int, inner int, cols int, rhsBatches []int) {
	for batch := 0; batch < batches; batch++ {
		aBase := batch * rows * inner
		bBase := rhsBatches[batch] * inner * cols
		dstBase := batch * rows * cols
		for row := 0; row < rows; row++ {
			for col := 0; col < cols; col++ {
				var sum N
				for k := 0; k < inner; k++ {
					sum = numAdd(sum, numMul(a[aBase+row*inner+k], b[bBase+k*cols+col]))
				}
				dst[dstBase+row*cols+col] = sum
			}
		}
	}
}

func matmulFloat32(a []float32, b []float32, dst []float32, batches int, rows int, inner int, cols int, rhsBatches []int) {
	for batch := 0; batch < batches; batch++ {
		aBase := batch * rows * inner
		bBase := rhsBatches[batch] * inner * cols
		dstBase := batch * rows * cols
		for row := 0; row < rows; row++ {
			for col := 0; col < cols; col++ {
				var sum float64
				for k := 0; k < inner; k++ {
					sum += float64(a[aBase+row*inner+k]) * float64(b[bBase+k*cols+col])
				}
				dst[dstBase+row*cols+col] = float32(sum)
			}
		}
	}
}

func matmulExact[T ExactInt](a []T, b []T, dst []T, batches int, rows int, inner int, cols int, rhsBatches []int, signed bool) {
	for batch := 0; batch < batches; batch++ {
		aBase := batch * rows * inner
		bBase := rhsBatches[batch] * inner * cols
		dstBase := batch * rows * cols
		for row := 0; row < rows; row++ {
			for col := 0; col < cols; col++ {
				var sum ExactX
				for k := 0; k < inner; k++ {
					var av, bv ExactX
					if signed {
						av = ExactI(int64(a[aBase+row*inner+k]))
						bv = ExactI(int64(b[bBase+k*cols+col]))
					} else {
						av = ExactU(uint64(a[aBase+row*inner+k]))
						bv = ExactU(uint64(b[bBase+k*cols+col]))
					}
					sum = ExactAdd(sum, ExactMul(av, bv))
				}
				dst[dstBase+row*cols+col] = ExactStore[T](sum, "collection element")
			}
		}
	}
}

// tensorMatmulWise runs matmulNum / matmulFloat32 / matmulExact on the typed
// slices, in the original row-col-k order so float32 accumulates in float64 and
// sized integer results accumulate in ExactX until the element store.
func tensorMatmulWise[T any](a []T, b []T, dst []T, batches int, rows int, inner int, cols int, rhsBatches []int) {
	switch any(a).(type) {
	case []int8:
		matmulExact(any(a).([]int8), any(b).([]int8), any(dst).([]int8), batches, rows, inner, cols, rhsBatches, true)
	case []int16:
		matmulExact(any(a).([]int16), any(b).([]int16), any(dst).([]int16), batches, rows, inner, cols, rhsBatches, true)
	case []int32:
		matmulExact(any(a).([]int32), any(b).([]int32), any(dst).([]int32), batches, rows, inner, cols, rhsBatches, true)
	case []int64:
		matmulExact(any(a).([]int64), any(b).([]int64), any(dst).([]int64), batches, rows, inner, cols, rhsBatches, true)
	case []uint8:
		matmulExact(any(a).([]uint8), any(b).([]uint8), any(dst).([]uint8), batches, rows, inner, cols, rhsBatches, false)
	case []uint16:
		matmulExact(any(a).([]uint16), any(b).([]uint16), any(dst).([]uint16), batches, rows, inner, cols, rhsBatches, false)
	case []uint32:
		matmulExact(any(a).([]uint32), any(b).([]uint32), any(dst).([]uint32), batches, rows, inner, cols, rhsBatches, false)
	case []uint64:
		matmulExact(any(a).([]uint64), any(b).([]uint64), any(dst).([]uint64), batches, rows, inner, cols, rhsBatches, false)
	case []int:
		matmulNum(any(a).([]int), any(b).([]int), any(dst).([]int), batches, rows, inner, cols, rhsBatches)
	case []uint:
		matmulNum(any(a).([]uint), any(b).([]uint), any(dst).([]uint), batches, rows, inner, cols, rhsBatches)
	case []float32:
		matmulFloat32(any(a).([]float32), any(b).([]float32), any(dst).([]float32), batches, rows, inner, cols, rhsBatches)
	case []float64:
		matmulNum(any(a).([]float64), any(b).([]float64), any(dst).([]float64), batches, rows, inner, cols, rhsBatches)
	default:
		panic("tensor arithmetic requires numeric elements")
	}
}

func tensorShapeEqual(left []int, right []int) bool {
	if len(left) != len(right) {
		return false
	}
	for i, dim := range left {
		if dim != right[i] {
			return false
		}
	}
	return true
}

func tensorMean[T any](data []T) T {
	// The mean is sum / count: an empty source is 0 / 0, which is NaN.
	var zero T
	switch any(zero).(type) {
	case float32:
		var total float32
		for _, value := range data {
			total += any(value).(float32)
		}
		return any(total / float32(len(data))).(T)
	case float64:
		var total float64
		for _, value := range data {
			total += any(value).(float64)
		}
		return any(total / float64(len(data))).(T)
	default:
		panic("tensor media requires floating-point elements")
	}
}

func (t TensorTensor[T]) Summa() T {
	td := t.liveData()
	var total T
	if len(td) == 0 {
		return total
	}
	return tensorSumWise(td)
}

func (t TensorTensor[T]) Media() T {
	return tensorMean(t.liveData())
}

func (a TensorTensor[T]) Addita(b TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	tensorAddWise(data, ad, bd)
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

func (a TensorTensor[T]) Subtracta(b TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	tensorSubWise(data, ad, bd)
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

func (a TensorTensor[T]) Multiplicata(b TensorTensor[T]) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor elementwise arithmetic requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	tensorMulWise(data, ad, bd)
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

// Silu is the fused SiLU activation x / (1 + exp(-x)) over a floating-point
// tensor, keeping the shape. An f32 element computes in float64 and rounds back
// once, matching the host composition the MIR lowering expands.
func (t TensorTensor[T]) Silu() TensorTensor[T] {
	td := t.liveData()
	data := make([]T, len(td))
	var zero T
	switch any(zero).(type) {
	case float32:
		for i, raw := range td {
			value := float64(any(raw).(float32))
			data[i] = any(float32(value / (1 + math.Exp(-value)))).(T)
		}
	case float64:
		for i, raw := range td {
			value := any(raw).(float64)
			data[i] = any(value / (1 + math.Exp(-value))).(T)
		}
	default:
		panic("tensor silu requires floating-point elements")
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, t.shape...)}
}

// Sigmoid is the logistic activation 0.5 * (1 + tanh(x / 2)) over a
// floating-point tensor, keeping the shape. The tanh form saturates instead of
// overflowing. An f32 element takes the half product in float32, the tanh in
// float64, and the final product in float32, matching the host composition the
// Rust emitter and the MIR lowering expand.
func (t TensorTensor[T]) Sigmoid() TensorTensor[T] {
	td := t.liveData()
	data := make([]T, len(td))
	var zero T
	switch any(zero).(type) {
	case float32:
		for i, raw := range td {
			half := any(raw).(float32) * 0.5
			data[i] = any(float32(0.5) * (1 + float32(math.Tanh(float64(half))))).(T)
		}
	case float64:
		for i, raw := range td {
			value := any(raw).(float64)
			data[i] = any(0.5 * (1 + math.Tanh(value*0.5))).(T)
		}
	default:
		panic("tensor sigmoid requires floating-point elements")
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, t.shape...)}
}

// tensorBinaryMath2 lifts one two-operand libm function over two equal-shape
// floating-point tensors, keeping the shape. A float32 pair computes in float64
// and rounds back once, as the MIR lowering and the scalar emitter do.
func tensorBinaryMath2[T any](a TensorTensor[T], b TensorTensor[T], name string, apply func(float64, float64) float64) TensorTensor[T] {
	if !tensorShapeEqual(a.shape, b.shape) {
		panic("tensor " + name + " requires equal shapes")
	}
	ad, bd := a.liveData(), b.liveData()
	data := make([]T, len(ad))
	var zero T
	switch any(zero).(type) {
	case float32:
		for i := range ad {
			y := float64(any(ad[i]).(float32))
			x := float64(any(bd[i]).(float32))
			data[i] = any(float32(apply(y, x))).(T)
		}
	case float64:
		for i := range ad {
			data[i] = any(apply(any(ad[i]).(float64), any(bd[i]).(float64))).(T)
		}
	default:
		panic("tensor " + name + " requires floating-point elements")
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, a.shape...)}
}

// Hypot is the Euclidean two-operand lift sqrt(y² + x²) without intermediate
// overflow or underflow, elementwise over two equal-shape floating-point
// tensors.
func (a TensorTensor[T]) Hypot(b TensorTensor[T]) TensorTensor[T] {
	return tensorBinaryMath2(a, b, "hypot", math.Hypot)
}

// Atan2 is the quadrant-aware angle of the point (x, y), elementwise over two
// equal-shape floating-point tensors: the receiver is y and the argument is x,
// as `y.atan2(x)` reads.
func (a TensorTensor[T]) Atan2(b TensorTensor[T]) TensorTensor[T] {
	return tensorBinaryMath2(a, b, "atan2", math.Atan2)
}

func (t TensorTensor[T]) Softmax() TensorTensor[T] {
	td := t.liveData()
	if len(t.shape) == 0 {
		panic("tensor softmax requires non-empty tensor")
	}
	for _, extent := range t.shape {
		if extent <= 0 {
			panic("tensor softmax requires all dimensions to be positive")
		}
	}
	data := make([]T, len(td))
	lastDim := t.shape[len(t.shape)-1]
	batch := len(data) / lastDim
	var zero T
	switch any(zero).(type) {
	case float32:
		for row := 0; row < batch; row++ {
			base := row * lastDim
			maxValue := math.Inf(-1)
			for column := 0; column < lastDim; column++ {
				value := float64(any(td[base+column]).(float32))
				if value > maxValue {
					maxValue = value
				}
			}
			var sum float64
			exps := make([]float64, lastDim)
			for column := 0; column < lastDim; column++ {
				value := float64(any(td[base+column]).(float32))
				exps[column] = math.Exp(value - maxValue)
				sum += exps[column]
			}
			for column := 0; column < lastDim; column++ {
				data[base+column] = any(float32(exps[column] / sum)).(T)
			}
		}
	case float64:
		for row := 0; row < batch; row++ {
			base := row * lastDim
			maxValue := math.Inf(-1)
			for column := 0; column < lastDim; column++ {
				value := any(td[base+column]).(float64)
				if value > maxValue {
					maxValue = value
				}
			}
			var sum float64
			exps := make([]float64, lastDim)
			for column := 0; column < lastDim; column++ {
				value := any(td[base+column]).(float64)
				exps[column] = math.Exp(value - maxValue)
				sum += exps[column]
			}
			for column := 0; column < lastDim; column++ {
				data[base+column] = any(exps[column] / sum).(T)
			}
		}
	default:
		panic("tensor softmax requires floating-point elements")
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, t.shape...)}
}

func (a TensorTensor[T]) Matmul(b TensorTensor[T]) TensorTensor[T] {
	receiverRank := len(a.shape)
	argumentRank := len(b.shape)
	if receiverRank == 2 && argumentRank == 1 {
		rows, inner := a.shape[0], a.shape[1]
		if inner != b.shape[0] {
			panic("tensor matmul requires compatible rank-2 shapes")
		}
		data := make([]T, rows)
		if rows > 0 && inner > 0 {
			ad, bd := a.liveData(), b.liveData()
			tensorMatmulWise(ad, bd, data, 1, rows, inner, 1, []int{0})
		}
		return TensorTensor[T]{data: data, shape: []int{rows}}
	}
	if receiverRank < 2 || receiverRank > 4 || argumentRank < 2 || argumentRank > receiverRank {
		panic("tensor matmul requires compatible rank-2 shapes")
	}
	receiverBatchRank := receiverRank - 2
	argumentBatchRank := argumentRank - 2
	for axis := 0; axis < argumentBatchRank; axis++ {
		lhsDim, rhsDim := a.shape[axis], b.shape[axis]
		if rhsDim == 0 {
			if lhsDim != 0 {
				panic("tensor matmul requires compatible rank-2 shapes")
			}
		} else if lhsDim%rhsDim != 0 {
			panic("tensor matmul requires compatible rank-2 shapes")
		}
	}
	rows, inner := a.shape[receiverRank-2], a.shape[receiverRank-1]
	argumentInner, cols := b.shape[argumentRank-2], b.shape[argumentRank-1]
	if inner != argumentInner {
		panic("tensor matmul requires compatible rank-2 shapes")
	}
	resultShape := append([]int{}, a.shape[:receiverBatchRank]...)
	resultShape = append(resultShape, rows, cols)
	batches := TensorElementCount(a.shape[:receiverBatchRank])
	data := make([]T, batches*rows*cols)
	if batches > 0 && rows > 0 && cols > 0 && inner > 0 {
		rhsBatches := make([]int, batches)
		for batch := 0; batch < batches; batch++ {
			rem := batch
			bBatch := 0
			stride := batches
			for axis := 0; axis < receiverBatchRank; axis++ {
				stride /= a.shape[axis]
				coord := rem / stride
				rem %= stride
				if axis < argumentBatchRank {
					group := a.shape[axis] / b.shape[axis]
					bBatch = bBatch*b.shape[axis] + coord/group
				}
			}
			rhsBatches[batch] = bBatch
		}
		ad, bd := a.liveData(), b.liveData()
		tensorMatmulWise(ad, bd, data, batches, rows, inner, cols, rhsBatches)
	}
	return TensorTensor[T]{data: data, shape: resultShape}
}

func (t TensorTensor[T]) Forma(shape []int) TensorTensor[T] {
	td := t.liveData()
	if TensorElementCount(shape) != len(td) {
		panic("tensor reshape element count mismatch")
	}
	return TensorTensor[T]{data: append([]T{}, td...), shape: append([]int{}, shape...)}
}

// Expande is `t.expanded(shape)`: broadcast the receiver to `shape`, with the
// same axis mapping as the Rust carrier (`Tensor::expanded`). Source axes map
// to target axes in order; an exact extent is preferred, a source extent of 1
// may stretch, and unmatched target axes are inserted. Among equally cheap
// mappings the rightmost one wins. Rust returns a zero-stride view over shared
// storage; this carrier has no strides, so Expande returns a materialized
// COPY with the same logical contents. It panics, as Rust errors, on a
// negative extent, an element count overflow, or no valid axis mapping.
func (t TensorTensor[T]) Expande(shape []int) TensorTensor[T] {
	const maxInt = int(^uint(0) >> 1)
	count := 1
	for _, dim := range shape {
		if dim < 0 {
			panic("tensor shape dimension must be non-negative")
		}
	}
	for _, dim := range shape {
		if dim > 0 && count > maxInt/dim {
			panic("tensor element count overflow")
		}
		count *= dim
	}
	sourceRank := len(t.shape)
	targetRank := len(shape)
	const impossible = int(^uint(0) >> 2)
	stretchCost := func(sourceAxis int, targetAxis int) int {
		if t.shape[sourceAxis] == shape[targetAxis] {
			return 0
		}
		if t.shape[sourceAxis] == 1 {
			return 1
		}
		return impossible
	}
	// costs[s][u]: cheapest mapping of source axes s.. into target axes u..
	costs := make([][]int, sourceRank+1)
	for s := range costs {
		costs[s] = make([]int, targetRank+1)
		if s != sourceRank {
			for u := range costs[s] {
				costs[s][u] = impossible
			}
		}
	}
	for s := sourceRank - 1; s >= 0; s-- {
		for u := targetRank - 1; u >= 0; u-- {
			best := costs[s][u+1]
			if rest := costs[s+1][u+1]; rest < impossible {
				if mapped := stretchCost(s, u) + rest; mapped < best {
					best = mapped
				}
			}
			if best > impossible {
				best = impossible
			}
			costs[s][u] = best
		}
	}
	if costs[0][0] >= impossible {
		panic("tensor broadcast shape mismatch")
	}
	targetToSource := make([]int, targetRank)
	for i := range targetToSource {
		targetToSource[i] = -1
	}
	sourceAxis, targetAxis := 0, 0
	for sourceAxis < sourceRank {
		skipTarget := costs[sourceAxis][targetAxis+1]
		mapTarget := impossible
		if rest := costs[sourceAxis+1][targetAxis+1]; rest < impossible {
			mapTarget = stretchCost(sourceAxis, targetAxis) + rest
		}
		if skipTarget <= mapTarget {
			targetAxis++
		} else {
			targetToSource[targetAxis] = sourceAxis
			sourceAxis++
			targetAxis++
		}
	}
	// Per-target-axis source stride; 0 marks a stretched or inserted axis.
	sourceStrides := make([]int, sourceRank)
	stride := 1
	for axis := sourceRank - 1; axis >= 0; axis-- {
		sourceStrides[axis] = stride
		stride *= t.shape[axis]
	}
	strides := make([]int, targetRank)
	for target, source := range targetToSource {
		if source >= 0 && t.shape[source] == shape[target] {
			strides[target] = sourceStrides[source]
		}
	}
	td := t.liveData()
	data := make([]T, count)
	counters := make([]int, targetRank)
	position := 0
	for i := 0; i < count; i++ {
		data[i] = td[position]
		for axis := targetRank - 1; axis >= 0; axis-- {
			counters[axis]++
			if counters[axis] < shape[axis] {
				position += strides[axis]
				break
			}
			counters[axis] = 0
			position -= strides[axis] * (shape[axis] - 1)
		}
	}
	return TensorTensor[T]{data: data, shape: append([]int{}, shape...)}
}

func (t TensorTensor[T]) Accipe(indices any) *T {
	offset, ok := tensorOffset(t.shape, indexSlice(indices))
	if !ok || offset >= TensorElementCount(t.shape) {
		return nil
	}
	if t.edgeBase != nil {
		val, resolved := t.evalCellAt(offset)
		if !resolved {
			panic(ErrTensorEdgeUnresolvedRead)
		}
		return &val
	}
	return &t.data[offset]
}

// ReadAt is the bracket read: `T` or a trap (like a lista index); `Accipe` stays
// the optional `*T` method form.
func (t TensorTensor[T]) ReadAt(indices any) T {
	offset, ok := tensorOffset(t.shape, indexSlice(indices))
	if !ok || offset >= TensorElementCount(t.shape) {
		panic("tensor get invalid index")
	}
	if t.edgeBase != nil {
		val, resolved := t.evalCellAt(offset)
		if !resolved {
			panic(ErrTensorEdgeUnresolvedRead)
		}
		return val
	}
	return t.data[offset]
}

// AccipeChecked is the failable method form `t.accipe(idx)`: the element, or
// the text error the runner reports (`tensor get invalid index`).
func (t TensorTensor[T]) AccipeChecked(indices any) (T, error) {
	offset, ok := tensorOffset(t.shape, indexSlice(indices))
	if !ok || offset >= TensorElementCount(t.shape) {
		var zero T
		return zero, errors.New("tensor get invalid index")
	}
	if t.edgeBase != nil {
		val, resolved := t.evalCellAt(offset)
		if !resolved {
			var zero T
			return zero, errors.New(ErrTensorEdgeUnresolvedRead)
		}
		return val, nil
	}
	return t.data[offset], nil
}

// PondeChecked is the failable method form `t.ponde(idx, v)`: it stores, or
// returns the text error the runner reports (`tensor set invalid index`).
func (t *TensorTensor[T]) PondeChecked(indices any, value T) error {
	if len(t.shiftLayers) > 0 {
		return errors.New(ErrTensorEdgeReadOnly)
	}
	offset, ok := tensorOffset(t.shape, indexSlice(indices))
	if !ok || offset >= len(t.data) {
		return errors.New("tensor set invalid index")
	}
	t.data[offset] = value
	return nil
}

func (t *TensorTensor[T]) Ponde(indices any, value T) {
	if len(t.shiftLayers) > 0 {
		panic(ErrTensorEdgeReadOnly)
	}
	offset, ok := tensorOffset(t.shape, indexSlice(indices))
	if !ok || offset >= len(t.data) {
		panic("tensor set invalid index")
	}
	t.data[offset] = value
}

// PondeFlat stores one row-major lane. Elementwise conversion loops already
// traverse Planata's flat representation, so routing their ordinal through
// the coordinate-indexed Ponde method would reject every rank above one.
func (t *TensorTensor[T]) PondeFlat(index int, value T) {
	if len(t.shiftLayers) > 0 {
		panic(ErrTensorEdgeReadOnly)
	}
	if index < 0 || index >= len(t.data) {
		panic("tensor set invalid index")
	}
	t.data[index] = value
}

func (t *TensorTensor[T]) Reple(value T) {
	if len(t.shiftLayers) > 0 {
		panic(ErrTensorEdgeReadOnly)
	}
	for i := range t.data {
		t.data[i] = value
	}
}

// Gather copies rows selected by a rank-one u32 ID tensor. The table stays
// rank two and the output's leading extent is the number of IDs, including
// zero for an empty ID tensor.
func (t TensorTensor[T]) Gather(ids TensorTensor[uint32]) TensorTensor[T] {
	td := t.liveData()
	idData := ids.liveData()
	if len(t.shape) != 2 {
		panic("tensor gather requires a rank-2 table receiver")
	}
	if len(ids.shape) != 1 {
		panic("tensor gather ids must be a rank-1 tensor")
	}
	rows, cols := t.shape[0], t.shape[1]
	data := make([]T, TensorElementCount([]int{len(idData), cols}))
	for outRow, id := range idData {
		if uint64(id) >= uint64(rows) {
			panic("tensor gather id " + strconv.FormatUint(uint64(id), 10) +
				" is out of range for table rows " + strconv.Itoa(rows))
		}
		start := int(id) * cols
		copy(data[outRow*cols:(outRow+1)*cols], td[start:start+cols])
	}
	return TensorTensor[T]{data: data, shape: []int{len(idData), cols}}
}

func (t TensorTensor[T]) Sectio(start int, end int) TensorTensor[T] {
	td := t.liveData()
	if len(t.shape) == 0 || start < 0 || end < start || end > t.shape[0] {
		panic("tensor slice invalid bounds")
	}
	inner := TensorElementCount(t.shape[1:])
	shape := append([]int{end - start}, t.shape[1:]...)
	return TensorTensor[T]{data: append([]T{}, td[start*inner:end*inner]...), shape: shape}
}

// IndexSliceNd is the bracket range read `t[a ‥ b, k, …]`: one slot per axis,
// each either a range (kept, with a step and an inclusive end) or a single
// index (the axis drops out). The result aliases the source when its selected
// cells are contiguous, and is fresh otherwise. Invalid bounds trap as usual.
func (t TensorTensor[T]) IndexSliceNd(starts []int, ends []int, steps []int, keeps []bool, inclusives []bool) TensorTensor[T] {
	rank := len(t.shape)
	if len(starts) != rank || len(ends) != rank || len(steps) != rank || len(keeps) != rank || len(inclusives) != rank {
		panic(TrapFail("tensor get invalid index"))
	}
	strides := make([]int, rank)
	stride := 1
	for axis := rank - 1; axis >= 0; axis-- {
		strides[axis] = stride
		stride *= t.shape[axis]
	}
	offset := 0
	var shape, keptStrides []int
	for axis := 0; axis < rank; axis++ {
		if steps[axis] <= 0 {
			panic(TrapFail("tensor get invalid index"))
		}
		end := ends[axis]
		if inclusives[axis] {
			if end == math.MaxInt {
				panic(TrapFail("tensor get invalid index"))
			}
			end++
		}
		start := starts[axis]
		if start < 0 || end < start || end > t.shape[axis] || (!keeps[axis] && start >= t.shape[axis]) {
			panic(TrapFail("tensor get invalid index"))
		}
		offset += start * strides[axis]
		if keeps[axis] {
			length := end - start
			shape = append(shape, (length+steps[axis]-1)/steps[axis])
			keptStrides = append(keptStrides, strides[axis]*steps[axis])
		}
	}
	td := t.liveData()
	count := TensorElementCount(shape)
	if count > 0 {
		contiguous := true
		expectedStride := 1
		for axis := len(shape) - 1; axis >= 0; axis-- {
			if shape[axis] > 1 && keptStrides[axis] != expectedStride {
				contiguous = false
				break
			}
			expectedStride *= shape[axis]
		}
		if contiguous {
			return TensorTensor[T]{data: td[offset : offset+count], shape: shape}
		}
	}
	data := make([]T, 0, count)
	counters := make([]int, len(shape))
	position := offset
	for i := 0; i < count; i++ {
		data = append(data, td[position])
		for axis := len(shape) - 1; axis >= 0; axis-- {
			counters[axis]++
			if counters[axis] < shape[axis] {
				position += keptStrides[axis]
				break
			}
			counters[axis] = 0
			position -= keptStrides[axis] * (shape[axis] - 1)
		}
	}
	return TensorTensor[T]{data: data, shape: shape}
}
