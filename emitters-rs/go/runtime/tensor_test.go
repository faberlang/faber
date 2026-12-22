package rt

import (
	"math"
	"reflect"
	"testing"
)

func tensorOf[T any](data []T, shape []int) TensorTensor[T] {
	return TensorTensor[T]{}.Strue(data, shape)
}

// TestTensorConstruction pins Crea / Strue / the shape accessors and the
// copy-on-the-way-in rule.
func TestTensorConstruction(t *testing.T) {
	filled := TensorTensor[int64]{}.Crea(7, []int{2, 3})
	if !reflect.DeepEqual(filled.Planata(), []int64{7, 7, 7, 7, 7, 7}) {
		t.Fatalf("Crea data = %v", filled.Planata())
	}
	if !reflect.DeepEqual(filled.Magnitudines(), []int{2, 3}) || filled.Rank() != 2 || filled.Longitudo() != 6 {
		t.Fatalf("Crea shape = %v rank %d count %d", filled.Magnitudines(), filled.Rank(), filled.Longitudo())
	}
	source := []int64{1, 2, 3, 4}
	built := tensorOf(source, []int{2, 2})
	source[0] = 99
	if built.Planata()[0] != 1 {
		t.Fatalf("Strue aliased the caller slice")
	}
	wantPanic(t, "tensor conversion expected 4 elements, got 3", func() {
		tensorOf([]int64{1, 2, 3}, []int{2, 2})
	})
	wantPanic(t, "tensor shape dimension must be non-negative", func() {
		TensorElementCount([]int{2, -1})
	})
	wantPanic(t, "tensor shape element count overflow", func() {
		TensorElementCount([]int{1 << 62, 1 << 62})
	})
	if TensorElementCount([]int{}) != 1 || TensorElementCount([]int{3, 0}) != 0 {
		t.Fatalf("element counts of the empty and zero shapes are wrong")
	}
}

func TestTensorGatherCopiesRowsAndKeepsEmptyShape(t *testing.T) {
	table := tensorOf([]int{10, 11, 20, 21, 30, 31}, []int{3, 2})
	got := table.Gather(tensorOf([]uint32{2, 0, 2}, []int{3}))
	if !reflect.DeepEqual(got.Planata(), []int{30, 31, 10, 11, 30, 31}) {
		t.Fatalf("Gather data = %v", got.Planata())
	}
	if !reflect.DeepEqual(got.Magnitudines(), []int{3, 2}) {
		t.Fatalf("Gather shape = %v", got.Magnitudines())
	}
	empty := table.Gather(tensorOf([]uint32{}, []int{0}))
	if !reflect.DeepEqual(empty.Magnitudines(), []int{0, 2}) || len(empty.Planata()) != 0 {
		t.Fatalf("empty Gather shape/data = %v / %v", empty.Magnitudines(), empty.Planata())
	}
	wantPanic(t, "tensor gather id 3 is out of range for table rows 3", func() {
		table.Gather(tensorOf([]uint32{3}, []int{1}))
	})
	wantPanic(t, "tensor gather requires a rank-2 table receiver", func() {
		tensorOf([]int{1, 2}, []int{1, 1, 2}).Gather(tensorOf([]uint32{0}, []int{1}))
	})
}

func TestTensorIndexSliceContiguousRangeAliasesSource(t *testing.T) {
	base := tensorOf([]float32{1, 2, 3, 4, 5, 6}, []int{2, 3})
	row := base.IndexSliceNd(
		[]int{0, 0}, []int{1, 3}, []int{1, 1}, []bool{false, true}, []bool{false, false},
	)
	base.Ponde([]int{0, 0}, float32(9))
	if got := row.ReadAt([]int{0}); got != 9 {
		t.Fatalf("contiguous range view read = %v, want updated source value 9", got)
	}
}

func TestTensorIndexSliceNdTrapsWithInvalidIndex(t *testing.T) {
	vec := tensorOf([]float32{1, 2, 3, 4}, []int{4})
	grid := tensorOf([]float32{1, 2, 3, 4, 5, 6, 7, 8}, []int{2, 4})
	wantInvalidIndexTrap := func(name string, f func()) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("%s: did not panic", name)
			}
			trap, ok := r.(FaberTrap)
			if !ok {
				t.Fatalf("%s: panic type = %T (%v), want FaberTrap", name, r, r)
			}
			if trap.Abort || trap.Class != ExitProgramLogic || trap.Text != "tensor get invalid index" {
				t.Fatalf("%s: trap = %+v, want TrapFail(%q)", name, trap, "tensor get invalid index")
			}
		}()
		f()
	}

	// Rank mismatch across slot slices.
	wantInvalidIndexTrap("rank mismatch", func() {
		grid.IndexSliceNd([]int{0}, []int{2}, []int{1}, []bool{true}, []bool{false})
	})
	// Dynamic non-positive step (mirrors stepped-slice-dynamic-step-clif-traps).
	wantInvalidIndexTrap("zero step", func() {
		vec.IndexSliceNd([]int{0}, []int{4}, []int{0}, []bool{true}, []bool{false})
	})
	wantInvalidIndexTrap("negative step", func() {
		vec.IndexSliceNd([]int{0}, []int{4}, []int{-1}, []bool{true}, []bool{false})
	})
	// Inverted range bounds (mirrors stepped-slice-dynamic-inverted-traps).
	wantInvalidIndexTrap("inverted bounds", func() {
		vec.IndexSliceNd([]int{2}, []int{0}, []int{1}, []bool{true}, []bool{false})
	})
	// Out-of-bounds dropped index slot (mirrors stepped-slice-dynamic-index-traps).
	wantInvalidIndexTrap("out-of-bounds dropped index", func() {
		grid.IndexSliceNd([]int{2, 0}, []int{2, 4}, []int{1, 2}, []bool{false, true}, []bool{true, false})
	})
	// Negative start, past-end bound, and inclusive MaxInt overflow.
	wantInvalidIndexTrap("negative start", func() {
		vec.IndexSliceNd([]int{-1}, []int{2}, []int{1}, []bool{true}, []bool{false})
	})
	wantInvalidIndexTrap("past-end bound", func() {
		vec.IndexSliceNd([]int{0}, []int{5}, []int{1}, []bool{true}, []bool{false})
	})
	wantInvalidIndexTrap("inclusive MaxInt", func() {
		vec.IndexSliceNd([]int{0}, []int{math.MaxInt}, []int{1}, []bool{true}, []bool{true})
	})
}

func TestTensorPondeFlatOnRankTwo(t *testing.T) {
	tensor := tensorOf([]int{0, 0, 0, 0}, []int{2, 2})
	tensor.PondeFlat(3, 17)
	if got := tensor.Planata(); !reflect.DeepEqual(got, []int{0, 0, 0, 17}) {
		t.Fatalf("PondeFlat rank-two data = %v", got)
	}
	wantPanic(t, "tensor set invalid index", func() {
		tensor.PondeFlat(4, 9)
	})
}

func TestTensorCopyInto(t *testing.T) {
	dst := tensorOf([]int64{1, 2}, []int{2})
	dst.Impone(tensorOf([]int64{7, 8}, []int{2}))
	if !reflect.DeepEqual(dst.Planata(), []int64{7, 8}) {
		t.Fatalf("Impone data = %v", dst.Planata())
	}
	wantPanic(t, ErrTensorCopyIntoShapeMismatch, func() {
		dst.Impone(tensorOf([]int64{9, 10, 11}, []int{3}))
	})
	if !reflect.DeepEqual(dst.Planata(), []int64{7, 8}) {
		t.Fatalf("failed Impone changed data = %v", dst.Planata())
	}
}

// TestTensorArithmetic pins elementwise arithmetic, matmul and the reductions.
func TestTensorArithmetic(t *testing.T) {
	a := tensorOf([]int64{1, 2, 3, 4}, []int{2, 2})
	b := tensorOf([]int64{5, 6, 7, 8}, []int{2, 2})
	if got := a.Addita(b).Planata(); !reflect.DeepEqual(got, []int64{6, 8, 10, 12}) {
		t.Fatalf("Addita = %v", got)
	}
	if got := b.Subtracta(a).Planata(); !reflect.DeepEqual(got, []int64{4, 4, 4, 4}) {
		t.Fatalf("Subtracta = %v", got)
	}
	if got := a.Multiplicata(b).Planata(); !reflect.DeepEqual(got, []int64{5, 12, 21, 32}) {
		t.Fatalf("Multiplicata = %v", got)
	}
	if got := a.Matmul(b).Planata(); !reflect.DeepEqual(got, []int64{19, 22, 43, 50}) {
		t.Fatalf("Matmul = %v", got)
	}
	if got := a.Summa(); got != 10 {
		t.Fatalf("Summa = %d", got)
	}
	if got := tensorOf([]float64{1, 2, 3, 6}, []int{4}).Media(); got != 3 {
		t.Fatalf("Media = %v", got)
	}
	wantPanic(t, "tensor elementwise arithmetic requires equal shapes", func() {
		a.Addita(tensorOf([]int64{1, 2, 3, 4}, []int{4}))
	})
	wantPanic(t, "tensor matmul requires compatible rank-2 shapes", func() {
		a.Matmul(tensorOf([]int64{1, 2, 3}, []int{3}))
	})
	if got := tensorOf([]float64{}, []int{0}).Media(); got == got {
		t.Fatalf("empty Media = %v, want NaN", got)
	}
	wantPanic(t, "tensor media requires floating-point elements", func() {
		a.Media()
	})
	wantPanic(t, "tensor arithmetic requires numeric elements", func() {
		tensorOf([]string{"a"}, []int{1}).Summa()
	})
}

func TestTensorSoftmaxNormalizesEachLastAxisRow(t *testing.T) {
	input := tensorOf([]float64{1, 2, 3, 0, 5, -1}, []int{2, 3})
	got := input.Softmax()
	want := []float64{
		0.09003057317038046, 0.24472847105479764, 0.6652409557748218,
		0.006676412513376451, 0.9908674725821726, 0.0024561149044509535,
	}
	for i, value := range got.Planata() {
		if math.Abs(value-want[i]) > 1e-15 {
			t.Fatalf("Softmax()[%d] = %.17g, want %.17g", i, value, want[i])
		}
	}
	if !reflect.DeepEqual(got.Magnitudines(), []int{2, 3}) {
		t.Fatalf("Softmax shape = %v", got.Magnitudines())
	}

	f32 := tensorOf([]float32{100, 101}, []int{1, 2}).Softmax().Planata()
	if math.Abs(float64(f32[0]+f32[1])-1) > 1e-7 {
		t.Fatalf("float32 Softmax row sums to %v", f32[0]+f32[1])
	}
	wantPanic(t, "tensor softmax requires non-empty tensor", func() {
		tensorOf([]float64{1}, []int{}).Softmax()
	})
	wantPanic(t, "tensor softmax requires all dimensions to be positive", func() {
		tensorOf([]float64{}, []int{2, 0}).Softmax()
	})
}

func TestTensorSiluKeepsShapeAndFloatingPointOnly(t *testing.T) {
	input := tensorOf([]float64{-1, 0, 1, 2}, []int{2, 2})
	got := input.Silu()
	want := []float64{
		-0.2689414213699951, 0,
		0.7310585786300049, 1.7615941559557649,
	}
	for i, value := range got.Planata() {
		if math.Abs(value-want[i]) > 1e-15 {
			t.Fatalf("Silu()[%d] = %.17g, want %.17g", i, value, want[i])
		}
	}
	if !reflect.DeepEqual(got.Magnitudines(), []int{2, 2}) {
		t.Fatalf("Silu shape = %v", got.Magnitudines())
	}
	if got := input.Planata(); !reflect.DeepEqual(got, []float64{-1, 0, 1, 2}) {
		t.Fatalf("Silu mutated its receiver: %v", got)
	}

	// An f32 element computes in float64 and rounds back once, as the host
	// composition does, so the f32 value is the rounded f64 result.
	f32 := tensorOf([]float32{-1, 0, 1, 2}, []int{4}).Silu().Planata()
	for i, value := range f32 {
		if math.Abs(float64(value)-want[i]) > 1e-7 {
			t.Fatalf("float32 Silu()[%d] = %v, want %.17g", i, value, want[i])
		}
	}

	if got := tensorOf([]float64{}, []int{0}).Silu().Planata(); len(got) != 0 {
		t.Fatalf("empty Silu = %v", got)
	}
	wantPanic(t, "tensor silu requires floating-point elements", func() {
		tensorOf([]int64{1}, []int{1}).Silu()
	})
}

func TestTensorSigmoidMatchesTheLogisticDefinition(t *testing.T) {
	input := tensorOf([]float64{-1, 0, 1, 2}, []int{2, 2})
	got := input.Sigmoid()
	want := []float64{
		0.2689414213699951, 0.5,
		0.7310585786300049, 0.8807970779778823,
	}
	for i, value := range got.Planata() {
		if math.Abs(value-want[i]) > 1e-15 {
			t.Fatalf("Sigmoid()[%d] = %.17g, want %.17g", i, value, want[i])
		}
	}
	if !reflect.DeepEqual(got.Magnitudines(), []int{2, 2}) {
		t.Fatalf("Sigmoid shape = %v", got.Magnitudines())
	}
	if data := input.Planata(); !reflect.DeepEqual(data, []float64{-1, 0, 1, 2}) {
		t.Fatalf("Sigmoid mutated its receiver: %v", data)
	}

	// The tanh form saturates instead of overflowing an exponential.
	saturated := tensorOf([]float64{1000, -1000}, []int{2}).Sigmoid().Planata()
	if saturated[0] != 1 || saturated[1] != 0 {
		t.Fatalf("Sigmoid saturation = %v, want [1 0]", saturated)
	}

	// An f32 element takes the half product and the final product in float32,
	// with the tanh in float64, as the host composition does.
	f32 := tensorOf([]float32{-1, 0, 1, 2}, []int{4}).Sigmoid().Planata()
	for i, value := range f32 {
		if math.Abs(float64(value)-want[i]) > 1e-7 {
			t.Fatalf("float32 Sigmoid()[%d] = %v, want %.17g", i, value, want[i])
		}
	}

	if got := tensorOf([]float64{}, []int{0}).Sigmoid().Planata(); len(got) != 0 {
		t.Fatalf("empty Sigmoid = %v", got)
	}
	wantPanic(t, "tensor sigmoid requires floating-point elements", func() {
		tensorOf([]int64{1}, []int{1}).Sigmoid()
	})
}

func TestTensorHypotAndAtan2LiftTwoEqualShapeTensors(t *testing.T) {
	legs := tensorOf([]float64{3, 4, 5}, []int{3})
	bases := tensorOf([]float64{4, 3, 12}, []int{3})

	spans := legs.Hypot(bases)
	wantSpans := []float64{5, 5, 13}
	for i, value := range spans.Planata() {
		if value != wantSpans[i] {
			t.Fatalf("Hypot()[%d] = %.17g, want %.17g", i, value, wantSpans[i])
		}
	}
	if !reflect.DeepEqual(spans.Magnitudines(), []int{3}) {
		t.Fatalf("Hypot shape = %v", spans.Magnitudines())
	}

	angles := legs.Atan2(bases)
	wantAngles := []float64{0.6435011087932844, 0.9272952180016122, 0.3947911196997615}
	for i, value := range angles.Planata() {
		if math.Abs(value-wantAngles[i]) > 1e-15 {
			t.Fatalf("Atan2()[%d] = %.17g, want %.17g", i, value, wantAngles[i])
		}
	}
	if !reflect.DeepEqual(angles.Magnitudines(), []int{3}) {
		t.Fatalf("Atan2 shape = %v", angles.Magnitudines())
	}
	if data := legs.Planata(); !reflect.DeepEqual(data, []float64{3, 4, 5}) {
		t.Fatalf("the lifts mutated their receiver: %v", data)
	}

	// Neither lift squares its operands, so two huge finite legs keep a finite
	// hypotenuse and an infinity keeps its exact IEEE angle.
	vast := tensorOf([]float64{1.0e200, 9.0e-200}, []int{2})
	wide := vast.Hypot(vast).Planata()
	wantWide := []float64{1.4142135623730951e200, 1.2727922061357859e-199}
	for i, value := range wide {
		if math.Abs(value-wantWide[i])/wantWide[i] > 1e-12 {
			t.Fatalf("vast Hypot[%d] = %.17g, want %.17g", i, value, wantWide[i])
		}
	}
	edges := tensorOf([]float64{math.Inf(1), math.NaN()}, []int{2})
	unit := tensorOf([]float64{1, 3}, []int{2})
	edgeSpans := edges.Hypot(unit).Planata()
	if !math.IsInf(edgeSpans[0], 1) || !math.IsNaN(edgeSpans[1]) {
		t.Fatalf("edge Hypot = %v", edgeSpans)
	}
	edgeAngles := edges.Atan2(unit).Planata()
	if edgeAngles[0] != math.Pi/2 || !math.IsNaN(edgeAngles[1]) {
		t.Fatalf("edge Atan2 = %v", edgeAngles)
	}

	// A float32 pair computes in float64 and rounds back once, so hypot(3, 4)
	// is exactly 5 at single precision too.
	f32 := tensorOf([]float32{3, 4}, []int{2}).Hypot(tensorOf([]float32{4, 3}, []int{2})).Planata()
	if f32[0] != 5 || f32[1] != 5 {
		t.Fatalf("float32 Hypot = %v", f32)
	}

	if got := tensorOf([]float64{}, []int{0}).Hypot(tensorOf([]float64{}, []int{0})).Planata(); len(got) != 0 {
		t.Fatalf("empty Hypot = %v", got)
	}
	wantPanic(t, "tensor hypot requires equal shapes", func() {
		legs.Hypot(tensorOf([]float64{1}, []int{1}))
	})
	wantPanic(t, "tensor atan2 requires floating-point elements", func() {
		ints := tensorOf([]int64{1}, []int{1})
		ints.Atan2(ints)
	})
}

func TestTensorSumF32AccumulatesWideAtLargeExtent(t *testing.T) {
	// A sequential float32 fold of ones stalls at 2^24. At this extent the
	// exactly-rounded result is 2^25, not the naive fold's 2^24.
	const n = (1 << 25) + 1
	data := make([]float32, n)
	for i := range data {
		data[i] = 1
	}
	tensor := TensorTensor[float32]{data: data, shape: []int{n}}
	got := tensor.Summa()
	want := float32(float64(n))
	if got != want {
		t.Fatalf("Summa() = %v, want correctly rounded exact sum %v", got, want)
	}
}

// TestTensorAccess pins Accipe / Ponde / Reple / Sectio / Forma / Materialize
// and every accepted index-list width.
func TestTensorAccess(t *testing.T) {
	m := tensorOf([]int64{1, 2, 3, 4, 5, 6}, []int{3, 2})
	if p := m.Accipe([]int{2, 1}); p == nil || *p != 6 {
		t.Fatalf("Accipe([2 1]) = %v", p)
	}
	for _, indices := range []any{[]uint32{1, 0}, []uint64{1, 0}, []int32{1, 0}, []int64{1, 0}} {
		if p := m.Accipe(indices); p == nil || *p != 3 {
			t.Fatalf("Accipe(%T) = %v", indices, p)
		}
	}
	if m.Accipe([]int{3, 0}) != nil || m.Accipe([]int{0}) != nil {
		t.Fatalf("an out-of-bounds or wrong-rank index must read nil")
	}
	wantPanic(t, "tensor index must be a numeric list", func() { m.Accipe("no") })
	if m.ReadAt([]int{2, 1}) != 6 {
		t.Fatalf("ReadAt([2 1]) must read the element")
	}
	wantPanic(t, "tensor get invalid index", func() { m.ReadAt([]int{3, 0}) })
	m.Ponde([]int{0, 1}, 20)
	if m.Planata()[1] != 20 {
		t.Fatalf("Ponde did not store")
	}
	wantPanic(t, "tensor set invalid index", func() { m.Ponde([]int{9, 9}, 1) })
	m.Reple(1)
	if !reflect.DeepEqual(m.Planata(), []int64{1, 1, 1, 1, 1, 1}) {
		t.Fatalf("Reple = %v", m.Planata())
	}
	grid := tensorOf([]int64{1, 2, 3, 4, 5, 6}, []int{3, 2})
	cut := grid.Sectio(1, 3)
	if !reflect.DeepEqual(cut.Planata(), []int64{3, 4, 5, 6}) || !reflect.DeepEqual(cut.Magnitudines(), []int{2, 2}) {
		t.Fatalf("Sectio = %v %v", cut.Planata(), cut.Magnitudines())
	}
	wantPanic(t, "tensor slice invalid bounds", func() { grid.Sectio(2, 1) })
	if got := grid.Forma([]int{2, 3}).Magnitudines(); !reflect.DeepEqual(got, []int{2, 3}) {
		t.Fatalf("Forma shape = %v", got)
	}
	wantPanic(t, "tensor reshape element count mismatch", func() { grid.Forma([]int{4, 2}) })
	copyOf := grid.Materialize()
	copyOf.Reple(0)
	if grid.Planata()[0] != 1 {
		t.Fatalf("Materialize aliased the source")
	}
}

// TestTensorCheckedMethodForms pins the failable method forms: the element or
// the runner's text error; a store that fails leaves the tensor unchanged.
func TestTensorCheckedMethodForms(t *testing.T) {
	grid := tensorOf([]float32{1, 2, 3, 4}, []int{2, 2})
	if v, err := grid.AccipeChecked([]int{1, 0}); err != nil || v != 3 {
		t.Fatalf("AccipeChecked in range = %v, %v", v, err)
	}
	if _, err := grid.AccipeChecked([]int{2, 0}); err == nil || err.Error() != "tensor get invalid index" {
		t.Fatalf("AccipeChecked out of range error = %v", err)
	}
	if err := grid.PondeChecked([]int{0, 1}, 9); err != nil {
		t.Fatalf("PondeChecked in range = %v", err)
	}
	if v, _ := grid.AccipeChecked([]int{0, 1}); v != 9 {
		t.Fatalf("PondeChecked did not store: %v", v)
	}
	if err := grid.PondeChecked([]int{0, 5}, 1); err == nil || err.Error() != "tensor set invalid index" {
		t.Fatalf("PondeChecked out of range error = %v", err)
	}
}

// TestTensorExpande pins Expande against the Rust `expanded_view_layout`
// mapping: exact extent first, a source extent of 1 may stretch, unmatched
// target axes are inserted, the rightmost mapping wins; and the three error
// texts.
func TestTensorExpande(t *testing.T) {
	row := tensorOf([]int64{1, 2, 3}, []int{3})
	got := row.Expande([]int{2, 3})
	if !reflect.DeepEqual(got.Magnitudines(), []int{2, 3}) ||
		!reflect.DeepEqual(got.Planata(), []int64{1, 2, 3, 1, 2, 3}) {
		t.Fatalf("row Expande [2 3] = %v %v", got.Magnitudines(), got.Planata())
	}
	col := tensorOf([]int64{1, 2}, []int{2, 1})
	got = col.Expande([]int{2, 3})
	if !reflect.DeepEqual(got.Planata(), []int64{1, 1, 1, 2, 2, 2}) {
		t.Fatalf("col Expande [2 3] = %v", got.Planata())
	}
	// A source extent of 1 stretches; unmatched leading target axes are inserted.
	one := tensorOf([]int64{7}, []int{1})
	got = one.Expande([]int{2, 2})
	if !reflect.DeepEqual(got.Planata(), []int64{7, 7, 7, 7}) {
		t.Fatalf("one Expande [2 2] = %v", got.Planata())
	}
	// Equal extents: the rightmost mapping wins, so [2] maps to the last axis.
	pair := tensorOf([]int64{1, 2}, []int{2})
	got = pair.Expande([]int{2, 2})
	if !reflect.DeepEqual(got.Planata(), []int64{1, 2, 1, 2}) {
		t.Fatalf("pair Expande [2 2] = %v", got.Planata())
	}
	// Identity, and the copy does not alias the receiver.
	same := row.Expande([]int{3})
	if !reflect.DeepEqual(same.Planata(), []int64{1, 2, 3}) {
		t.Fatalf("identity Expande = %v", same.Planata())
	}
	wantPanic(t, "tensor broadcast shape mismatch", func() { row.Expande([]int{2, 4}) })
	wantPanic(t, "tensor shape dimension must be non-negative", func() { row.Expande([]int{-1, 3}) })
	wantPanic(t, "tensor element count overflow", func() { row.Expande([]int{1 << 40, 1 << 40}) })
}

// TestTensorMaterializeCopyIsMutationIndependent pins the copy rule a
// generated `copy` binding relies on (`l_a := l_x.Materialize()`): the
// duplicate owns its data and shape slices, so a write through either side
// never reaches the other. The program shape it proves is
// `let a ← copy x; a[[0]] ← v; print x` printing the original values.
func TestTensorMaterializeCopyIsMutationIndependent(t *testing.T) {
	source := tensorOf([]int64{1, 2, 3, 4}, []int{2, 2})
	copied := source.Materialize()
	if !reflect.DeepEqual(copied.Planata(), []int64{1, 2, 3, 4}) ||
		!reflect.DeepEqual(copied.Magnitudines(), []int{2, 2}) {
		t.Fatalf("Materialize = %v %v", copied.Planata(), copied.Magnitudines())
	}
	// An element write through the copy leaves the source.
	copied.Ponde([]int{0, 0}, 9)
	if !reflect.DeepEqual(source.Planata(), []int64{1, 2, 3, 4}) {
		t.Fatalf("Ponde through the copy reached the source: %v", source.Planata())
	}
	// A write through the source leaves the copy.
	source.Ponde([]int{1, 1}, 8)
	if !reflect.DeepEqual(copied.Planata(), []int64{9, 2, 3, 4}) {
		t.Fatalf("Ponde through the source reached the copy: %v", copied.Planata())
	}
	// A fill through the copy leaves the source.
	copied.Reple(7)
	if !reflect.DeepEqual(source.Planata(), []int64{1, 2, 3, 8}) {
		t.Fatalf("Reple through the copy reached the source: %v", source.Planata())
	}
	// The shape slices are independent: reshaping the copy leaves the
	// source's shape.
	if got := copied.Forma([]int{4}).Magnitudines(); !reflect.DeepEqual(got, []int{4}) {
		t.Fatalf("Forma on the copy shape = %v", got)
	}
	if !reflect.DeepEqual(source.Magnitudines(), []int{2, 2}) {
		t.Fatalf("source shape = %v", source.Magnitudines())
	}
}

func TestTensorBatchedMatmulAndExactInt8(t *testing.T) {
	// Rank-3 [2, 2, 2] * Rank-2 [2, 2] broadcasts RHS across batches.
	left := tensorOf([]float32{1, 2, 3, 4, 5, 6, 7, 8}, []int{2, 2, 2})
	id := tensorOf([]float32{1, 0, 0, 1}, []int{2, 2})
	batched := left.Matmul(id)
	if !reflect.DeepEqual(batched.Magnitudines(), []int{2, 2, 2}) {
		t.Fatalf("batched shape = %v", batched.Magnitudines())
	}
	if !reflect.DeepEqual(batched.Planata(), []float32{1, 2, 3, 4, 5, 6, 7, 8}) {
		t.Fatalf("batched data = %v", batched.Planata())
	}

	// Rank-3 [2, 1, 2] * Rank-3 [2, 2, 1] pairs matching batch slices.
	lhs3 := tensorOf([]int32{1, 2, 3, 4}, []int{2, 1, 2})
	rhs3 := tensorOf([]int32{5, 6, 7, 8}, []int{2, 2, 1})
	prod3 := lhs3.Matmul(rhs3)
	if !reflect.DeepEqual(prod3.Magnitudines(), []int{2, 1, 1}) ||
		!reflect.DeepEqual(prod3.Planata(), []int32{17, 53}) {
		t.Fatalf("rank-3*rank-3 = %v %v", prod3.Magnitudines(), prod3.Planata())
	}

	// Exact i8 intermediates (100 + 100 - 100 + 0 = 100) fit at the store.
	a8 := tensorOf([]int8{100, 100, -100, 0}, []int{1, 4})
	b8 := tensorOf([]int8{1, 1, 1, 1}, []int{4, 1})
	c8 := a8.Matmul(b8)
	if !reflect.DeepEqual(c8.Planata(), []int8{100}) {
		t.Fatalf("exact i8 Matmul = %v", c8.Planata())
	}
	if got := tensorOf([]int8{100, 100, -100}, []int{3}).Summa(); got != 100 {
		t.Fatalf("exact i8 Summa = %d", got)
	}

	// Final i8 cell overflow traps at the store.
	over8 := tensorOf([]int8{100, 100}, []int{1, 2})
	ones8 := tensorOf([]int8{1, 1}, []int{2, 1})
	wantPanic(t, "200 does not fit in `i8` (collection element)", func() {
		over8.Matmul(ones8)
	})

	// f32 matmul accumulates in f64 and rounds once at the store.
	f32a := tensorOf([]float32{16777216, 1, -16777216}, []int{1, 3})
	f32b := tensorOf([]float32{1, 1, 1}, []int{3, 1})
	if got := f32a.Matmul(f32b).Planata(); !reflect.DeepEqual(got, []float32{1}) {
		t.Fatalf("f32 Matmul round-once = %v, want [1]", got)
	}

	// Divisible RHS batch extents: LHS [4, 1, 2] * RHS [2, 2, 1] maps
	// LHS batches (0,1)->RHS 0 and (2,3)->RHS 1.
	divLhs := tensorOf([]int32{1, 2, 3, 4, 5, 6, 7, 8}, []int{4, 1, 2})
	divRhs := tensorOf([]int32{10, 20, 30, 40}, []int{2, 2, 1})
	divOut := divLhs.Matmul(divRhs)
	if !reflect.DeepEqual(divOut.Magnitudines(), []int{4, 1, 1}) ||
		!reflect.DeepEqual(divOut.Planata(), []int32{50, 110, 390, 530}) {
		t.Fatalf("divisible batch Matmul = %v %v", divOut.Magnitudines(), divOut.Planata())
	}

	// Rank-1 RHS contraction: [2, 3] * [3] -> [2].
	gemvMat := tensorOf([]int32{1, 2, 3, 4, 5, 6}, []int{2, 3})
	gemvVec := tensorOf([]int32{10, 20, 30}, []int{3})
	gemvOut := gemvMat.Matmul(gemvVec)
	if !reflect.DeepEqual(gemvOut.Magnitudines(), []int{2}) ||
		!reflect.DeepEqual(gemvOut.Planata(), []int32{140, 320}) {
		t.Fatalf("rank-1 RHS Matmul = %v %v", gemvOut.Magnitudines(), gemvOut.Planata())
	}
}

type testZeroGhostPolicy struct{}

func (self *testZeroGhostPolicy) Remap(coord VectorVector[int]) VectorVector[int] {
	return VectorFromList([]int{0}, 1)
}

func (self *testZeroGhostPolicy) Transform(coord VectorVector[int], value float32) float32 {
	return -value
}

type testRemapOnlyPolicy struct{}

func (self *testRemapOnlyPolicy) Remap(coord VectorVector[int]) VectorVector[int] {
	return VectorFromList([]int{0}, 1)
}

type testCountingPolicy struct {
	remapCalls     int
	transformCalls int
}

func (self *testCountingPolicy) Remap(coord VectorVector[int]) VectorVector[int] {
	self.remapCalls++
	return VectorFromList([]int{0}, 1)
}

func (self *testCountingPolicy) Transform(coord VectorVector[int], value float32) float32 {
	self.transformCalls++
	return -value
}

func TestTensorShiftEdgeAndCoalesce(t *testing.T) {
	base := tensorOf([]float32{1, 2, 3, 4}, []int{4})

	if got := TensorLimes(TensorDisloco(base, []int{-1}), TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []float32{1, 1, 2, 3}) {
		t.Fatalf("clamp shift = %v, want [1 1 2 3]", got)
	}
	if got := TensorLimes(TensorDisloco(base, []int{1}), TensorEdgeReflect{}).Planata(); !reflect.DeepEqual(got, []float32{2, 3, 4, 3}) {
		t.Fatalf("reflect shift = %v, want [2 3 4 3]", got)
	}
	if got := TensorLimes(TensorDisloco(base, []int{5}), TensorEdgeWrap{}).Planata(); !reflect.DeepEqual(got, []float32{2, 3, 4, 1}) {
		t.Fatalf("wrap shift = %v, want [2 3 4 1]", got)
	}
	if got := TensorCoalesceOptional(TensorDisloco(base, []int{-2}), float32(9)).Planata(); !reflect.DeepEqual(got, []float32{9, 9, 1, 2}) {
		t.Fatalf("coalesce shift = %v, want [9 9 1 2]", got)
	}

	// Custom policy via non-nil and nil pointer (generic forwarding *new(P) path).
	small := tensorOf([]float32{1, 2, 3}, []int{3})
	if got := TensorLimes(TensorDisloco(small, []int{1}), &testZeroGhostPolicy{}).Planata(); !reflect.DeepEqual(got, []float32{2, 3, -1}) {
		t.Fatalf("custom policy = %v, want [2 3 -1]", got)
	}
	var nilCustom *testZeroGhostPolicy
	if got := TensorLimes(TensorDisloco(small, []int{1}), nilCustom).Planata(); !reflect.DeepEqual(got, []float32{2, 3, -1}) {
		t.Fatalf("nil custom policy = %v, want [2 3 -1]", got)
	}
	if got := TensorLimes(TensorDisloco(small, []int{1}), &testRemapOnlyPolicy{}).Planata(); !reflect.DeepEqual(got, []float32{2, 3, 1}) {
		t.Fatalf("remap-only policy = %v, want [2 3 1]", got)
	}

	// Rank-2 wrap and coalesce tensor.
	grid := tensorOf([]float32{1, 2, 3, 4}, []int{2, 2})
	if got := TensorLimes(TensorDisloco(grid, []int{1, 0}), TensorEdgeWrap{}).Planata(); !reflect.DeepEqual(got, []float32{3, 4, 1, 2}) {
		t.Fatalf("rank-2 wrap = %v, want [3 4 1 2]", got)
	}
	fallback := tensorOf([]float32{10, 20, 30, 40}, []int{2, 2})
	if got := TensorCoalesceOptionalTensor(TensorDisloco(grid, []int{0, 1}), fallback).Planata(); !reflect.DeepEqual(got, []float32{2, 20, 4, 40}) {
		t.Fatalf("coalesce tensor = %v, want [2 20 4 40]", got)
	}

	// Trap guards and zero-shift vs nonzero-shift unresolved read contract.
	wantPanic(t, "tensor edge operation rank mismatch", func() {
		TensorDisloco(base, []int{1, 2})
	})
	wantPanic(t, "tensor edge resolution requires an unresolved shifted view", func() {
		TensorLimes(tensorOf([]*float32{nil}, []int{1}), TensorEdgeClamp{})
	})

	zeroShift := TensorDisloco(small, []int{0})
	if got := zeroShift.Materialize().Planata(); len(got) != 3 || *got[0] != 1 || *got[2] != 3 {
		t.Fatalf("zero-shift Materialize = %v", got)
	}
	if got := zeroShift.Planata(); len(got) != 3 || *got[1] != 2 {
		t.Fatalf("zero-shift Planata = %v", got)
	}
	if got := zeroShift.ReadAt([]int{0}); got == nil || *got != 1 {
		t.Fatalf("zero-shift ReadAt([0]) = %v, want 1", got)
	}
	if got := TensorLimes(zeroShift, TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []float32{1, 2, 3}) {
		t.Fatalf("zero-shift TensorLimes = %v, want [1 2 3]", got)
	}

	nonzeroShift := TensorDisloco(small, []int{1})
	wantPanic(t, ErrTensorMaterializeUnresolved, func() {
		nonzeroShift.Materialize()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		nonzeroShift.Planata()
	})
	if got := nonzeroShift.ReadAt([]int{0}); got == nil || *got != 2 {
		t.Fatalf("nonzero-shift ReadAt([0]) = %v, want 2", got)
	}
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		nonzeroShift.ReadAt([]int{2})
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		nonzeroShift.Accipe([]int{2})
	})
	if _, err := nonzeroShift.AccipeChecked([]int{2}); err == nil || err.Error() != ErrTensorEdgeUnresolvedRead {
		t.Fatalf("nonzero-shift AccipeChecked([2]) = %v, want %q", err, ErrTensorEdgeUnresolvedRead)
	}

	// Ordinary optional-element tensors (shift == nil, []*T or []*Genus),
	// reassignment to a shifted view, and forwarding through Tensor<Option<T>>.
	v1, v3 := float32(10), float32(30)
	var unified TensorTensor[*float32] = tensorOf([]*float32{&v1, nil, &v3}, []int{3})
	if got := TensorCoalesceOptional(unified, float32(99)).Planata(); !reflect.DeepEqual(got, []float32{10, 99, 30}) {
		t.Fatalf("TensorCoalesceOptional = %v, want [10 99 30]", got)
	}
	optFallback := tensorOf([]float32{100, 200, 300}, []int{3})
	if got := TensorCoalesceOptionalTensor(unified, optFallback).Planata(); !reflect.DeepEqual(got, []float32{10, 200, 30}) {
		t.Fatalf("TensorCoalesceOptionalTensor = %v, want [10 200 30]", got)
	}
	// Reassign the same TensorTensor[*float32] variable to a shifted view.
	unified = TensorDisloco(small, []int{1})
	forwardCoalesce := func(view TensorTensor[*float32]) TensorTensor[float32] {
		return TensorCoalesceOptional(view, float32(-9))
	}
	if got := forwardCoalesce(unified).Planata(); !reflect.DeepEqual(got, []float32{2, 3, -9}) {
		t.Fatalf("forwarded shifted view = %v, want [2 3 -9]", got)
	}

	p1, pDef := &testZeroGhostPolicy{}, &testZeroGhostPolicy{}
	optPtrBase := tensorOf([]*testZeroGhostPolicy{p1, nil}, []int{2})
	if got := TensorCoalesceOptionalPtr(optPtrBase, pDef).Planata(); !reflect.DeepEqual(got, []*testZeroGhostPolicy{p1, pDef}) {
		t.Fatalf("TensorCoalesceOptionalPtr = %v", got)
	}
	optPtrFallback := tensorOf([]*testZeroGhostPolicy{pDef, p1}, []int{2})
	if got := TensorCoalesceOptionalPtrTensor(optPtrBase, optPtrFallback).Planata(); !reflect.DeepEqual(got, []*testZeroGhostPolicy{p1, p1}) {
		t.Fatalf("TensorCoalesceOptionalPtrTensor = %v", got)
	}
	shiftedPtr := TensorDislocoPtr(tensorOf([]*testZeroGhostPolicy{p1, pDef}, []int{2}), []int{1})
	wantPanic(t, ErrTensorMaterializeUnresolved, func() {
		shiftedPtr.Materialize()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		shiftedPtr.Planata()
	})
	if got := shiftedPtr.ReadAt([]int{0}); got != pDef {
		t.Fatalf("shiftedPtr ReadAt([0]) = %v, want %v", got, pDef)
	}
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		shiftedPtr.ReadAt([]int{1})
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		shiftedPtr.Accipe([]int{1})
	})
	if _, err := shiftedPtr.AccipeChecked([]int{1}); err == nil || err.Error() != ErrTensorEdgeUnresolvedRead {
		t.Fatalf("shiftedPtr AccipeChecked([1]) = %v, want %q", err, ErrTensorEdgeUnresolvedRead)
	}
	if got := TensorLimesPtr(shiftedPtr, TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []*testZeroGhostPolicy{pDef, pDef}) {
		t.Fatalf("TensorLimesPtr clamp = %v", got)
	}
	zeroShiftedPtr := TensorDislocoPtr(tensorOf([]*testZeroGhostPolicy{p1, pDef}, []int{2}), []int{0})
	if got := zeroShiftedPtr.Materialize().Planata(); !reflect.DeepEqual(got, []*testZeroGhostPolicy{p1, pDef}) {
		t.Fatalf("zeroShiftedPtr Materialize = %v", got)
	}

	// Shifted Tensor<Option<f32>> (TensorTensor[*float32]) preserves in-bounds nil
	// cells while trapping/resolving out-of-bounds shifted cells.
	f10, f30, f99 := float32(10), float32(30), float32(99)
	optShiftBase := tensorOf([]*float32{&f10, nil, &f30}, []int{3})
	shiftedOpt := TensorDislocoPtr(optShiftBase, []int{1})
	wantPanic(t, ErrTensorMaterializeUnresolved, func() {
		shiftedOpt.Materialize()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		shiftedOpt.Planata()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		shiftedOpt.ReadAt([]int{2})
	})
	if got := shiftedOpt.ReadAt([]int{0}); got != nil {
		t.Fatalf("shiftedOpt ReadAt([0]) (in-bounds nil) = %v, want nil", got)
	}
	if got := shiftedOpt.ReadAt([]int{1}); got == nil || *got != 30 {
		t.Fatalf("shiftedOpt ReadAt([1]) = %v, want 30", got)
	}
	coalescedOpt := TensorCoalesceOptionalPtr(shiftedOpt, &f99).Planata()
	if coalescedOpt[0] != nil || coalescedOpt[1] == nil || *coalescedOpt[1] != 30 || coalescedOpt[2] == nil || *coalescedOpt[2] != 99 {
		t.Fatalf("TensorCoalesceOptionalPtr on shifted Tensor<Option<f32>> = %v, want [nil 30 99]", coalescedOpt)
	}
	clampedOpt := TensorLimesPtr(shiftedOpt, TensorEdgeClamp{}).Planata()
	if clampedOpt[0] != nil || clampedOpt[1] == nil || *clampedOpt[1] != 30 || clampedOpt[2] == nil || *clampedOpt[2] != 30 {
		t.Fatalf("TensorLimesPtr clamp on shifted Tensor<Option<f32>> = %v, want [nil 30 30]", clampedOpt)
	}

	// Chained shifts: base.shift([1]).shift([0]) preserves cell 2's inner unresolved state
	// when coalescing ONLY the outer [0] layer.
	chainBase := tensorOf([]float32{10, 20, 30}, []int{3})
	chain10 := TensorDislocoPtr(TensorDisloco(chainBase, []int{1}), []int{0})
	wantPanic(t, ErrTensorMaterializeUnresolved, func() {
		chain10.Materialize()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		chain10.Planata()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		chain10.ReadAt([]int{2})
	})
	outerCoalesced10 := TensorCoalesceOptionalPtr(chain10, &f99)
	wantPanic(t, ErrTensorMaterializeUnresolved, func() {
		outerCoalesced10.Materialize()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		outerCoalesced10.Planata()
	})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		outerCoalesced10.ReadAt([]int{2})
	})
	if got := outerCoalesced10.ReadAt([]int{0}); got == nil || *got != 20 {
		t.Fatalf("outerCoalesced10 ReadAt([0]) = %v, want 20", got)
	}
	if got := outerCoalesced10.ReadAt([]int{1}); got == nil || *got != 30 {
		t.Fatalf("outerCoalesced10 ReadAt([1]) = %v, want 30", got)
	}
	if got := TensorCoalesceOptional(outerCoalesced10, float32(-1)).Planata(); !reflect.DeepEqual(got, []float32{20, 30, -1}) {
		t.Fatalf("inner coalesce after outer coalesce = %v, want [20 30 -1]", got)
	}
	if got := TensorLimes(outerCoalesced10, TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []float32{20, 30, 30}) {
		t.Fatalf("inner limes after outer coalesce = %v, want [20 30 30]", got)
	}
	// Resolve outer [0] shift with Clamp: cell 2 stays unresolved from inner [1] shift,
	// then second TensorLimes resolves inner [1] against chainBase.
	outerResolved := TensorLimesPtr(chain10, TensorEdgeClamp{})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		outerResolved.ReadAt([]int{2})
	})
	innerResolved := TensorLimes(outerResolved, TensorEdgeClamp{}).Planata()
	if !reflect.DeepEqual(innerResolved, []float32{20, 30, 30}) {
		t.Fatalf("chained two-step Limes = %v, want [20 30 30]", innerResolved)
	}
	// Chained shifts: base.shift([1]).shift([-1]) outer coalesce replaces cell 0 (outer miss)
	// with 99, then inner coalesce yields [99, 20, 30]; two-step clamp yields [20, 20, 30].
	chainNeg := TensorDislocoPtr(TensorDisloco(chainBase, []int{1}), []int{-1})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		chainNeg.ReadAt([]int{0})
	})
	outerCoalescedNeg := TensorCoalesceOptionalPtr(chainNeg, &f99)
	if got := TensorCoalesceOptional(outerCoalescedNeg, float32(-1)).Planata(); !reflect.DeepEqual(got, []float32{99, 20, 30}) {
		t.Fatalf("chained shift([1]).shift([-1]) two-step coalesce = %v, want [99 20 30]", got)
	}
	resolvedNeg := TensorLimes(TensorLimesPtr(chainNeg, TensorEdgeClamp{}), TensorEdgeClamp{}).Planata()
	if !reflect.DeepEqual(resolvedNeg, []float32{20, 20, 30}) {
		t.Fatalf("chained shift([1]).shift([-1]) two-step clamp = %v, want [20 20 30]", resolvedNeg)
	}

	// Chained shifts: base.shift([1]).shift([1]).limes<clamp>().limes<clamp>() == [30, 30, 30].
	chainPos := TensorDislocoPtr(TensorDisloco(chainBase, []int{1}), []int{1})
	resolvedPos := TensorLimes(TensorLimesPtr(chainPos, TensorEdgeClamp{}), TensorEdgeClamp{}).Planata()
	if !reflect.DeepEqual(resolvedPos, []float32{30, 30, 30}) {
		t.Fatalf("chained shift([1]).shift([1]) two-step clamp = %v, want [30 30 30]", resolvedPos)
	}

	// Overflow-safe extreme shifts (MaxInt / MinInt).
	const maxInt = int(^uint(0) >> 1)
	const minInt = -maxInt - 1
	three := tensorOf([]float32{10, 20, 30}, []int{3})
	if got := TensorLimes(TensorDisloco(three, []int{maxInt}), TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []float32{30, 30, 30}) {
		t.Fatalf("MaxInt clamp = %v, want [30 30 30]", got)
	}
	if got := TensorLimes(TensorDisloco(three, []int{minInt}), TensorEdgeClamp{}).Planata(); !reflect.DeepEqual(got, []float32{10, 10, 10}) {
		t.Fatalf("MinInt clamp = %v, want [10 10 10]", got)
	}
	if got := TensorLimes(TensorDisloco(three, []int{maxInt}), TensorEdgeWrap{}).Planata(); !reflect.DeepEqual(got, []float32{20, 30, 10}) {
		t.Fatalf("MaxInt wrap = %v, want [20 30 10]", got)
	}
	if got := TensorLimes(TensorDisloco(three, []int{maxInt}), TensorEdgeReflect{}).Planata(); !reflect.DeepEqual(got, []float32{20, 10, 20}) {
		t.Fatalf("MaxInt reflect = %v, want [20 10 20]", got)
	}
	if got := TensorCoalesceOptional(TensorDisloco(three, []int{maxInt}), float32(-1)).Planata(); !reflect.DeepEqual(got, []float32{-1, -1, -1}) {
		t.Fatalf("MaxInt coalesce = %v, want [-1 -1 -1]", got)
	}
	wantPanic(t, "tensor edge coordinate arithmetic overflow", func() {
		TensorLimes(TensorDisloco(three, []int{maxInt}), &testZeroGhostPolicy{}).Planata()
	})

	// Shifted views are read-only: Ponde, PondeChecked, PondeFlat, Reple, and Impone
	// all reject writes on both nonzero-shift and zero-shift views; Impone also
	// rejects copying from an unresolved shifted source.
	for _, view := range []TensorTensor[*float32]{nonzeroShift, zeroShift} {
		v := view
		wantPanic(t, ErrTensorEdgeReadOnly, func() {
			v.Ponde([]int{0}, &f99)
		})
		if err := v.PondeChecked([]int{0}, &f99); err == nil || err.Error() != ErrTensorEdgeReadOnly {
			t.Fatalf("shifted PondeChecked = %v, want %q", err, ErrTensorEdgeReadOnly)
		}
		wantPanic(t, ErrTensorEdgeReadOnly, func() {
			v.PondeFlat(0, &f99)
		})
		wantPanic(t, ErrTensorEdgeReadOnly, func() {
			v.Reple(&f99)
		})
		wantPanic(t, ErrTensorEdgeReadOnly, func() {
			v.Impone(zeroShift)
		})
	}
	denseOpt := tensorOf([]*float32{&f10, &f99, &f30}, []int{3})
	wantPanic(t, ErrTensorEdgeUnresolvedRead, func() {
		denseOpt.Impone(nonzeroShift)
	})

	// 1. Live shared storage: mutating base after TensorDisloco & TensorLimes is visible
	//    in both views, while Materialize decouples storage and allows writes.
	liveBase := tensorOf([]float32{1, 2, 3}, []int{3})
	liveShifted := TensorDisloco(liveBase, []int{1})
	liveEdge := TensorLimes(liveShifted, TensorEdgeClamp{})
	liveBase.Ponde([]int{1}, float32(99))
	if got := liveShifted.ReadAt([]int{0}); got == nil || *got != 99 {
		t.Fatalf("liveShifted ReadAt([0]) after base mutation = %v, want 99", got)
	}
	if got := liveEdge.Planata(); !reflect.DeepEqual(got, []float32{99, 3, 3}) {
		t.Fatalf("liveEdge Planata after base mutation = %v, want [99 3 3]", got)
	}
	if got := liveEdge.ReadAt([]int{0}); got != 99 {
		t.Fatalf("liveEdge ReadAt([0]) after base mutation = %v, want 99", got)
	}

	// 2. Resolved edge views stay read-only until Materialize(), and reject a second Limes.
	wantPanic(t, ErrTensorEdgeReadOnly, func() {
		liveEdge.Ponde([]int{0}, float32(7))
	})
	if err := liveEdge.PondeChecked([]int{0}, float32(7)); err == nil || err.Error() != ErrTensorEdgeReadOnly {
		t.Fatalf("resolved edge PondeChecked = %v, want %q", err, ErrTensorEdgeReadOnly)
	}
	wantPanic(t, ErrTensorEdgeReadOnly, func() {
		liveEdge.PondeFlat(0, float32(7))
	})
	wantPanic(t, ErrTensorEdgeReadOnly, func() {
		liveEdge.Reple(float32(7))
	})
	wantPanic(t, ErrTensorEdgeReadOnly, func() {
		liveEdge.Impone(liveBase)
	})
	mat := liveEdge.Materialize()
	liveBase.Ponde([]int{1}, float32(555))
	if got := mat.Planata(); !reflect.DeepEqual(got, []float32{99, 3, 3}) {
		t.Fatalf("materialized tensor should be decoupled from base, got %v", got)
	}
	mat.Ponde([]int{0}, float32(7))
	if got := mat.ReadAt([]int{0}); got != 7 {
		t.Fatalf("materialized tensor should allow writes, got %v", got)
	}

	// 3. Nested shift + nonuniform tensor coalesce fallback indexes at the inner layer's coord.
	fbTensor := tensorOf([]float32{100, 200, 300}, []int{3})
	innerShifted := TensorDisloco(chainBase, []int{1})
	outerShifted := TensorDislocoPtr(innerShifted, []int{1})
	// Resolve outer [1] with Clamp, then inner [1] with fbTensor:
	// ordinal 1 -> outer [1] maps to coord 2 -> inner [1] misses at coord 2 -> fbTensor[2] = 300!
	outerClamped := TensorLimesPtr(outerShifted, TensorEdgeClamp{})
	nestedCoalesced := TensorCoalesceOptionalTensor(outerClamped, fbTensor).Planata()
	if !reflect.DeepEqual(nestedCoalesced, []float32{30, 300, 300}) {
		t.Fatalf("nested shift + tensor coalesce = %v, want [30 300 300]", nestedCoalesced)
	}

	// 4. Coalescing a resolved Tensor<Option<f32>> edge view does not panic and reflects live mutations.
	ov1, ov2 := float32(10), float32(20)
	optBase := tensorOf([]*float32{&ov1, nil, &ov2}, []int{3})
	optResolved := TensorLimesPtr(TensorDislocoPtr(optBase, []int{1}), TensorEdgeClamp{})
	if got := TensorCoalesceOptional(optResolved, float32(-1)).Planata(); !reflect.DeepEqual(got, []float32{-1, 20, 20}) {
		t.Fatalf("coalesce resolved opt edge view = %v, want [-1 20 20]", got)
	}
	ov3 := float32(77)
	optBase.Ponde([]int{1}, &ov3)
	if got := TensorCoalesceOptional(optResolved, float32(-1)).Planata(); !reflect.DeepEqual(got, []float32{77, 20, 20}) {
		t.Fatalf("coalesce resolved opt edge view after base mutation = %v, want [77 20 20]", got)
	}

	// 5. Elementwise comparisons and arithmetic on a resolved edge view reflect post-Limes base mutations.
	cmpBase := tensorOf([]float32{1, 2, 3}, []int{3})
	cmpEdge := TensorLimes(TensorDisloco(cmpBase, []int{1}), TensorEdgeClamp{})
	cmpTarget := tensorOf([]float32{2, 99, 3}, []int{3})
	cmpBase.Ponde([]int{2}, float32(99))
	// cmpEdge is now [2, 99, 99]
	if got := cmpEdge.FuzzyAequa(cmpTarget).Planata(); !reflect.DeepEqual(got, []bool{true, true, false}) {
		t.Fatalf("cmpEdge.FuzzyAequa after base mutation = %v, want [true true false]", got)
	}
	if got := cmpTarget.Minora(cmpEdge).Planata(); !reflect.DeepEqual(got, []bool{false, false, true}) {
		t.Fatalf("cmpTarget.Minora(cmpEdge) after base mutation = %v, want [false false true]", got)
	}
	if got := cmpEdge.Addita(tensorOf([]float32{1, 1, 1}, []int{3})).Planata(); !reflect.DeepEqual(got, []float32{3, 100, 100}) {
		t.Fatalf("cmpEdge.Addita after base mutation = %v, want [3 100 100]", got)
	}
	// Matmul and TensorToSparsa also read live data from resolved views.
	matEdge := cmpEdge.Forma([]int{1, 3})
	matRhs := tensorOf([]float32{1, 1, 1}, []int{3, 1})
	if got := matEdge.Matmul(matRhs).Planata(); !reflect.DeepEqual(got, []float32{200}) {
		t.Fatalf("matEdge.Matmul after base mutation = %v, want [200]", got)
	}
	if got := TensorToSparsa(cmpEdge).Nonnihil(); got != 3 {
		t.Fatalf("TensorToSparsa(cmpEdge).Nonnihil() = %d, want 3", got)
	}

	// 6. Constructing shifted and edge-resolved views does not evaluate custom Remap/Transform policies eagerly.
	counting := &testCountingPolicy{}
	lazyBase := tensorOf([]float32{10, 20, 30, 40}, []int{4})
	lazyV1 := TensorLimes(TensorDisloco(lazyBase, []int{1}), counting)
	lazyV2 := TensorDisloco(lazyV1, []int{1})
	lazyV3 := TensorLimes(lazyV2, TensorEdgeClamp{})
	if counting.remapCalls != 0 || counting.transformCalls != 0 {
		t.Fatalf("view construction evaluated policy prematurely: remap=%d transform=%d", counting.remapCalls, counting.transformCalls)
	}
	// Reading a single in-bounds cell [0] -> outer [1] -> coord 1 -> inner [1] -> coord 2 (in bounds) => 0 policy calls.
	if got := lazyV3.ReadAt([]int{0}); got != 30 {
		t.Fatalf("lazyV3.ReadAt([0]) = %v, want 30", got)
	}
	if counting.remapCalls != 0 || counting.transformCalls != 0 {
		t.Fatalf("in-bounds ReadAt([0]) should not invoke custom policy: remap=%d transform=%d", counting.remapCalls, counting.transformCalls)
	}
	// Reading cell [2] -> outer [1] -> coord 3 -> inner [1] -> coord 4 (OOB) => 1 Remap + 1 Transform.
	if got := lazyV3.ReadAt([]int{2}); got != -10 {
		t.Fatalf("lazyV3.ReadAt([2]) = %v, want -10", got)
	}
	if counting.remapCalls != 1 || counting.transformCalls != 1 {
		t.Fatalf("single OOB ReadAt([2]) calls = (%d, %d), want (1, 1)", counting.remapCalls, counting.transformCalls)
	}
	// Planata on lazyV1 evaluates all 4 cells (1 OOB cell at index 3).
	if got := lazyV1.Planata(); !reflect.DeepEqual(got, []float32{20, 30, 40, -10}) {
		t.Fatalf("lazyV1.Planata() = %v, want [20 30 40 -10]", got)
	}
	if counting.remapCalls != 2 || counting.transformCalls != 2 {
		t.Fatalf("after lazyV1.Planata() calls = (%d, %d), want (2, 2)", counting.remapCalls, counting.transformCalls)
	}
}
