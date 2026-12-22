package rt

import (
	"reflect"
	"testing"
)

// TestIntervallumMembershipAndLength pins the half-open (kind 0) and inclusive
// (kind 1) bounds in both directions.
func TestIntervallumMembershipAndLength(t *testing.T) {
	up := IntervallumValue(0, 10, 0)
	if !up.Continet(0) || !up.Continet(9) || up.Continet(10) || up.Continet(-1) {
		t.Fatalf("half-open ascending membership is wrong")
	}
	if up.Longitudo() != 10 {
		t.Fatalf("half-open length = %d", up.Longitudo())
	}
	incl := IntervallumValue(0, 10, 1)
	if !incl.Continet(10) || incl.Longitudo() != 11 {
		t.Fatalf("inclusive membership or length is wrong")
	}
	down := IntervallumValue(10, 0, 0)
	if !down.Continet(10) || down.Continet(0) || down.Longitudo() != 10 {
		t.Fatalf("half-open descending interval is wrong")
	}
	if !reflect.DeepEqual(IntervallumValue(3, 6, 0).AdLista(), []int{3, 4, 5}) {
		t.Fatalf("AdLista ascending")
	}
	if !reflect.DeepEqual(IntervallumValue(5, 2, 0).AdLista(), []int{5, 4, 3}) {
		t.Fatalf("AdLista descending")
	}
	if len(IntervallumValue(4, 4, 0).AdLista()) != 0 {
		t.Fatalf("empty interval lists nothing")
	}
}

// TestIntervallumCoercere pins clamping into the valid values of each kind.
func TestIntervallumCoercere(t *testing.T) {
	half := IntervallumValue(0, 10, 0)
	if half.Coercere(-5) != 0 || half.Coercere(50) != 9 || half.Coercere(4) != 4 {
		t.Fatalf("half-open coercion is wrong")
	}
	incl := IntervallumValue(0, 10, 1)
	if incl.Coercere(50) != 10 {
		t.Fatalf("inclusive coercion is wrong")
	}
	desc := IntervallumValue(10, 0, 0)
	if desc.Coercere(-5) != 1 || desc.Coercere(50) != 10 {
		t.Fatalf("descending half-open coercion is wrong")
	}
	got := IntervallumValue(-5, 50, 1).CoercereIntervallum(half)
	// Intersecting into half-open [0, 10) preserves all ten points [0, 9] and takes target's kind.
	if !got.Continet(0) || !got.Continet(9) || got.Continet(10) || got.Longitudo() != 10 {
		t.Fatalf("CoercereIntervallum did not intersect into the target bounds")
	}
	emptyMid := IntervallumValue(5, 5, 0)
	if emptyMid.Coercere(3) != 3 || emptyMid.Coercere(8) != 8 {
		t.Fatalf("empty exclusive interval must return source unchanged")
	}
	minInt64 := int64(-1 << 63)
	emptyMin := IntervallumValue(minInt64, minInt64, 0)
	if emptyMin.Coercere(0) != 0 || emptyMin.Coercere(42) != 42 {
		t.Fatalf("empty exclusive interval at int64 min must return source unchanged")
	}
	if IntervallumValue(0, -3, 2).Coercere(5) != 5 || IntervallumValue(0, -3, 3).Coercere(5) != 5 {
		t.Fatalf("empty ascending-only interval must return source unchanged")
	}
}

// TestIntervallumInterAndUnion pins the set operations and the nil result for
// disjoint intervals.
func TestIntervallumInterAndUnion(t *testing.T) {
	a := IntervallumValue(0, 10, 1)
	b := IntervallumValue(5, 15, 1)
	inter := a.Inter(b)
	if inter == nil || !reflect.DeepEqual(inter.AdLista(), []int{5, 6, 7, 8, 9, 10}) {
		t.Fatalf("Inter = %v", inter)
	}
	union := a.Union(b)
	if union == nil || union.Longitudo() != 16 {
		t.Fatalf("Union = %v", union)
	}
	far := IntervallumValue(20, 30, 1)
	if a.Inter(far) != nil || a.Union(far) != nil {
		t.Fatalf("disjoint intervals must have no intersection and no union")
	}
	adjacent := IntervallumValue(11, 20, 1)
	if u := a.Union(adjacent); u == nil || u.Longitudo() != 21 {
		t.Fatalf("adjacent intervals union = %v", u)
	}
}

// TestIntervallumSteppedWalkLengthContains pins that a stored stride governs
// membership, cardinality and materialization for half-open, inclusive and
// descending stepped intervals.
func TestIntervallumSteppedWalkLengthContains(t *testing.T) {
	half := IntervallumValue(0, 10, 0, 2)
	if half.Longitudo() != 5 {
		t.Fatalf("stepped half-open length = %d", half.Longitudo())
	}
	if !reflect.DeepEqual(half.AdLista(), []int{0, 2, 4, 6, 8}) {
		t.Fatalf("stepped half-open AdLista = %v", half.AdLista())
	}
	if !half.Continet(0) || !half.Continet(8) {
		t.Fatalf("stepped half-open members must be contained")
	}
	if half.Continet(9) || half.Continet(3) || half.Continet(10) {
		t.Fatalf("stepped half-open non-members must be excluded")
	}

	incl := IntervallumValue(0, 10, 1, 2)
	if incl.Longitudo() != 6 {
		t.Fatalf("stepped inclusive length = %d", incl.Longitudo())
	}
	if !reflect.DeepEqual(incl.AdLista(), []int{0, 2, 4, 6, 8, 10}) {
		t.Fatalf("stepped inclusive AdLista = %v", incl.AdLista())
	}
	if !incl.Continet(10) || incl.Continet(9) {
		t.Fatalf("stepped inclusive membership is wrong")
	}

	desc := IntervallumValue(10, 0, 0, 2)
	if desc.Longitudo() != 5 {
		t.Fatalf("stepped descending length = %d", desc.Longitudo())
	}
	if !reflect.DeepEqual(desc.AdLista(), []int{10, 8, 6, 4, 2}) {
		t.Fatalf("stepped descending AdLista = %v", desc.AdLista())
	}
	if !desc.Continet(8) || desc.Continet(9) || desc.Continet(0) {
		t.Fatalf("stepped descending membership is wrong")
	}
}

// TestIntervallumSteppedOmitsStrideKeepsStepOne pins that omitting the stride,
// or passing a non-positive one, keeps the step-1 interval.
func TestIntervallumSteppedOmitsStrideKeepsStepOne(t *testing.T) {
	plain := IntervallumValue(0, 10, 0)
	if plain.Longitudo() != 10 {
		t.Fatalf("unstepped length = %d", plain.Longitudo())
	}
	if !reflect.DeepEqual(plain.AdLista(), []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		t.Fatalf("unstepped AdLista = %v", plain.AdLista())
	}
	zero := IntervallumValue(0, 10, 0, 0)
	if zero.Longitudo() != 10 {
		t.Fatalf("zero-stride length = %d", zero.Longitudo())
	}
	if !reflect.DeepEqual(zero.AdLista(), []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}) {
		t.Fatalf("zero-stride AdLista = %v", zero.AdLista())
	}
}

func TestIntervallumImpliedEmptySetOperations(t *testing.T) {
	for _, kind := range []int{2, 3} {
		empty := IntervallumValue(0, -1, kind)
		other := IntervallumValue(3, 0, 1, 2)
		if empty.Longitudo() != 0 || empty.Continet(0) || len(empty.AdLista()) != 0 {
			t.Fatal("negative implied interval is not empty")
		}
		if empty.Inter(other) != nil || other.Inter(empty) != nil {
			t.Fatal("empty intersection")
		}
		if got := empty.Union(other); got == nil || !reflect.DeepEqual(got.AdLista(), other.AdLista()) {
			t.Fatal("left empty union")
		}
		if got := other.Union(empty); got == nil || !reflect.DeepEqual(got.AdLista(), other.AdLista()) {
			t.Fatal("right empty union")
		}
		if got := empty.Union(empty); got == nil || got.Longitudo() != 0 {
			t.Fatal("two empty union")
		}
	}
	if IntervallumValue(0, 0, 2).Longitudo() != 0 || !reflect.DeepEqual(IntervallumValue(0, 0, 3).AdLista(), []int{0}) {
		t.Fatal("zero implied bounds")
	}
	clamped := IntervallumValue(4, 1, 1).CoercereIntervallum(IntervallumValue(0, 5, 3))
	if !reflect.DeepEqual(clamped.AdLista(), []int{4, 3, 2, 1}) {
		t.Fatal("clamping a descending interval must retain its direction")
	}
	up := IntervallumValue(0, 5, 3, 2)
	if !reflect.DeepEqual(up.AdLista(), []int{0, 2, 4}) || !up.Continet(4) || up.Continet(3) {
		t.Fatal("positive implied stepped interval")
	}
	if got := up.Inter(IntervallumValue(2, 4, 1)); got == nil || !got.Continet(2) {
		t.Fatal("nonempty implied intersection")
	}
}

func TestIntervallumCoercereIntervallumIntersectionAndEmptyTrap(t *testing.T) {
	half := IntervallumValue(0, 100, 0).CoercereIntervallum(IntervallumValue(0, 10, 0))
	if half.Longitudo() != 10 || !half.Continet(9) || half.Continet(10) {
		t.Fatalf("expected 0..10 intersection, got %+v", half)
	}
	right := IntervallumValue(0, 10, 1).CoercereIntervallum(IntervallumValue(5, 15, 0))
	if right.Longitudo() != 6 || !right.Continet(5) || !right.Continet(10) || right.Continet(11) {
		t.Fatalf("expected 5..11 intersection, got %+v", right)
	}

	assertTraps := func(name string, fn func()) {
		t.Helper()
		defer func() {
			r := recover()
			if r == nil {
				t.Fatalf("%s: expected empty interval clamp trap", name)
			}
			trap, ok := r.(FaberTrap)
			if !ok {
				t.Fatalf("%s: expected FaberTrap panic, got %T (%v)", name, r, r)
			}
			if got := trap.String(); got != "error: interval clamp produced an empty interval" {
				t.Fatalf("%s: unexpected trap text %q", name, got)
			}
		}()
		fn()
	}

	assertTraps("disjoint", func() {
		_ = IntervallumValue(0, 5, 0).CoercereIntervallum(IntervallumValue(5, 10, 0))
	})
	assertTraps("empty source", func() {
		_ = IntervallumValue(5, 5, 0).CoercereIntervallum(IntervallumValue(0, 10, 1))
	})
}

func TestIntervallumCursorExtremeAndEmpty(t *testing.T) {
	maxInt := int64(^uint64(0) >> 1)
	minInt := -maxInt - 1
	maxUint := ^uint64(0)

	var first int64 = -1
	count := 0
	for c := IntervallumValue(int64(0), maxInt, 1).Itera(); c.Habet(); c.Perge() {
		first = c.Valor()
		count++
		break
	}
	if count != 1 || first != 0 {
		t.Fatalf("0..=MaxInt64 immediate break: count=%d first=%d", count, first)
	}

	var spanVals []int64
	for c := IntervallumValue(minInt, maxInt, 1, maxInt).Itera(); c.Habet(); c.Perge() {
		spanVals = append(spanVals, c.Valor())
	}
	if !reflect.DeepEqual(spanVals, []int64{minInt, -1, maxInt - 1}) {
		t.Fatalf("MinInt64..=MaxInt64 step MaxInt64 = %v", spanVals)
	}

	var uFirst uint64
	uCount := 0
	for c := IntervallumValue(uint64(0), maxUint, 1).Itera(); c.Habet(); c.Perge() {
		uFirst = c.Valor()
		uCount++
		break
	}
	if uCount != 1 || uFirst != 0 {
		t.Fatalf("0..=MaxUint64 immediate break: count=%d first=%d", uCount, uFirst)
	}

	var uDesc []uint64
	for c := IntervallumValue(uint64(5), uint64(0), 0).Itera(); c.Habet(); c.Perge() {
		uDesc = append(uDesc, c.Valor())
	}
	if !reflect.DeepEqual(uDesc, []uint64{5, 4, 3, 2, 1}) {
		t.Fatalf("uint64(5)..0 = %v", uDesc)
	}

	var stepped []int
	for c := IntervallumValue(0, 10, 1, 2).Itera(); c.Habet(); c.Perge() {
		stepped = append(stepped, c.Valor())
	}
	if !reflect.DeepEqual(stepped, []int{0, 2, 4, 6, 8, 10}) {
		t.Fatalf("0..=10 step 2 = %v", stepped)
	}

	for _, empty := range []IntervallumIntervallum[int]{
		IntervallumValue(5, 5, 0),
		IntervallumValue(0, -3, 2),
		IntervallumValue(0, -3, 3),
	} {
		n := 0
		for c := empty.Itera(); c.Habet(); c.Perge() {
			n++
		}
		if n != 0 {
			t.Fatalf("empty interval %+v iterated %d times", empty, n)
		}
	}

	// Non-advancing float64 step at 2^53 must terminate instead of looping forever.
	startF := float64(int64(1) << 53)
	endF := float64((int64(1) << 53) + 2)
	var fVals []float64
	for c := IntervallumValue(startF, endF, 1, 1.0).Itera(); c.Habet(); c.Perge() {
		fVals = append(fVals, c.Valor())
		if len(fVals) > 10 {
			t.Fatalf("float64 cursor did not terminate")
		}
	}
	if len(fVals) != 1 || fVals[0] != startF {
		t.Fatalf("float64 2^53..2^53+2 step 1 = %v", fVals)
	}
}

func TestIntervallumFormaDecimal(t *testing.T) {
	decimal := func(v int64) string { return DecFmt(DecOf(v)) }
	for _, tc := range []struct {
		interval IntervallumIntervallum[int64]
		want     string
	}{
		{IntervallumValue(int64(-125000000), int64(250000000), 0), "-1.25‥2.5"},
		{IntervallumValue(int64(250000000), int64(0), 1, int64(25000000)), "2.5…0 per 0.25"},
	} {
		if got := tc.interval.Forma(decimal); got != tc.want {
			t.Errorf("Forma(decimal) = %q, want %q", got, tc.want)
		}
	}
	scaled := func(v int64) string { return DecFmt(DecOf(v, 2)) }
	if got := IntervallumValue(int64(-125), int64(250), 1, int64(25)).Forma(scaled); got != "-1.25…2.5 per 0.25" {
		t.Errorf("Forma(scale 2) = %q", got)
	}
	if got := IntervallumValue(2, 5, 0).Forma(); got != "2‥5" {
		t.Errorf("Forma() = %q", got)
	}
}
