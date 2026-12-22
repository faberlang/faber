package rt

import (
	"math"
	"math/big"
	"testing"
)

type ordered struct{ n int }

func (o *ordered) Compare(other ordered) int {
	if o.n < other.n {
		return -1
	}
	if o.n > other.n {
		return 1
	}
	return 0
}

// TestOrderCompareBuiltins pins integers, strings, floats (IEEE totalOrder),
// big integers and tuples (lexicographic).
func TestOrderCompareBuiltins(t *testing.T) {
	if OrderCompare(1, 2) != -1 || OrderCompare(int8(3), int8(3)) != 0 || OrderCompare(uint(5), uint(4)) != 1 {
		t.Fatalf("integer order is wrong")
	}
	if OrderCompare("a", "b") != -1 || OrderCompare("b", "a") != 1 || OrderCompare("a", "a") != 0 {
		t.Fatalf("string order is wrong")
	}
	if OrderCompare(math.Inf(-1), -1.0) != -1 || OrderCompare(0.0, math.Copysign(0, -1)) != 1 {
		t.Fatalf("float totalOrder is wrong (negative zero sorts below positive zero)")
	}
	if OrderCompare(float32(1), float32(2)) != -1 {
		t.Fatalf("float32 order is wrong")
	}
	if OrderCompare(big.NewInt(3), big.NewInt(2)) != 1 {
		t.Fatalf("inf order is wrong")
	}
	if OrderCompare([]any{1, "b"}, []any{1, "a"}) != 1 || OrderCompare([]any{1, "a"}, []any{2, "a"}) != -1 || OrderCompare([]any{1}, []any{1}) != 0 {
		t.Fatalf("tuple order is not lexicographic")
	}
}

// TestOrderOrderPrefersTheGenusCompare pins that a genus with its own
// `Compare` is ordered by it, and a built-in falls back to OrderCompare.
func TestOrderOrderPrefersTheGenusCompare(t *testing.T) {
	if OrderOrder(ordered{1}, ordered{2}) != -1 || OrderOrder(ordered{2}, ordered{1}) != 1 || OrderOrder(ordered{2}, ordered{2}) != 0 {
		t.Fatalf("genus Compare was not used")
	}
	if OrderOrder(3, 2) != 1 || OrderOrder("a", "b") != -1 {
		t.Fatalf("built-in fallback is wrong")
	}
	// Through OrderCompare's reflective tail (a non-pointer genus value).
	if OrderCompare(ordered{1}, ordered{3}) != -1 {
		t.Fatalf("reflective Compare dispatch is wrong")
	}
}

type genus struct{ n int }

func (g *genus) Compare(other *genus) int {
	if g.n < other.n {
		return -1
	}
	if g.n > other.n {
		return 1
	}
	return 0
}

// TestOrderGenusPointer pins that a genus carried as `*T` (pointer receiver
// Compare) orders through OrderOrder, directly and inside a tuple.
func TestOrderGenusPointer(t *testing.T) {
	a, b := &genus{1}, &genus{2}
	if OrderOrder(a, b) != -1 || OrderOrder(b, a) != 1 || OrderOrder(b, &genus{2}) != 0 {
		t.Fatalf("genus pointer Compare was not used")
	}
	if OrderCompare(a, b) != -1 || OrderCompare([]any{1, b}, []any{1, a}) != 1 {
		t.Fatalf("reflective pointer Compare dispatch is wrong")
	}
}

type equalPoint struct {
	X int
	Y int
}

type equalLine struct {
	A   *equalPoint
	Pts []*equalPoint
	Opt *equalPoint
}

func TestOrderEqualIsStructural(t *testing.T) {
	a := &equalPoint{1, 2}
	if !OrderEqual(a, &equalPoint{1, 2}) || OrderEqual(a, &equalPoint{1, 3}) {
		t.Fatal("genus pointers compare field by field")
	}
	var none *equalPoint
	if !OrderEqual(none, (*equalPoint)(nil)) || OrderEqual(a, none) {
		t.Fatal("nil handling")
	}
	l1 := &equalLine{A: &equalPoint{1, 2}, Pts: []*equalPoint{{9, 9}}}
	l2 := &equalLine{A: &equalPoint{1, 2}, Pts: []*equalPoint{{9, 9}}}
	if !OrderEqual(l1, l2) {
		t.Fatal("nested genus and list field")
	}
	l2.Pts[0].Y = 8
	if OrderEqual(l1, l2) {
		t.Fatal("list element differs")
	}
	if !OrderEqual([]any{1, &equalPoint{1, 2}}, []any{1, &equalPoint{1, 2}}) {
		t.Fatal("tuple")
	}
}

func TestOrderFloatLessIsATotalOrder(t *testing.T) {
	nan := math.NaN()
	negNan := math.Copysign(nan, -1)
	negZero := math.Copysign(0, -1)
	ordered := []float64{negNan, math.Inf(-1), -1, negZero, 0, 1, math.Inf(1), nan}
	for i, a := range ordered {
		for j, b := range ordered {
			if got := OrderFloatLess(a, b); got != (i < j) {
				t.Fatalf("OrderFloatLess(%v, %v) = %v, want %v", a, b, got, i < j)
			}
		}
	}
}
