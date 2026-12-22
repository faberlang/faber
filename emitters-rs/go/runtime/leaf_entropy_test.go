package rt

import (
	"regexp"
	"testing"
)

// TestLeafEntropyRegisteredRoutes pins the five `aleator` routes in the leaf
// registry.
func TestLeafEntropyRegisteredRoutes(t *testing.T) {
	for _, route := range []string{
		"aleator:fractum", "aleator:sortire", "aleator:octetos",
		"aleator:uuid", "aleator:semina",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// entropyDraw calls one entropy route, failing the test on a fault.
func entropyDraw(t *testing.T, route string, args ...interface{}) interface{} {
	t.Helper()
	value, fault := leafRoutes[route](args)
	if fault != nil {
		t.Fatalf("%s fault = %v", route, fault)
	}
	return value
}

// entropySeed installs seed n and unseeds the stream on test cleanup, so a
// seeded test cannot leak into another.
func entropySeed(t *testing.T, n int64) {
	t.Helper()
	entropyDraw(t, "aleator:semina", n)
	t.Cleanup(func() {
		_, _ = leafRoutes["aleator:semina"]([]interface{}{int64(-1)})
	})
}

// TestLeafEntropyFractumInUnitInterval pins `aleator:fractum`: 100 draws all
// land in [0, 1).
func TestLeafEntropyFractumInUnitInterval(t *testing.T) {
	entropySeed(t, 7)
	for i := 0; i < 100; i++ {
		value := entropyDraw(t, "aleator:fractum")
		got, ok := value.(float64)
		if !ok {
			t.Fatalf("draw %d = %#v, want float64", i, value)
		}
		if got < 0 || got >= 1 {
			t.Fatalf("draw %d = %v, want [0, 1)", i, got)
		}
	}
}

// TestLeafEntropySortireStaysInRange pins `aleator:sortire`: 200 draws land
// in the inclusive [min, max] window, and an inverted range is
// InvalidArgument.
func TestLeafEntropySortireStaysInRange(t *testing.T) {
	entropySeed(t, 11)
	for i := 0; i < 200; i++ {
		value := entropyDraw(t, "aleator:sortire", int64(-5), int64(5))
		got, ok := value.(int64)
		if !ok {
			t.Fatalf("draw %d = %#v, want int64", i, value)
		}
		if got < -5 || got > 5 {
			t.Fatalf("draw %d = %d, want [-5, 5]", i, got)
		}
	}

	value, fault := leafRoutes["aleator:sortire"]([]interface{}{int64(5), int64(1)})
	if value != nil {
		t.Fatalf("inverted range = %#v, want a fault", value)
	}
	if fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("inverted range fault = %v, want InvalidArgument", fault)
	}
}

// TestLeafEntropyOctetosLength pins `aleator:octetos`: the reply length is
// the requested n, a zero request is an empty non-nil slice, and a negative n
// is InvalidArgument.
func TestLeafEntropyOctetosLength(t *testing.T) {
	for _, n := range []int64{0, 1, 4, 33} {
		value := entropyDraw(t, "aleator:octetos", n)
		got, ok := value.([]byte)
		if !ok || int64(len(got)) != n {
			t.Fatalf("aleator:octetos(%d) = %#v, want %d bytes", n, value, n)
		}
	}

	value, fault := leafRoutes["aleator:octetos"]([]interface{}{int64(-1)})
	if value != nil {
		t.Fatalf("negative n = %#v, want a fault", value)
	}
	if fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("negative n fault = %v, want InvalidArgument", fault)
	}
}

// entropyUUIDPattern is the version-4 UUID layout (variant 10xx).
var entropyUUIDPattern = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$`)

// TestLeafEntropyUUIDVersion4 pins `aleator:uuid`: a lowercase version-4
// UUID.
func TestLeafEntropyUUIDVersion4(t *testing.T) {
	for i := 0; i < 8; i++ {
		value := entropyDraw(t, "aleator:uuid")
		got, ok := value.(string)
		if !ok || !entropyUUIDPattern.MatchString(got) {
			t.Fatalf("uuid %d = %#v, want a version-4 UUID", i, value)
		}
	}
}

// TestLeafEntropySeminaReplaysStream pins `aleator:semina`: the same seed
// twice reproduces the same `fractum` sequence.
func TestLeafEntropySeminaReplaysStream(t *testing.T) {
	entropySeed(t, 1234)
	first := make([]float64, 8)
	for i := range first {
		got, ok := entropyDraw(t, "aleator:fractum").(float64)
		if !ok {
			t.Fatalf("draw %d did not return float64", i)
		}
		first[i] = got
	}

	entropyDraw(t, "aleator:semina", int64(1234))
	second := make([]float64, 8)
	for i := range second {
		got, ok := entropyDraw(t, "aleator:fractum").(float64)
		if !ok {
			t.Fatalf("draw %d did not return float64", i)
		}
		second[i] = got
	}

	for i := range first {
		if first[i] != second[i] {
			t.Fatalf("draw %d = %v, want %v", i, second[i], first[i])
		}
	}
}
