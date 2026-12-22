package rt

import (
	"encoding/json"
	"testing"
)

type valorBox struct{ n int }

func decodeValorBox(m map[string]any) valorBox {
	n, _ := m["n"].(int)
	return valorBox{n: n}
}

// TestValorStructDecoder pins the three paths: an already-typed value passes
// through, a map is decoded by the callback, anything else reports failure.
func TestValorStructDecoder(t *testing.T) {
	if got, ok := ValorStruct(any(valorBox{n: 7}), decodeValorBox); !ok || got.n != 7 {
		t.Fatalf("typed passthrough = %v, %v", got, ok)
	}
	if got, ok := ValorStruct(any(map[string]any{"n": 9}), decodeValorBox); !ok || got.n != 9 {
		t.Fatalf("map decode = %v, %v", got, ok)
	}
	if got, ok := ValorStruct(any("text"), decodeValorBox); ok || got.n != 0 {
		t.Fatalf("a non-map, non-typed value must fail, got %v, %v", got, ok)
	}
}

// TestValorNumerusExtractsIntegers pins the dynamic extraction: integer
// carriers and integer JSON numbers convert, text and fractional numbers fail.
func TestValorNumerusExtractsIntegers(t *testing.T) {
	for _, in := range []any{5, int8(5), int16(5), int32(5), int64(5), uint(5), uint8(5), json.Number("5")} {
		if got, ok := ValorNumerus(in); !ok || got != 5 {
			t.Fatalf("ValorNumerus(%T %v) = %v, %v", in, in, got, ok)
		}
	}
	for _, in := range []any{"5", 5.5, json.Number("5.5"), true, nil, uint64(1 << 63)} {
		if got, ok := ValorNumerus(in); ok || got != 0 {
			t.Fatalf("ValorNumerus(%T %v) must fail, got %v, %v", in, in, got, ok)
		}
	}
}
