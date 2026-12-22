package rt

import "testing"

type ordoRow struct {
	A               int
	Z               int
	FaberFieldOrder string `faber:"field-order" json:"-"`
}

func TestRecordDisplayFollowsConstructionOrder(t *testing.T) {
	parts := []string{"a = 1", "z = 2"}
	if got := RecordDisplay("1,0", parts); got != "{ z = 2, a = 1 }" {
		t.Fatalf("construction order z, a: %q", got)
	}
	if got := RecordDisplay("", parts); got != "{ a = 1, z = 2 }" {
		t.Fatalf("zero order is the label order: %q", got)
	}
	if got := RecordDisplay("1,0", []string{}); got != "{  }" {
		t.Fatalf("an order naming missing fields falls back: %q", got)
	}
	if got := RecordDisplay("0,1", parts); got != "{ a = 1, z = 2 }" {
		t.Fatalf("label order: %q", got)
	}
}

func TestRecordOrderStaysOutOfEqualityAndKeys(t *testing.T) {
	zFirst := ordoRow{2, 1, "1,0"}
	aFirst := ordoRow{2, 1, ""}
	if !OrderEqual(zFirst, aFirst) {
		t.Fatal("display order is not value")
	}
	if OrderEqual(zFirst, ordoRow{3, 1, "1,0"}) {
		t.Fatal("fields still compare")
	}
	var key any = TupleKey([]any{zFirst})
	if key != TupleKey([]any{aFirst}) {
		t.Fatal("a record inside a composite key hashes by its fields")
	}
	if TupleParts(key)[0].(ordoRow).FaberFieldOrder != "" {
		t.Fatal("a stored composite key carries no display order")
	}
	if !OrderEqual(TupleParts(key), []any{zFirst}) {
		t.Fatal("the composite key reads back equal to the original record")
	}
	if got := DisplayValorTokens(zFirst, LatinTokens); got != `{"a": 2, "z": 1}` {
		t.Fatalf("dynamic display skips the order: %q", got)
	}
}
