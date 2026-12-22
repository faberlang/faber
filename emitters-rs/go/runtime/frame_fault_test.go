package rt

import (
	"reflect"
	"testing"
)

// TestSermoReadTextResultReturnsLeafFaultAsError pins the non-trapping reader:
// a leaf fault is the returned error, carrying the `{kind, path}` record a
// conversion row takes, and the success path returns the text with no error.
func TestSermoReadTextResultReturnsLeafFaultAsError(t *testing.T) {
	installLeaves(t)
	registerLeaf("leaf:missing", func(args []interface{}) (interface{}, *LeafError) {
		return nil, leafError(LeafKindNotFound, "/x")
	})
	registerLeaf("leaf:ok", func(args []interface{}) (interface{}, *LeafError) {
		return "fine", nil
	})
	failed := openWith("leaf:missing", nil)
	text, err := SermoReadTextResult(&failed)
	if err == nil || text != "" {
		t.Fatalf("failed read = %q, %v", text, err)
	}
	fault, ok := err.(*FrameFault)
	if !ok {
		t.Fatalf("error = %T, want *FrameFault", err)
	}
	want := map[string]interface{}{"kind": "NotFound", "path": "/x"}
	if got := SermoFaultRecord(err); !reflect.DeepEqual(got, want) {
		t.Fatalf("record = %v, want %v", got, want)
	}
	if fault.Error() != "map[kind:NotFound path:/x]" {
		t.Fatalf("error text = %q", fault.Error())
	}
	ok2 := openWith("leaf:ok", nil)
	if text, err := SermoReadTextResult(&ok2); text != "fine" || err != nil {
		t.Fatalf("ok read = %q, %v", text, err)
	}
}

// TestSermoFaultRecordWithoutRecord pins the record of a failure that carries
// none: a handler's thrown text and a non-fault error read as empty kind and
// path, so a boundary row falls back to its unknown-kind arm.
func TestSermoFaultRecordWithoutRecord(t *testing.T) {
	empty := map[string]interface{}{"kind": "", "path": ""}
	if got := SermoFaultRecord(&FrameFault{data: "thrown"}); !reflect.DeepEqual(got, empty) {
		t.Fatalf("thrown-text record = %v", got)
	}
	if got := SermoFaultRecord(nil); !reflect.DeepEqual(got, empty) {
		t.Fatalf("nil record = %v", got)
	}
}
