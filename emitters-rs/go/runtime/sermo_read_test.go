package rt

import (
	"reflect"
	"testing"
)

// readLeaf answers route with reply (or fault) and returns the conversation.
func readLeaf(t *testing.T, route string, reply interface{}, fault *LeafError) SermoSermo {
	t.Helper()
	installLeaves(t)
	registerLeaf(route, func(args []interface{}) (interface{}, *LeafError) { return reply, fault })
	return openWith(route, nil)
}

func TestSermoReadValueResult(t *testing.T) {
	cases := []struct {
		name  string
		reply interface{}
		want  interface{}
	}{
		{"unit", nil, nil},
		{"map", map[string]interface{}{"a": int64(1)}, map[string]interface{}{"a": int64(1)}},
		{"text", "x", "x"},
		{"streamed", []string{"a", "b"}, []interface{}{"a", "b"}},
	}
	for _, c := range cases {
		s := readLeaf(t, "read:"+c.name, c.reply, nil)
		got, err := SermoReadValueResult(&s)
		if err != nil || !reflect.DeepEqual(got, c.want) {
			t.Fatalf("%s: got %v, %v want %v", c.name, got, err, c.want)
		}
	}
}

func TestSermoReadTypedResults(t *testing.T) {
	s := readLeaf(t, "read:bool", true, nil)
	if v, err := SermoReadBoolResult(&s); err != nil || !v {
		t.Fatalf("bool: %v %v", v, err)
	}
	s = readLeaf(t, "read:float", 1.5, nil)
	if v, err := SermoReadFloatResult(&s); err != nil || v != 1.5 {
		t.Fatalf("float: %v %v", v, err)
	}
	s = readLeaf(t, "read:int-as-float", int64(3), nil)
	if v, err := SermoReadFloatResult(&s); err != nil || v != 3 {
		t.Fatalf("int as float: %v %v", v, err)
	}
	s = readLeaf(t, "read:bytes", []byte{1, 2}, nil)
	if v, err := SermoReadBytesResult(&s); err != nil || !reflect.DeepEqual(v, []byte{1, 2}) {
		t.Fatalf("bytes: %v %v", v, err)
	}
	s = readLeaf(t, "read:strings", []string{"a", "b"}, nil)
	if v, err := SermoReadStringsResult(&s); err != nil || !reflect.DeepEqual(v, []string{"a", "b"}) {
		t.Fatalf("strings: %v %v", v, err)
	}
	s = readLeaf(t, "read:no-strings", nil, nil)
	if v, err := SermoReadStringsResult(&s); err != nil || len(v) != 0 {
		t.Fatalf("empty strings: %v %v", v, err)
	}
	s = readLeaf(t, "read:drain", nil, nil)
	if err := SermoDrainResult(&s); err != nil {
		t.Fatalf("drain: %v", err)
	}
}

func TestSermoReadWrongShapeIsAnError(t *testing.T) {
	s := readLeaf(t, "read:wrong-bool", "no", nil)
	if _, err := SermoReadBoolResult(&s); err == nil || err.Error() != "boolean materialization requires a bool frame" {
		t.Fatalf("wrong bool error: %v", err)
	}
	s = readLeaf(t, "read:wrong-bytes", "no", nil)
	if _, err := SermoReadBytesResult(&s); err == nil || err.Error() != "byte materialization requires a byte frame" {
		t.Fatalf("wrong bytes error: %v", err)
	}
	s = readLeaf(t, "read:no-bool", nil, nil)
	if _, err := SermoReadBoolResult(&s); err == nil || err.Error() != "boolean materialization received no item frame" {
		t.Fatalf("missing bool error: %v", err)
	}
}

func TestSermoReadFaultIsAFrameFault(t *testing.T) {
	fault := leafError(LeafKindNotFound, "/missing")
	check := func(err error) {
		t.Helper()
		frameFault, ok := err.(*FrameFault)
		if !ok {
			t.Fatalf("error = %#v, want *FrameFault", err)
		}
		record := frameFault.Record()
		if record["kind"] != LeafKindNotFound || record["path"] != "/missing" {
			t.Fatalf("record = %v", record)
		}
	}
	s := readLeaf(t, "read:f1", nil, fault)
	_, err := SermoReadValueResult(&s)
	check(err)
	s = readLeaf(t, "read:f2", nil, fault)
	_, err = SermoReadBoolResult(&s)
	check(err)
	s = readLeaf(t, "read:f3", nil, fault)
	_, err = SermoReadStringsResult(&s)
	check(err)
	s = readLeaf(t, "read:f4", nil, fault)
	check(SermoDrainResult(&s))
}

func TestSermoReadTrappingFormPanics(t *testing.T) {
	s := readLeaf(t, "read:trap", nil, leafError(LeafKindIo, ""))
	defer func() {
		if recover() == nil {
			t.Fatal("SermoReadValue must panic on a fault")
		}
	}()
	SermoReadValue(&s)
}

func TestSermoReadAsChoosesTheReaderByType(t *testing.T) {
	s := readLeaf(t, "as:text", "x", nil)
	if v, err := SermoReadAsResult[string](&s); err != nil || v != "x" {
		t.Fatalf("string: %v %v", v, err)
	}
	s = readLeaf(t, "as:strings", []string{"a"}, nil)
	if v, err := SermoReadAsResult[[]string](&s); err != nil || !reflect.DeepEqual(v, []string{"a"}) {
		t.Fatalf("strings: %v %v", v, err)
	}
	s = readLeaf(t, "as:bytes", []byte{9}, nil)
	if v, err := SermoReadAsResult[[]byte](&s); err != nil || !reflect.DeepEqual(v, []byte{9}) {
		t.Fatalf("bytes: %v %v", v, err)
	}
	s = readLeaf(t, "as:value", int64(4), nil)
	if v, err := SermoReadAsResult[interface{}](&s); err != nil || v != int64(4) {
		t.Fatalf("value: %v %v", v, err)
	}
	s = readLeaf(t, "as:unsupported", "x", nil)
	if _, err := SermoReadAsResult[int8](&s); err == nil {
		t.Fatal("int8 has no reader")
	}
	s = readLeaf(t, "as:fault", nil, leafError(LeafKindNotFound, "/p"))
	if _, err := SermoReadAsResult[string](&s); err == nil {
		t.Fatal("a fault is an error")
	} else if _, ok := err.(*FrameFault); !ok {
		t.Fatalf("error = %#v, want *FrameFault", err)
	}
}
