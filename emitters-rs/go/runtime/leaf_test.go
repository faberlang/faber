package rt

import (
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"reflect"
	"strings"
	"testing"
)

// installLeaves empties the leaf registry for one test and restores the
// previous tables on cleanup.
func installLeaves(t *testing.T) {
	t.Helper()
	installRoutes(t, nil)
	previousLeaves := leafRoutes
	t.Cleanup(func() { leafRoutes = previousLeaves })
	leafRoutes = map[string]leafHandler{}
}

// leafDrain reads a conversation to its terminal and returns every frame.
func leafDrain(t *testing.T, s *SermoSermo) []frameRecord {
	t.Helper()
	frames := []frameRecord{}
	for {
		frame, ok := sermoNext(s)
		if !ok {
			t.Fatalf("conversation ended without a terminal frame")
		}
		frames = append(frames, frame)
		if frameIsTerminal(frame.code) {
			return frames
		}
	}
}

// TestLeafBridgeReplyKinds pins the reply-to-frame mapping: a bare done for
// unit, one item then done for a single value, one item per element for
// []string. The bridge answers on the builtin tier.
func TestLeafBridgeReplyKinds(t *testing.T) {
	installLeaves(t)
	replies := []struct {
		route string
		value interface{}
	}{
		{"leaf:unit", nil},
		{"leaf:bool", true},
		{"leaf:numerus", int64(7)},
		{"leaf:fractus", 1.5},
		{"leaf:textus", "salve"},
		{"leaf:octeti", []byte{1, 2}},
		{"leaf:tabula", map[string]interface{}{"a": int64(1)}},
		{"leaf:lista", []interface{}{int64(1), int64(2)}},
	}
	for _, reply := range replies {
		route, value := reply.route, reply.value
		registerLeaf(route, func(args []interface{}) (interface{}, *LeafError) {
			return value, nil
		})
	}
	registerLeaf("leaf:textos", func(args []interface{}) (interface{}, *LeafError) {
		return []string{"a", "b"}, nil
	})
	for _, reply := range replies {
		s := openWith(reply.route, nil)
		frames := leafDrain(t, &s)
		if reply.value == nil {
			if len(frames) != 1 || frames[0].code != codeDone || frames[0].data != nil {
				t.Fatalf("%s frames = %v", reply.route, frames)
			}
			continue
		}
		if len(frames) != 2 || frames[0].code != codeItem || frames[1].code != codeDone {
			t.Fatalf("%s frames = %v", reply.route, frames)
		}
		if !reflect.DeepEqual(frames[0].data, reply.value) {
			t.Fatalf("%s item = %v, want %v", reply.route, frames[0].data, reply.value)
		}
	}
	textos := openWith("leaf:textos", nil)
	if frames := leafDrain(t, &textos); len(frames) != 3 ||
		frames[0].data != "a" || frames[1].data != "b" || frames[2].code != codeDone {
		t.Fatalf("leaf:textos frames = %v", frames)
	}
	tiered := openWith("leaf:unit", nil)
	if tiered.conv.tier != tierBuiltin {
		t.Fatalf("leaf tier = %v, want builtin", tiered.conv.tier)
	}
}

// TestLeafBridgeErrorFrameCarriesKindAndPath pins the fault shape: an error
// terminal whose data is exactly the {kind, path} map, a Cancelled fault as a
// cancel terminal, and the materializer surfacing the same facts.
func TestLeafBridgeErrorFrameCarriesKindAndPath(t *testing.T) {
	installLeaves(t)
	registerLeaf("leaf:missing", func(args []interface{}) (interface{}, *LeafError) {
		return nil, leafError(LeafKindNotFound, "/x")
	})
	registerLeaf("leaf:stopped", func(args []interface{}) (interface{}, *LeafError) {
		return nil, leafError(LeafKindCancelled, "/y")
	})
	failed := openWith("leaf:missing", nil)
	frames := leafDrain(t, &failed)
	if len(frames) != 1 || frames[0].code != codeError {
		t.Fatalf("frames = %v", frames)
	}
	fault, ok := frames[0].data.(map[string]interface{})
	if !ok || fault["kind"] != "NotFound" || fault["path"] != "/x" {
		t.Fatalf("fault = %v", frames[0].data)
	}
	if len(fault) != 2 {
		t.Fatalf("fault carries more than kind and path: %v", fault)
	}
	recovered := func() (value interface{}) {
		defer func() { value = recover() }()
		SermoReadText(ptr(openWith("leaf:missing", nil)))
		return nil
	}()
	text, ok := recovered.(string)
	if !ok || !strings.Contains(text, "NotFound") || !strings.Contains(text, "/x") {
		t.Fatalf("materializer recover = %v", recovered)
	}
	cancelled := openWith("leaf:stopped", nil)
	cframes := leafDrain(t, &cancelled)
	if len(cframes) != 1 || cframes[0].code != codeCancel || cframes[0].data != nil {
		t.Fatalf("cancel frames = %v", cframes)
	}
}

// TestLeafKindWordsMatchRust pins the kind words to the Norma IoFault variant
// names (crates/faber-leaf/src/error.rs `word()`).
func TestLeafKindWordsMatchRust(t *testing.T) {
	words := []struct{ got, want string }{
		{LeafKindNotFound, "NotFound"},
		{LeafKindPermission, "Permission"},
		{LeafKindNotADirectory, "NotADirectory"},
		{LeafKindIsADirectory, "IsADirectory"},
		{LeafKindInvalidArgument, "InvalidArgument"},
		{LeafKindAlreadyExists, "AlreadyExists"},
		{LeafKindTimedOut, "TimedOut"},
		{LeafKindConnectionRefused, "ConnectionRefused"},
		{LeafKindConnectionReset, "ConnectionReset"},
		{LeafKindAddrInUse, "AddrInUse"},
		{LeafKindIo, "Io"},
		{LeafKindClosed, "Closed"},
		{LeafKindUnset, "Unset"},
		{LeafKindUnavailable, "Unavailable"},
		{LeafKindCancelled, "Cancelled"},
	}
	if len(words) != 15 {
		t.Fatalf("kind word table has %d entries, want 15", len(words))
	}
	for _, word := range words {
		if word.got != word.want {
			t.Fatalf("kind = %q, want %q", word.got, word.want)
		}
	}
}

// TestLeafErrorFromOSMapsKinds pins the OS error mapping onto the kind words.
func TestLeafErrorFromOSMapsKinds(t *testing.T) {
	cases := []struct {
		err  error
		kind string
	}{
		{fs.ErrNotExist, LeafKindNotFound},
		{fmt.Errorf("wrapped: %w", os.ErrNotExist), LeafKindNotFound},
		{fs.ErrPermission, LeafKindPermission},
		{fs.ErrExist, LeafKindAlreadyExists},
		{os.ErrDeadlineExceeded, LeafKindTimedOut},
		{io.EOF, LeafKindClosed},
		{net.ErrClosed, LeafKindClosed},
		{errors.New("boom"), LeafKindIo},
	}
	for _, c := range cases {
		got := leafErrorFromOS(c.err, "/x")
		if got == nil || got.Kind != c.kind || got.Path != "/x" {
			t.Fatalf("leafErrorFromOS(%v) = %v, want kind %s", c.err, got, c.kind)
		}
	}
	if leafErrorFromOS(nil, "/x") != nil {
		t.Fatalf("nil error mapped to a fault")
	}
}

// TestLeafArgReaders pins the argument readers: accepted kinds and the
// InvalidArgument fallback with an empty path.
func TestLeafArgReaders(t *testing.T) {
	args := []interface{}{"salve", int32(3), uint8(4), 1.5}
	if value, fault := leafArgString("t:route", args, 0); fault != nil || value != "salve" {
		t.Fatalf("leafArgString = %q, %v", value, fault)
	}
	if value, fault := leafArgInt("t:route", args, 1); fault != nil || value != 3 {
		t.Fatalf("leafArgInt(int32) = %d, %v", value, fault)
	}
	if value, fault := leafArgInt("t:route", args, 2); fault != nil || value != 4 {
		t.Fatalf("leafArgInt(uint8) = %d, %v", value, fault)
	}
	if _, fault := leafArgString("t:route", args, 1); fault == nil || fault.Kind != LeafKindInvalidArgument || fault.Path != "" {
		t.Fatalf("leafArgString wrong type = %v", fault)
	}
	if _, fault := leafArgInt("t:route", args, 3); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("leafArgInt(float) = %v", fault)
	}
	if _, fault := leafArgInt("t:route", args, 9); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("leafArgInt(missing) = %v", fault)
	}
	if value, fault := leafArgBytes("t:route", []interface{}{[]byte{1, 2}}, 0); fault != nil || string(value) != "\x01\x02" {
		t.Fatalf("leafArgBytes = %v, %v", value, fault)
	}
	if _, fault := leafArgBytes("t:route", []interface{}{"text"}, 0); fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("leafArgBytes(string) = %v", fault)
	}
}
