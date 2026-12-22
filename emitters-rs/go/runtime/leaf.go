package rt

import (
	"errors"
	"io"
	"io/fs"
	"net"
	"os"
	"os/exec"
	"reflect"
)

// The native leaf bridge for generated Go programs: Go ports of the shared
// Norma leaves answer `call '<leaf>:<route>'` the way the Rust runtime's
// `LeafDispatch` answers them (runtime/rust/src/leaf.rs). This file is the
// bridge only — the registry, the reply-to-frame mapping and the fault shape;
// the leaf port files call `registerLeaf` from their `init()`.
//
// A fault carries the two facts a failure carries into Faber: the kind word
// (the Norma `IoFault` variant name, crates/faber-leaf/src/error.rs) and the
// path. Platform message text never crosses.

// The kind words are exactly the `IoFault` variant names; spelling is
// interface.
const (
	LeafKindNotFound          = "NotFound"
	LeafKindPermission        = "Permission"
	LeafKindNotADirectory     = "NotADirectory"
	LeafKindIsADirectory      = "IsADirectory"
	LeafKindInvalidArgument   = "InvalidArgument"
	LeafKindAlreadyExists     = "AlreadyExists"
	LeafKindTimedOut          = "TimedOut"
	LeafKindConnectionRefused = "ConnectionRefused"
	LeafKindConnectionReset   = "ConnectionReset"
	LeafKindAddrInUse         = "AddrInUse"
	LeafKindIo                = "Io"
	LeafKindClosed            = "Closed"
	LeafKindUnset             = "Unset"
	LeafKindUnavailable       = "Unavailable"
	LeafKindCancelled         = "Cancelled"
)

// LeafError is one failed leaf call: the kind word and the leaf path.
type LeafError struct {
	Kind string
	Path string
}

func leafError(kind, path string) *LeafError {
	return &LeafError{Kind: kind, Path: path}
}

// leafErrorFromOS maps an OS/library error onto the fixed kind words. A nil
// error is no failure.
func leafErrorFromOS(err error, path string) *LeafError {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, fs.ErrNotExist), errors.Is(err, exec.ErrNotFound):
		return leafError(LeafKindNotFound, path)
	case errors.Is(err, fs.ErrPermission):
		return leafError(LeafKindPermission, path)
	case errors.Is(err, fs.ErrExist):
		return leafError(LeafKindAlreadyExists, path)
	case errors.Is(err, os.ErrDeadlineExceeded):
		return leafError(LeafKindTimedOut, path)
	case errors.Is(err, io.EOF), errors.Is(err, net.ErrClosed):
		return leafError(LeafKindClosed, path)
	default:
		return leafError(LeafKindIo, path)
	}
}

// leafHandler answers one leaf call with a reply value or a fault. A reply is
// nil (unit), bool, int64, float64, string, []byte, []string,
// map[string]interface{} or []interface{}.
type leafHandler func(args []interface{}) (interface{}, *LeafError)

// leafRoutes is the leaf registry, one tier of SermoDispatch between the
// builtins and the host hook.
var leafRoutes = map[string]leafHandler{}

// registerLeaf installs one route's handler.
func registerLeaf(route string, h leafHandler) {
	leafRoutes[route] = h
}

// leafDispatch answers a registered leaf route: true when the conversation
// was taken, false when the route is not a leaf route.
func leafDispatch(conv *SermoConversation, opener interface{}) bool {
	handler, ok := leafRoutes[conv.Route()]
	if !ok {
		return false
	}
	convSetTier(conv, tierBuiltin, false)
	args := leafOpenerArgs(opener)
	go func() {
		defer convRelease(conv)
		reply, fault := handler(args)
		if fault != nil {
			if fault.Kind == LeafKindCancelled {
				convTerminal(conv, codeCancel, nil)
				return
			}
			convTerminal(conv, codeError, map[string]interface{}{"kind": fault.Kind, "path": fault.Path})
			return
		}
		leafReply(conv, reply)
	}()
	return true
}

// leafOpenerArgs normalises the opener: nil means no arguments, an
// []interface{} opener is its elements, any other value is one argument. The
// opener crosses the goroutine boundary as a deep copy (D6.14).
func leafOpenerArgs(opener interface{}) []interface{} {
	switch value := deepCopy(opener).(type) {
	case nil:
		return nil
	case []interface{}:
		return value
	default:
		return []interface{}{value}
	}
}

// leafReply maps one handler reply onto frames: unit is a bare done, a single
// value is one item then done, []string streams one item per element. A reply
// outside the contract fails closed; the fault carries only the kind word.
func leafReply(conv *SermoConversation, reply interface{}) {
	switch value := reply.(type) {
	case nil:
		convTerminal(conv, codeDone, nil)
	case []string:
		for _, item := range value {
			SermoConvItem(conv, item)
		}
		convTerminal(conv, codeDone, nil)
	case bool, int64, float64, string, []byte, map[string]interface{}, []interface{}:
		SermoConvItem(conv, value)
		convTerminal(conv, codeDone, nil)
	default:
		convTerminal(conv, codeError, map[string]interface{}{"kind": LeafKindIo, "path": ""})
	}
}

// leafArgString reads argument i of a leaf call as text.
func leafArgString(route string, args []interface{}, i int) (string, *LeafError) {
	if i < 0 || i >= len(args) {
		return "", leafError(LeafKindInvalidArgument, "")
	}
	if value, ok := args[i].(string); ok {
		return value, nil
	}
	return "", leafError(LeafKindInvalidArgument, "")
}

// leafArgInt reads argument i of a leaf call as an integer. Signed and
// unsigned integer kinds of any width are accepted; the value widens to
// int64.
func leafArgInt(route string, args []interface{}, i int) (int64, *LeafError) {
	if i < 0 || i >= len(args) {
		return 0, leafError(LeafKindInvalidArgument, "")
	}
	switch value := reflect.ValueOf(args[i]); value.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return value.Int(), nil
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return int64(value.Uint()), nil
	default:
		return 0, leafError(LeafKindInvalidArgument, "")
	}
}

// leafArgBytes reads argument i of a leaf call as bytes.
func leafArgBytes(route string, args []interface{}, i int) ([]byte, *LeafError) {
	if i < 0 || i >= len(args) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if value, ok := args[i].([]byte); ok {
		return value, nil
	}
	return nil, leafError(LeafKindInvalidArgument, "")
}
