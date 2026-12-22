package rt

import "os"

// The terminal builtin `processus:exi` is served by the product, not by the
// blocking process leaf: Rust answers it in the generated program's dispatch,
// so it is registered here beside, not inside, the leaf_process.go routes the
// Rust leaf registry mirrors.

// leafExit ends the process; a seam for tests.
var leafExit = os.Exit

func init() {
	registerLeaf("processus:exi", leafProcessExit)
}

// leafProcessExit answers `processus:exi`: end the program with the given
// status. It does not return.
func leafProcessExit(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:exi"
	code, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	leafExit(int(code))
	return nil, nil
}
