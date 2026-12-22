package rt

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"testing"
	"time"
)

// TestLeafProcessNumerusRoutesMaterialize pins the numeric leaf reply seam:
// clock, entropy and process handlers all answer the bridge with int64, while
// Faber's Go numeric carrier is int.
func TestLeafProcessNumerusRoutesMaterialize(t *testing.T) {
	cases := []struct {
		route string
		args  []interface{}
	}{
		{"tempus:monotonicum", nil},
		{"aleator:sortire", []interface{}{int64(4), int64(4)}},
		{"processus:identitas", nil},
	}
	for _, test := range cases {
		s := openWith(test.route, test.args)
		got, err := SermoReadNumerus(&s)
		if err != nil || got < 0 {
			t.Errorf("%s materialized as %d, %v", test.route, got, err)
		}
		if test.route == "aleator:sortire" && got != 4 {
			t.Errorf("%s = %d, want 4", test.route, got)
		}
	}
}

// TestLeafProcessCapturaWaitsForEOF pins the capture result after both
// streams reach EOF and the child exits non-zero: bytes are retained and the
// exit code is data rather than an I/O fault.
func TestLeafProcessCapturaWaitsForEOF(t *testing.T) {
	value, fault := leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf out; printf err >&2; exit 9"},
	})
	if fault != nil {
		t.Fatalf("processus:captura fault = %v", fault)
	}
	got, ok := value.(map[string]interface{})
	if !ok || got["stdout"] != "out" || got["stderr"] != "err" || got["status"] != int64(9) {
		t.Fatalf("processus:captura = %#v, want both complete streams and exit status 9", value)
	}
}

// TestLeafProcessRegisteredRoutes pins all twelve process routes in the leaf
// registry.
func TestLeafProcessRegisteredRoutes(t *testing.T) {
	for _, route := range []string{
		"processus:lege", "processus:sedes", "processus:muta",
		"processus:identitas", "processus:argumenta", "processus:genera",
		"processus:dimitte", "processus:captura", "processus:exsequi",
		"processus:exsequetur", "processus:exspecta", "processus:neca",
	} {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
}

// TestLeafProcessMissingExecutablesMatchRunner pins process error identity and
// paths against the Rust runner for PATH lookup and explicit missing paths.
// Capture, spawn and detach must all retain the caller's original executable.
func TestLeafProcessMissingExecutablesMatchRunner(t *testing.T) {
	path := t.TempDir()
	t.Setenv("PATH", path)
	bare := "faber-missing-process-command"
	explicit := filepath.Join(path, "missing-explicit-command")

	for _, command := range []string{bare, explicit} {
		for _, route := range []string{
			"processus:captura", "processus:genera", "processus:dimitte",
		} {
			value, fault := leafRoutes[route]([]interface{}{[]string{command}})
			if value != nil {
				t.Errorf("%s(%q) = %#v, want a fault", route, command, value)
			}
			if fault == nil || fault.Kind != LeafKindNotFound || fault.Path != command {
				t.Errorf("%s(%q) fault = %v, want NotFound with original path %q",
					route, command, fault, command)
			}
		}
	}
}

// TestLeafProcessCaptura pins `processus:captura`: the child's exit status and
// captured streams, with a non-zero exit reported as data and only a failure
// to run the command reported as a fault.
func TestLeafProcessCaptura(t *testing.T) {
	value, fault := leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf out; echo err-bytes 1>&2; exit 7"},
	})
	if fault != nil {
		t.Fatalf("processus:captura fault = %v", fault)
	}
	got, ok := value.(map[string]interface{})
	if !ok || len(got) != 3 {
		t.Fatalf("processus:captura = %#v, want a status/stdout/stderr record", value)
	}
	if status, ok := got["status"].(int64); !ok || status != 7 {
		t.Fatalf("processus:captura status = %#v, want 7", got["status"])
	}
	if out, ok := got["stdout"].(string); !ok || out != "out" {
		t.Fatalf("processus:captura stdout = %#v, want %q", got["stdout"], "out")
	}
	if errText, ok := got["stderr"].(string); !ok || errText != "err-bytes\n" {
		t.Fatalf("processus:captura stderr = %#v, want %q", got["stderr"], "err-bytes\n")
	}

	value, fault = leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf proof-ok"},
	})
	if fault != nil {
		t.Fatalf("processus:captura fault = %v", fault)
	}
	got, ok = value.(map[string]interface{})
	if !ok || len(got) != 3 {
		t.Fatalf("processus:captura = %#v, want a status/stdout/stderr record", value)
	}
	if status, ok := got["status"].(int64); !ok || status != 0 {
		t.Fatalf("processus:captura status = %#v, want 0", got["status"])
	}
	if out, ok := got["stdout"].(string); !ok || out != "proof-ok" {
		t.Fatalf("processus:captura stdout = %#v, want %q", got["stdout"], "proof-ok")
	}

	missing := filepath.Join(t.TempDir(), "absent")
	value, fault = leafRoutes["processus:captura"]([]interface{}{[]string{missing}})
	if value != nil {
		t.Fatalf("processus:captura(%q) = %#v, want a fault", missing, value)
	}
	if fault == nil || fault.Kind != LeafKindNotFound || fault.Path != missing {
		t.Fatalf("processus:captura(%q) fault = %v, want NotFound with path %q",
			missing, fault, missing)
	}

	value, fault = leafRoutes["processus:captura"](nil)
	if value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("processus:captura(nil) = %#v, %v; want InvalidArgument", value, fault)
	}
}

func TestLeafProcessCapturaDecodesOutputLossily(t *testing.T) {
	const stdoutCommand = `printf '\377A\342\202B\303\251'`
	const stderrCommand = `printf '\376C\342\202D\303\251' >&2`
	value, fault := leafRoutes["processus:captura"]([]interface{}{[]string{
		"sh", "-c", stdoutCommand + "; " + stderrCommand,
	}})
	if fault != nil {
		t.Fatalf("processus:captura fault = %v", fault)
	}
	got := value.(map[string]interface{})
	if got["stdout"] != "�A�Bé" || got["stderr"] != "�C�Dé" {
		t.Fatalf("processus:captura streams = (%q, %q), want (%q, %q)",
			got["stdout"], got["stderr"], "�A�Bé", "�C�Dé")
	}
}

// TestLeafProcessExsequiDecodesOutputLossily pins both exec routes to the
// same lossy UTF-8 decoding used by the Rust process leaf.
func TestLeafProcessExsequiDecodesOutputLossily(t *testing.T) {
	const command = `printf '\377A\342\202B\303\251'`
	for _, route := range []string{"processus:exsequi", "processus:exsequetur"} {
		value, fault := leafRoutes[route]([]interface{}{command})
		if fault != nil {
			t.Fatalf("%s fault = %v", route, fault)
		}
		if value != "�A�Bé" {
			t.Fatalf("%s = %q, want %q", route, value, "�A�Bé")
		}
	}
}

// TestLeafProcessExsequi pins `processus:exsequi` and `processus:exsequetur`:
// both reply the command's stdout, and a command failure is a fault carrying
// the command as its path.
func TestLeafProcessExsequi(t *testing.T) {
	for _, route := range []string{"processus:exsequi", "processus:exsequetur"} {
		value, fault := leafRoutes[route]([]interface{}{"printf proof-ok"})
		if fault != nil {
			t.Fatalf("%s fault = %v", route, fault)
		}
		if got, ok := value.(string); !ok || got != "proof-ok" {
			t.Fatalf("%s = %#v, want %q", route, value, "proof-ok")
		}
	}

	value, fault := leafRoutes["processus:exsequi"]([]interface{}{"exit 3"})
	if value != nil {
		t.Fatalf("processus:exsequi(exit 3) = %#v, want a fault", value)
	}
	if fault == nil || fault.Kind != LeafKindIo || fault.Path != "exit 3" {
		t.Fatalf("processus:exsequi(exit 3) fault = %v, want Io with path %q", fault, "exit 3")
	}

	value, fault = leafRoutes["processus:exsequi"]([]interface{}{""})
	if value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("processus:exsequi empty = %#v, %v; want InvalidArgument", value, fault)
	}
	value, fault = leafRoutes["processus:exsequetur"](nil)
	if value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("processus:exsequetur(nil) = %#v, %v; want InvalidArgument", value, fault)
	}
}

// TestLeafProcessGeneraReturnsPositivePid pins spawn and reaping of a child.
func TestLeafProcessGeneraReturnsPositivePid(t *testing.T) {
	value, fault := leafRoutes["processus:genera"]([]interface{}{[]string{"true"}})
	if fault != nil {
		t.Fatalf("processus:genera fault = %v", fault)
	}
	pid, ok := value.(int64)
	if !ok || pid <= 0 {
		t.Fatalf("processus:genera = %#v, want positive int64 pid", value)
	}

	value, fault = leafRoutes["processus:exspecta"]([]interface{}{pid})
	if fault != nil {
		t.Fatalf("processus:exspecta(%d) fault = %v", pid, fault)
	}
	if code, ok := value.(int64); !ok || code != 0 {
		t.Fatalf("processus:exspecta(%d) = %#v, want exit code 0", pid, value)
	}
}

// TestLeafProcessExspectaReturnsExitCode pins exit status and registry removal.
func TestLeafProcessExspectaReturnsExitCode(t *testing.T) {
	value, fault := leafRoutes["processus:genera"]([]interface{}{[]string{"sh", "-c", "exit 3"}})
	if fault != nil {
		t.Fatalf("processus:genera fault = %v", fault)
	}
	pid, ok := value.(int64)
	if !ok || pid <= 0 {
		t.Fatalf("processus:genera = %#v, want positive int64 pid", value)
	}

	value, fault = leafRoutes["processus:exspecta"]([]interface{}{pid})
	if fault != nil {
		t.Fatalf("processus:exspecta(%d) fault = %v", pid, fault)
	}
	if code, ok := value.(int64); !ok || code != 3 {
		t.Fatalf("processus:exspecta(%d) = %#v, want exit code 3", pid, value)
	}
	value, fault = leafRoutes["processus:exspecta"]([]interface{}{pid})
	if value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
		t.Fatalf("second processus:exspecta(%d) = %#v, %v; want InvalidArgument", pid, value, fault)
	}
}

// TestLeafProcessNecaKillsAndExspectaPrompt pins kill and signal exit status.
func TestLeafProcessNecaKillsAndExspectaPrompt(t *testing.T) {
	value, fault := leafRoutes["processus:genera"]([]interface{}{[]string{"sleep", "30"}})
	if fault != nil {
		t.Fatalf("processus:genera fault = %v", fault)
	}
	pid, ok := value.(int64)
	if !ok || pid <= 0 {
		t.Fatalf("processus:genera = %#v, want positive int64 pid", value)
	}

	value, fault = leafRoutes["processus:neca"]([]interface{}{pid})
	if fault != nil || value != nil {
		t.Fatalf("processus:neca(%d) = %#v, %v; want unit", pid, value, fault)
	}
	started := time.Now()
	value, fault = leafRoutes["processus:exspecta"]([]interface{}{pid})
	if fault != nil {
		t.Fatalf("processus:exspecta(%d) fault = %v", pid, fault)
	}
	if code, ok := value.(int64); !ok || code != -1 {
		t.Fatalf("processus:exspecta(%d) = %#v, want exit code -1", pid, value)
	}
	if elapsed := time.Since(started); elapsed >= 5*time.Second {
		t.Fatalf("processus:exspecta(%d) took %s, want under 5s", pid, elapsed)
	}
}

// TestLeafProcessEmptyArgvIsInvalid pins the shared argv guard.
func TestLeafProcessEmptyArgvIsInvalid(t *testing.T) {
	for route, args := range map[string][]interface{}{
		"processus:genera":  nil,
		"processus:dimitte": {""},
	} {
		value, fault := leafRoutes[route](args)
		if value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Errorf("%s(%v) = %#v, %v; want InvalidArgument", route, args, value, fault)
		}
	}
}

// TestLeafProcessIdentitas pins `processus:identitas`: the process id as int64.
func TestLeafProcessIdentitas(t *testing.T) {
	value, fault := leafRoutes["processus:identitas"](nil)
	if fault != nil {
		t.Fatalf("processus:identitas fault = %v", fault)
	}
	got, ok := value.(int64)
	if !ok || got != int64(os.Getpid()) {
		t.Fatalf("processus:identitas = %#v, want %d", value, os.Getpid())
	}
}

// TestLeafProcessMutaSedes pins `processus:muta` then `processus:sedes`: the
// working directory moves to the argument and is reported after resolving
// symlinks. The initial directory is restored on cleanup.
func TestLeafProcessMutaSedes(t *testing.T) {
	previous, err := os.Getwd()
	if err != nil {
		t.Fatalf("os.Getwd: %v", err)
	}
	dir := t.TempDir()
	t.Cleanup(func() {
		if err := os.Chdir(previous); err != nil {
			t.Errorf("restore cwd: %v", err)
		}
	})

	value, fault := leafRoutes["processus:muta"]([]interface{}{dir})
	if fault != nil {
		t.Fatalf("processus:muta(%q) fault = %v", dir, fault)
	}
	if value != nil {
		t.Fatalf("processus:muta(%q) = %#v, want unit", dir, value)
	}

	value, fault = leafRoutes["processus:sedes"](nil)
	if fault != nil {
		t.Fatalf("processus:sedes fault = %v", fault)
	}
	got, ok := value.(string)
	if !ok {
		t.Fatalf("processus:sedes = %#v, want string", value)
	}
	want, err := filepath.EvalSymlinks(dir)
	if err != nil {
		t.Fatalf("filepath.EvalSymlinks(%q): %v", dir, err)
	}
	resolved, err := filepath.EvalSymlinks(got)
	if err != nil {
		t.Fatalf("filepath.EvalSymlinks(%q): %v", got, err)
	}
	if resolved != want {
		t.Fatalf("processus:sedes = %q, want %q", resolved, want)
	}
}

// TestLeafProcessMutaMissingDirectory pins the fault of a chdir into a path
// that does not exist: NotFound with the argument as Path.
func TestLeafProcessMutaMissingDirectory(t *testing.T) {
	missing := filepath.Join(t.TempDir(), "absent")
	value, fault := leafRoutes["processus:muta"]([]interface{}{missing})
	if value != nil {
		t.Fatalf("processus:muta(%q) = %#v, want a fault", missing, value)
	}
	if fault == nil || fault.Kind != LeafKindNotFound || fault.Path != missing {
		t.Fatalf("processus:muta(%q) fault = %v, want NotFound with path %q",
			missing, fault, missing)
	}
}

// TestLeafProcessLege pins `processus:lege`: a set variable replies a present
// record with its value, a set-empty one a present empty record, and an unset
// one an absent record (the Rust leaf's shape).
func TestLeafProcessLege(t *testing.T) {
	const name = "FABER_LEAF_PROCESS_58B2EABD"
	t.Setenv(name, "salve-processus")
	const empty = "FABER_LEAF_PROCESS_EMPTY_58B2EABD"
	t.Setenv(empty, "")

	want := func(route string, arg string, present bool, text string) {
		value, fault := leafRoutes[route]([]interface{}{arg})
		if fault != nil {
			t.Fatalf("%s(%q) fault = %v", route, arg, fault)
		}
		got, ok := value.(map[string]interface{})
		if !ok || got["present"] != present || got["value"] != text || len(got) != 2 {
			t.Fatalf("%s(%q) = %#v, want present=%v value=%q", route, arg, value, present, text)
		}
	}
	want("processus:lege", name, true, "salve-processus")
	want("processus:lege", empty, true, "")

	const unset = "FABER_LEAF_PROCESS_UNSET_58B2EABD"
	if previous, wasSet := os.LookupEnv(unset); wasSet {
		os.Unsetenv(unset)
		t.Cleanup(func() { os.Setenv(unset, previous) })
	}
	want("processus:lege", unset, false, "")
}

// TestLeafProcessArgumenta pins `processus:argumenta`: the program arguments
// after the executable, one string per element.
func TestLeafProcessArgumenta(t *testing.T) {
	value, fault := leafRoutes["processus:argumenta"](nil)
	if fault != nil {
		t.Fatalf("processus:argumenta fault = %v", fault)
	}
	got, ok := value.([]string)
	if !ok {
		t.Fatalf("processus:argumenta = %#v, want []string", value)
	}
	if !reflect.DeepEqual(got, os.Args[1:]) {
		t.Fatalf("processus:argumenta = %#v, want %#v", got, os.Args[1:])
	}
}

// TestLeafProcessRejectsInvalidArgs pins the argument-shape faults: extra
// arguments on the no-argument routes and missing or non-text arguments on
// `lege`/`muta` are InvalidArgument with an empty path.
func TestLeafProcessRejectsInvalidArgs(t *testing.T) {
	for _, route := range []string{
		"processus:sedes", "processus:identitas", "processus:argumenta",
	} {
		value, fault := leafRoutes[route]([]interface{}{"extra"})
		if value != nil {
			t.Fatalf("%s extra-arg = %#v, want a fault", route, value)
		}
		if fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Fatalf("%s extra-arg fault = %v, want InvalidArgument", route, fault)
		}
	}
	for _, route := range []string{"processus:lege", "processus:muta"} {
		for _, args := range [][]interface{}{nil, {int64(7)}} {
			value, fault := leafRoutes[route](args)
			if value != nil {
				t.Fatalf("%s(%v) = %#v, want a fault", route, args, value)
			}
			if fault == nil || fault.Kind != LeafKindInvalidArgument || fault.Path != "" {
				t.Fatalf("%s(%v) fault = %v, want InvalidArgument", route, args, fault)
			}
		}
	}
}

func TestLeafProcessCaptureOptions(t *testing.T) {
	t.Setenv("FABER_LEAF_GO_OVERRIDE", "inherited")
	t.Setenv("FABER_LEAF_GO_INHERITED", "kept")
	dir := t.TempDir()
	// overrides win over an already-set variable; other inherited vars stay.
	value, fault := leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf %s/%s \"$FABER_LEAF_GO_OVERRIDE\" \"$FABER_LEAF_GO_INHERITED\""},
		[]interface{}{"", "", map[string]interface{}{"FABER_LEAF_GO_OVERRIDE": "override"}, int64(-1), false},
	})
	if fault != nil {
		t.Fatalf("captura env precedence fault = %v", fault)
	}
	if got := value.(map[string]interface{}); got["stdout"] != "override/kept" {
		t.Fatalf("captura env precedence = %#v, want override over inherited", value)
	}
	// stdin is piped, env and cwd reach the child, and -1 is no deadline.
	value, fault = leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf %s-$FABER_LEAF_GO_CWD \"$(cat)\""},
		[]interface{}{"piped", dir, map[string]interface{}{"FABER_LEAF_GO_CWD": "envd"}, int64(-1), false},
	})
	if fault != nil {
		t.Fatalf("captura options fault = %v", fault)
	}
	got := value.(map[string]interface{})
	if got["status"] != int64(0) || got["stdout"] != "piped-envd" {
		t.Fatalf("captura = %#v, want piped stdin and env", value)
	}

	value, fault = leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "pwd"},
		[]interface{}{"", dir, map[string]interface{}{}, int64(-1), false},
	})
	if fault != nil {
		t.Fatalf("captura cwd fault = %v", fault)
	}
	if real, _ := filepath.EvalSymlinks(dir); value.(map[string]interface{})["stdout"] != real+"\n" {
		t.Fatalf("captura cwd = %#v, want %q", value, real)
	}

	// raw answers each stream as bytes.
	value, fault = leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "printf '\\377A'"},
		[]interface{}{"", "", map[string]interface{}{}, int(-1), true},
	})
	if fault != nil {
		t.Fatalf("captura raw fault = %v", fault)
	}
	got = value.(map[string]interface{})
	if out, ok := got["stdout"].([]byte); !ok || !bytes.Equal(out, []byte{0xFF, 'A'}) {
		t.Fatalf("captura raw stdout = %#v, want raw bytes", got["stdout"])
	}

	// a deadline kills a slow child, which reports no exit code.
	started := time.Now()
	value, fault = leafRoutes["processus:captura"]([]interface{}{
		[]string{"sh", "-c", "exec sleep 30"},
		[]interface{}{"", "", map[string]interface{}{}, int64(100), false},
	})
	if fault != nil {
		t.Fatalf("captura timeout fault = %v", fault)
	}
	if value.(map[string]interface{})["status"] == int64(0) || time.Since(started) > 10*time.Second {
		t.Fatalf("captura timeout = %#v after %s, want a killed child", value, time.Since(started))
	}

	for name, options := range map[string][]interface{}{
		"empty":           {},
		"one slot":        {""},
		"four":            {"", "", map[string]interface{}{}, int64(-1)},
		"six":             {"", "", map[string]interface{}{}, int64(-1), false, false},
		"stdin":           {7, "", map[string]interface{}{}, int64(-1), false},
		"cwd":             {"", 7, map[string]interface{}{}, int64(-1), false},
		"env text":        {"", "", "A=B", int64(-1), false},
		"env list":        {"", "", []interface{}{"A=B"}, int64(-1), false},
		"env value":       {"", "", map[string]interface{}{"A": 7}, int64(-1), false},
		"env typed value": {"", "", map[string]int64{"A": 7}, int64(-1), false},
		"timeout":         {"", "", map[string]interface{}{}, "1000", false},
		"negative":        {"", "", map[string]interface{}{}, int64(-2), false},
		"raw":             {"", "", map[string]interface{}{}, int64(-1), "yes"},
		"raw int":         {"", "", map[string]interface{}{}, int64(-1), int64(1)},
	} {
		if value, fault := leafRoutes["processus:captura"]([]interface{}{
			[]interface{}{"sh", "-c", "printf never"}, options,
		}); value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Errorf("captura options (%s) = %#v, %v; want InvalidArgument", name, value, fault)
		}
	}
}

func TestLeafProcessSpawnOptions(t *testing.T) {
	t.Setenv("FABER_LEAF_GO_SPAWN", "inherited")
	t.Setenv("FABER_LEAF_GO_SPAWN_INHERITED", "kept")
	dir := t.TempDir()

	// env overrides an already-set variable, inherited vars still reach the
	// child, and a new process group is applied; the child is reapable.
	value, fault := leafRoutes["processus:genera"]([]interface{}{
		[]string{"sh", "-c", "cd \"$PWD\" && printf %s/%s \"$FABER_LEAF_GO_SPAWN\" \"$FABER_LEAF_GO_SPAWN_INHERITED\" > spawned; exit 4"},
		[]interface{}{dir, map[string]interface{}{"FABER_LEAF_GO_SPAWN": "spawned"}, true},
	})
	if fault != nil {
		t.Fatalf("genera options fault = %v", fault)
	}
	pid := value.(int64)
	if code, fault := leafRoutes["processus:exspecta"]([]interface{}{pid}); fault != nil || code != int64(4) {
		t.Fatalf("exspecta(%d) = %v, %v; want exit 4", pid, code, fault)
	}
	if data, err := os.ReadFile(filepath.Join(dir, "spawned")); err != nil || string(data) != "spawned/kept" {
		t.Fatalf("spawned file = %q, %v; want override and inherited env written in cwd", data, err)
	}

	for name, options := range map[string][]interface{}{
		"empty":           {},
		"two":             {"", map[string]interface{}{}},
		"four":            {"", map[string]interface{}{}, false, false},
		"cwd":             {7, map[string]interface{}{}, false},
		"env text":        {"", "A=B", false},
		"env list":        {"", []interface{}{}, false},
		"env value":       {"", map[string]interface{}{"A": 7}, false},
		"env typed value": {"", map[string]int64{"A": 7}, false},
		"group":           {"", map[string]interface{}{}, int64(1)},
	} {
		if value, fault := leafRoutes["processus:genera"]([]interface{}{
			[]interface{}{"true"}, options,
		}); value != nil || fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Errorf("genera options (%s) = %#v, %v; want InvalidArgument", name, value, fault)
		}
	}
}
