package rt

import (
	"bytes"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"syscall"
	"testing"
	"time"
)

// leafFsRoutes is the Rust leaf's ROUTES table, all 49 routes.
var leafFsRoutes = []string{
	"solum:lege", "solum:hauri", "solum:hauriet", "solum:digere", "solum:partem", "solum:inveni",
	"solum:carpe", "solum:carpiet", "solum:scribe", "solum:scribet", "solum:funde",
	"solum:conde", "solum:appone", "solum:apponet", "solum:exstat", "solum:exstabit",
	"solum:directoriumne", "solum:regularene", "solum:legibilene", "solum:vinculumne",
	"solum:mensura", "solum:modus", "solum:status", "solum:status_async",
	"solum:sequere", "solum:sequetur", "solum:vincula", "solum:dele", "solum:delet",
	"solum:copy", "solum:copy_async", "solum:renomina", "solum:renominabit",
	"solum:tange", "solum:tanget", "solum:modum", "solum:crea", "solum:creabit",
	"solum:enumera", "solum:enumerabit", "solum:amputa", "solum:amputabit",
	"solum:iunge", "solum:parens", "solum:nomen", "solum:suffixum", "solum:absolve",
	"solum:domus", "solum:temporarium",
}

// leafFsCall runs one registered route.
func leafFsCall(t *testing.T, route string, args ...interface{}) (interface{}, *LeafError) {
	t.Helper()
	handler := leafRoutes[route]
	if handler == nil {
		t.Fatalf("leaf route %q is not registered", route)
	}
	return handler(args)
}

// leafFsOK runs one route and insists it succeeds.
func leafFsOK(t *testing.T, route string, args ...interface{}) interface{} {
	t.Helper()
	value, fault := leafFsCall(t, route, args...)
	if fault != nil {
		t.Fatalf("%s(%v) fault = %+v", route, args, *fault)
	}
	return value
}

// leafFsFault runs one route and insists it fails with exactly this kind and
// path; a fault has no other fields.
func leafFsFault(t *testing.T, route, kind, path string, args ...interface{}) {
	t.Helper()
	value, fault := leafFsCall(t, route, args...)
	if fault == nil {
		t.Fatalf("%s(%v) = %#v, want fault %s %q", route, args, value, kind, path)
	}
	if value != nil {
		t.Fatalf("%s(%v) returned a value %#v beside a fault", route, args, value)
	}
	if *fault != (LeafError{Kind: kind, Path: path}) {
		t.Fatalf("%s(%v) fault = %+v, want {%s %q}", route, args, *fault, kind, path)
	}
	if got := reflect.TypeOf(*fault).NumField(); got != 2 {
		t.Fatalf("LeafError has %d fields, want exactly Kind and Path", got)
	}
}

// leafFsWrite stages a fixture file.
func leafFsWrite(t *testing.T, path string, data []byte) {
	t.Helper()
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func leafFsRead(t *testing.T, path string) []byte {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	return data
}

// leafFsNames lists a directory's entry names, sorted.
func leafFsNames(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read dir %s: %v", dir, err)
	}
	names := []string{}
	for _, entry := range entries {
		names = append(names, entry.Name())
	}
	return names
}

func TestLeafFsRegisteredRoutes(t *testing.T) {
	if len(leafFsRoutes) != 49 {
		t.Fatalf("route table has %d entries, want 49", len(leafFsRoutes))
	}
	for _, route := range leafFsRoutes {
		if leafRoutes[route] == nil {
			t.Fatalf("leaf route %q is not registered", route)
		}
	}
	if leafRoutes["solum:nope"] != nil {
		t.Fatalf("solum:nope must not be a route")
	}
}

// TestLeafFsRegistrationForm pins the one-per-line registration spelling the
// Rust route-table check greps.
func TestLeafFsRegistrationForm(t *testing.T) {
	var source strings.Builder
	for _, file := range []string{"leaf_fs.go", "leaf_fs_path.go"} {
		source.Write(leafFsRead(t, file))
	}
	for _, route := range leafFsRoutes {
		if !strings.Contains(source.String(), "registerLeaf(\""+route+"\", leafFs") {
			t.Fatalf("no registerLeaf line for %s", route)
		}
	}
}

func TestLeafFsDigest(t *testing.T) {
	path := filepath.Join(t.TempDir(), "digest")
	leafFsWrite(t, path, []byte("abc"))
	if got := leafFsOK(t, "solum:digere", path); got != "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad" {
		t.Fatalf("digest = %#v, want SHA-256 of abc", got)
	}
	leafFsFault(t, "solum:digere", LeafKindNotFound, path+".missing", path+".missing")
}

func TestLeafFsArgumentFaults(t *testing.T) {
	for _, route := range leafFsRoutes {
		switch route {
		case "solum:domus", "solum:temporarium":
			leafFsFault(t, route, LeafKindInvalidArgument, "", "unexpected")
			continue
		}
		leafFsFault(t, route, LeafKindInvalidArgument, "")
		leafFsFault(t, route, LeafKindInvalidArgument, "", int64(7))
	}
	dir := t.TempDir()
	file := filepath.Join(dir, "f")
	for _, route := range []string{"solum:scribe", "solum:scribet", "solum:appone", "solum:apponet"} {
		leafFsFault(t, route, LeafKindInvalidArgument, "", file)
		leafFsFault(t, route, LeafKindInvalidArgument, "", file, int64(1))
	}
	leafFsFault(t, "solum:funde", LeafKindInvalidArgument, "", file, "text")
	leafFsFault(t, "solum:funde", LeafKindInvalidArgument, "", file, []interface{}{int64(256)})
	leafFsFault(t, "solum:conde", LeafKindInvalidArgument, "", file, int64(1))
	leafFsFault(t, "solum:conde", LeafKindInvalidArgument, "", file)
	leafFsFault(t, "solum:partem", LeafKindInvalidArgument, "", file, "0", int64(1))
	leafFsFault(t, "solum:partem", LeafKindInvalidArgument, "", file, int64(0))
	leafFsFault(t, "solum:inveni", LeafKindInvalidArgument, "", file, int64(1), int64(0), int64(1))
	leafFsFault(t, "solum:modum", LeafKindInvalidArgument, "", file, "0644")
	leafFsFault(t, "solum:vincula", LeafKindInvalidArgument, "", file)
	leafFsFault(t, "solum:copy", LeafKindInvalidArgument, "", file)
	leafFsFault(t, "solum:renomina", LeafKindInvalidArgument, "", file)
}

func TestLeafFsWriteThenReadTextRoundTrips(t *testing.T) {
	path := filepath.Join(t.TempDir(), "roundtrip")
	if v := leafFsOK(t, "solum:scribe", path, "roundtrip-ok"); v != nil {
		t.Fatalf("scribe = %#v, want unit", v)
	}
	if got := leafFsOK(t, "solum:lege", path); got != "roundtrip-ok" {
		t.Fatalf("lege = %#v", got)
	}
	leafFsOK(t, "solum:scribet", path, "short")
	if got := leafFsOK(t, "solum:lege", path); got != "short" {
		t.Fatalf("scribet must truncate; lege = %#v", got)
	}
}

func TestLeafFsReadTextFaults(t *testing.T) {
	dir := t.TempDir()
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:lege", LeafKindNotFound, missing, missing)
	leafFsFault(t, "solum:lege", LeafKindIsADirectory, dir, dir)
	leafFsFault(t, "solum:carpe", LeafKindIsADirectory, dir, dir)
	bad := filepath.Join(dir, "bad")
	leafFsWrite(t, bad, []byte{0xff, 0xfe, 'x'})
	leafFsFault(t, "solum:lege", LeafKindIo, bad, bad)
	under := filepath.Join(bad, "child")
	leafFsFault(t, "solum:lege", LeafKindNotADirectory, under, under)
}

func TestLeafFsReadBytesAndCeiling(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "blob")
	blob := []byte{0x00, 0xff, 0x10, 'a'}
	leafFsWrite(t, path, blob)
	for _, route := range []string{"solum:hauri", "solum:hauriet"} {
		if got := leafFsOK(t, route, path); !bytes.Equal(got.([]byte), blob) {
			t.Fatalf("%s = %v", route, got)
		}
	}
	if got := leafFsOK(t, "solum:hauri", path, int64(4)); !bytes.Equal(got.([]byte), blob) {
		t.Fatalf("hauri at the ceiling = %v", got)
	}
	leafFsFault(t, "solum:hauri", LeafKindInvalidArgument, "", path, int64(3))
	leafFsFault(t, "solum:hauri", LeafKindInvalidArgument, "", path, int64(-1))
	leafFsFault(t, "solum:hauri", LeafKindInvalidArgument, "", path, "4")
	leafFsFault(t, "solum:hauri", LeafKindIsADirectory, dir, dir)
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:hauri", LeafKindNotFound, missing, missing)
	leafFsFault(t, "solum:hauri", LeafKindNotFound, missing, missing, int64(4))
	empty := filepath.Join(dir, "empty")
	leafFsWrite(t, empty, nil)
	if got := leafFsOK(t, "solum:hauri", empty); len(got.([]byte)) != 0 {
		t.Fatalf("hauri of an empty file = %v", got)
	}
}

func TestLeafFsReadRange(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "range")
	leafFsWrite(t, path, []byte("0123456789"))
	cases := []struct {
		offset, length int64
		want           string
	}{
		{0, 4, "0123"},
		{3, 4, "3456"},
		{8, 100, "89"},
		{10, 4, ""},
		{99, 4, ""},
		{2, 0, ""},
	}
	for _, c := range cases {
		got := leafFsOK(t, "solum:partem", path, c.offset, c.length)
		if string(got.([]byte)) != c.want {
			t.Fatalf("partem(%d,%d) = %q, want %q", c.offset, c.length, got, c.want)
		}
	}
	leafFsFault(t, "solum:partem", LeafKindInvalidArgument, "", path, int64(-1), int64(1))
	leafFsFault(t, "solum:partem", LeafKindInvalidArgument, "", path, int64(0), int64(-1))
	leafFsFault(t, "solum:partem", LeafKindInvalidArgument, "", path, int64(0), int64(leafFsMaxRangeReadBytes+1))
	leafFsFault(t, "solum:partem", LeafKindIsADirectory, dir, dir, int64(0), int64(1))
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:partem", LeafKindNotFound, missing, missing, int64(0), int64(1))
}

func TestLeafFsFindReportsAbsoluteOffsetOrMinusOne(t *testing.T) {
	path := filepath.Join(t.TempDir(), "find")
	leafFsWrite(t, path, []byte("alpha beta gamma"))
	find := func(pattern string, offset, length int64) interface{} {
		return leafFsOK(t, "solum:inveni", path, pattern, offset, length)
	}
	if got := find("beta", 0, 64); got != int64(6) {
		t.Fatalf("find beta = %#v", got)
	}
	if got := find("gamma", 6, 64); got != int64(11) {
		t.Fatalf("offset is absolute; got %#v", got)
	}
	if got := find("alpha", 1, 64); got != int64(-1) {
		t.Fatalf("a match before the range start is not found; got %#v", got)
	}
	if got := find("", 4, 64); got != int64(4) {
		t.Fatalf("an empty pattern matches at the range start; got %#v", got)
	}
	if got := find("gamma", 0, 8); got != int64(-1) {
		t.Fatalf("a match past the range length is not found; got %#v", got)
	}
	if got := find("zzz", 0, 64); got != int64(-1) {
		t.Fatalf("absent pattern = %#v", got)
	}
	missing := path + "-missing"
	leafFsFault(t, "solum:inveni", LeafKindNotFound, missing, missing, "x", int64(0), int64(1))
	leafFsFault(t, "solum:inveni", LeafKindInvalidArgument, "", path, "x", int64(-1), int64(1))
}

func TestLeafFsReadLinesSplitsLikeRust(t *testing.T) {
	path := filepath.Join(t.TempDir(), "lines")
	cases := []struct {
		text string
		want []string
	}{
		{"one\ntwo\nthree\n", []string{"one", "two", "three"}},
		{"one\ntwo", []string{"one", "two"}},
		{"a\r\nb\r\n", []string{"a", "b"}},
		{"a\rb\n", []string{"a\rb"}},
		{"a\n\nb\n", []string{"a", "", "b"}},
		{"\n", []string{""}},
		{"", []string{}},
	}
	for _, c := range cases {
		leafFsWrite(t, path, []byte(c.text))
		for _, route := range []string{"solum:carpe", "solum:carpiet"} {
			got := leafFsOK(t, route, path)
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("%s(%q) = %#v, want %#v", route, c.text, got, c.want)
			}
		}
	}
	missing := path + "-missing"
	leafFsFault(t, "solum:carpe", LeafKindNotFound, missing, missing)
}

func TestLeafFsWriteFaults(t *testing.T) {
	dir := t.TempDir()
	noParent := filepath.Join(dir, "no", "such", "file")
	leafFsFault(t, "solum:scribe", LeafKindNotFound, noParent, noParent, "x")
	leafFsFault(t, "solum:funde", LeafKindNotFound, noParent, noParent, []byte("x"))
	leafFsFault(t, "solum:appone", LeafKindNotFound, noParent, noParent, "x")
	leafFsFault(t, "solum:scribe", LeafKindIsADirectory, dir, dir, "x")
	leafFsFault(t, "solum:funde", LeafKindIsADirectory, dir, dir, []byte("x"))
	leafFsFault(t, "solum:appone", LeafKindIsADirectory, dir, dir, "x")
	file := filepath.Join(dir, "file")
	leafFsWrite(t, file, []byte("x"))
	under := filepath.Join(file, "child")
	leafFsFault(t, "solum:scribe", LeafKindNotADirectory, under, under, "x")
}

func TestLeafFsWriteBytesExact(t *testing.T) {
	path := filepath.Join(t.TempDir(), "bytes")
	raw := []byte{0x00, 0xff, 0x10, 0xc3}
	leafFsOK(t, "solum:funde", path, raw)
	if got := leafFsRead(t, path); !bytes.Equal(got, raw) {
		t.Fatalf("funde wrote %v", got)
	}
	leafFsOK(t, "solum:funde", path, []interface{}{int64(1), int64(2), uint8(3)})
	if got := leafFsRead(t, path); !bytes.Equal(got, []byte{1, 2, 3}) {
		t.Fatalf("funde of an integer list wrote %v", got)
	}
	leafFsOK(t, "solum:funde", path, []byte{})
	if got := leafFsRead(t, path); len(got) != 0 {
		t.Fatalf("funde of no bytes wrote %v", got)
	}
}

func TestLeafFsAppendCreatesThenAppends(t *testing.T) {
	path := filepath.Join(t.TempDir(), "log")
	leafFsOK(t, "solum:appone", path, "one\n")
	leafFsOK(t, "solum:apponet", path, "two\n")
	if got := string(leafFsRead(t, path)); got != "one\ntwo\n" {
		t.Fatalf("append wrote %q", got)
	}
}

func TestLeafFsDurableReplaceTextAndBytes(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "target.bin")
	leafFsOK(t, "solum:funde", path, []byte("old"))
	leafFsOK(t, "solum:conde", path, "new-complete")
	if got := string(leafFsRead(t, path)); got != "new-complete" {
		t.Fatalf("text replace left %q", got)
	}
	leafFsOK(t, "solum:conde", path, []byte{0x00, 0xff, 0x10})
	if got := leafFsRead(t, path); !bytes.Equal(got, []byte{0x00, 0xff, 0x10}) {
		t.Fatalf("bytes replace left %v", got)
	}
	leafFsOK(t, "solum:conde", path, []interface{}{int64(7), int64(8)})
	if got := leafFsRead(t, path); !bytes.Equal(got, []byte{7, 8}) {
		t.Fatalf("integer-list replace left %v", got)
	}
	if got := leafFsNames(t, dir); !reflect.DeepEqual(got, []string{"target.bin"}) {
		t.Fatalf("a conde temporary survived: %v", got)
	}
	fresh := filepath.Join(dir, "fresh")
	leafFsOK(t, "solum:conde", fresh, "created")
	if got := string(leafFsRead(t, fresh)); got != "created" {
		t.Fatalf("conde of a new file wrote %q", got)
	}
}

func TestLeafFsDurableFailureLeavesOldFileIntact(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permission bits")
	}
	dir := t.TempDir()
	target := filepath.Join(dir, "target.bin")
	leafFsWrite(t, target, []byte("old-complete"))
	if err := os.Chmod(dir, 0o500); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(dir, 0o700)
	leafFsFault(t, "solum:conde", LeafKindPermission, target, target, "new")
	if err := os.Chmod(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if got := string(leafFsRead(t, target)); got != "old-complete" {
		t.Fatalf("failed replace changed the target to %q", got)
	}
	if got := leafFsNames(t, dir); !reflect.DeepEqual(got, []string{"target.bin"}) {
		t.Fatalf("failed replace left %v", got)
	}
}

func TestLeafFsDurableFailsBeforeReplacingWhenDirectoryUnreadable(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root ignores directory permission bits")
	}
	dir := t.TempDir()
	target := filepath.Join(dir, "target.bin")
	leafFsWrite(t, target, []byte("old-complete"))
	if err := os.Chmod(dir, 0o300); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(dir, 0o700)
	leafFsFault(t, "solum:conde", LeafKindPermission, target, target, "new")
	if err := os.Chmod(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	if got := string(leafFsRead(t, target)); got != "old-complete" {
		t.Fatalf("refusal arrived after the replace: %q", got)
	}
}

func TestLeafFsDurableDirectoryTargetErrorsAndLeavesNoTemporary(t *testing.T) {
	dir := t.TempDir()
	leafFsWrite(t, filepath.Join(dir, "sibling.bin"), []byte("sibling"))
	targetDir := filepath.Join(dir, "target-dir")
	if err := os.Mkdir(targetDir, 0o755); err != nil {
		t.Fatal(err)
	}
	_, fault := leafFsCall(t, "solum:conde", targetDir, []byte{1, 2, 3})
	if fault == nil || fault.Path != targetDir {
		t.Fatalf("a file cannot replace a directory; fault = %v", fault)
	}
	if got := leafFsNames(t, dir); !reflect.DeepEqual(got, []string{"sibling.bin", "target-dir"}) {
		t.Fatalf("entries after the refused replace: %v", got)
	}
}

func TestLeafFsDurableNeedsAFileName(t *testing.T) {
	leafFsFault(t, "solum:conde", LeafKindInvalidArgument, "", "/", "x")
	leafFsFault(t, "solum:conde", LeafKindInvalidArgument, "", "..", "x")
}

func TestLeafFsDurableMissingDirectoryIsNotFound(t *testing.T) {
	target := filepath.Join(t.TempDir(), "no", "dir", "f")
	leafFsFault(t, "solum:conde", LeafKindNotFound, target, target, "x")
}

func TestLeafFsPredicates(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "file")
	link := filepath.Join(dir, "link")
	dirLink := filepath.Join(dir, "dirlink")
	broken := filepath.Join(dir, "broken")
	missing := filepath.Join(dir, "missing")
	leafFsWrite(t, file, []byte("x"))
	for link, target := range map[string]string{link: file, dirLink: dir, broken: missing} {
		if err := os.Symlink(target, link); err != nil {
			t.Fatal(err)
		}
	}
	type row struct {
		path                                      string
		exists, isDir, regular, readable, symlink bool
	}
	rows := []row{
		{file, true, false, true, true, false},
		{dir, true, true, false, false, false},
		{link, true, false, true, true, true},
		{dirLink, true, true, false, false, true},
		{broken, false, false, false, false, true},
		{missing, false, false, false, false, false},
		{"", false, false, false, false, false},
	}
	for _, r := range rows {
		for _, route := range []string{"solum:exstat", "solum:exstabit"} {
			if got := leafFsOK(t, route, r.path); got != r.exists {
				t.Fatalf("%s(%q) = %v", route, r.path, got)
			}
		}
		if got := leafFsOK(t, "solum:directoriumne", r.path); got != r.isDir {
			t.Fatalf("directoriumne(%q) = %v", r.path, got)
		}
		if got := leafFsOK(t, "solum:regularene", r.path); got != r.regular {
			t.Fatalf("regularene(%q) = %v", r.path, got)
		}
		if got := leafFsOK(t, "solum:legibilene", r.path); got != r.readable {
			t.Fatalf("legibilene(%q) = %v", r.path, got)
		}
		if got := leafFsOK(t, "solum:vinculumne", r.path); got != r.symlink {
			t.Fatalf("vinculumne(%q) = %v", r.path, got)
		}
	}
}

func TestLeafFsUnreadableFileIsNotReadable(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root reads everything")
	}
	file := filepath.Join(t.TempDir(), "locked")
	leafFsWrite(t, file, []byte("x"))
	if err := os.Chmod(file, 0); err != nil {
		t.Fatal(err)
	}
	if got := leafFsOK(t, "solum:legibilene", file); got != false {
		t.Fatalf("legibilene of a mode-0 file = %v", got)
	}
	leafFsFault(t, "solum:lege", LeafKindPermission, file, file)
}

func TestLeafFsByteLengthAndMode(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target")
	link := filepath.Join(dir, "link")
	leafFsWrite(t, target, []byte("12345"))
	if err := os.Chmod(target, 0o640); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	if got := leafFsOK(t, "solum:mensura", target); got != int64(5) {
		t.Fatalf("mensura = %#v", got)
	}
	if got := leafFsOK(t, "solum:mensura", link); got != int64(5) {
		t.Fatalf("mensura must follow the symlink; got %#v", got)
	}
	if got := leafFsOK(t, "solum:modus", link); got != int64(0o640) {
		t.Fatalf("modus must follow the symlink; got %#o", got)
	}
	if err := syscall.Chmod(target, 0o4755); err != nil {
		t.Fatal(err)
	}
	if got := leafFsOK(t, "solum:modus", target); got != int64(0o4755) {
		t.Fatalf("modus must keep the setuid bit; got %#o", got)
	}
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:mensura", LeafKindNotFound, missing, missing)
	leafFsFault(t, "solum:modus", LeafKindNotFound, missing, missing)
}

func TestLeafFsStatusMap(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "stat")
	leafFsWrite(t, path, []byte("stat"))
	if err := os.Chmod(path, 0o644); err != nil {
		t.Fatal(err)
	}
	when := time.Unix(1_700_000_000, 0)
	if err := os.Chtimes(path, when, when); err != nil {
		t.Fatal(err)
	}
	for _, route := range []string{"solum:status", "solum:status_async"} {
		fields, ok := leafFsOK(t, route, path).(map[string]interface{})
		if !ok {
			t.Fatalf("%s did not answer a map", route)
		}
		want := map[string]interface{}{
			"mode":         int64(0o644),
			"link_count":   int64(1),
			"owner":        int64(os.Getuid()),
			"group":        int64(os.Getgid()),
			"byte_length":  int64(4),
			"modified":     int64(1_700_000_000_000),
			"is_directory": false,
			"is_symlink":   false,
		}
		if len(fields) != len(want) {
			t.Fatalf("%s fields = %v", route, fields)
		}
		for key, value := range want {
			if key == "group" {
				continue // a created file's group follows the directory on some hosts
			}
			if fields[key] != value {
				t.Fatalf("%s[%s] = %#v, want %#v", route, key, fields[key], value)
			}
		}
	}
	if got := leafFsOK(t, "solum:status", dir).(map[string]interface{})["is_directory"]; got != true {
		t.Fatalf("status of a directory is_directory = %v", got)
	}
}

func TestLeafFsStatusDoesNotFollowSymlinks(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target")
	link := filepath.Join(dir, "link")
	leafFsWrite(t, target, []byte("0123456789"))
	if err := os.Symlink(target, link); err != nil {
		t.Fatal(err)
	}
	fields := leafFsOK(t, "solum:status", link).(map[string]interface{})
	if fields["is_symlink"] != true || fields["is_directory"] != false {
		t.Fatalf("status of a symlink = %v", fields)
	}
	if fields["byte_length"] == int64(10) {
		t.Fatalf("status followed the symlink: %v", fields)
	}
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:status", LeafKindNotFound, missing, missing)
}

func TestLeafFsErrnoMapping(t *testing.T) {
	cases := map[syscall.Errno]string{
		syscall.ENOENT:       LeafKindNotFound,
		syscall.EPERM:        LeafKindPermission,
		syscall.EACCES:       LeafKindPermission,
		syscall.EEXIST:       LeafKindAlreadyExists,
		syscall.ENOTDIR:      LeafKindNotADirectory,
		syscall.EISDIR:       LeafKindIsADirectory,
		syscall.EINVAL:       LeafKindInvalidArgument,
		syscall.EPIPE:        LeafKindClosed,
		syscall.ETIMEDOUT:    LeafKindTimedOut,
		syscall.ECONNREFUSED: LeafKindConnectionRefused,
		syscall.ECONNRESET:   LeafKindConnectionReset,
		syscall.EADDRINUSE:   LeafKindAddrInUse,
		syscall.ENOTEMPTY:    LeafKindIo,
		syscall.EIO:          LeafKindIo,
	}
	for errno, kind := range cases {
		got := leafFsError(&os.PathError{Op: "x", Path: "/secret/text", Err: errno}, "p")
		if *got != (LeafError{Kind: kind, Path: "p"}) {
			t.Fatalf("%v maps to %+v, want {%s p}", errno, *got, kind)
		}
	}
	if leafFsError(nil, "p") != nil {
		t.Fatalf("a nil error is no fault")
	}
}

func TestLeafFsAppendBytesUnavailable(t *testing.T) {
	leafFsFault(t, "solum:apponet", LeafKindUnavailable, "", "x", []byte{0, 255})
}
