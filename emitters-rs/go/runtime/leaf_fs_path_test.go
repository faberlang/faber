package rt

import (
	"os"
	"path/filepath"
	"reflect"
	"sort"
	"strings"
	"testing"
	"time"
)

func TestLeafFsPathStrings(t *testing.T) {
	type row struct{ path, parent, name, ext string }
	rows := []row{
		{"a/b.fab", "a", "b.fab", ".fab"},
		{"alpha/beta/notes.txt", "alpha/beta", "notes.txt", ".txt"},
		{"a.tar.gz", "", "a.tar.gz", ".gz"},
		{"/a", "/", "a", ""},
		{"/", "", "", ""},
		{"", "", "", ""},
		{".", "", "", ""},
		{"..", "", "", ""},
		{"a/..", "a", "", ""},
		{"a/b/", "a", "b", ""},
		{"a//b", "a", "b", ""},
		{"a//b/c", "a//b", "c", ""},
		{"a/./b", "a", "b", ""},
		{"./a", ".", "a", ""},
		{"a/.", "", "a", ""},
		{".bashrc", "", ".bashrc", ""},
		{"dir/.bashrc", "dir", ".bashrc", ""},
		{"noext", "", "noext", ""},
		{"trailing.", "", "trailing.", "."},
	}
	for _, r := range rows {
		if got := leafFsOK(t, "solum:parens", r.path); got != r.parent {
			t.Errorf("parens(%q) = %q, want %q", r.path, got, r.parent)
		}
		if got := leafFsOK(t, "solum:nomen", r.path); got != r.name {
			t.Errorf("nomen(%q) = %q, want %q", r.path, got, r.name)
		}
		if got := leafFsOK(t, "solum:suffixum", r.path); got != r.ext {
			t.Errorf("suffixum(%q) = %q, want %q", r.path, got, r.ext)
		}
	}
}

func TestLeafFsJoin(t *testing.T) {
	cases := []struct {
		args []interface{}
		want string
	}{
		{[]interface{}{[]string{"alpha", "beta", "notes.txt"}}, "alpha/beta/notes.txt"},
		{[]interface{}{"alpha", "beta", "notes.txt"}, "alpha/beta/notes.txt"},
		{[]interface{}{[]interface{}{"alpha", "beta"}}, "alpha/beta"},
		{[]interface{}{[]string{"/tmp/", "x"}}, "/tmp/x"},
		{[]interface{}{[]string{"a", "/abs", "b"}}, "/abs/b"},
		{[]interface{}{[]string{"a", ""}}, "a/"},
		{[]interface{}{[]string{"", "a"}}, "a"},
		{[]interface{}{[]string{}}, ""},
		{[]interface{}{[]string{"only"}}, "only"},
	}
	for _, c := range cases {
		if got := leafFsOK(t, "solum:iunge", c.args...); got != c.want {
			t.Errorf("iunge(%#v) = %q, want %q", c.args, got, c.want)
		}
	}
	leafFsFault(t, "solum:iunge", LeafKindInvalidArgument, "", "a", int64(1))
	leafFsFault(t, "solum:iunge", LeafKindInvalidArgument, "", []interface{}{int64(1)})
}

func TestLeafFsResolve(t *testing.T) {
	relative := "faber-leaf-resolve-missing"
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if got := leafFsOK(t, "solum:absolve", relative); got != filepath.Join(cwd, relative) {
		t.Fatalf("a missing relative path joins onto the cwd; got %v", got)
	}
	absolute := "/no/such/faber-leaf/resolve"
	if got := leafFsOK(t, "solum:absolve", absolute); got != absolute {
		t.Fatalf("an absolute missing path is returned as-is; got %v", got)
	}
	dir := t.TempDir()
	real, err := filepath.EvalSymlinks(dir)
	if err != nil {
		t.Fatal(err)
	}
	link := filepath.Join(dir, "link")
	if err := os.Symlink(real, link); err != nil {
		t.Fatal(err)
	}
	if got := leafFsOK(t, "solum:absolve", link); got != real {
		t.Fatalf("an existing path resolves symlinks; got %v, want %v", got, real)
	}
}

func TestLeafFsHomeAndTemp(t *testing.T) {
	t.Setenv("HOME", "/home/faber-test")
	if got := leafFsOK(t, "solum:domus"); got != "/home/faber-test" {
		t.Fatalf("domus = %v", got)
	}
	os.Unsetenv("HOME")
	if got := leafFsOK(t, "solum:domus"); got != "/" {
		t.Fatalf("domus without HOME = %v", got)
	}
	temp, ok := leafFsOK(t, "solum:temporarium").(string)
	if !ok || temp == "" {
		t.Fatalf("temporarium = %#v", temp)
	}
	if temp != "/" && strings.HasSuffix(temp, "/") {
		t.Fatalf("temporarium has a trailing slash: %q", temp)
	}
	if canonical, err := filepath.EvalSymlinks(os.TempDir()); err == nil && temp != canonical {
		t.Fatalf("temporarium = %q, want canonical %q", temp, canonical)
	}
	t.Setenv("TMPDIR", t.TempDir()+"/")
	if got := leafFsOK(t, "solum:temporarium").(string); strings.HasSuffix(got, "/") {
		t.Fatalf("temporarium kept a trailing slash: %q", got)
	}
}

func TestLeafFsLinks(t *testing.T) {
	dir := t.TempDir()
	target := filepath.Join(dir, "target")
	link := filepath.Join(dir, "link")
	leafFsWrite(t, target, []byte("payload"))
	leafFsOK(t, "solum:vincula", target, link)
	if got := leafFsOK(t, "solum:vinculumne", link); got != true {
		t.Fatalf("vinculumne = %v", got)
	}
	for _, route := range []string{"solum:sequere", "solum:sequetur"} {
		if got := leafFsOK(t, route, link); got != target {
			t.Fatalf("%s = %v", route, got)
		}
	}
	if got := leafFsOK(t, "solum:lege", link); got != "payload" {
		t.Fatalf("reading through the link = %v", got)
	}
	leafFsFault(t, "solum:vincula", LeafKindAlreadyExists, link, target, link)
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:sequere", LeafKindNotFound, missing, missing)
	leafFsFault(t, "solum:sequere", LeafKindInvalidArgument, target, target)
	noParent := filepath.Join(dir, "no", "link")
	leafFsFault(t, "solum:vincula", LeafKindNotFound, noParent, target, noParent)
}

func TestLeafFsDelete(t *testing.T) {
	dir := t.TempDir()
	file := filepath.Join(dir, "file")
	link := filepath.Join(dir, "link")
	leafFsWrite(t, file, []byte("x"))
	if err := os.Symlink(file, link); err != nil {
		t.Fatal(err)
	}
	leafFsOK(t, "solum:dele", link)
	if _, err := os.Lstat(link); err == nil {
		t.Fatalf("the link survived")
	}
	if _, err := os.Stat(file); err != nil {
		t.Fatalf("deleting the link removed its target: %v", err)
	}
	leafFsOK(t, "solum:delet", file)
	leafFsFault(t, "solum:dele", LeafKindNotFound, file, file)
	sub := filepath.Join(dir, "sub")
	if err := os.Mkdir(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	leafFsFault(t, "solum:dele", LeafKindIsADirectory, sub, sub)
	dirLink := filepath.Join(dir, "dirlink")
	if err := os.Symlink(sub, dirLink); err != nil {
		t.Fatal(err)
	}
	leafFsOK(t, "solum:dele", dirLink)
	if _, err := os.Stat(sub); err != nil {
		t.Fatalf("deleting a directory link removed the directory: %v", err)
	}
}

func TestLeafFsCopy(t *testing.T) {
	dir := t.TempDir()
	source := filepath.Join(dir, "source")
	dest := filepath.Join(dir, "dest")
	leafFsWrite(t, source, []byte("copied-bytes"))
	if err := os.Chmod(source, 0o750); err != nil {
		t.Fatal(err)
	}
	leafFsOK(t, "solum:copy", source, dest)
	if got := string(leafFsRead(t, dest)); got != "copied-bytes" {
		t.Fatalf("copy wrote %q", got)
	}
	if info, err := os.Stat(dest); err != nil || info.Mode().Perm() != 0o750 {
		t.Fatalf("copy kept mode %v (%v), want 0750", info.Mode().Perm(), err)
	}
	leafFsWrite(t, source, []byte("v2"))
	leafFsOK(t, "solum:copy_async", source, dest)
	if got := string(leafFsRead(t, dest)); got != "v2" {
		t.Fatalf("copy over an existing file left %q", got)
	}
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:copy", LeafKindNotFound, missing, missing, dest)
	leafFsFault(t, "solum:copy", LeafKindInvalidArgument, dir, dir, dest)
	noParent := filepath.Join(dir, "no", "dest")
	leafFsFault(t, "solum:copy", LeafKindNotFound, source, source, noParent)
}

func TestLeafFsRename(t *testing.T) {
	dir := t.TempDir()
	source := filepath.Join(dir, "source")
	dest := filepath.Join(dir, "dest")
	leafFsWrite(t, source, []byte("moved"))
	leafFsOK(t, "solum:renomina", source, dest)
	if got := string(leafFsRead(t, dest)); got != "moved" {
		t.Fatalf("rename moved %q", got)
	}
	if _, err := os.Stat(source); err == nil {
		t.Fatalf("the source survived the rename")
	}
	leafFsFault(t, "solum:renominabit", LeafKindNotFound, source, source, dest)
	leafFsWrite(t, source, []byte("again"))
	leafFsOK(t, "solum:renominabit", source, dest)
	if got := string(leafFsRead(t, dest)); got != "again" {
		t.Fatalf("rename over an existing file left %q", got)
	}
	leafFsWrite(t, source, []byte("x"))
	sub := filepath.Join(dir, "sub")
	if err := os.Mkdir(sub, 0o755); err != nil {
		t.Fatal(err)
	}
	leafFsFault(t, "solum:renomina", LeafKindIsADirectory, source, source, sub)
}

func TestLeafFsTouchAdvancesMtimeWithoutTruncating(t *testing.T) {
	path := filepath.Join(t.TempDir(), "touch")
	leafFsWrite(t, path, []byte("content"))
	old := time.Unix(0, 0)
	if err := os.Chtimes(path, old, old); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0o444); err != nil {
		t.Fatal(err)
	}
	leafFsOK(t, "solum:tange", path)
	info, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if !info.ModTime().After(old.Add(time.Hour)) {
		t.Fatalf("touch must advance mtime; got %v", info.ModTime())
	}
	if got := string(leafFsRead(t, path)); got != "content" {
		t.Fatalf("touch changed the content to %q", got)
	}
}

func TestLeafFsTouchCreatesMissingFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "created")
	leafFsOK(t, "solum:tanget", path)
	if got := leafFsRead(t, path); len(got) != 0 {
		t.Fatalf("touch created %v", got)
	}
	noParent := filepath.Join(dir, "no", "such")
	leafFsFault(t, "solum:tange", LeafKindNotFound, noParent, noParent)
}

func TestLeafFsSetMode(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "file")
	leafFsWrite(t, path, []byte("x"))
	leafFsOK(t, "solum:modum", path, int64(0o600))
	if got := leafFsOK(t, "solum:modus", path); got != int64(0o600) {
		t.Fatalf("modus after modum = %#o", got)
	}
	leafFsOK(t, "solum:modum", path, int64(0o4755))
	if got := leafFsOK(t, "solum:modus", path); got != int64(0o4755) {
		t.Fatalf("modum must set raw mode bits; modus = %#o", got)
	}
	leafFsFault(t, "solum:modum", LeafKindInvalidArgument, "", path, int64(-1))
	leafFsFault(t, "solum:modum", LeafKindInvalidArgument, "", path, int64(1)<<32)
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:modum", LeafKindNotFound, missing, missing, int64(0o644))
}

func TestLeafFsCreateDir(t *testing.T) {
	dir := t.TempDir()
	nested := filepath.Join(dir, "a", "b", "c")
	leafFsOK(t, "solum:crea", nested)
	if got := leafFsOK(t, "solum:directoriumne", nested); got != true {
		t.Fatalf("crea did not make the directory")
	}
	leafFsOK(t, "solum:creabit", nested)
	leafFsOK(t, "solum:crea", nested+"/")
	leafFsOK(t, "solum:crea", "")
	file := filepath.Join(dir, "file")
	leafFsWrite(t, file, []byte("x"))
	leafFsFault(t, "solum:crea", LeafKindAlreadyExists, file, file)
	under := filepath.Join(file, "child")
	leafFsFault(t, "solum:crea", LeafKindNotADirectory, under, under)
}

func TestLeafFsListDir(t *testing.T) {
	dir := t.TempDir()
	leafFsWrite(t, filepath.Join(dir, "b.txt"), nil)
	leafFsWrite(t, filepath.Join(dir, "a.txt"), nil)
	if err := os.Mkdir(filepath.Join(dir, "sub"), 0o755); err != nil {
		t.Fatal(err)
	}
	for _, route := range []string{"solum:enumera", "solum:enumerabit"} {
		got := leafFsOK(t, route, dir).([]string)
		sort.Strings(got)
		if want := []string{"a.txt", "b.txt", "sub"}; !reflect.DeepEqual(got, want) {
			t.Fatalf("%s = %v, want %v", route, got, want)
		}
	}
	empty := filepath.Join(dir, "sub")
	if got := leafFsOK(t, "solum:enumera", empty); !reflect.DeepEqual(got, []string{}) {
		t.Fatalf("enumera of an empty directory = %#v", got)
	}
	file := filepath.Join(dir, "a.txt")
	leafFsFault(t, "solum:enumera", LeafKindNotADirectory, file, file)
	missing := filepath.Join(dir, "missing")
	leafFsFault(t, "solum:enumera", LeafKindNotFound, missing, missing)
}

func TestLeafFsRemoveTree(t *testing.T) {
	dir := t.TempDir()
	tree := filepath.Join(dir, "tree")
	leafFsOK(t, "solum:crea", filepath.Join(tree, "deep", "er"))
	leafFsWrite(t, filepath.Join(tree, "deep", "er", "f"), []byte("x"))
	leafFsOK(t, "solum:amputa", tree)
	if got := leafFsOK(t, "solum:exstat", tree); got != false {
		t.Fatalf("amputa left the tree")
	}
	leafFsFault(t, "solum:amputa", LeafKindNotFound, tree, tree)
	leafFsFault(t, "solum:amputabit", LeafKindNotFound, tree, tree)
	file := filepath.Join(dir, "file")
	leafFsWrite(t, file, []byte("x"))
	leafFsFault(t, "solum:amputa", LeafKindNotADirectory, file, file)
	keep := filepath.Join(dir, "keep")
	leafFsOK(t, "solum:crea", keep)
	link := filepath.Join(dir, "link")
	if err := os.Symlink(keep, link); err != nil {
		t.Fatal(err)
	}
	leafFsOK(t, "solum:amputabit", link)
	if _, err := os.Lstat(link); err == nil {
		t.Fatalf("the link survived")
	}
	if got := leafFsOK(t, "solum:directoriumne", keep); got != true {
		t.Fatalf("amputa of a link removed the linked directory")
	}
}
