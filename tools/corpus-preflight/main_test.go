package main

import (
	"bytes"
	"encoding/json"
	"go/importer"
	"go/token"
	"go/types"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestProtocol(t *testing.T) {
	input := "{broken}\n" + strings.Repeat("x", maxRequest+1) + "\n" + `{"version":1,"id":"next","language":"unknown","source":"","context":{}}` + "\n"
	var out bytes.Buffer
	if err := serve(strings.NewReader(input), &out); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(out.String()), "\n")
	if len(lines) != 3 {
		t.Fatalf("responses: %d", len(lines))
	}
	for i, line := range lines {
		var r response
		if err := json.Unmarshal([]byte(line), &r); err != nil || r.Status != "unavailable" {
			t.Fatalf("response %d: %s (%v)", i, line, err)
		}
		if i == 2 && r.ID != "next" {
			t.Fatal(r)
		}
	}
}
func TestResidentChecks(t *testing.T) {
	llvm, err := exec.Command("llvm-config", "--bindir").Output()
	if err != nil {
		t.Skip("llvm-config unavailable")
	}
	clang := filepath.Join(strings.TrimSpace(string(llvm)), "clang")
	dir := t.TempDir()
	header := filepath.Join(dir, "header.h")
	pch := filepath.Join(dir, "header.pch")
	if err := os.WriteFile(header, []byte("typedef int number;\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if out, err := exec.Command(clang, "-O0", "-pthread", "-I", dir, "-x", "c-header", header, "-o", pch).CombinedOutput(); err != nil {
		t.Fatalf("PCH: %v %s", err, out)
	}
	resource, err := exec.Command(clang, "-print-resource-dir").Output()
	if err != nil {
		t.Fatal(err)
	}
	sysroot := "/"
	if output, err := exec.Command("xcrun", "--show-sdk-path").Output(); err == nil {
		sysroot = strings.TrimSpace(string(output))
	}
	runtimeDir, err := filepath.Abs("../../emitters-rs/go/runtime")
	if err != nil {
		t.Fatal(err)
	}
	contexts := map[string]context{"c": {PCH: pch, IncludeDir: dir, Sysroot: sysroot, ResourceDir: strings.TrimSpace(string(resource))}, "go": {RuntimeDir: runtimeDir, GoVersion: "go1.22", GoArch: runtime.GOARCH}}
	sources := map[string][]string{"c": {"number f(void) { return 1; }", "number f(void) { return unknown; }", "number f(void) { return 2; }"}, "go": {"package p\nimport _ \"faber/rt\"\nvar _ = 1", "package p\nvar _ = missing", "package p\nvar _ = 2"}}
	c := newChecker()
	defer c.close()
	var requests bytes.Buffer
	encoder := json.NewEncoder(&requests)
	for _, language := range []string{"c", "go"} {
		for i, source := range sources[language] {
			got := c.check(request{ID: "test", Language: language, Source: &source, Context: contexts[language]})
			want := "accepted"
			if i == 1 {
				want = "rejected"
			}
			if got.Status != want {
				t.Fatalf("%s %d: %+v", language, i, got)
			}
			if err := encoder.Encode(request{Version: 1, ID: language, Language: language, Source: &source, Context: contexts[language]}); err != nil {
				t.Fatal(err)
			}
		}
	}
	var output bytes.Buffer
	if err := serve(&requests, &output); err != nil {
		t.Fatal(err)
	}
	decoder := json.NewDecoder(&output)
	for _, language := range []string{"c", "go"} {
		for i := 0; i < 3; i++ {
			var got response
			if err := decoder.Decode(&got); err != nil {
				t.Fatal(err)
			}
			want := "accepted"
			if i == 1 {
				want = "rejected"
			}
			if got.ID != language || got.Status != want {
				t.Fatalf("service %s %d: %+v", language, i, got)
			}
		}
	}
	for _, language := range []string{"c", "go"} {
		for i, source := range sources[language] {
			if language == "go" && i == 0 {
				source = "package p\nvar _ = 1"
			}
			got := c.check(request{ID: "cli", Language: language, Source: &source, Context: contexts[language]})
			file := filepath.Join(dir, "case."+language)
			if err := os.WriteFile(file, []byte(source), 0600); err != nil {
				t.Fatal(err)
			}
			var cmd *exec.Cmd
			if language == "c" {
				ctx := contexts["c"]
				cmd = exec.Command(clang, "-O0", "-pthread", "-I", ctx.IncludeDir, "-include-pch", ctx.PCH, "-isysroot", ctx.Sysroot, "-resource-dir", ctx.ResourceDir, "-fsyntax-only", file)
			} else {
				cmd = exec.Command("go", "tool", "compile", "-o", filepath.Join(dir, "case.o"), file)
			}
			err := cmd.Run()
			if (err == nil) != (got.Status == "accepted") || got.Status == "unavailable" {
				t.Fatalf("%s CLI case %d: %v; checker: %+v", language, i, err, got)
			}
		}
	}
	missing := "package p\nimport _ \"example.invalid/not-present\""
	if got := c.check(request{ID: "missing", Language: "go", Source: &missing, Context: contexts["go"]}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	missingHeader := "#include <missing-preflight-header.h>\n"
	if got := c.check(request{ID: "missing-header", Language: "c", Source: &missingHeader, Context: contexts["c"]}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	missingRuntime := contexts["go"]
	missingRuntime.RuntimeDir = filepath.Join(dir, "missing-runtime")
	if got := c.check(request{ID: "missing-runtime", Language: "go", Source: &missing, Context: missingRuntime}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	bad := contexts["c"]
	bad.PCH = filepath.Join(dir, "missing.pch")
	empty := ""
	if got := c.check(request{ID: "bad", Language: "c", Source: &empty, Context: bad}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	bad.PCH = filepath.Join(dir, "invalid.pch")
	if err := os.WriteFile(bad.PCH, []byte("invalid"), 0600); err != nil {
		t.Fatal(err)
	}
	if got := c.check(request{ID: "bad", Language: "c", Source: &empty, Context: bad}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	if err := os.WriteFile(pch, []byte("changed"), 0600); err != nil {
		t.Fatal(err)
	}
	if got := c.check(request{ID: "changed", Language: "c", Source: &empty, Context: contexts["c"]}); got.Status != "unavailable" {
		t.Fatal(got)
	}
	badGo := contexts["go"]
	badGo.GoVersion = "go999.0"
	if got := c.check(request{ID: "version", Language: "go", Source: &empty, Context: badGo}); got.Status != "unavailable" {
		t.Fatal(got)
	}
}

func TestCorruptExportUnavailable(t *testing.T) {
	missing := ""
	inner := importer.ForCompiler(token.NewFileSet(), "gc", func(string) (io.ReadCloser, error) { return io.NopCloser(strings.NewReader("corrupt")), nil })
	imp := trackingImporter{inner: inner, missing: &missing}
	if _, err := imp.Import("broken"); err == nil || missing != "broken" {
		t.Fatalf("error=%v missing=%q", err, missing)
	}
}

func TestGoArchitectureSizes(t *testing.T) {
	checker := newChecker()
	defer checker.close()
	ctx := context{GoVersion: "go1.22", GoArch: "386"}
	missing := ""
	checker.goContexts[ctx] = &goContext{sizes: types.SizesFor("gc", ctx.GoArch), missing: &missing}
	source := "package p\nconst n int = 1 << 32\n"
	got := checker.check(request{ID: "overflow", Language: "go", Source: &source, Context: ctx})
	dir := t.TempDir()
	file := filepath.Join(dir, "overflow.go")
	if err := os.WriteFile(file, []byte(source), 0600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("go", "tool", "compile", "-o", filepath.Join(dir, "overflow.o"), file)
	cmd.Env = append(os.Environ(), "GOOS=linux", "GOARCH=386")
	if err := cmd.Run(); err == nil || got.Status != "rejected" {
		t.Fatalf("compiler=%v checker=%+v", err, got)
	}
	invalid := loadGoContext(context{GoArch: "not-an-architecture"})
	if invalid.err == nil {
		t.Fatal("unsupported GOARCH accepted")
	}
}

func TestIdentityRequest(t *testing.T) {
	var out bytes.Buffer
	if err := serve(strings.NewReader("{\"version\":1,\"id\":\"identity\",\"language\":\"identity\",\"source\":\"\",\"context\":{}}\n"), &out); err != nil {
		t.Fatal(err)
	}
	var r response
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatal(err)
	}
	if r.ID != "identity" || r.Status != "identity" || r.Identity == nil || r.Identity.ClangVersion == "" || r.Identity.ClangTarget == "" || r.Identity.GoVersion != runtime.Version() || r.Identity.GoOS != runtime.GOOS || r.Identity.GoArch != runtime.GOARCH {
		t.Fatalf("identity: %+v", r)
	}
}
