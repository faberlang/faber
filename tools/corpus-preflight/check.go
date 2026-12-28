package main

import (
	stdcontext "context"
	"encoding/json"
	"fmt"
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"go/version"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

type goContext struct {
	imports types.Importer
	err     error
	missing *string
	sizes   types.Sizes
}
type trackingImporter struct {
	inner   types.Importer
	missing *string
}

func (i trackingImporter) Import(path string) (*types.Package, error) {
	pkg, err := i.inner.Import(path)
	if err != nil {
		*i.missing = path
	}
	return pkg, err
}

type checker struct {
	clang      *clangChecker
	goContexts map[context]*goContext
}

func newChecker() *checker { return &checker{clang: newClang(), goContexts: map[context]*goContext{}} }
func (c *checker) close()  { c.clang.close() }
func (c *checker) check(r request) response {
	switch r.Language {
	case "c":
		return c.clang.check(r)
	case "go":
		return c.checkGo(r)
	default:
		return answer(r.ID, "unavailable", "unsupported language")
	}
}
func loadGoContext(ctx context) *goContext {
	g := &goContext{}
	g.missing = new(string)
	g.sizes = types.SizesFor("gc", ctx.GoArch)
	if g.sizes == nil {
		g.err = fmt.Errorf("unsupported gc GOARCH %q", ctx.GoArch)
		return g
	}
	if !filepath.IsAbs(ctx.RuntimeDir) || !version.IsValid(ctx.GoVersion) {
		g.err = fmt.Errorf("absolute runtime_dir and go_version are required")
		return g
	}
	if version.IsValid(runtime.Version()) && version.Compare(ctx.GoVersion, runtime.Version()) > 0 {
		g.err = fmt.Errorf("go_version exceeds the helper's Go toolchain")
		return g
	}
	mod, err := os.ReadFile(filepath.Join(ctx.RuntimeDir, "go.mod"))
	if err != nil {
		g.err = err
		return g
	}
	if !strings.Contains("\n"+string(mod)+"\n", "\nmodule faber/rt\n") && !strings.Contains("\n"+string(mod)+"\n", "\nmodule faber/rt\r\n") {
		g.err = fmt.Errorf("runtime_dir must be the faber/rt module")
		return g
	}
	deadline, cancel := stdcontext.WithTimeout(stdcontext.Background(), 45*time.Second)
	defer cancel()
	cmd := exec.CommandContext(deadline, "go", "list", "-compiler=gc", "-deps", "-export", "-json=ImportPath,Export", "std", "./...")
	cmd.Dir = ctx.RuntimeDir
	cmd.Env = append(os.Environ(), "GOARCH="+ctx.GoArch)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err = cmd.Run(); err != nil {
		g.err = fmt.Errorf("go list: %v: %s", err, stderr.String())
		return g
	}
	exports := map[string]string{}
	dec := json.NewDecoder(strings.NewReader(stdout.String()))
	for {
		var pkg struct{ ImportPath, Export string }
		err = dec.Decode(&pkg)
		if err == io.EOF {
			break
		}
		if err != nil {
			g.err = err
			return g
		}
		if pkg.Export != "" {
			exports[pkg.ImportPath] = pkg.Export
		}
	}
	inner := importer.ForCompiler(token.NewFileSet(), "gc", func(path string) (io.ReadCloser, error) {
		file, ok := exports[path]
		if !ok {
			*g.missing = path
			return nil, fmt.Errorf("no export data for %s", path)
		}
		f, err := os.Open(file)
		if err != nil {
			*g.missing = path
		}
		return f, err
	})
	g.imports = trackingImporter{inner: inner, missing: g.missing}
	return g
}
func (c *checker) checkGo(r request) response {
	g, ok := c.goContexts[r.Context]
	if !ok {
		g = loadGoContext(r.Context)
		c.goContexts[r.Context] = g
	}
	if g.err != nil {
		return answer(r.ID, "unavailable", g.err.Error())
	}
	files := token.NewFileSet()
	f, err := parser.ParseFile(files, "main.go", *r.Source, parser.AllErrors|parser.SkipObjectResolution)
	if err != nil {
		return answer(r.ID, "rejected", err.Error())
	}
	*g.missing = ""
	var diagnostics strings.Builder
	cfg := types.Config{Importer: g.imports, Sizes: g.sizes, GoVersion: r.Context.GoVersion, Error: func(err error) {
		if diagnostics.Len() < maxDiagnostic {
			message := err.Error()
			remaining := maxDiagnostic - diagnostics.Len()
			if len(message) > remaining {
				message = message[:remaining]
			}
			diagnostics.WriteString(message)
			if diagnostics.Len() < maxDiagnostic {
				diagnostics.WriteByte('\n')
			}
		}
	}}
	_, err = cfg.Check("preflight.local", files, []*ast.File{f}, nil)
	if *g.missing != "" {
		return answer(r.ID, "unavailable", diagnostics.String())
	}
	if err != nil {
		return answer(r.ID, "rejected", diagnostics.String())
	}
	return answer(r.ID, "accepted", diagnostics.String())
}
