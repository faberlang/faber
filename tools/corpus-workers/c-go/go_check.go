package main

import (
	"context"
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
	"path"
	"path/filepath"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

// GoConfig configures the persistent go/types check worker.
type GoConfig struct {
	RuntimeDir string
	GoVersion  string
	GoArch     string
}

// GoChecker type-checks single-file and multi-file Go packages with a cached
// `go list -deps -export` importer for `std` and `faber/rt`.
type GoChecker struct {
	runtimeDir  string
	goVersion   string
	goArch      string
	sizes       types.Sizes
	exports     map[string]string
	toolchainID    string
	cacheMu        sync.Mutex
	sharedFset     *token.FileSet
	sharedImporter types.Importer
	pkgCache       map[string]*types.Package
}

func normalizeGoVersion(v string) string {
	if v == "" {
		v = runtime.Version()
	}
	if version.IsValid(v) {
		return version.Lang(v)
	}
	return "go1.22"
}

func newGoChecker(cfg GoConfig) (*GoChecker, error) {
	goArch := cfg.GoArch
	if goArch == "" {
		goArch = runtime.GOARCH
	}
	sizes := types.SizesFor("gc", goArch)
	if sizes == nil {
		return nil, fmt.Errorf("unsupported gc GOARCH %q", goArch)
	}
	goVer := normalizeGoVersion(cfg.GoVersion)
	if version.IsValid(runtime.Version()) && version.Compare(goVer, runtime.Version()) > 0 {
		return nil, fmt.Errorf("go_version %q exceeds toolchain %q", goVer, runtime.Version())
	}

	g := &GoChecker{
		goVersion:   goVer,
		goArch:      goArch,
		sizes:       sizes,
		exports:     make(map[string]string),
		sharedFset:  token.NewFileSet(),
		pkgCache:    make(map[string]*types.Package),
		toolchainID: fmt.Sprintf("go-types:%s/%s", runtime.Version(), goArch),
	}
	g.sharedImporter = importer.ForCompiler(g.sharedFset, "gc", func(importPath string) (io.ReadCloser, error) {
		file, ok := g.exports[importPath]
		if !ok {
			return nil, fmt.Errorf("no export data for %s", importPath)
		}
		return os.Open(file)
	})

	listDir := ""
	patterns := []string{"std"}
	if cfg.RuntimeDir != "" {
		abs, err := filepath.Abs(cfg.RuntimeDir)
		if err != nil {
			return nil, err
		}
		mod, err := os.ReadFile(filepath.Join(abs, "go.mod"))
		if err != nil {
			return nil, fmt.Errorf("read go runtime go.mod: %w", err)
		}
		modText := "\n" + string(mod) + "\n"
		if !strings.Contains(modText, "\nmodule faber/rt\n") && !strings.Contains(modText, "\nmodule faber/rt\r\n") {
			return nil, fmt.Errorf("runtime_dir %q must be the faber/rt module", abs)
		}
		g.runtimeDir = abs
		listDir = abs
		patterns = []string{"std", "./..."}
	}

	if err := g.loadExports(listDir, patterns); err != nil {
		return nil, err
	}
	return g, nil
}

func (g *GoChecker) loadExports(dir string, patterns []string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 45*time.Second)
	defer cancel()
	args := append([]string{"list", "-compiler=gc", "-deps", "-export", "-json=ImportPath,Export"}, patterns...)
	cmd := exec.CommandContext(ctx, "go", args...)
	if dir != "" {
		cmd.Dir = dir
	}
	cmd.Env = append(os.Environ(), "GOARCH="+g.goArch)
	var stdout, stderr strings.Builder
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Run(); err != nil {
		return fmt.Errorf("go list: %v: %s", err, strings.TrimSpace(stderr.String()))
	}
	dec := json.NewDecoder(strings.NewReader(stdout.String()))
	for {
		var pkg struct{ ImportPath, Export string }
		err := dec.Decode(&pkg)
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		if pkg.Export != "" {
			g.exports[pkg.ImportPath] = pkg.Export
		}
	}
	return nil
}

func (g *GoChecker) Capabilities() []TargetCapability {
	return []TargetCapability{{
		Target:          "go",
		Tiers:           []string{"check"},
		ToolchainID:     g.toolchainID,
		MaxPayloadBytes: MaxPayloadBytes,
	}}
}

// perCallImporter shares one gcimporter and cached read-only external packages safely across
// goroutines so every job sees canonical *types.Package identities, while isolating
// missing-package tracking and local sub-packages per job.
type perCallImporter struct {
	g       *GoChecker
	local   map[string]*types.Package
	missing string
}

func (i *perCallImporter) Import(importPath string) (*types.Package, error) {
	if p, ok := i.local[importPath]; ok {
		return p, nil
	}
	i.g.cacheMu.Lock()
	defer i.g.cacheMu.Unlock()
	if p, ok := i.g.pkgCache[importPath]; ok {
		return p, nil
	}
	pkg, err := i.g.sharedImporter.Import(importPath)
	if err != nil {
		i.missing = importPath
		return nil, err
	}
	i.g.pkgCache[importPath] = pkg
	return pkg, nil
}

func (g *GoChecker) newCallImporter(local map[string]*types.Package) *perCallImporter {
	return &perCallImporter{g: g, local: local}
}

func (g *GoChecker) Check(_ context.Context, req TargetJobRequest) TargetJobResponse {
	start := time.Now()
	groups := make(map[string][]ArtifactFile)
	for _, f := range req.Files {
		rel, err := safeRelPath(f.Path)
		if err != nil {
			return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
		}
		if strings.ToLower(filepath.Ext(rel)) != ".go" {
			continue
		}
		dir := path.Dir(filepath.ToSlash(rel))
		groups[dir] = append(groups[dir], ArtifactFile{Path: rel, Content: f.Content})
	}
	if len(groups) == 0 {
		return errResponse(req.JobID, "check", "no Go source files in request", uint64(time.Since(start).Milliseconds()))
	}

	dirs := make([]string, 0, len(groups))
	for d := range groups {
		dirs = append(dirs, d)
	}
	sort.Slice(dirs, func(i, j int) bool {
		// Check deeper packages before root "." so local imports resolve cleanly if needed.
		di := strings.Count(dirs[i], "/")
		dj := strings.Count(dirs[j], "/")
		if dirs[i] == "." {
			di = -1
		}
		if dirs[j] == "." {
			dj = -1
		}
		if di != dj {
			return di > dj
		}
		return dirs[i] < dirs[j]
	})

	fset := token.NewFileSet()
	localPkgs := make(map[string]*types.Package)
	var diags strings.Builder
	appendDiag := func(msg string) {
		if diags.Len() >= maxDiagnosticBytes {
			return
		}
		rem := maxDiagnosticBytes - diags.Len()
		if len(msg) > rem {
			msg = msg[:rem]
		}
		diags.WriteString(msg)
		if diags.Len() < maxDiagnosticBytes {
			diags.WriteByte('\n')
		}
	}

	rejected := false
	for _, dir := range dirs {
		files := groups[dir]
		sort.Slice(files, func(i, j int) bool { return files[i].Path < files[j].Path })
		parsed := make([]*ast.File, 0, len(files))
		pkgName := ""
		for _, f := range files {
			af, err := parser.ParseFile(fset, f.Path, f.Content.RawBytes(), parser.AllErrors|parser.SkipObjectResolution)
			if err != nil {
				rejected = true
				appendDiag(err.Error())
			}
			if af != nil {
				if pkgName == "" && af.Name != nil {
					pkgName = af.Name.Name
				}
				parsed = append(parsed, af)
			}
		}
		if len(parsed) == 0 {
			continue
		}
		importPath := "preflight.local"
		if dir != "." {
			importPath = "preflight.local/" + dir
		}
		imp := g.newCallImporter(localPkgs)
		cfg := types.Config{
			Importer:  imp,
			Sizes:     g.sizes,
			GoVersion: g.goVersion,
			Error: func(err error) {
				appendDiag(err.Error())
			},
		}
		pkg, err := cfg.Check(importPath, fset, parsed, nil)
		if err != nil {
			rejected = true
			if diags.Len() == 0 {
				appendDiag(err.Error())
			}
		}
		if pkg != nil {
			localPkgs[importPath] = pkg
			if dir != "." && pkgName != "" {
				localPkgs[pkgName] = pkg
			}
		}
	}

	elapsed := uint64(time.Since(start).Milliseconds())
	if rejected {
		return errResponse(req.JobID, "check", truncateDiagnostic(diags.String()), elapsed)
	}
	resp := okResponse(req.JobID, "check", elapsed)
	resp.Diagnostics = truncateDiagnostic(diags.String())
	return resp
}
