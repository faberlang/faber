package main

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"time"
)

const maxDiagnosticBytes = 64 << 10

// CConfig configures the persistent C check worker.
type CConfig struct {
	IncludeDir  string
	PCHPath     string
	Sysroot     string
	ResourceDir string
	ClangBin    string
	Slots       int
}

type resolvedCConfig struct {
	includeDir  string
	pchPath     string
	sysroot     string
	resourceDir string
	clangBin    string
	ownsPCHDir  string
	pchInfo     os.FileInfo
	hasPCH      bool
}

func resolveCConfig(cfg CConfig) (resolvedCConfig, error) {
	clangBin := cfg.ClangBin
	if clangBin == "" {
		found, err := exec.LookPath("clang")
		if err != nil {
			return resolvedCConfig{}, fmt.Errorf("clang not found: %w", err)
		}
		clangBin = found
	}
	res := resolvedCConfig{
		clangBin:    clangBin,
		includeDir:  cfg.IncludeDir,
		pchPath:     cfg.PCHPath,
		sysroot:     cfg.Sysroot,
		resourceDir: cfg.ResourceDir,
	}
	if res.includeDir != "" {
		abs, err := filepath.Abs(res.includeDir)
		if err != nil {
			return resolvedCConfig{}, err
		}
		if _, err := os.Stat(abs); err != nil {
			return resolvedCConfig{}, fmt.Errorf("c include dir %q: %w", abs, err)
		}
		res.includeDir = abs
	}
	if res.resourceDir == "" {
		if out, err := exec.Command(clangBin, "-print-resource-dir").Output(); err == nil {
			res.resourceDir = strings.TrimSpace(string(out))
		}
	}
	if res.sysroot == "" {
		res.sysroot = detectSysroot()
	}
	if res.pchPath != "" {
		abs, err := filepath.Abs(res.pchPath)
		if err != nil {
			return resolvedCConfig{}, err
		}
		info, err := os.Stat(abs)
		if err != nil {
			return resolvedCConfig{}, fmt.Errorf("c pch %q: %w", abs, err)
		}
		res.pchPath = abs
		res.pchInfo = info
		res.hasPCH = true
	} else if res.includeDir != "" {
		header := filepath.Join(res.includeDir, "faber.h")
		if _, err := os.Stat(header); err == nil {
			tmpDir, err := os.MkdirTemp("", "faber-c-pch-*")
			if err != nil {
				return resolvedCConfig{}, err
			}
			pchOut := filepath.Join(tmpDir, "faber.h.pch")
			if err := buildFaberPCH(clangBin, res.includeDir, header, res.sysroot, res.resourceDir, pchOut); err == nil {
				if info, err := os.Stat(pchOut); err == nil {
					res.pchPath = pchOut
					res.pchInfo = info
					res.hasPCH = true
					res.ownsPCHDir = tmpDir
				} else {
					_ = os.RemoveAll(tmpDir)
				}
			} else {
				_ = os.RemoveAll(tmpDir)
			}
		}
	}
	return res, nil
}

func (r *resolvedCConfig) cleanup() {
	if r.ownsPCHDir != "" {
		_ = os.RemoveAll(r.ownsPCHDir)
		r.ownsPCHDir = ""
	}
}

func (r *resolvedCConfig) pchValid() error {
	if !r.hasPCH {
		return nil
	}
	cur, err := os.Stat(r.pchPath)
	if err != nil {
		return fmt.Errorf("PCH disappeared: %w", err)
	}
	if !os.SameFile(r.pchInfo, cur) || r.pchInfo.Size() != cur.Size() || !r.pchInfo.ModTime().Equal(cur.ModTime()) {
		return fmt.Errorf("PCH changed on disk; restart worker")
	}
	return nil
}

func detectSysroot() string {
	if runtime.GOOS == "darwin" {
		if out, err := exec.Command("xcrun", "--show-sdk-path").Output(); err == nil {
			if s := strings.TrimSpace(string(out)); s != "" {
				return s
			}
		}
	}
	if _, err := os.Stat("/"); err == nil {
		return "/"
	}
	return ""
}

func buildFaberPCH(clangBin, includeDir, header, sysroot, resourceDir, outPath string) error {
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	args := []string{"-O0", "-pthread", "-I", includeDir}
	if sysroot != "" {
		args = append(args, "-isysroot", sysroot)
	}
	if resourceDir != "" {
		args = append(args, "-resource-dir", resourceDir)
	}
	args = append(args, "-x", "c-header", header, "-o", outPath)
	cmd := exec.CommandContext(ctx, clangBin, args...)
	if out, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("build PCH: %v: %s", err, strings.TrimSpace(string(out)))
	}
	return nil
}

func truncateDiagnostic(s string) string {
	if len(s) <= maxDiagnosticBytes {
		return s
	}
	return s[:maxDiagnosticBytes] + "\n[diagnostic truncated]"
}

func safeRelPath(raw string) (string, error) {
	cleaned := filepath.Clean(filepath.FromSlash(raw))
	if filepath.IsAbs(cleaned) || cleaned == ".." || strings.HasPrefix(cleaned, ".."+string(filepath.Separator)) || cleaned == "." {
		return "", fmt.Errorf("unsafe artifact path %q", raw)
	}
	return cleaned, nil
}

func splitCFiles(req TargetJobRequest) (tus []ArtifactFile, headers []ArtifactFile, err error) {
	for _, f := range req.Files {
		rel, err := safeRelPath(f.Path)
		if err != nil {
			return nil, nil, err
		}
		nf := ArtifactFile{Path: rel, Content: f.Content}
		switch strings.ToLower(filepath.Ext(rel)) {
		case ".c":
			tus = append(tus, nf)
		case ".h":
			headers = append(headers, nf)
		}
	}
	if len(tus) == 0 && len(req.Files) > 0 {
		// Fallback for single-file requests whose entry path omits .c.
		rel, err := safeRelPath(req.Files[0].Path)
		if err != nil {
			return nil, nil, err
		}
		tus = append(tus, ArtifactFile{Path: rel, Content: req.Files[0].Content})
	}
	return tus, headers, nil
}

func (r *resolvedCConfig) commonArgs() []string {
	args := []string{"-x", "c", "-O0", "-pthread"}
	if r.includeDir != "" {
		args = append(args, "-I", r.includeDir)
	}
	if r.hasPCH {
		args = append(args, "-include-pch", r.pchPath)
	}
	if r.sysroot != "" {
		args = append(args, "-isysroot", r.sysroot)
	}
	if r.resourceDir != "" {
		args = append(args, "-resource-dir", r.resourceDir)
	}
	return args
}

func containsNul(b []byte) bool {
	for _, c := range b {
		if c == 0 {
			return true
		}
	}
	return false
}
