//go:build !cgo || !libclang

package main

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// CChecker checks emitted C using `clang -fsyntax-only` when built without `-tags libclang`.
type CChecker struct {
	res         resolvedCConfig
	toolchainID string
}

func newCChecker(cfg CConfig) (*CChecker, error) {
	res, err := resolveCConfig(cfg)
	if err != nil {
		return nil, err
	}
	version := "clang"
	if out, err := exec.Command(res.clangBin, "--version").Output(); err == nil {
		lines := strings.SplitN(strings.TrimSpace(string(out)), "\n", 2)
		if len(lines) > 0 && lines[0] != "" {
			version = lines[0]
		}
	}
	return &CChecker{
		res:         res,
		toolchainID: "clang-cli:" + version,
	}, nil
}

func (c *CChecker) Close() {
	c.res.cleanup()
}

func (c *CChecker) Capabilities() []TargetCapability {
	return []TargetCapability{{
		Target:          "c",
		Tiers:           []string{"check"},
		ToolchainID:     c.toolchainID,
		MaxPayloadBytes: MaxPayloadBytes,
	}}
}

func (c *CChecker) Check(ctx context.Context, req TargetJobRequest) TargetJobResponse {
	start := time.Now()
	if err := c.res.pchValid(); err != nil {
		return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
	}
	tus, headers, err := splitCFiles(req)
	if err != nil {
		return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
	}
	if len(tus) == 0 {
		return errResponse(req.JobID, "check", "no C translation units in request", uint64(time.Since(start).Milliseconds()))
	}

	baseArgs := append(c.res.commonArgs(), "-fsyntax-only")
	if len(tus) == 1 && len(headers) == 0 {
		raw := tus[0].Content.RawBytes()
		if containsNul(raw) {
			return errResponse(req.JobID, "check", fmt.Sprintf("C file %q contains NUL byte", tus[0].Path), uint64(time.Since(start).Milliseconds()))
		}
		args := append(baseArgs, "-")
		cmd := exec.CommandContext(ctx, c.res.clangBin, args...)
		cmd.Stdin = bytes.NewReader(raw)
		out, err := cmd.CombinedOutput()
		elapsed := uint64(time.Since(start).Milliseconds())
		if err != nil {
			return errResponse(req.JobID, "check", truncateDiagnostic(string(out)), elapsed)
		}
		resp := okResponse(req.JobID, "check", elapsed)
		resp.Diagnostics = truncateDiagnostic(string(out))
		return resp
	}

	tmpDir, err := os.MkdirTemp("", "faber-c-cli-*")
	if err != nil {
		return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
	}
	defer os.RemoveAll(tmpDir)

	allFiles := make([]ArtifactFile, 0, len(headers)+len(tus))
	allFiles = append(allFiles, headers...)
	allFiles = append(allFiles, tus...)
	for _, f := range allFiles {
		if containsNul(f.Content.RawBytes()) {
			return errResponse(req.JobID, "check", fmt.Sprintf("C file %q contains NUL byte", f.Path), uint64(time.Since(start).Milliseconds()))
		}
		full := filepath.Join(tmpDir, f.Path)
		if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
			return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
		}
		if err := os.WriteFile(full, f.Content.RawBytes(), 0o644); err != nil {
			return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
		}
	}

	var diags strings.Builder
	rejected := false
	for _, tu := range tus {
		args := append([]string{}, baseArgs...)
		args = append(args, "-I", tmpDir, filepath.Join(tmpDir, tu.Path))
		cmd := exec.CommandContext(ctx, c.res.clangBin, args...)
		out, err := cmd.CombinedOutput()
		diags.Write(out)
		if err != nil {
			rejected = true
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
