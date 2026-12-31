//go:build cgo && libclang

package main

/*
#include <clang-c/Index.h>
#include <stdlib.h>
#include <string.h>

static int check_tu(
	CXIndex index,
	const char *tu_name,
	const char **args,
	int num_args,
	struct CXUnsavedFile *unsaved,
	unsigned num_unsaved,
	char **diagnostics
) {
	CXTranslationUnit unit = NULL;
	enum CXErrorCode ec = clang_parseTranslationUnit2(
		index, tu_name, args, num_args, unsaved, num_unsaved,
		CXTranslationUnit_None, &unit
	);
	if (ec != CXError_Success || !unit) {
		return -1;
	}
	int rejected = 0;
	size_t used = 0, limit = 65536;
	*diagnostics = (char *)calloc(limit + 1, 1);
	if (!*diagnostics) {
		clang_disposeTranslationUnit(unit);
		return -1;
	}
	unsigned count = clang_getNumDiagnostics(unit);
	for (unsigned i = 0; i < count; ++i) {
		CXDiagnostic d = clang_getDiagnostic(unit, i);
		enum CXDiagnosticSeverity sev = clang_getDiagnosticSeverity(d);
		if (sev == CXDiagnostic_Fatal) rejected = 2;
		else if (sev >= CXDiagnostic_Error && rejected == 0) rejected = 1;
		CXString s = clang_formatDiagnostic(d, clang_defaultDiagnosticDisplayOptions());
		const char *text = clang_getCString(s);
		if (text && used < limit) {
			while (*text && used < limit) {
				(*diagnostics)[used++] = *text++;
			}
			if (used < limit) (*diagnostics)[used++] = '\n';
		}
		clang_disposeString(s);
		clang_disposeDiagnostic(d);
	}
	clang_disposeTranslationUnit(unit);
	return rejected;
}
*/
import "C"
import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"
	"unsafe"
)

// CChecker checks emitted C via libclang and a cached faber.h.pch.
type CChecker struct {
	res         resolvedCConfig
	toolchainID string
	indices     chan C.CXIndex
}

func newCChecker(cfg CConfig) (*CChecker, error) {
	res, err := resolveCConfig(cfg)
	if err != nil {
		return nil, err
	}
	slots := cfg.Slots
	if slots <= 0 {
		slots = 1
	}
	indices := make(chan C.CXIndex, slots)
	for i := 0; i < slots; i++ {
		indices <- C.clang_createIndex(0, 0)
	}
	v := C.clang_getClangVersion()
	version := strings.TrimSpace(C.GoString(C.clang_getCString(v)))
	C.clang_disposeString(v)
	if version == "" {
		version = "libclang"
	}
	return &CChecker{
		res:         res,
		toolchainID: "libclang:" + version,
		indices:     indices,
	}, nil
}

func (c *CChecker) Close() {
	close(c.indices)
	for idx := range c.indices {
		C.clang_disposeIndex(idx)
	}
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

func (c *CChecker) Check(_ context.Context, req TargetJobRequest) TargetJobResponse {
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

	var tmpDir string
	if len(headers) > 0 || len(tus) > 1 {
		// Materialize headers/TUs in a temp include dir so relative #include resolution matches disk builds.
		tmpDir, err = os.MkdirTemp("", "faber-c-multi-*")
		if err != nil {
			return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
		}
		defer os.RemoveAll(tmpDir)
		for _, h := range headers {
			full := filepath.Join(tmpDir, h.Path)
			if err := os.MkdirAll(filepath.Dir(full), 0o755); err != nil {
				return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
			}
			if err := os.WriteFile(full, h.Content.RawBytes(), 0o644); err != nil {
				return errResponse(req.JobID, "check", err.Error(), uint64(time.Since(start).Milliseconds()))
			}
		}
	}

	// Build CXUnsavedFile array once for all TUs (and headers when multi-file).
	allFiles := make([]ArtifactFile, 0, len(tus)+len(headers))
	allFiles = append(allFiles, tus...)
	allFiles = append(allFiles, headers...)
	for _, f := range allFiles {
		if containsNul(f.Content.RawBytes()) {
			return errResponse(req.JobID, "check", fmt.Sprintf("C file %q contains NUL byte", f.Path), uint64(time.Since(start).Milliseconds()))
		}
	}

	baseArgs := c.res.commonArgs()
	if tmpDir != "" {
		baseArgs = append(baseArgs, "-I", tmpDir)
	}
	// If any TU doesn't start with a faber.h include and PCH is disabled, keep standard resolution.
	cArgs := make([]*C.char, len(baseArgs))
	for i, a := range baseArgs {
		cArgs[i] = C.CString(a)
		defer C.free(unsafe.Pointer(cArgs[i]))
	}

	unsaved := make([]C.struct_CXUnsavedFile, len(allFiles))
	cNames := make([]*C.char, len(allFiles))
	cContents := make([]*C.char, len(allFiles))
	for i, f := range allFiles {
		name := f.Path
		if tmpDir != "" {
			name = filepath.Join(tmpDir, f.Path)
		}
		raw := f.Content.RawBytes()
		cNames[i] = C.CString(name)
		defer C.free(unsafe.Pointer(cNames[i]))
		cContents[i] = C.CString(string(raw))
		defer C.free(unsafe.Pointer(cContents[i]))
		unsaved[i] = C.struct_CXUnsavedFile{
			Filename: cNames[i],
			Contents: cContents[i],
			Length:   C.ulong(len(raw)),
		}
	}

	idx := <-c.indices
	defer func() { c.indices <- idx }()

	var diags strings.Builder
	rejected := false
	for i := range tus {
		var cDiag *C.char
		var argsPtr **C.char
		if len(cArgs) > 0 {
			argsPtr = &cArgs[0]
		}
		res := C.check_tu(
			idx,
			cNames[i],
			argsPtr,
			C.int(len(cArgs)),
			&unsaved[0],
			C.uint(len(unsaved)),
			&cDiag,
		)
		if cDiag != nil {
			diags.WriteString(C.GoString(cDiag))
			C.free(unsafe.Pointer(cDiag))
		}
		if res < 0 {
			return errResponse(req.JobID, "check", "libclang failed to parse translation unit "+tus[i].Path, uint64(time.Since(start).Milliseconds()))
		}
		if res > 0 {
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
