package main

/*
#include <clang-c/Index.h>
#include <stdlib.h>
#include <string.h>

static char *default_target(CXIndex index) {
 struct CXUnsavedFile file = {"identity.c", "", 0};
 const char *args[] = {"-x", "c"};
 CXTranslationUnit unit = NULL;
 if (clang_parseTranslationUnit2(index, "identity.c", args, 2, &file, 1, CXTranslationUnit_None, &unit) != CXError_Success || !unit) return NULL;
 CXTargetInfo info = clang_getTranslationUnitTargetInfo(unit);
 char *result = NULL;
 if (info) {
  CXString triple = clang_TargetInfo_getTriple(info);
  const char *text = clang_getCString(triple);
  if (text) result = strdup(text);
  clang_disposeString(triple);
  clang_TargetInfo_dispose(info);
 }
 clang_disposeTranslationUnit(unit);
 return result;
}

static int check_source(CXIndex index, const char *source, size_t length, const char *include, const char *pch, const char *sysroot, const char *resource, char **diagnostics) {
 const char *args[] = {"-x", "c", "-O0", "-pthread", "-I", include, "-include-pch", pch, "-isysroot", sysroot, "-resource-dir", resource};
 struct CXUnsavedFile file = {"preflight.c", source, length};
 CXTranslationUnit unit = NULL;
 if (clang_parseTranslationUnit2(index, "preflight.c", args, 12, &file, 1, CXTranslationUnit_None, &unit) != CXError_Success || !unit) return -1;
 int rejected = 0;
 // Bound native diagnostic accumulation as well as the JSON response.
 size_t used = 0, limit = 65536;
 *diagnostics = calloc(limit + 1, 1);
 if (!*diagnostics) { clang_disposeTranslationUnit(unit); return -1; }
 for (unsigned i = 0; i < clang_getNumDiagnostics(unit); ++i) {
  CXDiagnostic d = clang_getDiagnostic(unit, i);
  enum CXDiagnosticSeverity severity = clang_getDiagnosticSeverity(d);
  if (severity == CXDiagnostic_Fatal) rejected = 2;
  else if (severity >= CXDiagnostic_Error && rejected == 0) rejected = 1;
  CXString s = clang_formatDiagnostic(d, clang_defaultDiagnosticDisplayOptions());
  const char *text = clang_getCString(s);
  if (text && used < limit) { while (*text && used < limit) (*diagnostics)[used++] = *text++; if (used < limit) (*diagnostics)[used++] = '\n'; }
  clang_disposeString(s); clang_disposeDiagnostic(d);
 }
 clang_disposeTranslationUnit(unit);
 return rejected;
}
*/
import "C"
import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"unsafe"
)

type clangChecker struct {
	index    C.CXIndex
	contexts map[context]clangContext
}
type clangContext struct {
	err error
	pch os.FileInfo
}

func newClang() *clangChecker {
	return &clangChecker{C.clang_createIndex(0, 0), map[context]clangContext{}}
}
func (c *clangChecker) close() { C.clang_disposeIndex(c.index) }
func (c *clangChecker) identity() (string, string) {
	version := C.clang_getClangVersion()
	defer C.clang_disposeString(version)
	target := C.default_target(c.index)
	if target == nil {
		return C.GoString(C.clang_getCString(version)), ""
	}
	defer C.free(unsafe.Pointer(target))
	return C.GoString(C.clang_getCString(version)), C.GoString(target)
}
func (c *clangChecker) run(src string, ctx context) (int, string) {
	vals := []string{src, ctx.IncludeDir, ctx.PCH, ctx.Sysroot, ctx.ResourceDir}
	cs := make([]*C.char, len(vals))
	for i, v := range vals {
		cs[i] = C.CString(v)
		defer C.free(unsafe.Pointer(cs[i]))
	}
	var diagnostic *C.char
	result := C.check_source(c.index, cs[0], C.size_t(len(src)), cs[1], cs[2], cs[3], cs[4], &diagnostic)
	if diagnostic == nil {
		return int(result), "libclang could not parse translation unit"
	}
	defer C.free(unsafe.Pointer(diagnostic))
	return int(result), C.GoString(diagnostic)
}
func (c *clangChecker) check(r request) response {
	ctx := r.Context
	entry, ok := c.contexts[ctx]
	if !ok {
		var err error
		for _, p := range []string{ctx.PCH, ctx.IncludeDir, ctx.Sysroot, ctx.ResourceDir} {
			if !filepath.IsAbs(p) {
				err = fmt.Errorf("C context paths must be absolute")
				break
			}
			if _, e := os.Stat(p); e != nil {
				err = e
				break
			}
		}
		if err == nil {
			result, diag := c.run("", ctx)
			if result != 0 {
				err = fmt.Errorf("invalid C context: %s", diag)
			}
		}
		entry.err = err
		if err == nil {
			entry.pch, entry.err = os.Stat(ctx.PCH)
		}
		c.contexts[ctx] = entry
	}
	if entry.err != nil {
		return answer(r.ID, "unavailable", entry.err.Error())
	}
	current, err := os.Stat(ctx.PCH)
	if err != nil || !os.SameFile(entry.pch, current) || entry.pch.Size() != current.Size() || !entry.pch.ModTime().Equal(current.ModTime()) {
		return answer(r.ID, "unavailable", "PCH changed or disappeared; restart the helper")
	}
	if strings.ContainsRune(*r.Source, 0) {
		return answer(r.ID, "unavailable", "C source contains NUL")
	}
	result, diag := c.run(*r.Source, ctx)
	if result < 0 {
		return answer(r.ID, "unavailable", diag)
	}
	if result == 2 {
		return answer(r.ID, "unavailable", diag)
	}
	if result > 0 {
		return answer(r.ID, "rejected", diag)
	}
	return answer(r.ID, "accepted", diag)
}
