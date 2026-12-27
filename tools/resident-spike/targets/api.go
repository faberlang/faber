package main

/*
#include <clang-c/Index.h>
#include <stdlib.h>
static int validate(CXIndex index, const char* path, const char *src, size_t n,
 const char *header, const char *pch, const char *sdk,const char *resources) {
 const char *args[]={"-O0","-pthread","-I",header,"-include-pch",pch,"-isysroot",sdk,"-resource-dir", resources};
 struct CXUnsavedFile file={path,src,n};
 CXTranslationUnit unit=NULL;
 if(clang_parseTranslationUnit2(index,path,args,10,&file,1,CXTranslationUnit_None,&unit))return -1;
 int result=0;
 for(unsigned i=0;i<clang_getNumDiagnostics(unit);i++){
  CXDiagnostic d=clang_getDiagnostic(unit,i);
  if(clang_getDiagnosticSeverity(d)>=CXDiagnostic_Error)result=1;
  clang_disposeDiagnostic(d);
 }
 clang_disposeTranslationUnit(unit);return result;
}
*/
import "C"
import (
	"go/ast"
	"go/importer"
	"go/parser"
	"go/token"
	"go/types"
	"io"
	"os"
	"strings"
	"unsafe"
)

type validator func(string) bool

func api(lang string) (validator, func()) {
	if lang == "go" {
		exports := map[string]string{}
		for _, line := range strings.Split(read(root+"/imports"), "\n") {
			name, file, ok := strings.Cut(strings.TrimPrefix(line, "packagefile "), "=")
			if ok {
				exports[name] = file
			}
		}
		imp := importer.ForCompiler(token.NewFileSet(), "gc", func(p string) (io.ReadCloser, error) { return os.Open(exports[p]) })
		cfg := types.Config{Importer: imp, GoVersion: "go1.22"}
		return func(src string) bool {
			files := token.NewFileSet()
			f, e := parser.ParseFile(files, "main.go", src, parser.SkipObjectResolution)
			if e != nil {
				return false
			}
			_, e = cfg.Check("probe.local", files, []*ast.File{f}, nil)
			return e == nil
		}, func() {}
	}
	idx := C.clang_createIndex(0, 0)
	var args []*C.char
	for _, v := range []string{abs(root + "/clang/main.c"), abs("emitters-rs/c/runtime/c"), abs(root + "/faber.pch"), strings.TrimSpace(read(root + "/sdk")), strings.TrimSpace(read(root + "/resource"))} {
		args = append(args, C.CString(v))
	}
	return func(src string) bool {
			s := C.CString(src)
			defer C.free(unsafe.Pointer(s))
			result := C.validate(idx, args[0], s, C.size_t(len(src)), args[1], args[2], args[3], args[4])
			if result < 0 {
				panic("libclang transport failure")
			}
			return result == 0
		}, func() {
			C.clang_disposeIndex(idx)
			for _, s := range args {
				C.free(unsafe.Pointer(s))
			}
		}
}
