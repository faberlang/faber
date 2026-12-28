// corpus-preflight is an opt-in, isolated static checking service.
package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"runtime"
)

const maxRequest = 8 << 20
const maxDiagnostic = 64 << 10

type context struct {
	RuntimeDir  string `json:"runtime_dir,omitempty"`
	GoVersion   string `json:"go_version,omitempty"`
	GoArch      string `json:"go_arch,omitempty"`
	PCH         string `json:"pch,omitempty"`
	IncludeDir  string `json:"include_dir,omitempty"`
	Sysroot     string `json:"sysroot,omitempty"`
	ResourceDir string `json:"resource_dir,omitempty"`
}
type request struct {
	Version  int     `json:"version"`
	ID       string  `json:"id"`
	Language string  `json:"language"`
	Source   *string `json:"source"`
	Context  context `json:"context"`
}
type response struct {
	Version    int       `json:"version"`
	ID         string    `json:"id"`
	Status     string    `json:"status"`
	Diagnostic string    `json:"diagnostic"`
	Identity   *identity `json:"identity,omitempty"`
}

type identity struct {
	ClangVersion string `json:"clang_version"`
	ClangTarget  string `json:"clang_target"`
	GoVersion    string `json:"go_version"`
	GoOS         string `json:"go_os"`
	GoArch       string `json:"go_arch"`
}

func answer(id, status, diagnostic string) response {
	if len(diagnostic) > maxDiagnostic {
		diagnostic = diagnostic[:maxDiagnostic] + "\n[diagnostic truncated]"
	}
	return response{Version: 1, ID: id, Status: status, Diagnostic: diagnostic}
}
func serve(in io.Reader, out io.Writer) error {
	reader := bufio.NewReader(in)
	enc := json.NewEncoder(out)
	checker := newChecker()
	defer checker.close()
	for {
		var line []byte
		oversized := false
		for {
			part, err := reader.ReadSlice('\n')
			if !oversized && len(line)+len(part) > maxRequest {
				oversized = true
				line = nil
			}
			if !oversized {
				line = append(line, part...)
			}
			if err == bufio.ErrBufferFull {
				continue
			}
			if err != nil && err != io.EOF {
				return err
			}
			if err == io.EOF && len(part) == 0 && len(line) == 0 && !oversized {
				return nil
			}
			break
		}
		var r request
		var result response
		if oversized {
			result = answer("", "unavailable", "request exceeds 8 MiB")
		} else {
			dec := json.NewDecoder(bytes.NewReader(line))
			dec.DisallowUnknownFields()
			err := dec.Decode(&r)
			var extra any
			if err == nil && dec.Decode(&extra) != io.EOF {
				err = fmt.Errorf("multiple JSON values")
			}
			if err != nil {
				result = answer("", "unavailable", "invalid request: "+err.Error())
			} else if r.Version != 1 || r.ID == "" || r.Source == nil {
				result = answer(r.ID, "unavailable", "version 1, nonempty id and source are required")
			} else if r.Language == "identity" {
				version, target := checker.clang.identity()
				result = answer(r.ID, "identity", "")
				result.Identity = &identity{version, target, runtime.Version(), runtime.GOOS, runtime.GOARCH}
			} else {
				result = checker.check(r)
			}
		}
		if err := enc.Encode(result); err != nil {
			return err
		}
	}
}
func main() {
	if err := serve(os.Stdin, os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
