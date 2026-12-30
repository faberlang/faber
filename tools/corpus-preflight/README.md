# Resident corpus preflight

This opt-in helper checks emitted C with libclang and Go with `go/types` in a separate, persistent process. It is not part of the CLI, normal builds, CI, or releases. Run it outside a fork-sensitive JIT process. It is not a sandbox for untrusted inputs. A result is a static check, not execution or a link check.

## Setup

Install Go 1.22 or newer and matching LLVM/Clang tools, libclang and headers. Build and test from this directory (set the runtime library search path as required on your host):

```sh
export CGO_CFLAGS="-I$(llvm-config --includedir)"
export CGO_LDFLAGS="-L$(llvm-config --libdir) -Wl,-rpath,$(llvm-config --libdir) -lclang"
go test ./...
go build -o corpus-preflight .
```

Use the `clang` corresponding to that libclang to prepare a PCH, for example from the repository root:

```sh
clang="$(llvm-config --bindir)/clang"
include="$PWD/emitters-rs/c/runtime/c"
"$clang" -O0 -pthread -I"$include" -x c-header "$include/faber.h" -o /absolute/path/faber.pch
"$clang" -print-resource-dir
```

Supply the compiler's absolute resource directory, its SDK/sysroot directory (`xcrun --show-sdk-path` on macOS; typically `/` on Linux), the absolute runtime include directory and the PCH path. Generate the PCH for the same compiler, target, flags, SDK and runtime header as the requests. The helper uses `-x c -O0 -pthread -I <include_dir> -include-pch <pch> -isysroot <sysroot> -resource-dir <resource_dir>`.

For Go, supply the absolute directory of the exact `faber/rt` runtime module and a Go language version such as `go1.22`, and an explicit target architecture such as `amd64` or `386`. On the first request for a context, the helper runs `go list -deps -export -json=ImportPath,Export std ./...` in that directory, using the service's inherited Go toolchain and environment. It uses the gc compiler with the requested GOARCH for export data and `go/types` integer sizes, and caches export paths and importer data for that context. Ensure the Go executable, build cache, module dependencies, GOOS and relevant Go environment match the intended compilation. Arbitrary modules outside the runtime dependency closure and standard library are not resolved. Import data must remain readable for the life of the service.

Contexts and their files, environment and toolchain must stay immutable for a process lifetime; restart the helper after changes, including an unavailable context. Each C request creates and disposes a translation unit. Each Go request uses a new file set and package scope; only imported package data is shared. Requests are processed sequentially. The helper may execute `go list` once for each distinct Go context, never for each fixture in a reused context.

## JSONL protocol, version 1

Send one UTF-8 JSON object per line to stdin; stdout contains one JSON response line per request, in order. stderr is reserved for process errors. For example:

```json
{"version":1,"id":"case-1","language":"go","source":"package main\nfunc main() {}\n","context":{"runtime_dir":"/absolute/runtime","go_version":"go1.22","go_arch":"amd64"}}
{"version":1,"id":"case-2","language":"c","source":"int main(void) { return 0; }\n","context":{"pch":"/absolute/faber.pch","include_dir":"/absolute/include","sysroot":"/absolute/sdk","resource_dir":"/absolute/clang/resources"}}
```

`version` must be 1, `id` a nonempty string, `language` either `c` or `go`, and `source` a string (which may be empty). Context paths must be absolute. Unknown fields are rejected. A response is `{"version":1,"id":"case-1","status":"accepted","diagnostic":""}`. Status is `accepted` if the static checker found no errors, `rejected` for source errors, or `unavailable` for invalid context, missing tools/import data, or protocol failures. Treat unavailable as a fallback signal, never as acceptance. Diagnostics may include warnings even on acceptance.

Clients may also send `{"version":1,"id":"identity","language":"identity","source":"","context":{}}`. The `identity` response includes an `identity` object with `clang_version`, `clang_target`, `go_version`, `go_os`, and `go_arch`; these identify the linked libclang and the Go runtime used to build the helper. Older helpers return `unavailable`. Clients must fall back when identity or context equivalence cannot be established.

Requests are limited to 8 MiB including the newline; diagnostics are limited to 64 KiB plus a truncation marker. An oversized line is drained before processing the next request. Malformed or oversized JSON has an empty response ID because it cannot reliably be recovered. JSON strings escape embedded newlines; never send multiline JSON. EOF ends the service. Go context creation has a 45-second timeout and resolves the full standard library once to support arbitrary standard imports without per-fixture subprocesses. Fatal Clang diagnostics are unavailable because analysis may be incomplete. The caller should bound the process lifetime and handle crashes or an incomplete response as unavailable.
