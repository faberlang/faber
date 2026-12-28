package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/url"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

type obj = map[string]any
type message struct {
	Method string
	ID     any
	Result json.RawMessage
	Error  any
	Params struct {
		URI         string
		Version     int
		Diagnostics []diagnostic
		Items       []any
	}
}
type diagnostic struct {
	Severity int
	Message  string
}
type server struct {
	cmd     *exec.Cmd
	input   io.WriteCloser
	output  *bufio.Reader
	uri     string
	version int
}

func (s *server) send(m obj) {
	m["jsonrpc"] = "2.0"
	b, e := json.Marshal(m)
	check(e)
	_, e = fmt.Fprintf(s.input, "Content-Length: %d\r\n\r\n%s", len(b), b)
	check(e)
}
func (s *server) wait(id int) message {
	timer := time.AfterFunc(12*time.Second, func() { s.cmd.Process.Kill() })
	defer timer.Stop()
	for {
		var n int
		for {
			line, e := s.output.ReadString('\n')
			check(e)
			if line == "\r\n" {
				break
			}
			if v, ok := strings.CutPrefix(line, "Content-Length: "); ok {
				n, e = strconv.Atoi(strings.TrimSpace(v))
				check(e)
			}
		}
		if n <= 0 || n > 64000000 {
			panic(n)
		}
		b := make([]byte, n)
		_, e := io.ReadFull(s.output, b)
		check(e)
		var m message
		check(json.Unmarshal(b, &m))
		if m.ID != nil && m.Method != "" {
			var r any
			if m.Method == "workspace/configuration" {
				r = make([]any, len(m.Params.Items))
			}
			s.send(obj{"id": m.ID, "result": r})
			continue
		}
		if id == 0 {
			if m.Method == "textDocument/publishDiagnostics" && m.Params.URI == s.uri && m.Params.Version == s.version {
				return m
			}
		} else if m.ID == float64(id) && m.Method == "" {
			if m.Error != nil {
				panic(fmt.Sprint(m.Error))
			}
			return m
		}
	}
}
func uri(path string) string { return (&url.URL{Scheme: "file", Path: abs(path)}).String() }
func lsp(lang string) (validator, func()) {
	dir := root + "/clang"
	cmd := exec.Command("clangd", "-j=2", "--log=error", "--background-index=false", "--enable-config=false", "--clang-tidy=false")
	options := obj{}
	if lang == "go" {
		dir = root + "/golang"
		cmd = exec.Command(abs(root+"/bin/gopls"), "serve")
		options = obj{"pullDiagnostics": true, "diagnosticsTrigger": "Save", "staticcheck": false}
	}
	cmd.Dir = abs(dir)
	cmd.Stderr = os.Stderr
	input, e := cmd.StdinPipe()
	check(e)
	output, e := cmd.StdoutPipe()
	check(e)
	s := server{cmd, input, bufio.NewReader(output), uri(dir + "/main." + lang), 0}
	check(cmd.Start())
	s.send(obj{"method": "initialize", "id": 1, "params": obj{"processId": os.Getpid(), "rootUri": uri(dir), "workspaceFolders": []obj{{"uri": uri(dir), "name": "probe"}}, "initializationOptions": options, "capabilities": obj{"textDocument": obj{"diagnostic": obj{}, "publishDiagnostics": obj{"versionSupport": true}}}}})
	s.wait(1)
	var last string
	var accepted bool
	duplicates := 0
	s.send(obj{"method": "initialized", "params": obj{}})
	return func(src string) bool {
			// clangd can omit a new publication for a no-op change. Only reuse an
			// identical text in this exact document with its fixed compilation context.
			if lang == "c" && s.version > 0 && src == last {
				duplicates++
				return accepted
			}
			last = src
			accepted = false
			s.version++
			doc := obj{"uri": s.uri, "version": s.version}
			if s.version == 1 {
				doc["text"] = src
				doc["languageId"] = lang
				s.send(obj{"method": "textDocument/didOpen", "params": obj{"textDocument": doc}})
			} else {
				s.send(obj{"method": "textDocument/didChange", "params": obj{"textDocument": doc, "contentChanges": []obj{{"text": src}}, "wantDiagnostics": true}})
			}
			var ds []diagnostic
			if lang == "go" {
				id := s.version + 1
				s.send(obj{"method": "textDocument/diagnostic", "id": id, "params": obj{"textDocument": obj{"uri": s.uri}}})
				var r struct {
					Kind  string
					Items json.RawMessage
				}
				raw := s.wait(id).Result
				check(json.Unmarshal(raw, &r))
				// gopls v0.25.0 sends an empty kind for a complete items report.
				if (r.Kind != "full" && r.Kind != "") || len(r.Items) == 0 {
					panic("incomplete report")
				}
				check(json.Unmarshal(r.Items, &ds))
			} else {
				ds = s.wait(0).Params.Diagnostics
			}
			for _, d := range ds {
				if d.Severity == 1 {
					fmt.Fprintln(os.Stderr, s.version, d.Message)
					return false
				}
			}
			accepted = true
			return true
		}, func() {
			fmt.Fprintln(os.Stderr, "identical updates reused", duplicates)
			s.send(obj{"method": "shutdown", "id": s.version + 2})
			s.wait(s.version + 2)
			s.send(obj{"method": "exit"})
			input.Close()
			check(cmd.Wait())
		}
}
