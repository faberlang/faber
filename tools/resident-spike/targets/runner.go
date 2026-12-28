// Probe generated targets on trusted stdout fixtures. Run from the Faber root.
package main

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"time"
)

const root = "target/services"

func check(err error) {
	if err != nil {
		panic(err)
	}
}
func abs(p string) string     { s, e := filepath.Abs(p); check(e); return s }
func read(p string) string    { v, e := os.ReadFile(p); check(e); return string(v) }
func write(p, content string) { check(os.WriteFile(p, []byte(content), 0644)) }
func command(limit time.Duration, name string, args ...string) (string, string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), limit)
	defer cancel()
	c := exec.CommandContext(ctx, name, args...)
	var out, err bytes.Buffer
	c.Stdout = &out
	c.Stderr = &err
	e := c.Run()
	if ctx.Err() != nil {
		e = ctx.Err()
	}
	return out.String(), err.String(), e
}
func normalize(s string) string {
	lines := strings.Split(strings.ReplaceAll(s, "\r\n", "\n"), "\n")
	for i := range lines {
		lines[i] = strings.TrimRight(lines[i], " \t")
	}
	return strings.Trim(strings.Join(lines, "\n"), "\n")
}

type fixture struct {
	id         int
	path, want string
	pin        bool
}

func fixtures(limit int) []fixture {
	var result []fixture
	for i, path := range strings.Fields(read(root + "/list")) {
		if i == limit {
			break
		}
		src := read(path)
		head, want, ok := strings.Cut(src, "+++ text stdout\n")
		if !ok {
			panic(path)
		}
		result = append(result, fixture{i, path, normalize(want), strings.Contains(head, "[case.targets.c]")})
	}
	return result
}
func faberBin() string {
	if bin := os.Getenv("FABER_BIN"); bin != "" {
		return bin
	}
	return "faber"
}
func (f fixture) source(lang string) string { return fmt.Sprintf("%s/src/f%04d.%s", root, f.id, lang) }
func (f fixture) emit(lang string) string {
	out, diag, e := command(10*time.Second, faberBin(), "emit", "-t", lang, f.path)
	path := f.source(lang)
	write(path+".log", diag)
	if e != nil || len(out) == 0 {
		write(path, "")
		if strings.Contains(diag, "E1765") {
			return "E1765"
		}
		return "emit-error"
	}
	write(path, out)
	return "emitted"
}
func parallel(jobs int, fs []fixture, work func(fixture)) {
	tasks := make(chan fixture)
	var group sync.WaitGroup
	for range jobs {
		group.Add(1)
		go func() {
			defer group.Done()
			for f := range tasks {
				work(f)
			}
		}()
	}
	for _, f := range fs {
		tasks <- f
	}
	close(tasks)
	group.Wait()
}
func tool(name string) string {
	return filepath.Join(runtime.GOROOT(), "pkg/tool", runtime.GOOS+"_"+runtime.GOARCH, name)
}
