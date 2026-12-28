package main

import (
	"context"
	"fmt"
	"os"
	"strconv"
	"sync"
	"time"
)

// Use the real binaries even if a static checker disagrees. Each worker owns
// one output slot. A failed compiler or linker never admits an old executable.
func runOne(f fixture, lang, slot string, emit bool, validate validator, decision *string) string {
	executable := root + "/obj/" + slot
	path := f.source(lang)
	fail := func(phase, out, diag string, e error) string {
		if e == context.DeadlineExceeded {
			phase += "-timeout"
		}
		write(fmt.Sprintf("%s/obj/f%04d.%s.log", root, f.id, lang), fmt.Sprintf("%s %v\nwant=%q\nstdout=%q\n%s", phase, e, f.want, out, diag))
		return phase
	}
	if lang != "clif" {
		if emit {
			if result := f.emit(lang); result != "emitted" {
				return result
			}
		}
		source := read(path)
		if source == "" {
			return "no-source"
		}
		*decision = strconv.FormatBool(validate(source))
	}
	var out, diag string
	var err error
	switch lang {
	case "c":
		out, diag, err = command(12*time.Second, "clang", append(clangArgs(path, true), "-lm", "-o", executable)...)
		if err != nil {
			return fail("build", out, diag, err)
		}
	case "go":
		archive := executable + ".a"
		out, diag, err = compile(path, archive)
		if err != nil {
			return fail("compile", out, diag, err)
		}
		out, diag, err = command(12*time.Second, tool("link"), "-s", "-w", "-importcfg", root+"/imports", "-o", executable, archive)
		if err != nil {
			return fail("link", out, diag, err)
		}
	case "clif":
		out, diag, err = command(12*time.Second, faberBin(), "run", "-t", "clif-jit", "--device", "cpu", f.path)
	default:
		panic(lang)
	}
	if lang != "clif" {
		out, diag, err = command(3*time.Second, executable)
	}
	if err != nil {
		return fail("nonzero", out, diag, err)
	}
	if normalize(out) != f.want {
		return fail("wrong", out, diag, nil)
	}
	return "pass"
}

func execute(fs []fixture) {
	start := time.Now()
	emit := os.Args[4] == "fresh"
	type job struct{ i, l int }
	ch := make(chan job)
	var wg sync.WaitGroup
	var logMu sync.Mutex
	langs := [3]string{"c", "go", "clif"}
	rows := make([][3]string, len(fs))
	checks := make([][3]string, len(fs))
	for worker := range 12 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			c, doneC := api("c")
			defer doneC()
			g, doneG := api("go")
			defer doneG()
			validators := [3]validator{c, g, nil}
			for j := range ch {
				f := fs[j.i]
				l := langs[j.l]
				t := time.Now()
				status := runOne(f, l, fmt.Sprintf("w%d-%s", worker, l), emit, validators[j.l], &checks[j.i][j.l])
				rows[j.i][j.l] = status
				logMu.Lock()
				fmt.Fprintf(os.Stderr, "%d\t%s\t%s\t%d\n", f.id, l, status, time.Since(t).Microseconds())
				logMu.Unlock()
			}
		}()
	}
	for i := range fs {
		for l := range langs {
			ch <- job{i, l}
		}
	}
	close(ch)
	wg.Wait()
	all := 0
	for i, f := range fs {
		r := rows[i]
		for _, s := range r {
			if s == "" {
				panic("missing verdict")
			}
		}
		if r == [3]string{"pass", "pass", "pass"} {
			all++
		}
		fmt.Printf("%d\t%s\t%s\t%s\t%t\t%s\t%s\t%s\n", f.id, r[0], r[1], r[2], f.pin, f.path, checks[i][0], checks[i][1])
	}
	fmt.Fprintf(os.Stderr, "RESULT run n=%d matched_all=%d wall=%s\n", len(fs), all, time.Since(start))
}
