package main

import (
	"fmt"
	"os"
	"os/exec"
	"sort"
	"strconv"
	"strings"
	"time"
)

func clangArgs(path string, pch bool) []string {
	a := []string{"-pthread", "-O0", "-I" + abs("emitters-rs/c/runtime/c")}
	if pch {
		a = append(a, "-include-pch", abs(root+"/faber.pch"))
	}
	return append(a, path)
}
func compile(path, output string) (string, string, error) {
	return command(10*time.Second, tool("compile"), "-lang=go1.22", "-importcfg", root+"/imports", "-p", "main", "-o", output, path)
}
func cli(lang, path string, pch bool) bool {
	var o, d string
	var err error
	if lang == "c" {
		o, d, err = command(10*time.Second, "clang", append(clangArgs(path, pch), "-fsyntax-only")...)
	} else {
		o, d, err = compile(path, root+"/obj/check.a")
	}
	if err != nil {
		if _, ok := err.(*exec.ExitError); !ok {
			panic(err)
		}
		fmt.Fprintln(os.Stderr, path, strings.Split(o+d, "\n")[0])
	}
	return err == nil
}
func cases(mode, lang string, n int) []fixture {
	var list []fixture
	for _, f := range fixtures(-1) {
		if mode == "pair" || mode == "joint" {
			if read(f.source("c")) == "" || read(f.source("go")) == "" {
				continue
			}
		} else if read(f.source(lang)) == "" {
			continue
		}
		list = append(list, f)
		if len(list) == n {
			break
		}
	}
	return list
}
func main() {
	if len(os.Args) < 5 {
		panic("probe c|go stage|cli|cold|lsp|grouped|api|run count pair|all|fresh|staged")
	}
	lang, mode := os.Args[1], os.Args[2]
	n, e := strconv.Atoi(os.Args[3])
	check(e)
	if n < 1 || (lang != "c" && lang != "go") {
		panic("invalid language or count")
	}
	if mode == "stage" {
		stage(fixtures(n))
		return
	}
	if mode == "run" && (os.Args[4] == "fresh" || os.Args[4] == "staged") {
		execute(fixtures(n))
		return
	}
	fs := cases(os.Args[4], lang, n)
	if len(fs) != n {
		panic("insufficient emitted inputs")
	}
	if mode == "run" {
		execute(fs)
		return
	}
	sources := make([]string, len(fs))
	for i, f := range fs {
		sources[i] = read(f.source(lang))
	}
	var validate validator
	start := time.Now()
	if mode == "grouped" {
		if lang != "go" {
			panic("grouped mode requires Go")
		}
		fs, sources = groupByImports(fs, sources)
	}
	close := func() {}
	switch mode {
	case "api":
		validate, close = api(lang)
	case "lsp", "grouped":
		validate, close = lsp(lang)
	case "cli", "cold":
	default:
		panic(mode)
	}
	var samples []int64
	bad := 0
	controlSource := ""
	for i, f := range fs {
		t := time.Now()
		var ok bool
		if validate == nil {
			ok = cli(lang, f.source(lang), mode != "cold")
		} else {
			ok = validate(sources[i])
		}
		if !ok {
			bad++
		} else if controlSource == "" {
			controlSource = sources[i]
		}
		elapsed := time.Since(t).Microseconds()
		samples = append(samples, elapsed)
		fmt.Printf("%d\t%t\t%d\n", f.id, ok, elapsed)
	}
	elapsed := time.Since(start)
	sort.Slice(samples[1:], func(i, j int) bool { return samples[i+1] < samples[j+1] })
	fmt.Fprintf(os.Stderr, "RESULT %s %s n=%d rejected=%d wall=%s first_us=%d median_us=%d p95_us=%d\n", lang, mode, len(fs), bad, elapsed, samples[0], samples[len(fs)/2], samples[len(fs)*95/100])
	// Replay a known accepted real case around each corruption.
	if controlSource == "" {
		panic("no accepted source available for corruption controls")
	}
	src := controlSource
	broken := []string{"\nint bad( {\n", "\nint bad(void){return missing_symbol;}\n", "\nint main(void){return 0;}\n"}
	if lang == "go" {
		broken = []string{"\nfunc bad( {\n", "\nvar bad int = \"text\"\n", "\nfunc main(){}\n"}
	}
	for i, suffix := range []string{"", broken[0], "", broken[1], "", broken[2], ""} {
		var ok bool
		if validate != nil {
			ok = validate(src + suffix)
		} else {
			path := root + "/obj/control." + lang
			write(path, src+suffix)
			ok = cli(lang, path, mode != "cold")
		}
		if ok != (i%2 == 0) {
			panic(fmt.Sprintf("control %d got %v", i, ok))
		}
	}
	close()
	fmt.Fprintln(os.Stderr, "controls passed")
}
func stage(fs []fixture) {
	lines := make([]string, len(fs))
	index := make(map[int]int, len(fs))
	for i, f := range fs {
		index[f.id] = i
	}
	parallel(12, fs, func(f fixture) {
		c := f.emit("c")
		g := f.emit("go")
		lines[index[f.id]] = fmt.Sprintf("%d\t%s\t%s\t%t\t%s\n", f.id, c, g, f.pin, f.path)
	})
	for _, line := range lines {
		fmt.Print(line)
	}
}

// Group on the emitted import block, without editing any source bytes.
func groupByImports(fs []fixture, sources []string) ([]fixture, []string) {
	type entry struct {
		index int
		key   string
	}
	order := make([]entry, len(fs))
	blocks := map[string]bool{}
	for i, src := range sources {
		_, body, found := strings.Cut(src, "\nimport (\n")
		key, _, end := strings.Cut(body, "\n)")
		if !found || !end {
			key = src
		}
		order[i] = entry{i, key}
		blocks[key] = true
	}
	sort.SliceStable(order, func(i, j int) bool { return order[i].key < order[j].key })
	out := make([]fixture, len(fs))
	text := make([]string, len(fs))
	for i, row := range order {
		out[i] = fs[row.index]
		text[i] = sources[row.index]
	}
	fmt.Fprintln(os.Stderr, "import groups", len(blocks))
	return out, text
}
