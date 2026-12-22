package rt

import (
	"bytes"
	"errors"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

// leafProcessPoll is the capture deadline poll interval, the Go twin of the
// Rust leaf's TIMEOUT_POLL.
const leafProcessPoll = 10 * time.Millisecond

// The process leaf bridge for generated Go programs: Go ports of the shared
// Norma process leaf (crates/faber-leaf/src/process.rs). It serves all twelve
// process routes: environment reads, working directory, process id and
// program arguments, spawn, detach, wait and kill, capture, and exec.

var (
	leafProcessChildrenMu sync.Mutex
	leafProcessChildren   = make(map[int64]*os.Process)
)

func init() {
	registerLeaf("processus:lege", leafProcessReadEnv)
	registerLeaf("processus:sedes", leafProcessCwd)
	registerLeaf("processus:muta", leafProcessChdir)
	registerLeaf("processus:identitas", leafProcessPid)
	registerLeaf("processus:argumenta", leafProcessArguments)
	registerLeaf("processus:genera", leafProcessSpawn)
	registerLeaf("processus:dimitte", leafProcessDetach)
	registerLeaf("processus:captura", leafProcessCapture)
	registerLeaf("processus:exsequi", leafProcessExec)
	registerLeaf("processus:exsequetur", leafProcessExec)
	registerLeaf("processus:exspecta", leafProcessWait)
	registerLeaf("processus:neca", leafProcessKill)
}

// leafProcessArgv accepts either an intact string-list argument or flattened
// positional strings, as produced when the bridge opens a lista<textus>.
func leafProcessArgv(route string, args []interface{}) ([]string, *LeafError) {
	var argv []string
	if len(args) == 1 {
		if intact, ok := args[0].([]string); ok {
			argv = append([]string(nil), intact...)
		}
	}
	if argv == nil {
		argv = make([]string, len(args))
		for i, arg := range args {
			text, ok := arg.(string)
			if !ok {
				return nil, leafError(LeafKindInvalidArgument, "")
			}
			argv[i] = text
		}
	}
	if len(argv) == 0 || argv[0] == "" {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return argv, nil
}

// leafProcessSpawn answers `processus:genera` with an inherited-stdio child.
func leafProcessSpawn(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:genera"
	argvArgs, options := leafProcessSplitOptions(args)
	argv, fault := leafProcessArgv(route, argvArgs)
	if fault != nil {
		return nil, fault
	}
	var opts *leafProcessSpawnOptions
	if options != nil {
		if opts, fault = parseLeafProcessSpawnOptions(route, options); fault != nil {
			return nil, fault
		}
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	if opts != nil {
		if fault := opts.apply(route, cmd); fault != nil {
			return nil, fault
		}
	}
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		return nil, leafErrorFromOS(err, argv[0])
	}
	pid := int64(cmd.Process.Pid)
	leafProcessChildrenMu.Lock()
	leafProcessChildren[pid] = cmd.Process
	leafProcessChildrenMu.Unlock()
	return pid, nil
}

// leafProcessDetach starts a child with null stdio and reaps it asynchronously.
func leafProcessDetach(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:dimitte"
	argv, fault := leafProcessArgv(route, args)
	if fault != nil {
		return nil, fault
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	if err := cmd.Start(); err != nil {
		return nil, leafErrorFromOS(err, argv[0])
	}
	pid := int64(cmd.Process.Pid)
	// WHY: reap a detached child so it cannot remain a zombie.
	go func() { _ = cmd.Wait() }()
	return pid, nil
}

// leafProcessCapture answers `processus:captura` with the child's exit status
// and captured output. A non-zero exit is data, not a fault.
func leafProcessCapture(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:captura"
	argvArgs, options := leafProcessSplitOptions(args)
	argv, fault := leafProcessArgv(route, argvArgs)
	if fault != nil {
		return nil, fault
	}
	cmd := exec.Command(argv[0], argv[1:]...)
	if options == nil {
		var stderr bytes.Buffer
		cmd.Stderr = &stderr
		stdout, err := cmd.Output()
		status := int64(0)
		if err != nil {
			exitErr, ok := err.(*exec.ExitError)
			if !ok {
				return nil, leafErrorFromOS(err, argv[0])
			}
			status = int64(exitErr.ExitCode())
		}
		return map[string]interface{}{
			"status": status,
			"stdout": leafProcessText(stdout),
			"stderr": leafProcessText(stderr.Bytes()),
		}, nil
	}
	opts, fault := parseLeafProcessCaptureOptions(route, options)
	if fault != nil {
		return nil, fault
	}
	if fault := opts.apply(route, cmd); fault != nil {
		return nil, fault
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, leafErrorFromOS(err, argv[0])
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	status := int64(-1)
	if opts.timeoutMs < 0 {
		if err := <-done; isLeafProcessExit(err) {
			status = int64(cmd.ProcessState.ExitCode())
		}
	} else {
		timer := time.NewTimer(time.Duration(opts.timeoutMs) * time.Millisecond)
		defer timer.Stop()
		select {
		case err := <-done:
			if isLeafProcessExit(err) {
				status = int64(cmd.ProcessState.ExitCode())
			}
		case <-timer.C:
			// WHY: best-effort like the Rust leaf; the child is still reaped below.
			_ = cmd.Process.Kill()
			<-done
			if cmd.ProcessState != nil {
				status = int64(cmd.ProcessState.ExitCode())
			}
		}
	}
	if opts.raw {
		return map[string]interface{}{
			"status": status,
			"stdout": []byte(stdout.String()),
			"stderr": []byte(stderr.String()),
		}, nil
	}
	return map[string]interface{}{
		"status": status,
		"stdout": leafProcessText(stdout.Bytes()),
		"stderr": leafProcessText(stderr.Bytes()),
	}, nil
}

// isLeafProcessExit reports a wait error that only carries the child's exit
// status, which capture returns as data rather than a fault.
func isLeafProcessExit(err error) bool {
	var exitErr *exec.ExitError
	return err == nil || errors.As(err, &exitErr)
}

// leafProcessSplitOptions splits a trailing options list off the positional
// arguments, the port of the Rust `split_options`: a route that accepts
// options sees either the legacy all-text argv or `[argv, options]`, and only
// a trailing list is options.
func leafProcessSplitOptions(args []interface{}) ([]interface{}, []interface{}) {
	if len(args) == 0 {
		return args, nil
	}
	switch last := args[len(args)-1].(type) {
	case []interface{}:
		if last == nil {
			return args, nil
		}
		return args[:len(args)-1], last
	}
	return args, nil
}

// leafProcessOptionsDir applies a non-empty working directory.
func leafProcessOptionsDir(cmd *exec.Cmd, dir string) {
	if dir != "" {
		cmd.Dir = dir
	}
}

// leafProcessOptionsEnv seeds `cmd.Env` with the inherited environment first
// so the overrides appended after it win Go's last-duplicate-wins rule.
func leafProcessOptionsEnv(cmd *exec.Cmd, env interface{}) {
	cmd.Env = append(cmd.Env, os.Environ()...)
	switch env := env.(type) {
	case map[string]interface{}:
		for key, value := range env {
			if text, ok := value.(string); ok {
				cmd.Env = append(cmd.Env, key+"="+text)
			}
		}
	case map[string]string:
		for key, value := range env {
			cmd.Env = append(cmd.Env, key+"="+value)
		}
	}
}

// leafProcessEnvOK reports whether `value` is an env record mapping text to
// text; any other map type or a non-text value is InvalidArgument upstream,
// never a coerced string.
func leafProcessEnvOK(value interface{}) bool {
	switch env := value.(type) {
	case map[string]string:
		return true
	case map[string]interface{}:
		for _, item := range env {
			if _, ok := item.(string); !ok {
				return false
			}
		}
		return true
	}
	return false
}

// leafProcessSpawnOptions mirrors the Rust `SpawnOptions`.
type leafProcessSpawnOptions struct {
	cwd             string
	env             interface{}
	newProcessGroup bool
}

// parseLeafProcessSpawnOptions validates the three-slot spawn options list;
// every slot is required and typed, so a wrong shape is InvalidArgument and
// never a defaulted slot.
func parseLeafProcessSpawnOptions(route string, items []interface{}) (*leafProcessSpawnOptions, *LeafError) {
	if len(items) != 3 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	cwd, fault := leafArgString(route, items, 0)
	if fault != nil || !leafProcessEnvOK(items[1]) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	group, ok := items[2].(bool)
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return &leafProcessSpawnOptions{cwd: cwd, env: items[1], newProcessGroup: group}, nil
}

func (opts *leafProcessSpawnOptions) apply(route string, cmd *exec.Cmd) *LeafError {
	leafProcessOptionsDir(cmd, opts.cwd)
	leafProcessOptionsEnv(cmd, opts.env)
	if opts.newProcessGroup {
		if err := leafProcessSetNewProcessGroup(cmd); err != nil {
			return leafError(LeafKindInvalidArgument, "")
		}
	}
	return nil
}

// leafProcessCaptureOptions mirrors the Rust `CaptureOptions`.
type leafProcessCaptureOptions struct {
	stdin     string
	cwd       string
	env       interface{}
	timeoutMs int64
	raw       bool
}

// parseLeafProcessCaptureOptions validates the five-slot options list in the
// fixed order the Norma wrapper builds.
func parseLeafProcessCaptureOptions(route string, items []interface{}) (*leafProcessCaptureOptions, *LeafError) {
	if len(items) != 5 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	stdin, fault := leafArgString(route, items, 0)
	if fault != nil {
		return nil, fault
	}
	cwd, fault := leafArgString(route, items, 1)
	if fault != nil || !leafProcessEnvOK(items[2]) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	timeoutMs, fault := leafArgInt(route, items, 3)
	if fault != nil {
		return nil, fault
	}
	raw, ok := items[4].(bool)
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if timeoutMs < -1 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return &leafProcessCaptureOptions{
		stdin: stdin, cwd: cwd, env: items[2], timeoutMs: timeoutMs, raw: raw,
	}, nil
}

func (opts *leafProcessCaptureOptions) apply(route string, cmd *exec.Cmd) *LeafError {
	leafProcessOptionsDir(cmd, opts.cwd)
	leafProcessOptionsEnv(cmd, opts.env)
	cmd.Stdin = strings.NewReader(opts.stdin)
	return nil
}

// leafProcessText mirrors Rust's String::from_utf8_lossy, including one
// replacement for each malformed UTF-8 sequence (not each invalid byte).
func leafProcessText(raw []byte) string {
	const replacement = "\uFFFD"
	var text strings.Builder
	for i := 0; i < len(raw); {
		first := raw[i]
		if first < 0x80 {
			text.WriteByte(first)
			i++
			continue
		}

		width, secondMin, secondMax := 0, byte(0x80), byte(0xBF)
		switch {
		case first >= 0xC2 && first <= 0xDF:
			width = 2
		case first == 0xE0:
			width, secondMin = 3, 0xA0
		case first >= 0xE1 && first <= 0xEC || first >= 0xEE && first <= 0xEF:
			width = 3
		case first == 0xED:
			width, secondMax = 3, 0x9F
		case first == 0xF0:
			width, secondMin = 4, 0x90
		case first >= 0xF1 && first <= 0xF3:
			width = 4
		case first == 0xF4:
			width, secondMax = 4, 0x8F
		}
		if width == 0 {
			text.WriteString(replacement)
			i++
			continue
		}
		if i+1 == len(raw) {
			text.WriteString(replacement)
			break
		}
		if raw[i+1] < secondMin || raw[i+1] > secondMax {
			text.WriteString(replacement)
			i++
			continue
		}

		validBytes := 2
		for validBytes < width && i+validBytes < len(raw) &&
			raw[i+validBytes] >= 0x80 && raw[i+validBytes] <= 0xBF {
			validBytes++
		}
		if validBytes < width {
			text.WriteString(replacement)
			i += validBytes
			if i == len(raw) {
				break
			}
			continue
		}
		text.Write(raw[i : i+width])
		i += width
	}
	return text.String()
}

// leafProcessExec answers `processus:exsequi` and `processus:exsequetur`
// (one handler, two registrations) with the shell command's stdout. Any
// command failure is a fault carrying the command as its path.
func leafProcessExec(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:exsequi"
	command, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	if command == "" {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	stdout, err := exec.Command("sh", "-c", command).Output()
	if err != nil {
		return nil, leafErrorFromOS(err, command)
	}
	return leafProcessText(stdout), nil
}

// leafProcessWait removes a tracked process and returns its exit code.
func leafProcessWait(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:exspecta"
	pid, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	leafProcessChildrenMu.Lock()
	process, ok := leafProcessChildren[pid]
	if ok {
		delete(leafProcessChildren, pid)
	}
	leafProcessChildrenMu.Unlock()
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	state, err := process.Wait()
	if err != nil {
		return nil, leafErrorFromOS(err, strconv.FormatInt(pid, 10))
	}
	return int64(state.ExitCode()), nil
}

// leafProcessKill kills a tracked process but leaves it for exspecta to reap.
func leafProcessKill(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:neca"
	pid, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	leafProcessChildrenMu.Lock()
	process, ok := leafProcessChildren[pid]
	if ok {
		_ = process.Kill()
	}
	leafProcessChildrenMu.Unlock()
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return nil, nil
}

// leafProcessNoArgs enforces the empty argument list of the no-argument
// routes; any argument is InvalidArgument (Rust `empty_ok`).
func leafProcessNoArgs(args []interface{}) *LeafError {
	if len(args) != 0 {
		return leafError(LeafKindInvalidArgument, "")
	}
	return nil
}

// leafProcessReadEnv answers `processus:lege` with the same `{present, value}`
// record as the Rust leaf: an unset variable is `{present: false, value: ""}`
// (the Norma wrapper turns that into `none`), a set-to-empty variable is a
// present empty string.
func leafProcessReadEnv(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:lege"
	name, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	value, ok := os.LookupEnv(name)
	return map[string]interface{}{"present": ok, "value": value}, nil
}

// leafProcessCwd answers `processus:sedes`: the current working directory.
func leafProcessCwd(args []interface{}) (interface{}, *LeafError) {
	if fault := leafProcessNoArgs(args); fault != nil {
		return nil, fault
	}
	dir, err := os.Getwd()
	if err != nil {
		return nil, leafErrorFromOS(err, "")
	}
	return dir, nil
}

// leafProcessChdir answers `processus:muta`: change the working directory to
// the path argument. The fault carries that path, so a missing directory is
// NotFound with Path equal to the argument.
func leafProcessChdir(args []interface{}) (interface{}, *LeafError) {
	const route = "processus:muta"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	if err := os.Chdir(path); err != nil {
		return nil, leafErrorFromOS(err, path)
	}
	return nil, nil
}

// leafProcessPid answers `processus:identitas`: the process id.
func leafProcessPid(args []interface{}) (interface{}, *LeafError) {
	if fault := leafProcessNoArgs(args); fault != nil {
		return nil, fault
	}
	return int64(os.Getpid()), nil
}

// leafProcessArgv answers `processus:argumenta`: the program arguments after
// the executable, one item per element (the Rust `argv` reply).
func leafProcessArguments(args []interface{}) (interface{}, *LeafError) {
	if fault := leafProcessNoArgs(args); fault != nil {
		return nil, fault
	}
	return os.Args[1:], nil
}
