package rt

import (
	"io"
	"os"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

// The directory, link, rename, copy, touch, mode-set, remove and path-string
// halves of the Go fs leaf (crates/faber-leaf/src/fs.rs). The path-string
// routes follow Rust's std::path on unix, not Go's path/filepath, so a
// program sees one answer on every target: `a//b` keeps its parent `a`,
// `a/b/` has the name `b`, `.bashrc` has no extension.

func init() {
	registerLeaf("solum:sequere", leafFsReadLink)
	registerLeaf("solum:sequetur", leafFsReadLink)
	registerLeaf("solum:vincula", leafFsCreateLink)
	registerLeaf("solum:dele", leafFsDelete)
	registerLeaf("solum:delet", leafFsDelete)
	registerLeaf("solum:copy", leafFsCopy)
	registerLeaf("solum:copy_async", leafFsCopy)
	registerLeaf("solum:renomina", leafFsRename)
	registerLeaf("solum:renominabit", leafFsRename)
	registerLeaf("solum:tange", leafFsTouch)
	registerLeaf("solum:tanget", leafFsTouch)
	registerLeaf("solum:modum", leafFsSetMode)
	registerLeaf("solum:crea", leafFsCreateDir)
	registerLeaf("solum:creabit", leafFsCreateDir)
	registerLeaf("solum:enumera", leafFsListDir)
	registerLeaf("solum:enumerabit", leafFsListDir)
	registerLeaf("solum:amputa", leafFsRemoveTree)
	registerLeaf("solum:amputabit", leafFsRemoveTree)
	registerLeaf("solum:iunge", leafFsJoin)
	registerLeaf("solum:parens", leafFsParentRoute)
	registerLeaf("solum:nomen", leafFsNameRoute)
	registerLeaf("solum:suffixum", leafFsExtensionRoute)
	registerLeaf("solum:absolve", leafFsResolve)
	registerLeaf("solum:domus", leafFsHome)
	registerLeaf("solum:temporarium", leafFsTempDir)
}

// ---- path strings (Rust std::path semantics, unix) ----

const (
	leafFsRoot = iota
	leafFsCurDir
	leafFsParentDir
	leafFsNormal
)

type leafFsComponent struct {
	kind       int
	start, end int
}

// leafFsComponents splits a path the way Rust's Path::components does: a
// leading "/" is the root, repeated separators collapse, a "." is a component
// only at the very start of a rootless path, ".." is a parent component.
func leafFsComponents(path string) []leafFsComponent {
	var out []leafFsComponent
	i := 0
	rooted := strings.HasPrefix(path, "/")
	if rooted {
		out = append(out, leafFsComponent{leafFsRoot, 0, 1})
		i = 1
	}
	for i < len(path) {
		if path[i] == '/' {
			i++
			continue
		}
		j := i
		for j < len(path) && path[j] != '/' {
			j++
		}
		switch path[i:j] {
		case ".":
			if i == 0 && !rooted {
				out = append(out, leafFsComponent{leafFsCurDir, i, j})
			}
		case "..":
			out = append(out, leafFsComponent{leafFsParentDir, i, j})
		default:
			out = append(out, leafFsComponent{leafFsNormal, i, j})
		}
		i = j
	}
	return out
}

// leafFsParent is Path::parent: the path minus its last component, kept as a
// slice of the original text. A root or empty path has no parent.
func leafFsParent(path string) (string, bool) {
	comps := leafFsComponents(path)
	if len(comps) == 0 || comps[len(comps)-1].kind == leafFsRoot {
		return "", false
	}
	if len(comps) == 1 {
		return "", true
	}
	return path[:comps[len(comps)-2].end], true
}

// leafFsFileName is Path::file_name: the last component when it is a normal
// name, else "".
func leafFsFileName(path string) string {
	comps := leafFsComponents(path)
	if len(comps) == 0 {
		return ""
	}
	last := comps[len(comps)-1]
	if last.kind != leafFsNormal {
		return ""
	}
	return path[last.start:last.end]
}

// leafFsExtension is Path::extension: the text after the last dot of the
// file name, "" when the name has no dot or only a leading dot. The reply is
// that text without the dot, and ok is whether an extension exists.
func leafFsExtension(path string) (string, bool) {
	name := leafFsFileName(path)
	dot := strings.LastIndexByte(name, '.')
	if name == ".." || dot <= 0 {
		return "", false
	}
	return name[dot+1:], true
}

// leafFsPush is PathBuf::push: an absolute part replaces the path, any other
// part is appended after a separator when the path is non-empty and does not
// already end in one.
func leafFsPush(base, part string) string {
	if strings.HasPrefix(part, "/") {
		return part
	}
	if base != "" && !strings.HasSuffix(base, "/") {
		base += "/"
	}
	return base + part
}

// leafFsJoinParts reads the `solum:iunge` argument: one string list, or the
// flattened strings of a list opener. No argument is InvalidArgument; an
// intact empty list joins to "".
func leafFsJoinParts(args []interface{}) ([]string, *LeafError) {
	if len(args) == 0 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if len(args) == 1 {
		switch list := args[0].(type) {
		case []string:
			return list, nil
		case []interface{}:
			args = list
		}
	}
	parts := make([]string, len(args))
	for i, arg := range args {
		text, ok := arg.(string)
		if !ok {
			return nil, leafError(LeafKindInvalidArgument, "")
		}
		parts[i] = text
	}
	return parts, nil
}

// leafFsJoin answers `solum:iunge`: join path segments.
func leafFsJoin(args []interface{}) (interface{}, *LeafError) {
	parts, fault := leafFsJoinParts(args)
	if fault != nil {
		return nil, fault
	}
	path := ""
	for _, part := range parts {
		path = leafFsPush(path, part)
	}
	return leafFsLossy(path), nil
}

// leafFsParentRoute answers `solum:parens`: the parent path, "" when none.
func leafFsParentRoute(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:parens", args, 0)
	if fault != nil {
		return nil, fault
	}
	parent, _ := leafFsParent(path)
	return leafFsLossy(parent), nil
}

// leafFsNameRoute answers `solum:nomen`: the final segment, "" when none.
func leafFsNameRoute(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:nomen", args, 0)
	if fault != nil {
		return nil, fault
	}
	return leafFsLossy(leafFsFileName(path)), nil
}

// leafFsExtensionRoute answers `solum:suffixum`: the extension with its
// leading dot, "" when none.
func leafFsExtensionRoute(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:suffixum", args, 0)
	if fault != nil {
		return nil, fault
	}
	if ext, ok := leafFsExtension(path); ok {
		return leafFsLossy("." + ext), nil
	}
	return "", nil
}

// leafFsResolve answers `solum:absolve`: the canonical path, or, when the
// path cannot be canonicalised (it does not exist yet), an absolute path
// as-is or a relative one joined onto the working directory.
func leafFsResolve(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:absolve", args, 0)
	if fault != nil {
		return nil, fault
	}
	absolute := path
	cwd, cwdErr := os.Getwd()
	if !strings.HasPrefix(path, "/") && cwdErr == nil {
		absolute = leafFsPush(cwd, path)
	}
	if path != "" {
		if canonical, err := filepath.EvalSymlinks(absolute); err == nil {
			return leafFsLossy(canonical), nil
		}
	}
	return leafFsLossy(absolute), nil
}

// leafFsNoArgs enforces the empty argument list of `domus` and
// `temporarium`.
func leafFsNoArgs(args []interface{}) *LeafError {
	if len(args) != 0 {
		return leafError(LeafKindInvalidArgument, "")
	}
	return nil
}

// leafFsHome answers `solum:domus`: $HOME, "/" when unset.
func leafFsHome(args []interface{}) (interface{}, *LeafError) {
	if fault := leafFsNoArgs(args); fault != nil {
		return nil, fault
	}
	if home, ok := os.LookupEnv("HOME"); ok && strings.ToValidUTF8(home, "") == home {
		return home, nil
	}
	return "/", nil
}

// leafFsTempDir answers `solum:temporarium`: the canonical temporary
// directory without a trailing separator, so it agrees with the canonical
// working directory after a chdir.
func leafFsTempDir(args []interface{}) (interface{}, *LeafError) {
	if fault := leafFsNoArgs(args); fault != nil {
		return nil, fault
	}
	path := os.TempDir()
	if canonical, err := filepath.EvalSymlinks(path); err == nil {
		path = canonical
	}
	// A filesystem root has no parent and keeps its separator; trimming it
	// would leave an empty string.
	if _, ok := leafFsParent(path); !ok {
		return leafFsLossy(path), nil
	}
	return leafFsLossy(strings.TrimRight(path, "/")), nil
}

// ---- links, delete, copy, rename, touch, mode ----

// leafFsReadLink answers `solum:sequere`: the target a symlink names.
func leafFsReadLink(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:sequere", args, 0)
	if fault != nil {
		return nil, fault
	}
	target, err := os.Readlink(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	return leafFsLossy(target), nil
}

// leafFsCreateLink answers `solum:vincula`: (source, destination) makes
// `destination` a symlink to `source`. A fault carries the destination.
func leafFsCreateLink(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:vincula"
	source, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	destination, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	if err := syscall.Symlink(source, destination); err != nil {
		return nil, leafFsError(err, destination)
	}
	return nil, nil
}

// leafFsDelete answers `solum:dele`: remove one non-directory entry. A
// directory is IsADirectory, a symlink is removed itself.
func leafFsDelete(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:dele", args, 0)
	if fault != nil {
		return nil, fault
	}
	if info, err := os.Lstat(path); err == nil && info.IsDir() {
		return nil, leafError(LeafKindIsADirectory, path)
	}
	if err := syscall.Unlink(path); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsCopy answers `solum:copy`: (source, destination) copies one regular
// file's bytes and permission bits. Every fault carries the source, the
// Rust leaf's rule.
func leafFsCopy(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:copy"
	source, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	destination, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	reader, err := os.Open(source)
	if err != nil {
		return nil, leafFsError(err, source)
	}
	defer reader.Close()
	info, err := reader.Stat()
	if err != nil {
		return nil, leafFsError(err, source)
	}
	if !info.Mode().IsRegular() {
		return nil, leafError(LeafKindInvalidArgument, source)
	}
	mode, _, _, _ := leafFsStatFields(info)
	writer, err := os.OpenFile(destination, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, os.FileMode(mode&0o777))
	if err != nil {
		return nil, leafFsError(err, source)
	}
	if wInfo, err := writer.Stat(); err == nil && wInfo.Mode().IsRegular() {
		if err := syscall.Fchmod(int(writer.Fd()), uint32(mode)); err != nil {
			writer.Close()
			return nil, leafFsError(err, source)
		}
	}
	if _, err := io.Copy(writer, reader); err != nil {
		writer.Close()
		return nil, leafFsError(err, source)
	}
	if err := writer.Close(); err != nil {
		return nil, leafFsError(err, source)
	}
	return nil, nil
}

// leafFsRename answers `solum:renomina`: (source, destination). A fault
// carries the source.
func leafFsRename(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:renomina"
	source, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	destination, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	if err := syscall.Rename(source, destination); err != nil {
		return nil, leafFsError(err, source)
	}
	return nil, nil
}

// leafFsTouch answers `solum:tange`: advance an existing path's mtime
// without touching its content, or create an empty file.
func leafFsTouch(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:tange", args, 0)
	if fault != nil {
		return nil, fault
	}
	if _, err := os.Stat(path); err == nil {
		now := time.Now()
		if err := os.Chtimes(path, now, now); err != nil {
			return nil, leafFsError(err, path)
		}
		return nil, nil
	}
	if err := os.WriteFile(path, nil, 0o666); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsSetMode answers `solum:modum`: (path, mode) sets the raw mode bits
// (setuid, setgid and sticky included). A mode outside 0..=2^32-1 is
// InvalidArgument.
func leafFsSetMode(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:modum"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	mode, fault := leafArgInt(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	if mode < 0 || mode > 0xFFFFFFFF {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if err := syscall.Chmod(path, uint32(mode)); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// ---- directories ----

// leafFsIsDir reports whether path (symlinks followed) is a directory.
func leafFsIsDir(path string) bool {
	info, err := os.Stat(path)
	return err == nil && info.IsDir()
}

// leafFsMkdirAll is Rust's create_dir_all: an empty path is done, an
// existing directory is done, a missing parent is created first. An
// existing non-directory keeps mkdir's own fault (AlreadyExists).
func leafFsMkdirAll(path string) error {
	if path == "" {
		return nil
	}
	err := syscall.Mkdir(path, 0o777)
	if err == nil {
		return nil
	}
	if err != syscall.ENOENT {
		if leafFsIsDir(path) {
			return nil
		}
		return err
	}
	parent, ok := leafFsParent(path)
	if !ok {
		return syscall.EIO
	}
	if err := leafFsMkdirAll(parent); err != nil {
		return err
	}
	if err := syscall.Mkdir(path, 0o777); err != nil && !leafFsIsDir(path) {
		return err
	}
	return nil
}

// leafFsCreateDir answers `solum:crea`: create a directory and its missing
// parents.
func leafFsCreateDir(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:crea", args, 0)
	if fault != nil {
		return nil, fault
	}
	if err := leafFsMkdirAll(path); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsListDir answers `solum:enumera`: the entry names of a directory, in
// directory order, without "." and "..". A non-directory is NotADirectory.
func leafFsListDir(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:enumera", args, 0)
	if fault != nil {
		return nil, fault
	}
	dir, err := os.Open(path)
	if err != nil {
		if info, statErr := os.Stat(path); statErr == nil && !info.IsDir() {
			return nil, leafError(LeafKindNotADirectory, path)
		}
		return nil, leafFsError(err, path)
	}
	defer dir.Close()
	if info, err := dir.Stat(); err == nil && !info.IsDir() {
		return nil, leafError(LeafKindNotADirectory, path)
	}
	names, err := dir.Readdirnames(-1)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	out := make([]string, len(names))
	for i, name := range names {
		out[i] = leafFsLossy(name)
	}
	return out, nil
}

// leafFsRemoveTree answers `solum:amputa`: remove a directory and
// everything under it. A symlink is unlinked, never followed; a missing path
// is NotFound and a plain file is NotADirectory.
func leafFsRemoveTree(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:amputa", args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	switch {
	case info.Mode()&os.ModeSymlink != 0:
		err = syscall.Unlink(path)
	case !info.IsDir():
		return nil, leafError(LeafKindNotADirectory, path)
	default:
		err = os.RemoveAll(path)
	}
	if err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}
