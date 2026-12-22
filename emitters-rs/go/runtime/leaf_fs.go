package rt

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"time"
	"unicode/utf8"
)

// Go port of the shared fs leaf (crates/faber-leaf/src/fs.rs): the `solum:*`
// routes. This file holds the read, write, query and status routes; the
// directory, link, rename, copy, touch and path-string routes live in
// leaf_fs_path.go. The async-named routes (`hauriet`, `scribet`, ...) share
// their synchronous twin's handler.
//
// A fault carries only the kind word and the path the Rust leaf names; an
// argument fault carries an empty path. Platform message text never crosses.

// leafFsMaxRangeReadBytes is the largest single `solum:partem` allocation
// (512 MiB), the Rust leaf's MAX_RANGE_READ_BYTES.
const leafFsMaxRangeReadBytes = 512 * 1024 * 1024

func init() {
	registerLeaf("solum:lege", leafFsReadText)
	registerLeaf("solum:hauri", leafFsReadBytes)
	registerLeaf("solum:hauriet", leafFsReadBytes)
	registerLeaf("solum:digere", leafFsDigest)
	registerLeaf("solum:partem", leafFsReadRange)
	registerLeaf("solum:inveni", leafFsFind)
	registerLeaf("solum:carpe", leafFsReadLines)
	registerLeaf("solum:carpiet", leafFsReadLines)
	registerLeaf("solum:scribe", leafFsWriteText)
	registerLeaf("solum:scribet", leafFsWriteText)
	registerLeaf("solum:funde", leafFsWriteBytes)
	registerLeaf("solum:conde", leafFsWriteDurably)
	registerLeaf("solum:appone", leafFsAppendText)
	registerLeaf("solum:apponet", leafFsAppendAsync)
	registerLeaf("solum:exstat", leafFsExists)
	registerLeaf("solum:exstabit", leafFsExists)
	registerLeaf("solum:directoriumne", leafFsIsDirectory)
	registerLeaf("solum:regularene", leafFsIsRegular)
	registerLeaf("solum:legibilene", leafFsIsReadable)
	registerLeaf("solum:vinculumne", leafFsIsSymlink)
	registerLeaf("solum:mensura", leafFsByteLength)
	registerLeaf("solum:modus", leafFsMode)
	registerLeaf("solum:status", leafFsStatus)
	registerLeaf("solum:status_async", leafFsStatus)
}

// leafFsError maps an OS error onto the fixed kind words by errno, the way
// the Rust leaf's FsError::from_io maps io::ErrorKind. The mapping is by
// errno rather than by Go's fs.Err* sentinels because those fold distinct
// kinds together (ENOTEMPTY reads as "exists"; Rust keeps it an Io fault).
func leafFsError(err error, path string) *LeafError {
	if err == nil {
		return nil
	}
	var errno syscall.Errno
	if errors.As(err, &errno) {
		switch errno {
		case syscall.ENOENT:
			return leafError(LeafKindNotFound, path)
		case syscall.EPERM, syscall.EACCES:
			return leafError(LeafKindPermission, path)
		case syscall.EPIPE:
			return leafError(LeafKindClosed, path)
		case syscall.EEXIST:
			return leafError(LeafKindAlreadyExists, path)
		case syscall.EINVAL:
			return leafError(LeafKindInvalidArgument, path)
		case syscall.ETIMEDOUT:
			return leafError(LeafKindTimedOut, path)
		case syscall.ECONNREFUSED:
			return leafError(LeafKindConnectionRefused, path)
		case syscall.ECONNRESET:
			return leafError(LeafKindConnectionReset, path)
		case syscall.EADDRINUSE:
			return leafError(LeafKindAddrInUse, path)
		case syscall.EISDIR:
			return leafError(LeafKindIsADirectory, path)
		case syscall.ENOTDIR:
			return leafError(LeafKindNotADirectory, path)
		}
		return leafError(LeafKindIo, path)
	}
	if errors.Is(err, os.ErrInvalid) {
		return leafError(LeafKindInvalidArgument, path)
	}
	return leafError(LeafKindIo, path)
}

// leafFsLossy is the Go twin of `to_string_lossy`: invalid UTF-8 becomes
// U+FFFD.
func leafFsLossy(text string) string {
	return strings.ToValidUTF8(text, "�")
}

// leafFsArgData reads a byte payload: a []byte, or a list of integers in
// 0..=255 (a `list<b8>` carried inside a `list<value>` opener).
func leafFsArgData(args []interface{}, i int) ([]byte, *LeafError) {
	if i < 0 || i >= len(args) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	if data, ok := args[i].([]byte); ok {
		return data, nil
	}
	list, ok := args[i].([]interface{})
	if !ok {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	data := make([]byte, len(list))
	for j, item := range list {
		value, fault := leafArgInt("solum", []interface{}{item}, 0)
		if fault != nil || value < 0 || value > 255 {
			return nil, leafError(LeafKindInvalidArgument, "")
		}
		data[j] = byte(value)
	}
	return data, nil
}

// leafFsRefuseDirectory faults IsADirectory when path (symlinks followed)
// names a directory.
func leafFsRefuseDirectory(path string) *LeafError {
	if info, err := os.Stat(path); err == nil && info.IsDir() {
		return leafError(LeafKindIsADirectory, path)
	}
	return nil
}

// leafFsReadTextFile reads a whole file as UTF-8 text; invalid UTF-8 is an
// Io fault, as Rust's read_to_string reports InvalidData.
func leafFsReadTextFile(path string) (string, *LeafError) {
	if fault := leafFsRefuseDirectory(path); fault != nil {
		return "", fault
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return "", leafFsError(err, path)
	}
	if !utf8.Valid(data) {
		return "", leafError(LeafKindIo, path)
	}
	return string(data), nil
}

// leafFsReadText answers `solum:lege`: the whole file as text.
func leafFsReadText(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:lege", args, 0)
	if fault != nil {
		return nil, fault
	}
	text, fault := leafFsReadTextFile(path)
	if fault != nil {
		return nil, fault
	}
	return text, nil
}

// leafFsReadBytes answers `solum:hauri`: the whole file as bytes. An optional
// second argument is a byte ceiling; a larger file is InvalidArgument.
func leafFsReadBytes(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:hauri"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	if fault := leafFsRefuseDirectory(path); fault != nil {
		return nil, fault
	}
	if len(args) > 1 {
		ceiling, fault := leafArgInt(route, args, 1)
		if fault != nil {
			return nil, fault
		}
		if ceiling < 0 {
			return nil, leafError(LeafKindInvalidArgument, "")
		}
		info, err := os.Stat(path)
		if err != nil {
			return nil, leafFsError(err, path)
		}
		if info.Size() > ceiling {
			return nil, leafError(LeafKindInvalidArgument, "")
		}
	}
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	return data, nil
}

func leafFsDigest(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:digere"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	defer file.Close()

	hasher := sha256.New()
	if _, err := io.Copy(hasher, file); err != nil {
		return nil, leafFsError(err, path)
	}
	return hex.EncodeToString(hasher.Sum(nil)), nil
}

// leafFsRangeBytes reads up to length bytes at offset. A range past the end
// is short or empty, not a fault.
func leafFsRangeBytes(path string, offset, length int64) ([]byte, *LeafError) {
	if offset < 0 || length < 0 || length > leafFsMaxRangeReadBytes {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	defer file.Close()
	wanted := length
	if info, err := file.Stat(); err == nil {
		switch {
		case info.Mode().IsRegular():
			remaining := info.Size() - offset
			if remaining < 0 {
				remaining = 0
			}
			if remaining < wanted {
				wanted = remaining
			}
		case info.IsDir():
			return nil, leafError(LeafKindIsADirectory, path)
		}
	}
	if _, err := file.Seek(offset, io.SeekStart); err != nil {
		return nil, leafFsError(err, path)
	}
	buf := make([]byte, wanted)
	filled := 0
	for filled < len(buf) {
		n, err := file.Read(buf[filled:])
		filled += n
		if err == io.EOF {
			break
		}
		if err != nil {
			return nil, leafFsError(err, path)
		}
	}
	return buf[:filled], nil
}

// leafFsReadRange answers `solum:partem`: (path, offset, length) -> bytes.
func leafFsReadRange(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:partem"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	offset, fault := leafArgInt(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	length, fault := leafArgInt(route, args, 2)
	if fault != nil {
		return nil, fault
	}
	data, fault := leafFsRangeBytes(path, offset, length)
	if fault != nil {
		return nil, fault
	}
	return data, nil
}

// leafFsFind answers `solum:inveni`: (path, pattern, offset, length) -> the
// absolute offset of the first match in the range, or -1. An empty pattern
// matches at the range start.
func leafFsFind(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:inveni"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	pattern, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	offset, fault := leafArgInt(route, args, 2)
	if fault != nil {
		return nil, fault
	}
	length, fault := leafArgInt(route, args, 3)
	if fault != nil {
		return nil, fault
	}
	window, fault := leafFsRangeBytes(path, offset, length)
	if fault != nil {
		return nil, fault
	}
	if pattern == "" {
		return offset, nil
	}
	position := bytes.Index(window, []byte(pattern))
	if position < 0 || offset > math.MaxInt64-int64(position) {
		return int64(-1), nil
	}
	return offset + int64(position), nil
}

// leafFsSplitLines splits like Rust's str::lines: a line ends at "\n" with an
// optional "\r" before it; the last line need not end; a bare "\r" stays in
// its line.
func leafFsSplitLines(text string) []string {
	lines := []string{}
	for len(text) > 0 {
		end := strings.IndexByte(text, '\n')
		if end < 0 {
			lines = append(lines, text)
			break
		}
		line := text[:end]
		if strings.HasSuffix(line, "\r") {
			line = line[:len(line)-1]
		}
		lines = append(lines, line)
		text = text[end+1:]
	}
	return lines
}

// leafFsReadLines answers `solum:carpe`: the file's lines.
func leafFsReadLines(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:carpe", args, 0)
	if fault != nil {
		return nil, fault
	}
	text, fault := leafFsReadTextFile(path)
	if fault != nil {
		return nil, fault
	}
	return leafFsSplitLines(text), nil
}

// leafFsWriteText answers `solum:scribe`: (path, data) creates or truncates.
func leafFsWriteText(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:scribe"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	data, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	if err := os.WriteFile(path, []byte(data), 0o666); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsWriteBytes answers `solum:funde`: (path, bytes) creates or truncates.
func leafFsWriteBytes(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:funde", args, 0)
	if fault != nil {
		return nil, fault
	}
	data, fault := leafFsArgData(args, 1)
	if fault != nil {
		return nil, fault
	}
	if err := os.WriteFile(path, data, 0o666); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsWriteDurably answers `solum:conde`: (path, text-or-bytes) replaces
// the file atomically.
func leafFsWriteDurably(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:conde", args, 0)
	if fault != nil {
		return nil, fault
	}
	if len(args) < 2 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	var data []byte
	if text, ok := args[1].(string); ok {
		data = []byte(text)
	} else if data, fault = leafFsArgData(args, 1); fault != nil {
		return nil, fault
	}
	if fault := leafFsReplaceDurably(path, data); fault != nil {
		return nil, fault
	}
	return nil, nil
}

// leafFsTempSerial keeps two same-instant durable writes from one process on
// distinct temporary names.
var leafFsTempSerial atomic.Uint64

// leafFsReplaceDurably is the durable whole-file replace. Order: open the
// parent directory, write a hidden sibling temporary, flush it, rename it
// over the target, flush the directory entry. The temporary lives in the
// target's directory so the rename stays on one filesystem. A failure before
// the rename leaves the previous complete file and removes the temporary.
func leafFsReplaceDurably(target string, data []byte) *LeafError {
	parent, ok := leafFsParent(target)
	if !ok || parent == "" {
		parent = "."
	}
	name := leafFsFileName(target)
	if name == "" {
		return leafError(LeafKindInvalidArgument, "")
	}
	temp := leafFsPush(parent, "."+leafFsLossy(name)+".faber-conde-"+
		strconv.Itoa(os.Getpid())+"-"+strconv.FormatInt(time.Now().UnixNano(), 10)+"-"+
		strconv.FormatUint(leafFsTempSerial.Add(1), 10))
	directory, err := os.Open(parent)
	if err != nil {
		return leafFsError(err, target)
	}
	defer directory.Close()

	staged := func() *LeafError {
		file, err := os.OpenFile(temp, os.O_WRONLY|os.O_CREATE|os.O_TRUNC, 0o666)
		if err != nil {
			return leafFsError(err, target)
		}
		if _, err := file.Write(data); err != nil {
			file.Close()
			return leafFsError(err, target)
		}
		if err := file.Sync(); err != nil {
			file.Close()
			return leafFsError(err, target)
		}
		if err := file.Close(); err != nil {
			return leafFsError(err, target)
		}
		if err := syscall.Rename(temp, target); err != nil {
			return leafFsError(err, target)
		}
		if err := directory.Sync(); err != nil {
			return leafFsError(err, target)
		}
		return nil
	}()
	if staged != nil {
		// Best-effort: the staging error is the outcome that matters.
		os.Remove(temp)
		return staged
	}
	return nil
}

// leafFsAppendAsync refuses byte payloads until this host supports them.
func leafFsAppendAsync(args []interface{}) (interface{}, *LeafError) {
	if len(args) > 1 {
		switch args[1].(type) {
		case []byte, []interface{}:
			return nil, leafError(LeafKindUnavailable, "")
		}
	}
	return leafFsAppendText(args)
}

// leafFsAppendText answers `solum:appone`: (path, data) appends, creating.
func leafFsAppendText(args []interface{}) (interface{}, *LeafError) {
	const route = "solum:appone"
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	data, fault := leafArgString(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_APPEND|os.O_CREATE, 0o666)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	if _, err := file.WriteString(data); err != nil {
		file.Close()
		return nil, leafFsError(err, path)
	}
	if err := file.Close(); err != nil {
		return nil, leafFsError(err, path)
	}
	return nil, nil
}

// leafFsQuery answers one boolean predicate over a followed-symlink stat;
// any stat failure is false, never a fault.
func leafFsQuery(route string, args []interface{}, test func(os.FileInfo) bool) (interface{}, *LeafError) {
	path, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Stat(path)
	return err == nil && test(info), nil
}

// leafFsExists answers `solum:exstat`: whether the path exists (symlinks
// followed).
func leafFsExists(args []interface{}) (interface{}, *LeafError) {
	return leafFsQuery("solum:exstat", args, func(os.FileInfo) bool { return true })
}

// leafFsIsDirectory answers `solum:directoriumne`.
func leafFsIsDirectory(args []interface{}) (interface{}, *LeafError) {
	return leafFsQuery("solum:directoriumne", args, func(info os.FileInfo) bool { return info.IsDir() })
}

// leafFsIsRegular answers `solum:regularene`.
func leafFsIsRegular(args []interface{}) (interface{}, *LeafError) {
	return leafFsQuery("solum:regularene", args, func(info os.FileInfo) bool { return info.Mode().IsRegular() })
}

// leafFsIsReadable answers `solum:legibilene`: a regular file the process
// can open for reading.
func leafFsIsReadable(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:legibilene", args, 0)
	if fault != nil {
		return nil, fault
	}
	if info, err := os.Stat(path); err != nil || !info.Mode().IsRegular() {
		return false, nil
	}
	file, err := os.Open(path)
	if err != nil {
		return false, nil
	}
	file.Close()
	return true, nil
}

// leafFsIsSymlink answers `solum:vinculumne`: the path itself is a symlink.
func leafFsIsSymlink(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:vinculumne", args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Lstat(path)
	return err == nil && info.Mode()&os.ModeSymlink != 0, nil
}

// leafFsByteLength answers `solum:mensura`: the file size (symlinks
// followed).
func leafFsByteLength(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:mensura", args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	return info.Size(), nil
}

// leafFsStatFields reads the unix mode bits (07777), link count, owner and
// group of one stat result.
func leafFsStatFields(info os.FileInfo) (mode, links, owner, group int64) {
	if stat, ok := info.Sys().(*syscall.Stat_t); ok {
		return int64(stat.Mode) & 0o7777, int64(stat.Nlink), int64(stat.Uid), int64(stat.Gid)
	}
	return 0, 1, 0, 0
}

// leafFsMode answers `solum:modus`: the permission bits (symlinks followed).
func leafFsMode(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:modus", args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Stat(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	mode, _, _, _ := leafFsStatFields(info)
	return mode, nil
}

// leafFsStatus answers `solum:status`: the tabula Norma turns into a
// FileStatus. It reads the path itself, not a symlink target.
func leafFsStatus(args []interface{}) (interface{}, *LeafError) {
	path, fault := leafArgString("solum:status", args, 0)
	if fault != nil {
		return nil, fault
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, leafFsError(err, path)
	}
	var modified int64
	if mtime := info.ModTime(); !mtime.Before(time.Unix(0, 0)) {
		modified = mtime.UnixMilli()
	}
	mode, links, owner, group := leafFsStatFields(info)
	return map[string]interface{}{
		"mode":         mode,
		"link_count":   links,
		"owner":        owner,
		"group":        group,
		"byte_length":  info.Size(),
		"modified":     modified,
		"is_directory": info.IsDir(),
		"is_symlink":   info.Mode()&os.ModeSymlink != 0,
	}, nil
}
