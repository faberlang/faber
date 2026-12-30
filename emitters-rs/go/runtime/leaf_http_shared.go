package rt

import (
	"errors"
	"io"
	"io/fs"
	"net"
	"os"
	"reflect"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

// The http leaf bridge for generated Go programs: Go ports of the shared
// Norma http leaf (crates/faber-leaf/src/http.rs). This file holds what the
// client and the server halves share: the process-global handle tables, the
// timeout-carrying connection, argument and header carriers, the HTTP/1.1
// message reader and the error mapping. Like the Rust leaf, the protocol is
// parsed here, over raw TCP (and crypto/tls), not through net/http.

const (
	leafHttpDefaultMaxBody = 1048576
	leafHttpDefaultTimeout = 60 * time.Second
	// leafHttpMaxChunkLine is the longest chunk-size line either direction
	// accepts; a longer one is hostile.
	leafHttpMaxChunkLine = 64
	leafHttpMaxHead      = 64 * 1024
	leafHttpMaxHeaders   = 64
)

// leafHttpAgent is one `http:agent` handle: the per-call timeout and an
// optional extra CA bundle path for TLS.
type leafHttpAgent struct {
	timeout time.Duration
	caPath  string
	hasCA   bool
}

// leafHttpReader is one open response body (`http:request_open` /
// `http:request_head`): bytes read past the head, the declared length when
// there is one, and whether the body is chunked.
type leafHttpReader struct {
	conn         net.Conn
	leftover     []byte
	hasRemaining bool
	remaining    uint64
	chunked      bool
	done         bool
}

// leafHttpWriter is one open chunked response (`http:respond_open`).
type leafHttpWriter struct{ conn net.Conn }

// leafHttpUpload is one open chunked client request (`http:upload_open`).
type leafHttpUpload struct{ conn net.Conn }

// leafHttpPending is one written request awaiting its response head
// (`http:request_send` / `http:upload_finish`).
type leafHttpPending struct{ conn net.Conn }

// leafHttpRequest is one accepted request awaiting its response.
type leafHttpRequest struct {
	conn    net.Conn
	headers []leafHttpHeader
}

var (
	leafHttpMu       sync.Mutex
	leafHttpHandles  = make(map[int64]interface{})
	leafHttpRequests = make(map[string]*leafHttpRequest)
	leafHttpNextID   atomic.Int64
	leafHttpNextConn atomic.Int64
)

func init() {
	leafHttpNextID.Store(1)
	leafHttpNextConn.Store(1)
}

func leafHttpInsert(handle interface{}) int64 {
	id := leafHttpNextID.Add(1) - 1
	leafHttpMu.Lock()
	leafHttpHandles[id] = handle
	leafHttpMu.Unlock()
	return id
}

func leafHttpRestore(id int64, handle interface{}) {
	leafHttpMu.Lock()
	leafHttpHandles[id] = handle
	leafHttpMu.Unlock()
}

// leafHttpTake removes handle id from the table. Like the Rust leaf, a handle
// being worked on is out of the table, so a second concurrent use of it
// reports a closed handle.
func leafHttpTake(id int64) (interface{}, bool) {
	leafHttpMu.Lock()
	defer leafHttpMu.Unlock()
	handle, ok := leafHttpHandles[id]
	if ok {
		delete(leafHttpHandles, id)
	}
	return handle, ok
}

func leafHttpPeek(id int64) (interface{}, bool) {
	leafHttpMu.Lock()
	defer leafHttpMu.Unlock()
	handle, ok := leafHttpHandles[id]
	return handle, ok
}

func leafHttpTakeRequest(id string) (*leafHttpRequest, bool) {
	leafHttpMu.Lock()
	defer leafHttpMu.Unlock()
	slot, ok := leafHttpRequests[id]
	if ok {
		delete(leafHttpRequests, id)
	}
	return slot, ok
}

// leafHttpCloseHandle releases whatever a handle owns.
func leafHttpCloseHandle(handle interface{}) {
	switch h := handle.(type) {
	case *leafHttpListener:
		_ = h.ln.Close()
	case *leafHttpReader:
		_ = h.conn.Close()
	case *leafHttpWriter:
		_ = h.conn.Close()
	case *leafHttpUpload:
		_ = h.conn.Close()
	case *leafHttpPending:
		_ = h.conn.Close()
	}
}

// leafHttpConn carries the per-operation timeout: every read and every write
// gets a fresh deadline, as the Rust leaf's socket read and write timeouts do.
type leafHttpConn struct {
	net.Conn
	timeout time.Duration
}

func (c *leafHttpConn) Read(p []byte) (int, error) {
	_ = c.Conn.SetReadDeadline(time.Now().Add(c.timeout))
	return c.Conn.Read(p)
}

func (c *leafHttpConn) Write(p []byte) (int, error) {
	_ = c.Conn.SetWriteDeadline(time.Now().Add(c.timeout))
	return c.Conn.Write(p)
}

// leafHttpIoFault maps an I/O failure onto the kind words the way the Rust
// leaf's `LeafError::from_io` does. A stream the peer closed reads as a
// broken pipe there and is `Closed`; end of file mid-message is `Io`.
func leafHttpIoFault(err error, path string) *LeafError {
	var netErr net.Error
	switch {
	case err == nil:
		return nil
	case errors.Is(err, os.ErrDeadlineExceeded):
		return leafError(LeafKindTimedOut, path)
	case errors.Is(err, syscall.ECONNREFUSED):
		return leafError(LeafKindConnectionRefused, path)
	case errors.Is(err, syscall.ECONNRESET):
		return leafError(LeafKindConnectionReset, path)
	case errors.Is(err, syscall.EPIPE), errors.Is(err, net.ErrClosed):
		return leafError(LeafKindClosed, path)
	case errors.Is(err, syscall.EADDRINUSE):
		return leafError(LeafKindAddrInUse, path)
	case errors.Is(err, fs.ErrNotExist):
		return leafError(LeafKindNotFound, path)
	case errors.Is(err, fs.ErrPermission):
		return leafError(LeafKindPermission, path)
	case errors.Is(err, fs.ErrExist):
		return leafError(LeafKindAlreadyExists, path)
	case errors.Is(err, syscall.EINVAL):
		return leafError(LeafKindInvalidArgument, path)
	case errors.As(err, &netErr) && netErr.Timeout():
		return leafError(LeafKindTimedOut, path)
	default:
		return leafError(LeafKindIo, path)
	}
}

func leafHttpInvalid() *LeafError { return leafError(LeafKindInvalidArgument, "") }
func leafHttpClosed() *LeafError  { return leafError(LeafKindClosed, "") }

// leafHttpPeerGone reports a read error that means the peer went away
// mid-stream; reading past a closed peer ends the message instead of raising.
func leafHttpPeerGone(err error) bool {
	return errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) ||
		errors.Is(err, syscall.ECONNRESET) || errors.Is(err, syscall.EPIPE)
}

// ---------------------------------------------------------------------------
// Argument carriers. The Rust leaf folds each opener element into one of
// Nil, Str, Int, Bool, Bytes, Strs, Map or List; the same classes are read
// here from the Go value shapes the bridge hands over.

const (
	leafHttpNil = iota
	leafHttpStr
	leafHttpIntKind
	leafHttpBool
	leafHttpBytes
	leafHttpStrs
	leafHttpMap
	leafHttpList
	leafHttpOther
)

func leafHttpInt(value interface{}) (int64, bool) {
	switch v := reflect.ValueOf(value); v.Kind() {
	case reflect.Int, reflect.Int8, reflect.Int16, reflect.Int32, reflect.Int64:
		return v.Int(), true
	case reflect.Uint, reflect.Uint8, reflect.Uint16, reflect.Uint32, reflect.Uint64:
		return int64(v.Uint()), true
	}
	return 0, false
}

func leafHttpKindOf(value interface{}) int {
	switch v := value.(type) {
	case nil:
		return leafHttpNil
	case string:
		return leafHttpStr
	case bool:
		return leafHttpBool
	case []byte:
		return leafHttpBytes
	case []string:
		return leafHttpStrs
	case map[string]interface{}, map[string]string:
		return leafHttpMap
	case []map[string]interface{}, []map[string]string:
		return leafHttpList
	case []interface{}:
		allStrings, allBytes := true, len(v) > 0
		for _, item := range v {
			if _, ok := item.(string); !ok {
				allStrings = false
			}
			if n, ok := leafHttpInt(item); !ok || n < 0 || n > 255 {
				allBytes = false
			}
		}
		switch {
		case allStrings:
			return leafHttpStrs
		case allBytes:
			return leafHttpBytes
		}
		return leafHttpList
	}
	if _, ok := leafHttpInt(value); ok {
		return leafHttpIntKind
	}
	return leafHttpOther
}

// leafHttpBodyOf reads a body slot: text and bytes carry their bytes, every
// other value is an empty body.
func leafHttpBodyOf(value interface{}) []byte {
	switch leafHttpKindOf(value) {
	case leafHttpStr:
		return []byte(value.(string))
	case leafHttpBytes:
		if raw, ok := value.([]byte); ok {
			return raw
		}
		list := value.([]interface{})
		out := make([]byte, len(list))
		for i, item := range list {
			n, _ := leafHttpInt(item)
			out[i] = byte(n)
		}
		return out
	}
	return nil
}

// leafHttpHeader is one header row; the list keeps arrival order.
type leafHttpHeader struct{ name, value string }

func leafHttpStringField(row interface{}, key string) (string, bool) {
	switch m := row.(type) {
	case map[string]interface{}:
		text, ok := m[key].(string)
		return text, ok
	case map[string]string:
		text, ok := m[key]
		return text, ok
	}
	return "", false
}

// leafHttpHeadersOf reads a headers slot: none or a list of text is no
// headers, a list of `{name, value}` maps is the rows, a map is its pairs.
func leafHttpHeadersOf(value interface{}) ([]leafHttpHeader, *LeafError) {
	switch leafHttpKindOf(value) {
	case leafHttpNil, leafHttpStrs:
		return nil, nil
	case leafHttpList:
		var rows []interface{}
		switch list := value.(type) {
		case []interface{}:
			rows = list
		case []map[string]interface{}:
			for _, row := range list {
				rows = append(rows, row)
			}
		case []map[string]string:
			for _, row := range list {
				rows = append(rows, row)
			}
		}
		var headers []leafHttpHeader
		for _, row := range rows {
			name, nameOK := leafHttpStringField(row, "name")
			text, valueOK := leafHttpStringField(row, "value")
			if nameOK && valueOK {
				headers = append(headers, leafHttpHeader{name, text})
			}
		}
		return headers, nil
	case leafHttpMap:
		pairs := map[string]string{}
		switch m := value.(type) {
		case map[string]interface{}:
			for key, item := range m {
				if text, ok := item.(string); ok {
					pairs[key] = text
				}
			}
		case map[string]string:
			pairs = m
		}
		keys := make([]string, 0, len(pairs))
		for key := range pairs {
			keys = append(keys, key)
		}
		sort.Strings(keys)
		headers := make([]leafHttpHeader, 0, len(keys))
		for _, key := range keys {
			headers = append(headers, leafHttpHeader{key, pairs[key]})
		}
		return headers, nil
	}
	return nil, leafHttpInvalid()
}

// leafHttpHeadersAt reads the headers slot at index; an absent slot is none.
func leafHttpHeadersAt(args []interface{}, index int) ([]leafHttpHeader, *LeafError) {
	if index >= len(args) {
		return nil, nil
	}
	return leafHttpHeadersOf(args[index])
}

func leafHttpBodyAt(args []interface{}, index int) []byte {
	if index >= len(args) {
		return nil
	}
	return leafHttpBodyOf(args[index])
}

// leafHttpHeadersReply is the `[{name, value}]` carrier Norma folds back.
func leafHttpHeadersReply(headers []leafHttpHeader) []interface{} {
	out := make([]interface{}, len(headers))
	for i, header := range headers {
		out[i] = map[string]interface{}{"name": header.name, "value": header.value}
	}
	return out
}

// leafHttpText mirrors Rust's String::from_utf8_lossy.
func leafHttpText(raw []byte) string { return leafProcessText(raw) }

func leafHttpWriteHeaders(head *strings.Builder, headers []leafHttpHeader) {
	for _, header := range headers {
		head.WriteString(header.name)
		head.WriteString(": ")
		head.WriteString(header.value)
		head.WriteString("\r\n")
	}
}

// ---------------------------------------------------------------------------
// The HTTP/1.1 message reader.

// leafHttpMessage is one parsed request or response head plus the body bytes
// read with it.
type leafHttpMessage struct {
	status        int
	method        string
	target        string
	headers       []leafHttpHeader
	body          []byte
	contentLength uint64
	hasLength     bool
	chunked       bool
}

func leafHttpIsTokenChar(c byte) bool {
	switch {
	case c >= '0' && c <= '9', c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z':
		return true
	}
	return strings.IndexByte("!#$%&'*+-.^_`|~", c) >= 0
}

func leafHttpIsToken(text string) bool {
	if text == "" {
		return false
	}
	for i := 0; i < len(text); i++ {
		if !leafHttpIsTokenChar(text[i]) {
			return false
		}
	}
	return true
}

func leafHttpHasControl(text string) bool {
	for i := 0; i < len(text); i++ {
		if text[i] < 0x20 || text[i] == 0x7f {
			return true
		}
	}
	return false
}

// leafHttpParseHead parses a head that ends in the blank line. It is as strict
// as httparse: exact `HTTP/1.0|1.1`, a three-digit status, a token method, a
// token header name, no folded lines, at most 64 headers.
func leafHttpParseHead(head []byte, response bool) (*leafHttpMessage, bool) {
	text := string(head[:len(head)-4])
	lines := strings.Split(text, "\r\n")
	first, rest := lines[0], lines[1:]
	msg := &leafHttpMessage{}
	if response {
		if len(first) < 12 || !strings.HasPrefix(first, "HTTP/1.") ||
			(first[7] != '0' && first[7] != '1') || first[8] != ' ' {
			return nil, false
		}
		code, err := strconv.Atoi(first[9:12])
		if err != nil || code < 0 || first[9] < '0' || first[9] > '9' {
			return nil, false
		}
		if tail := first[12:]; tail != "" && (tail[0] != ' ' || leafHttpHasControl(tail[1:])) {
			return nil, false
		}
		msg.status = code
	} else {
		parts := strings.Split(first, " ")
		if len(parts) != 3 || !leafHttpIsToken(parts[0]) || parts[1] == "" ||
			leafHttpHasControl(parts[1]) {
			return nil, false
		}
		version := parts[2]
		if len(version) != 8 || !strings.HasPrefix(version, "HTTP/1.") ||
			(version[7] != '0' && version[7] != '1') {
			return nil, false
		}
		msg.method, msg.target = parts[0], parts[1]
	}
	for _, line := range rest {
		if line == "" {
			break
		}
		if len(msg.headers) >= leafHttpMaxHeaders {
			return nil, false
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 || !leafHttpIsToken(line[:colon]) {
			return nil, false
		}
		value := strings.Trim(line[colon+1:], " \t")
		for i := 0; i < len(value); i++ {
			if (value[i] < 0x20 && value[i] != '\t') || value[i] == 0x7f {
				return nil, false
			}
		}
		msg.headers = append(msg.headers, leafHttpHeader{line[:colon], value})
	}
	for _, header := range msg.headers {
		switch {
		case strings.EqualFold(header.name, "transfer-encoding") &&
			strings.Contains(strings.ToLower(header.value), "chunked"):
			msg.chunked = true
		case !msg.hasLength && strings.EqualFold(header.name, "content-length"):
			if length, err := strconv.ParseUint(header.value, 10, 64); err == nil {
				msg.contentLength, msg.hasLength = length, true
			}
		}
	}
	return msg, true
}

func leafHttpFindHeadEnd(buf []byte, from int) int {
	if from < 0 {
		from = 0
	}
	for i := from; i+4 <= len(buf); i++ {
		if buf[i] == '\r' && buf[i+1] == '\n' && buf[i+2] == '\r' && buf[i+3] == '\n' {
			return i + 4
		}
	}
	return -1
}

// leafHttpReadMessage reads one message head and, when drain is set, its
// body. A client reads a response for an `http:request*` call; a server reads
// a request for `http:accept`.
func leafHttpReadMessage(conn net.Conn, maxBody int, response, drain bool) (*leafHttpMessage, *LeafError) {
	var buf []byte
	scratch := make([]byte, 4096)
	headEnd := -1
	for headEnd < 0 {
		n, err := conn.Read(scratch)
		if n == 0 {
			switch {
			case err == nil:
				continue
			case errors.Is(err, io.EOF):
				return nil, leafHttpClosed()
			}
			return nil, leafHttpIoFault(err, "")
		}
		prior := len(buf)
		buf = append(buf, scratch[:n]...)
		if headEnd = leafHttpFindHeadEnd(buf, prior-3); headEnd >= 0 {
			break
		}
		if len(buf) > leafHttpMaxHead {
			return nil, leafHttpInvalid()
		}
	}
	msg, ok := leafHttpParseHead(buf[:headEnd], response)
	if !ok {
		return nil, leafHttpInvalid()
	}
	leftover := append([]byte(nil), buf[headEnd:]...)
	if msg.hasLength && msg.contentLength > uint64(maxBody) {
		return nil, leafHttpInvalid()
	}
	var fault *LeafError
	switch {
	case !drain:
		msg.body = leftover
	case msg.chunked:
		msg.body, fault = leafHttpReadChunkedBody(conn, leftover, maxBody)
	case msg.hasLength || response:
		msg.body, fault = leafHttpReadLengthBody(conn, leftover, msg, maxBody)
	default:
		msg.body = leftover
	}
	if fault != nil {
		return nil, fault
	}
	return msg, nil
}

func leafHttpReadLengthBody(conn net.Conn, leftover []byte, msg *leafHttpMessage, maxBody int) ([]byte, *LeafError) {
	body := leftover
	if msg.hasLength {
		target := int(msg.contentLength)
		if len(body) >= target {
			return body[:target], nil
		}
		already := len(body)
		body = append(body, make([]byte, target-already)...)
		if _, err := io.ReadFull(conn, body[already:]); err != nil {
			return nil, leafHttpIoFault(err, "")
		}
		return body, nil
	}
	scratch := make([]byte, 4096)
	for {
		n, err := conn.Read(scratch)
		body = append(body, scratch[:n]...)
		if len(body) > maxBody {
			return nil, leafHttpInvalid()
		}
		if n == 0 && err != nil {
			if errors.Is(err, io.EOF) {
				return body, nil
			}
			return nil, leafHttpIoFault(err, "")
		}
	}
}

// leafHttpParseChunkSize reads a chunk-size line without its CRLF: the hex
// before any extension.
func leafHttpParseChunkSize(line string) (uint64, bool) {
	hex := line
	if semi := strings.IndexByte(hex, ';'); semi >= 0 {
		hex = hex[:semi]
	}
	size, err := strconv.ParseUint(strings.TrimSpace(hex), 16, 64)
	return size, err == nil
}

func leafHttpReadChunkedBody(conn net.Conn, leftover []byte, maxBody int) ([]byte, *LeafError) {
	pending := leftover
	var body []byte
	for {
		// A chunk-size line is only parseable once its closing CRLF has
		// arrived; anything shorter reads more bytes, and a line longer than
		// the cap is hostile and must not be buffered.
		end := -1
		for i := 0; i+2 <= len(pending); i++ {
			if pending[i] == '\r' && pending[i+1] == '\n' {
				end = i
				break
			}
		}
		if end < 0 || end > leafHttpMaxChunkLine {
			if len(pending) > leafHttpMaxChunkLine {
				return nil, leafHttpInvalid()
			}
			scratch := make([]byte, 1024)
			n, err := conn.Read(scratch)
			if n == 0 {
				if err == nil {
					continue
				}
				if errors.Is(err, io.EOF) {
					return body, nil
				}
				return nil, leafHttpIoFault(err, "")
			}
			pending = append(pending, scratch[:n]...)
			continue
		}
		size, ok := leafHttpParseChunkSize(string(pending[:end]))
		if !ok {
			return nil, leafHttpInvalid()
		}
		if size > uint64(maxBody) || uint64(len(body))+size > uint64(maxBody) {
			return nil, leafHttpInvalid()
		}
		pending = pending[end+2:]
		if size == 0 {
			return body, nil
		}
		want := int(size) + 2
		for len(pending) < want {
			scratch := make([]byte, 4096)
			n, err := conn.Read(scratch)
			if n == 0 {
				if err == nil {
					continue
				}
				if errors.Is(err, io.EOF) {
					return nil, leafHttpClosed()
				}
				return nil, leafHttpIoFault(err, "")
			}
			pending = append(pending, scratch[:n]...)
		}
		body = append(body, pending[:size]...)
		pending = pending[want:]
	}
}

// leafHttpReason is the reason phrase for the statuses the leaf names; every
// other status goes out with an empty phrase.
func leafHttpReason(status int) string {
	switch status {
	case 101:
		return "Switching Protocols"
	case 200:
		return "OK"
	case 201:
		return "Created"
	case 204:
		return "No Content"
	case 400:
		return "Bad Request"
	case 404:
		return "Not Found"
	case 413:
		return "Payload Too Large"
	case 500:
		return "Internal Server Error"
	}
	return ""
}

// leafHttpWriteResponse writes a status line, framing and headers, and the body
// when there is one. A status outside 0..65535 goes out as 200.
func leafHttpWriteResponse(conn net.Conn, status int64, headers []leafHttpHeader, body []byte, hasBody, chunked bool) error {
	code := 200
	if status >= 0 && status <= 65535 {
		code = int(status)
	}
	var head strings.Builder
	head.WriteString("HTTP/1.1 " + strconv.Itoa(code) + " " + leafHttpReason(code) + "\r\n")
	if chunked {
		head.WriteString("transfer-encoding: chunked\r\n")
	} else if hasBody {
		head.WriteString("Content-Length: " + strconv.Itoa(len(body)) + "\r\n")
	}
	leafHttpWriteHeaders(&head, headers)
	head.WriteString("\r\n")
	out := []byte(head.String())
	if hasBody && !chunked {
		out = append(out, body...)
	}
	_, err := conn.Write(out)
	return err
}
