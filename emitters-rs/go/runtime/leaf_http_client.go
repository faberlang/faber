package rt

import (
	"crypto/tls"
	"crypto/x509"
	"errors"
	"io"
	"net"
	"os"
	"strconv"
	"strings"
	"time"
)

// The http client half of the leaf (crates/faber-leaf/src/http.rs): the
// verb routes, the generic request, the streaming and split exchanges, and
// the incremental body read. Requests are written by hand over a raw TCP (or
// TLS) connection with `Connection: close`, exactly as the Rust leaf does.

func init() {
	registerLeaf("http:agent", leafHttpAgentRoute)
	registerLeaf("http:get", leafHttpGetRoute)
	registerLeaf("http:delete", leafHttpDelete)
	registerLeaf("http:post", leafHttpPost)
	registerLeaf("http:put", leafHttpPut)
	registerLeaf("http:patch", leafHttpPatch)
	registerLeaf("http:request", leafHttpRequestRoute)
	registerLeaf("http:request_open", leafHttpRequestOpen)
	registerLeaf("http:read", leafHttpRead)
	registerLeaf("http:request_send", leafHttpRequestSend)
	registerLeaf("http:upload_open", leafHttpUploadOpen)
	registerLeaf("http:upload_chunk", leafHttpUploadChunk)
	registerLeaf("http:upload_finish", leafHttpUploadFinish)
	registerLeaf("http:request_head", leafHttpRequestHead)
}

// leafHttpAgentRoute answers `http:agent`: a handle holding a per-call timeout
// (milliseconds, default 60 seconds) and an optional extra CA bundle path.
func leafHttpAgentRoute(args []interface{}) (interface{}, *LeafError) {
	agent := &leafHttpAgent{timeout: leafHttpDefaultTimeout}
	if len(args) > 0 {
		if ms, ok := leafHttpInt(args[0]); ok && ms > 0 {
			agent.timeout = time.Duration(ms) * time.Millisecond
		}
	}
	if len(args) > 1 {
		if path, ok := args[1].(string); ok {
			agent.caPath, agent.hasCA = path, true
		}
	}
	return leafHttpInsert(agent), nil
}

// leafHttpLookupAgent reads an agent's settings; an unknown or foreign id
// means the defaults.
func leafHttpLookupAgent(id int64) *leafHttpAgent {
	if handle, ok := leafHttpPeek(id); ok {
		if agent, ok := handle.(*leafHttpAgent); ok {
			return agent
		}
	}
	return &leafHttpAgent{timeout: leafHttpDefaultTimeout}
}

// leafHttpOpener is one client call after argument folding.
type leafHttpOpener struct {
	hasAgent bool
	agent    int64
	method   string
	url      string
	headers  []leafHttpHeader
	body     []byte
}

// leafHttpOpenerOf reads `[agent?, method, url, headers?, body?]`.
func leafHttpOpenerOf(args []interface{}) (*leafHttpOpener, *LeafError) {
	opener := &leafHttpOpener{}
	offset := 0
	if len(args) > 0 {
		if id, ok := leafHttpInt(args[0]); ok {
			opener.hasAgent, opener.agent, offset = true, id, 1
		}
	}
	method, fault := leafArgString("http:request", args, offset)
	if fault != nil {
		return nil, fault
	}
	url, fault := leafArgString("http:request", args, offset+1)
	if fault != nil {
		return nil, fault
	}
	headers, fault := leafHttpHeadersAt(args, offset+2)
	if fault != nil {
		return nil, fault
	}
	opener.method, opener.url, opener.headers = method, url, headers
	opener.body = leafHttpBodyAt(args, offset+3)
	return opener, nil
}

// leafHttpVerbOpener reads `[agent?, url, headers?]` or, for a body verb,
// `[agent?, url, headers?, body?]`. A non-header second slot of a body verb
// is the body itself.
func leafHttpVerbOpener(method string, args []interface{}, hasBody bool) (*leafHttpOpener, *LeafError) {
	opener := &leafHttpOpener{method: method}
	offset := 0
	if len(args) > 0 {
		if id, ok := leafHttpInt(args[0]); ok {
			opener.hasAgent, opener.agent, offset = true, id, 1
		}
	}
	url, fault := leafArgString("http:request", args, offset)
	if fault != nil {
		return nil, fault
	}
	opener.url = url
	if !hasBody {
		headers, fault := leafHttpHeadersAt(args, offset+1)
		if fault != nil {
			return nil, fault
		}
		opener.headers = headers
		return opener, nil
	}
	if offset+1 >= len(args) {
		return opener, nil
	}
	switch slot := args[offset+1]; leafHttpKindOf(slot) {
	case leafHttpList, leafHttpMap, leafHttpStrs:
		headers, fault := leafHttpHeadersOf(slot)
		if fault != nil {
			return nil, fault
		}
		opener.headers = headers
		opener.body = leafHttpBodyAt(args, offset+2)
	default:
		opener.body = leafHttpBodyOf(slot)
	}
	return opener, nil
}

func leafHttpVerb(method string, hasBody bool) leafHandler {
	return func(args []interface{}) (interface{}, *LeafError) {
		opener, fault := leafHttpVerbOpener(method, args, hasBody)
		if fault != nil {
			return nil, fault
		}
		return leafHttpExchange(opener, false)
	}
}

var (
	leafHttpDelete = leafHttpVerb("DELETE", false)
	leafHttpPost   = leafHttpVerb("POST", true)
	leafHttpPut    = leafHttpVerb("PUT", true)
	leafHttpPatch  = leafHttpVerb("PATCH", true)
)

func leafHttpGetRoute(args []interface{}) (interface{}, *LeafError) {
	opener, fault := leafHttpVerbOpener("GET", args, false)
	if fault != nil {
		return nil, fault
	}
	return leafHttpExchange(opener, false)
}

func leafHttpRequestRoute(args []interface{}) (interface{}, *LeafError) {
	opener, fault := leafHttpOpenerOf(args)
	if fault != nil {
		return nil, fault
	}
	return leafHttpExchange(opener, false)
}

func leafHttpRequestOpen(args []interface{}) (interface{}, *LeafError) {
	opener, fault := leafHttpOpenerOf(args)
	if fault != nil {
		return nil, fault
	}
	return leafHttpExchange(opener, true)
}

// leafHttpURL is an `http` or `https` URL split into its parts.
type leafHttpURL struct {
	https  bool
	host   string
	port   uint16
	target string
}

// leafHttpSplitURL splits an `http` or `https` URL; the host keeps IPv6
// brackets and the port defaults from the scheme.
func leafHttpSplitURL(url string) (*leafHttpURL, *LeafError) {
	scheme, rest, found := strings.Cut(url, "://")
	if !found {
		return nil, leafHttpInvalid()
	}
	var https bool
	switch scheme {
	case "https":
		https = true
	case "http":
	default:
		return nil, leafHttpInvalid()
	}
	authority, target := rest, "/"
	if index := strings.IndexAny(rest, "/?"); index >= 0 {
		authority, target = rest[:index], rest[index:]
	}
	// An IPv6 literal carries colons of its own, so the port separator is
	// only a colon after the closing bracket.
	portColon := -1
	if close := strings.LastIndexByte(authority, ']'); close >= 0 {
		if offset := strings.IndexByte(authority[close:], ':'); offset >= 0 {
			portColon = close + offset
		}
	} else {
		portColon = strings.LastIndexByte(authority, ':')
	}
	parts := &leafHttpURL{https: https, host: authority, target: target}
	if https {
		parts.port = 443
	} else {
		parts.port = 80
	}
	if portColon >= 0 && portColon > 0 {
		port, err := strconv.ParseUint(authority[portColon+1:], 10, 16)
		if err != nil {
			return nil, leafHttpInvalid()
		}
		parts.host, parts.port = authority[:portColon], uint16(port)
	}
	return parts, nil
}

// leafHttpClientTLS wraps a connected stream in a TLS client. The roots are
// the system roots plus the agent's CA bundle, when it names one.
func leafHttpClientTLS(conn net.Conn, host string, agent *leafHttpAgent) (net.Conn, *LeafError) {
	roots, err := x509.SystemCertPool()
	if err != nil || roots == nil {
		roots = x509.NewCertPool()
	}
	if agent.hasCA {
		pem, err := os.ReadFile(agent.caPath)
		if err != nil {
			return nil, leafHttpIoFault(err, agent.caPath)
		}
		if !roots.AppendCertsFromPEM(pem) && strings.Contains(string(pem), "-----BEGIN") {
			return nil, leafHttpInvalid()
		}
	}
	bare := strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	return tls.Client(conn, &tls.Config{RootCAs: roots, ServerName: bare, MinVersion: tls.VersionTLS12}), nil
}

// leafHttpSend connects, writes the request head and body, and returns the
// stream with the response still unread.
func leafHttpSend(opener *leafHttpOpener) (net.Conn, *LeafError) {
	agent := &leafHttpAgent{timeout: leafHttpDefaultTimeout}
	if opener.hasAgent {
		agent = leafHttpLookupAgent(opener.agent)
	}
	url, fault := leafHttpSplitURL(opener.url)
	if fault != nil {
		return nil, fault
	}
	addr := url.host + ":" + strconv.Itoa(int(url.port))
	tcp, err := net.Dial("tcp", addr)
	if err != nil {
		return nil, leafHttpIoFault(err, addr)
	}
	var conn net.Conn = &leafHttpConn{Conn: tcp, timeout: agent.timeout}
	if url.https {
		secured, fault := leafHttpClientTLS(conn, url.host, agent)
		if fault != nil {
			_ = tcp.Close()
			return nil, fault
		}
		conn = secured
	}
	hostHeader := url.host + ":" + strconv.Itoa(int(url.port))
	if (url.https && url.port == 443) || (!url.https && url.port == 80) {
		hostHeader = url.host
	}
	var head strings.Builder
	head.WriteString(opener.method + " " + url.target + " HTTP/1.1\r\nHost: " + hostHeader +
		"\r\nConnection: close\r\n")
	if len(opener.body) > 0 {
		head.WriteString("Content-Length: " + strconv.Itoa(len(opener.body)) + "\r\n")
	}
	leafHttpWriteHeaders(&head, opener.headers)
	head.WriteString("\r\n")
	out := append([]byte(head.String()), opener.body...)
	if _, err := conn.Write(out); err != nil {
		_ = conn.Close()
		return nil, leafHttpIoFault(err, addr)
	}
	return conn, nil
}

func leafHttpReaderReply(msg *leafHttpMessage, conn net.Conn) map[string]interface{} {
	id := leafHttpInsert(&leafHttpReader{
		conn:         conn,
		leftover:     msg.body,
		hasRemaining: msg.hasLength,
		remaining:    msg.contentLength,
		chunked:      msg.chunked,
	})
	return map[string]interface{}{
		"reader":  id,
		"status":  int64(msg.status),
		"headers": leafHttpHeadersReply(msg.headers),
	}
}

func leafHttpExchange(opener *leafHttpOpener, open bool) (interface{}, *LeafError) {
	conn, fault := leafHttpSend(opener)
	if fault != nil {
		return nil, fault
	}
	msg, fault := leafHttpReadMessage(conn, leafHttpDefaultMaxBody, true, !open)
	if fault != nil {
		_ = conn.Close()
		return nil, fault
	}
	if open {
		return leafHttpReaderReply(msg, conn), nil
	}
	_ = conn.Close()
	return map[string]interface{}{
		"status":  int64(msg.status),
		"headers": leafHttpHeadersReply(msg.headers),
		"body":    leafHttpText(msg.body),
	}, nil
}

// leafHttpRequestSend answers `http:request_send`: it writes the request and
// pends the stream without reading the response head.
func leafHttpRequestSend(args []interface{}) (interface{}, *LeafError) {
	opener, fault := leafHttpOpenerOf(args)
	if fault != nil {
		return nil, fault
	}
	conn, fault := leafHttpSend(opener)
	if fault != nil {
		return nil, fault
	}
	return leafHttpInsert(&leafHttpPending{conn: conn}), nil
}

func leafHttpHasForbiddenUploadHeader(headers []leafHttpHeader) bool {
	for _, header := range headers {
		if strings.EqualFold(header.name, "content-length") ||
			strings.EqualFold(header.name, "transfer-encoding") {
			return true
		}
	}
	return false
}

func leafHttpTakeUpload(id int64) (*leafHttpUpload, *LeafError) {
	handle, ok := leafHttpTake(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	upload, ok := handle.(*leafHttpUpload)
	if !ok {
		leafHttpRestore(id, handle)
		return nil, leafHttpInvalid()
	}
	return upload, nil
}

// leafHttpUploadOpen answers `http:upload_open`: it opens a chunked client
// request body and refuses caller-supplied framing headers or initial bodies.
func leafHttpUploadOpen(args []interface{}) (interface{}, *LeafError) {
	opener, fault := leafHttpOpenerOf(args)
	if fault != nil {
		return nil, fault
	}
	if len(opener.body) > 0 || leafHttpHasForbiddenUploadHeader(opener.headers) {
		return nil, leafHttpInvalid()
	}
	opener.headers = append(opener.headers, leafHttpHeader{name: "Transfer-Encoding", value: "chunked"})
	conn, fault := leafHttpSend(opener)
	if fault != nil {
		return nil, fault
	}
	return leafHttpInsert(&leafHttpUpload{conn: conn}), nil
}

// leafHttpUploadChunk answers `http:upload_chunk`: it frames and writes one
// chunk up to 1 MiB, ignoring empty chunks and dropping the handle on write
// failure.
func leafHttpUploadChunk(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:upload_chunk", args, 0)
	if fault != nil {
		return nil, fault
	}
	data := leafHttpBodyAt(args, 1)
	if len(data) > leafHttpDefaultMaxBody {
		return nil, leafHttpInvalid()
	}
	upload, fault := leafHttpTakeUpload(id)
	if fault != nil {
		return nil, fault
	}
	if len(data) > 0 {
		if err := leafHttpWriteChunk(upload.conn, data); err != nil {
			_ = upload.conn.Close()
			return nil, leafHttpIoFault(err, "")
		}
	}
	leafHttpRestore(id, upload)
	return nil, nil
}

// leafHttpUploadFinish answers `http:upload_finish`: it writes the
// terminating chunk and promotes the stream to a pending response handle.
func leafHttpUploadFinish(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:upload_finish", args, 0)
	if fault != nil {
		return nil, fault
	}
	upload, fault := leafHttpTakeUpload(id)
	if fault != nil {
		return nil, fault
	}
	if err := leafHttpWriteChunk(upload.conn, nil); err != nil {
		_ = upload.conn.Close()
		return nil, leafHttpIoFault(err, "")
	}
	return leafHttpInsert(&leafHttpPending{conn: upload.conn}), nil
}

// leafHttpRequestHead answers `http:request_head`: it reads the response head
// of a request pended by `http:request_send` and opens its reader.
func leafHttpRequestHead(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:request_head", args, 0)
	if fault != nil {
		return nil, fault
	}
	handle, ok := leafHttpTake(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	pending, ok := handle.(*leafHttpPending)
	if !ok {
		leafHttpRestore(id, handle)
		return nil, leafHttpInvalid()
	}
	msg, fault := leafHttpReadMessage(pending.conn, leafHttpDefaultMaxBody, true, false)
	if fault != nil {
		_ = pending.conn.Close()
		return nil, fault
	}
	return leafHttpReaderReply(msg, pending.conn), nil
}

// leafHttpRead answers `http:read`: one bounded pull from an open body, as
// `{bytes, done}`. The pull waits until `max` bytes are gathered or the body
// ends, as the Rust leaf does.
func leafHttpRead(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:read", args, 0)
	if fault != nil {
		return nil, fault
	}
	max := 65536
	if len(args) > 1 {
		if value, ok := leafHttpInt(args[1]); ok && value > 0 {
			max = int(value)
		}
	}
	handle, ok := leafHttpTake(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	reader, ok := handle.(*leafHttpReader)
	if !ok {
		leafHttpRestore(id, handle)
		return nil, leafHttpInvalid()
	}
	var out []byte
	if !reader.done && !reader.chunked {
		leafHttpTakeLeftover(reader, max, &out)
	}
	if !reader.done && len(out) == 0 {
		if fault := leafHttpFill(reader, max, &out); fault != nil {
			// The failed reader is dropped, as in the Rust leaf: a later read
			// reports a closed handle.
			_ = reader.conn.Close()
			return nil, fault
		}
	}
	if reader.hasRemaining && reader.remaining == 0 && len(reader.leftover) == 0 {
		reader.done = true
	}
	// A finished reader stays registered, so a later read reports `done`
	// rather than a closed handle.
	leafHttpRestore(id, reader)
	if out == nil {
		out = []byte{}
	}
	return map[string]interface{}{"bytes": out, "done": reader.done}, nil
}

func leafHttpTakeLeftover(reader *leafHttpReader, max int, out *[]byte) {
	if len(reader.leftover) == 0 {
		return
	}
	take := len(reader.leftover)
	if take > max {
		take = max
	}
	*out = append(*out, reader.leftover[:take]...)
	reader.leftover = reader.leftover[take:]
	if reader.hasRemaining {
		if uint64(take) > reader.remaining {
			reader.remaining = 0
		} else {
			reader.remaining -= uint64(take)
		}
	}
}

func leafHttpFill(reader *leafHttpReader, max int, out *[]byte) *LeafError {
	for len(*out) < max && !reader.done {
		if reader.chunked {
			chunk, more, fault := leafHttpNextChunk(reader, max)
			switch {
			case fault != nil && fault.Kind == LeafKindConnectionReset:
				reader.done = true
			case fault != nil:
				return fault
			case more && len(chunk) > 0:
				*out = append(*out, chunk...)
			default:
				reader.done = true
			}
			continue
		}
		if len(reader.leftover) == 0 && !(reader.hasRemaining && reader.remaining == 0) {
			want := max - len(*out)
			if reader.hasRemaining && reader.remaining < uint64(want) {
				want = int(reader.remaining)
			}
			if want < 1 {
				want = 1
			}
			buf := make([]byte, want)
			n, err := reader.conn.Read(buf)
			switch {
			case n > 0:
				reader.leftover = append(reader.leftover, buf[:n]...)
			case err == nil:
			case leafHttpPeerGone(err):
				reader.done = true
			default:
				return leafHttpIoFault(err, "")
			}
			continue
		}
		if len(reader.leftover) == 0 {
			if reader.hasRemaining && reader.remaining == 0 {
				reader.done = true
			}
			break
		}
		leafHttpTakeLeftover(reader, max-len(*out), out)
	}
	return nil
}

// leafHttpReadByte pops one byte, refilling the reader's pending bytes from
// the stream. A peer that went away reads as the end of the stream.
func leafHttpReadByte(reader *leafHttpReader) (byte, bool, *LeafError) {
	if len(reader.leftover) == 0 {
		buf := make([]byte, 512)
		n, err := reader.conn.Read(buf)
		switch {
		case n > 0:
			reader.leftover = append(reader.leftover, buf[:n]...)
		case err == nil:
			return leafHttpReadByte(reader)
		case leafHttpPeerGone(err):
			return 0, false, nil
		default:
			return 0, false, leafHttpIoFault(err, "")
		}
	}
	b := reader.leftover[0]
	reader.leftover = reader.leftover[1:]
	return b, true, nil
}

func leafHttpReadExact(reader *leafHttpReader, want int) ([]byte, *LeafError) {
	var out []byte
	for len(out) < want {
		if len(reader.leftover) > 0 {
			take := len(reader.leftover)
			if take > want-len(out) {
				take = want - len(out)
			}
			out = append(out, reader.leftover[:take]...)
			reader.leftover = reader.leftover[take:]
			continue
		}
		chunk := want - len(out)
		if chunk > 8192 {
			chunk = 8192
		}
		buf := make([]byte, chunk)
		n, err := reader.conn.Read(buf)
		switch {
		case n > 0:
			out = append(out, buf[:n]...)
		case err == nil:
		case errors.Is(err, io.EOF):
			return nil, leafHttpClosed()
		default:
			return nil, leafHttpIoFault(err, "")
		}
	}
	return out, nil
}

// leafHttpNextChunk reads one chunk. The boolean is false at a clean end of
// stream; an empty chunk is the terminating one.
func leafHttpNextChunk(reader *leafHttpReader, max int) ([]byte, bool, *LeafError) {
	var line []byte
	for {
		b, ok, fault := leafHttpReadByte(reader)
		if fault != nil {
			return nil, false, fault
		}
		if !ok {
			if len(line) == 0 {
				return nil, false, nil
			}
			return nil, false, leafHttpClosed()
		}
		line = append(line, b)
		if len(line) >= 2 && line[len(line)-2] == '\r' && line[len(line)-1] == '\n' {
			break
		}
		if len(line) > leafHttpMaxChunkLine {
			return nil, false, leafHttpInvalid()
		}
	}
	size, ok := leafHttpParseChunkSize(string(line[:len(line)-2]))
	if !ok || size > uint64(max) {
		return nil, false, leafHttpInvalid()
	}
	if size == 0 {
		// The terminator CRLF frames the end of the chunked body; a short read
		// is a truncated message the caller must hear about.
		if _, fault := leafHttpReadExact(reader, 2); fault != nil {
			return nil, false, fault
		}
		return nil, true, nil
	}
	data, fault := leafHttpReadExact(reader, int(size)+2)
	if fault != nil {
		return nil, false, fault
	}
	return data[:size], true, nil
}
