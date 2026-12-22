package rt

import (
	"bufio"
	"bytes"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

// ------------------------------------------------------------------- helpers

var leafWsHandlers = map[string]leafHandler{
	"websocket:connect":        leafWsConnect,
	"websocket:connect_open":   leafWsConnectOpen,
	"websocket:connect_finish": leafWsConnectFinish,
	"websocket:accept":         leafWsAccept,
	"websocket:send":           leafWsSendText,
	"websocket:send_bytes":     leafWsSendBytes,
	"websocket:receive":        leafWsReceive,
	"websocket:close":          leafWsClose,
}

func leafWsCall(route string, args ...interface{}) (interface{}, *LeafError) {
	return leafWsHandlers[route](args)
}

func leafWsOK(t *testing.T, route string, args ...interface{}) interface{} {
	t.Helper()
	reply, fault := leafWsCall(route, args...)
	if fault != nil {
		t.Fatalf("%s fault = %+v", route, *fault)
	}
	return reply
}

func leafWsWantFault(t *testing.T, kind string, reply interface{}, fault *LeafError) {
	t.Helper()
	if fault == nil {
		t.Fatalf("want fault %s, got reply %#v", kind, reply)
	}
	if fault.Kind != kind {
		t.Fatalf("fault = %+v, want kind %s", *fault, kind)
	}
}

func leafWsID(t *testing.T, reply interface{}) int64 {
	t.Helper()
	id, ok := reply.(int64)
	if !ok {
		t.Fatalf("reply = %#v, want int64 id", reply)
	}
	return id
}

// leafWsFakeHTTP stands in for the http leaf's request table: it parses an
// upgrade request off an accepted connection and files it under a request id
// that leafWsTakeUpgrade hands to websocket:accept.
type leafWsFakeHTTP struct {
	mu       sync.Mutex
	next     int
	requests map[string]*leafWsUpgrade
}

func leafWsInstallFakeHTTP(t *testing.T) *leafWsFakeHTTP {
	t.Helper()
	fake := &leafWsFakeHTTP{requests: map[string]*leafWsUpgrade{}}
	previous := leafWsTakeUpgrade
	leafWsTakeUpgrade = func(id string) (*leafWsUpgrade, *LeafError) {
		fake.mu.Lock()
		defer fake.mu.Unlock()
		upgrade, ok := fake.requests[id]
		if !ok {
			return nil, leafError(LeafKindClosed, "")
		}
		delete(fake.requests, id)
		return upgrade, nil
	}
	t.Cleanup(func() {
		leafWsTakeUpgrade = previous
		leafWsResetHandles()
	})
	return fake
}

// take accepts one connection on ln, reads its request head and files it.
func (f *leafWsFakeHTTP) take(t *testing.T, ln net.Listener) (string, [2]string) {
	t.Helper()
	conn, err := ln.Accept()
	if err != nil {
		t.Fatalf("accept: %v", err)
	}
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	br := bufio.NewReader(conn)
	budget := leafWsMaxHead
	requestLine, fault := leafWsReadLine(br, &budget)
	if fault != nil {
		t.Fatalf("request line fault = %+v", *fault)
	}
	var headers [][2]string
	for {
		line, fault := leafWsReadLine(br, &budget)
		if fault != nil {
			t.Fatalf("header fault = %+v", *fault)
		}
		if line == "" {
			break
		}
		colon := strings.IndexByte(line, ':')
		headers = append(headers, [2]string{line[:colon], strings.TrimSpace(line[colon+1:])})
	}
	_ = conn.SetReadDeadline(time.Time{})
	buffered, _ := br.Peek(br.Buffered())
	f.mu.Lock()
	f.next++
	id := "req-" + strconv.Itoa(f.next)
	f.requests[id] = &leafWsUpgrade{conn: conn, buffered: append([]byte(nil), buffered...), headers: headers}
	f.mu.Unlock()
	return id, [2]string{requestLine, ""}
}

func leafWsListen(t *testing.T) (net.Listener, int) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	return ln, ln.Addr().(*net.TCPAddr).Port
}

func leafWsClosedPort(t *testing.T) int {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	port := ln.Addr().(*net.TCPAddr).Port
	_ = ln.Close()
	return port
}

// leafWsRawPeer is the far end of a leaf socket driven frame by frame.
type leafWsRawPeer struct {
	conn net.Conn
	br   *bufio.Reader
	id   int64 // the leaf socket's handle
}

func (p *leafWsRawPeer) write(t *testing.T, data []byte) {
	t.Helper()
	_ = p.conn.SetWriteDeadline(time.Now().Add(5 * time.Second))
	if _, err := p.conn.Write(data); err != nil {
		t.Fatalf("raw write: %v", err)
	}
}

// read decodes the next frame the leaf sent; wantMasked is true when the leaf
// is the client.
func (p *leafWsRawPeer) read(t *testing.T, wantMasked bool) leafWsFrame {
	t.Helper()
	_ = p.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	frame, err := leafWsReadFrame(p.br, wantMasked)
	if err != nil {
		t.Fatalf("raw read: %v", err)
	}
	return frame
}

func leafWsReadRequest(t *testing.T, conn net.Conn) (*bufio.Reader, string, string) {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	br := bufio.NewReader(conn)
	budget := leafWsMaxHead
	request, fault := leafWsReadLine(br, &budget)
	if fault != nil {
		t.Fatalf("request line fault = %+v", *fault)
	}
	key := ""
	for {
		line, fault := leafWsReadLine(br, &budget)
		if fault != nil {
			t.Fatalf("header fault = %+v", *fault)
		}
		if line == "" {
			return br, request, key
		}
		if name, value, ok := strings.Cut(line, ":"); ok && strings.EqualFold(name, "sec-websocket-key") {
			key = strings.TrimSpace(value)
		}
	}
}

// leafWsRawServer starts a hand-driven server and opens a leaf client socket
// with connect_open; finish says whether to answer the handshake properly.
func leafWsRawServer(t *testing.T) (*leafWsRawPeer, net.Conn, string) {
	t.Helper()
	ln, port := leafWsListen(t)
	t.Cleanup(leafWsResetHandles)
	id := leafWsID(t, leafWsOK(t, "websocket:connect_open", fmt.Sprintf("ws://127.0.0.1:%d/chat", port)))
	conn, err := ln.Accept()
	if err != nil {
		t.Fatalf("accept: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	br, request, key := leafWsReadRequest(t, conn)
	if !strings.HasPrefix(request, "GET /chat HTTP/1.1") || key == "" {
		t.Fatalf("request = %q key = %q", request, key)
	}
	return &leafWsRawPeer{conn: conn, br: br, id: id}, conn, key
}

// leafWsRawClientPeer is a ready leaf client socket whose server side is the
// returned raw peer.
func leafWsRawClientPeer(t *testing.T) *leafWsRawPeer {
	t.Helper()
	peer, conn, key := leafWsRawServer(t)
	peer.write(t, []byte("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: "+
		leafWsAcceptKey(key)+"\r\n\r\n"))
	_ = conn
	leafWsOK(t, "websocket:connect_finish", peer.id)
	return peer
}

// leafWsRawServerPeer is a ready leaf server socket (websocket:accept) whose
// client side is the returned raw peer; it has already consumed the 101.
func leafWsRawServerPeer(t *testing.T) *leafWsRawPeer {
	t.Helper()
	fake := leafWsInstallFakeHTTP(t)
	ln, port := leafWsListen(t)
	conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		t.Fatalf("dial: %v", err)
	}
	t.Cleanup(func() { _ = conn.Close() })
	key := "dGhlIHNhbXBsZSBub25jZQ=="
	if _, err := conn.Write([]byte("GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: " +
		key + "\r\nSec-WebSocket-Version: 13\r\n\r\n")); err != nil {
		t.Fatalf("write: %v", err)
	}
	requestID, _ := fake.take(t, ln)
	id := leafWsID(t, leafWsOK(t, "websocket:accept", requestID))
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	br := bufio.NewReader(conn)
	status, headers, fault := leafWsReadHead(br)
	if fault != nil || status != 101 {
		t.Fatalf("101 head = %d, %v", status, fault)
	}
	if accept, _ := leafWsHeader(headers, "Sec-WebSocket-Accept"); accept != "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" {
		t.Fatalf("accept header = %q", accept)
	}
	return &leafWsRawPeer{conn: conn, br: br, id: id}
}

var leafWsTestMask = [4]byte{0x37, 0xfa, 0x21, 0x3d}

// --------------------------------------------------------------- RFC 6455 bytes

func TestLeafWsAcceptKeyRFCSample(t *testing.T) {
	if got := leafWsAcceptKey("dGhlIHNhbXBsZSBub25jZQ=="); got != "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=" {
		t.Fatalf("accept key = %q", got)
	}
}

func TestLeafWsEncodeFrameRFCExamples(t *testing.T) {
	hello := []byte("Hello")
	mask := leafWsTestMask
	cases := []struct {
		name string
		got  []byte
		want []byte
	}{
		{"unmasked text", leafWsEncodeFrame(true, leafWsOpText, hello, nil), []byte{0x81, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}},
		{"masked text", leafWsEncodeFrame(true, leafWsOpText, hello, &mask), []byte{0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58}},
		{"first fragment", leafWsEncodeFrame(false, leafWsOpText, []byte("Hel"), nil), []byte{0x01, 0x03, 0x48, 0x65, 0x6c}},
		{"last fragment", leafWsEncodeFrame(true, leafWsOpContinuation, []byte("lo"), nil), []byte{0x80, 0x02, 0x6c, 0x6f}},
		{"ping", leafWsEncodeFrame(true, leafWsOpPing, hello, nil), []byte{0x89, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}},
		{"masked pong", leafWsEncodeFrame(true, leafWsOpPong, hello, &mask), []byte{0x8a, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58}},
	}
	for _, c := range cases {
		if !bytes.Equal(c.got, c.want) {
			t.Errorf("%s = % x, want % x", c.name, c.got, c.want)
		}
	}
	// 16-bit length: 256 bytes; 64-bit length: 65536 bytes.
	mid := leafWsEncodeFrame(true, leafWsOpBinary, make([]byte, 256), nil)
	if !bytes.Equal(mid[:4], []byte{0x82, 0x7e, 0x01, 0x00}) || len(mid) != 4+256 {
		t.Errorf("256-byte head = % x len %d", mid[:4], len(mid))
	}
	big := leafWsEncodeFrame(true, leafWsOpBinary, make([]byte, 65536), nil)
	if !bytes.Equal(big[:10], []byte{0x82, 0x7f, 0, 0, 0, 0, 0, 0x01, 0, 0}) || len(big) != 10+65536 {
		t.Errorf("65536-byte head = % x len %d", big[:10], len(big))
	}
	edge := leafWsEncodeFrame(true, leafWsOpBinary, make([]byte, 125), nil)
	if edge[1] != 125 {
		t.Errorf("125-byte length byte = %d", edge[1])
	}
	edge = leafWsEncodeFrame(true, leafWsOpBinary, make([]byte, 126), nil)
	if edge[1] != 126 || binary.BigEndian.Uint16(edge[2:4]) != 126 {
		t.Errorf("126-byte head = % x", edge[:4])
	}
}

func decodeOne(t *testing.T, raw []byte, wantMasked bool) (leafWsFrame, error) {
	t.Helper()
	return leafWsReadFrame(bufio.NewReader(bytes.NewReader(raw)), wantMasked)
}

func TestLeafWsDecodeFrames(t *testing.T) {
	frame, err := decodeOne(t, []byte{0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58}, true)
	if err != nil || !frame.fin || frame.op != leafWsOpText || string(frame.payload) != "Hello" {
		t.Fatalf("masked hello = %+v, %v", frame, err)
	}
	frame, err = decodeOne(t, []byte{0x81, 0x05, 'H', 'e', 'l', 'l', 'o'}, false)
	if err != nil || string(frame.payload) != "Hello" {
		t.Fatalf("unmasked hello = %+v, %v", frame, err)
	}
	for _, size := range []int{0, 125, 126, 300, 65535, 65536, 70000} {
		payload := bytes.Repeat([]byte{0xAB}, size)
		for _, masked := range []bool{false, true} {
			var mask *[4]byte
			if masked {
				mask = &leafWsTestMask
			}
			frame, err := decodeOne(t, leafWsEncodeFrame(true, leafWsOpBinary, payload, mask), masked)
			if err != nil || !bytes.Equal(frame.payload, payload) {
				t.Fatalf("size %d masked %v round trip failed: %v", size, masked, err)
			}
		}
	}
	bad := []struct {
		name   string
		raw    []byte
		masked bool
	}{
		{"reserved bit", []byte{0xC1, 0x00}, false},
		{"unknown opcode", []byte{0x83, 0x00}, false},
		{"unmasked frame to a server", []byte{0x81, 0x00}, true},
		{"masked frame to a client", []byte{0x81, 0x80, 0, 0, 0, 0}, false},
		{"fragmented control", []byte{0x09, 0x00}, false},
		{"oversize control", []byte{0x89, 0x7e, 0x00, 0x7e}, false},
		{"length high bit", []byte{0x82, 0x7f, 0x80, 0, 0, 0, 0, 0, 0, 0}, false},
		{"frame over the limit", []byte{0x82, 0x7f, 0, 0, 0, 0, 0x02, 0, 0, 0}, false},
		{"truncated payload", []byte{0x81, 0x05, 'H', 'e'}, false},
	}
	for _, c := range bad {
		if frame, err := decodeOne(t, c.raw, c.masked); err == nil {
			t.Errorf("%s decoded as %+v, want an error", c.name, frame)
		}
	}
}

// ------------------------------------------------------------- URL and routes

func TestLeafWsRegisteredRoutes(t *testing.T) {
	for route := range leafWsHandlers {
		if leafRoutes[route] == nil {
			t.Errorf("%s not registered", route)
		}
	}
	if leafRoutes["websocket:nope"] != nil {
		t.Error("websocket:nope registered")
	}
	if len(leafWsHandlers) != 8 {
		t.Errorf("handler table has %d routes, want 8", len(leafWsHandlers))
	}
}

func TestLeafWsSplitURL(t *testing.T) {
	cases := []struct {
		url    string
		secure bool
		host   string
		port   int
		target string
	}{
		{"ws://127.0.0.1:9/chat", false, "127.0.0.1", 9, "/chat"},
		{"ws://example.com", false, "example.com", 80, "/"},
		{"wss://example.com/x?y=1", true, "example.com", 443, "/x?y=1"},
		{"ws://[::1]", false, "[::1]", 80, "/"},
		{"ws://[::1]:8080/chat?room=1", false, "[::1]", 8080, "/chat?room=1"},
		{"wss://[2001:db8::1]/", true, "[2001:db8::1]", 443, "/"},
		{"ws://host?q=1", false, "host", 80, "?q=1"},
	}
	for _, c := range cases {
		secure, host, port, target, fault := leafWsSplitURL(c.url)
		if fault != nil || secure != c.secure || host != c.host || port != c.port || target != c.target {
			t.Errorf("%s = %v %q %d %q %v", c.url, secure, host, port, target, fault)
		}
	}
	for _, url := range []string{"no-scheme", "http://x/", "ws://h:notaport/", "ws://h:70000/"} {
		if _, _, _, _, fault := leafWsSplitURL(url); fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Errorf("%s fault = %v, want InvalidArgument", url, fault)
		}
	}
}

func TestLeafWsBadArguments(t *testing.T) {
	t.Cleanup(leafWsResetHandles)
	calls := []struct {
		route string
		args  []interface{}
	}{
		{"websocket:connect", nil},
		{"websocket:connect", []interface{}{int64(1)}},
		{"websocket:connect_open", []interface{}{[]byte("ws://x")}},
		{"websocket:connect_finish", []interface{}{"id"}},
		{"websocket:accept", []interface{}{int64(1)}},
		{"websocket:send", nil},
		{"websocket:send", []interface{}{"id", "text"}},
		{"websocket:send", []interface{}{int64(1), int64(2)}},
		{"websocket:send_bytes", []interface{}{int64(1)}},
		{"websocket:send_bytes", []interface{}{int64(1), int64(5)}},
		{"websocket:receive", nil},
		{"websocket:receive", []interface{}{"x"}},
		{"websocket:close", nil},
	}
	for _, c := range calls {
		reply, fault := leafWsHandlers[c.route](c.args)
		if fault == nil || fault.Kind != LeafKindInvalidArgument || fault.Path != "" {
			t.Errorf("%s(%v) = %v, %v; want InvalidArgument with no path", c.route, c.args, reply, fault)
		}
	}
}

func TestLeafWsUnknownHandleIsClosed(t *testing.T) {
	t.Cleanup(leafWsResetHandles)
	for _, c := range []struct {
		route string
		args  []interface{}
	}{
		{"websocket:send", []interface{}{int64(987654), "x"}},
		{"websocket:send_bytes", []interface{}{int64(987654), []byte("x")}},
		{"websocket:receive", []interface{}{int64(987654)}},
		{"websocket:connect_finish", []interface{}{int64(987654)}},
	} {
		reply, fault := leafWsHandlers[c.route](c.args)
		leafWsWantFault(t, LeafKindClosed, reply, fault)
	}
	// close is best-effort teardown and succeeds on an unknown id.
	leafWsOK(t, "websocket:close", int64(987654))
}

func TestLeafWsAcceptFaults(t *testing.T) {
	t.Cleanup(leafWsResetHandles)
	previous := leafWsTakeUpgrade
	leafWsTakeUpgrade = nil
	reply, fault := leafWsCall("websocket:accept", "req-1")
	leafWsWantFault(t, LeafKindUnavailable, reply, fault)
	leafWsTakeUpgrade = previous

	fake := leafWsInstallFakeHTTP(t)
	reply, fault = leafWsCall("websocket:accept", "no-such-request")
	leafWsWantFault(t, LeafKindClosed, reply, fault)

	// A request without Sec-WebSocket-Key is InvalidArgument and is consumed.
	ln, port := leafWsListen(t)
	conn, err := net.Dial("tcp", fmt.Sprintf("127.0.0.1:%d", port))
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_, _ = conn.Write([]byte("GET / HTTP/1.1\r\nHost: x\r\n\r\n"))
	requestID, _ := fake.take(t, ln)
	reply, fault = leafWsCall("websocket:accept", requestID)
	leafWsWantFault(t, LeafKindInvalidArgument, reply, fault)
	reply, fault = leafWsCall("websocket:accept", requestID)
	leafWsWantFault(t, LeafKindClosed, reply, fault)
}

// ----------------------------------------------------- loopback round trips

func TestLeafWsEchoRoundTrip(t *testing.T) {
	fake := leafWsInstallFakeHTTP(t)
	ln, port := leafWsListen(t)
	done := make(chan string, 1)
	go func() {
		// A failed helper exits this goroutine early; always report.
		msg := "server goroutine exited early"
		defer func() { done <- msg }()
		requestID, request := fake.take(t, ln)
		if !strings.HasPrefix(request[0], "GET /ws HTTP/1.1") {
			msg = "request line " + request[0]
			return
		}
		sock, fault := leafWsCall("websocket:accept", requestID)
		if fault != nil {
			msg = "accept fault " + fault.Kind
			return
		}
		got, fault := leafWsCall("websocket:receive", sock)
		if fault != nil {
			msg = "receive fault " + fault.Kind
			return
		}
		text := got.(map[string]interface{})["text"].(string)
		if _, fault := leafWsCall("websocket:send", sock, text); fault != nil {
			msg = "send fault " + fault.Kind
			return
		}
		// Binary echo.
		got, fault = leafWsCall("websocket:receive", sock)
		if fault != nil {
			msg = "receive bytes fault " + fault.Kind
			return
		}
		data := got.(map[string]interface{})["bytes"].([]byte)
		if _, fault := leafWsCall("websocket:send_bytes", sock, data); fault != nil {
			msg = "send_bytes fault " + fault.Kind
			return
		}
		// The client closes: the next receive is a clean end.
		got, fault = leafWsCall("websocket:receive", sock)
		if fault != nil || got.(map[string]interface{})["done"] != true {
			msg = fmt.Sprintf("tail = %v %v", got, fault)
			return
		}
		leafWsCall("websocket:close", sock)
		msg = ""
	}()
	client := leafWsID(t, leafWsOK(t, "websocket:connect", fmt.Sprintf("ws://127.0.0.1:%d/ws", port)))
	leafWsOK(t, "websocket:send", client, "ping")
	reply := leafWsOK(t, "websocket:receive", client)
	want := map[string]interface{}{"kind": "text", "text": "ping", "done": false}
	if !reflect.DeepEqual(reply, want) {
		t.Fatalf("receive = %#v, want %#v", reply, want)
	}
	payload := []byte{0, 1, 2, 0xff, 0xfe}
	leafWsOK(t, "websocket:send_bytes", client, payload)
	reply = leafWsOK(t, "websocket:receive", client)
	want = map[string]interface{}{"kind": "binary", "text": "", "bytes": payload, "done": false}
	if !reflect.DeepEqual(reply, want) {
		t.Fatalf("binary receive = %#v, want %#v", reply, want)
	}
	leafWsOK(t, "websocket:close", client)
	if msg := <-done; msg != "" {
		t.Fatal(msg)
	}
	// A closed handle is gone.
	_, fault := leafWsCall("websocket:send", client, "late")
	leafWsWantFault(t, LeafKindClosed, nil, fault)
}

// TestLeafWsSplitHandshakeLoopback mirrors the websocket-loopback proof: both
// ends on one thread, the client handshake split around the server accept.
func TestLeafWsSplitHandshakeLoopback(t *testing.T) {
	fake := leafWsInstallFakeHTTP(t)
	ln, port := leafWsListen(t)
	client := leafWsID(t, leafWsOK(t, "websocket:connect_open", fmt.Sprintf("ws://127.0.0.1:%d/chat", port)))
	// Before connect_finish the client cannot send.
	_, fault := leafWsCall("websocket:send", client, "x")
	leafWsWantFault(t, LeafKindInvalidArgument, nil, fault)
	requestID, request := fake.take(t, ln)
	if !strings.HasPrefix(request[0], "GET /chat HTTP/1.1") {
		t.Fatalf("request line = %q", request[0])
	}
	server := leafWsID(t, leafWsOK(t, "websocket:accept", requestID))
	leafWsOK(t, "websocket:connect_finish", client)
	// A second finish on a ready socket is InvalidArgument and keeps it usable.
	_, fault = leafWsCall("websocket:connect_finish", client)
	leafWsWantFault(t, LeafKindInvalidArgument, nil, fault)

	leafWsOK(t, "websocket:send", client, "ping")
	got := leafWsOK(t, "websocket:receive", server).(map[string]interface{})
	if got["text"] != "ping" || got["done"] != false {
		t.Fatalf("server receive = %#v", got)
	}
	leafWsOK(t, "websocket:send", server, "pong")
	got = leafWsOK(t, "websocket:receive", client).(map[string]interface{})
	if got["text"] != "pong" {
		t.Fatalf("client receive = %#v", got)
	}
	// Large messages cross the 16-bit and 64-bit length encodings both ways.
	for _, size := range []int{125, 126, 65535, 65536, 200000} {
		text := strings.Repeat("x", size)
		leafWsOK(t, "websocket:send", client, text)
		got := leafWsOK(t, "websocket:receive", server).(map[string]interface{})
		if got["text"] != text {
			t.Fatalf("size %d client->server text mismatch", size)
		}
		leafWsOK(t, "websocket:send", server, text)
		got = leafWsOK(t, "websocket:receive", client).(map[string]interface{})
		if got["text"] != text {
			t.Fatalf("size %d server->client text mismatch", size)
		}
	}
	leafWsOK(t, "websocket:close", client)
	got = leafWsOK(t, "websocket:receive", server).(map[string]interface{})
	if got["done"] != true || got["text"] != "" {
		t.Fatalf("tail = %#v, want a clean done", got)
	}
	// Once done, receive keeps answering done, and send is a fault.
	got = leafWsOK(t, "websocket:receive", server).(map[string]interface{})
	if got["done"] != true {
		t.Fatalf("second tail = %#v", got)
	}
	_, fault = leafWsCall("websocket:send", server, "late")
	leafWsWantFault(t, LeafKindIo, nil, fault)
	leafWsOK(t, "websocket:close", server)
}

func TestLeafWsSendBytesAcceptsText(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	leafWsOK(t, "websocket:send_bytes", peer.id, "abc")
	frame := peer.read(t, true)
	if frame.op != leafWsOpBinary || string(frame.payload) != "abc" {
		t.Fatalf("frame = %+v", frame)
	}
}

// ----------------------------------------- frame level, leaf as the client

func TestLeafWsClientFramesAreMaskedAndServerFramesDecode(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	leafWsOK(t, "websocket:send", peer.id, "salve")
	_ = peer.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	raw := make([]byte, 11)
	if _, err := io.ReadFull(peer.br, raw); err != nil {
		t.Fatal(err)
	}
	if raw[0] != 0x81 || raw[1]&0x80 == 0 || raw[1]&0x7f != 5 {
		t.Fatalf("client head = % x, want masked text of 5 bytes", raw[:2])
	}
	rest := raw[2:]
	mask := rest[:4]
	for i := range rest[4:] {
		rest[4+i] ^= mask[i%4]
	}
	if string(rest[4:]) != "salve" {
		t.Fatalf("payload = %q", rest[4:])
	}

	peer.write(t, []byte{0x81, 0x05, 'r', 'e', 'd', 'd', 'e'})
	want := map[string]interface{}{"kind": "text", "text": "redde", "done": false}
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, want) {
		t.Fatalf("receive = %#v, want %#v", got, want)
	}
}

func TestLeafWsReceiveHandlesControlAndFragments(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	// Controls, including one between fragments, are skipped while pings get pongs.
	peer.write(t, leafWsEncodeFrame(true, leafWsOpPing, []byte("beat"), nil))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpPong, nil, nil))
	peer.write(t, leafWsEncodeFrame(false, leafWsOpText, []byte("Hel"), nil))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpPing, nil, nil))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpContinuation, []byte("lo"), nil))
	want := map[string]interface{}{"kind": "text", "text": "Hello", "done": false}
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, want) {
		t.Fatalf("fragmented receive = %#v, want %#v", got, want)
	}
	if pong := peer.read(t, true); pong.op != leafWsOpPong || string(pong.payload) != "beat" {
		t.Fatalf("pong = %+v", pong)
	}
	if pong := peer.read(t, true); pong.op != leafWsOpPong {
		t.Fatalf("mid-fragment pong = %+v", pong)
	}
	peer.write(t, leafWsEncodeFrame(true, leafWsOpText, nil, nil))
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, map[string]interface{}{"kind": "text", "text": "", "done": false}) {
		t.Fatalf("empty text receive = %#v", got)
	}
	// A three-way fragmented binary message.
	peer.write(t, leafWsEncodeFrame(false, leafWsOpBinary, []byte{1, 2}, nil))
	peer.write(t, leafWsEncodeFrame(false, leafWsOpContinuation, []byte{3}, nil))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpContinuation, []byte{4, 5}, nil))
	wantBin := map[string]interface{}{"kind": "binary", "text": "", "bytes": []byte{1, 2, 3, 4, 5}, "done": false}
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, wantBin) {
		t.Fatalf("fragmented binary receive = %#v", got)
	}
}

func TestLeafWsCloseHandshake(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	// A peer close with status 1000 and a reason is a clean done, answered by
	// echoing the close frame.
	closePayload := append([]byte{0x03, 0xe8}, "bye"...)
	peer.write(t, leafWsEncodeFrame(true, leafWsOpClose, closePayload, nil))
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, map[string]interface{}{"kind": "close", "text": "", "done": true}) {
		t.Fatalf("close receive = %#v", got)
	}
	echo := peer.read(t, true)
	if echo.op != leafWsOpClose || !bytes.Equal(echo.payload, closePayload) {
		t.Fatalf("close echo = %+v", echo)
	}
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, map[string]interface{}{"kind": "close", "text": "", "done": true}) {
		t.Fatalf("receive after close = %#v", got)
	}
	reply, fault := leafWsCall("websocket:send", peer.id, "late")
	leafWsWantFault(t, LeafKindIo, reply, fault)
}

func TestLeafWsCloseSendsCloseFrameAndDropsPending(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	leafWsOK(t, "websocket:close", peer.id)
	frame := peer.read(t, true)
	if frame.op != leafWsOpClose || len(frame.payload) != 0 {
		t.Fatalf("close frame = %+v", frame)
	}
	_ = peer.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := peer.br.ReadByte(); err == nil {
		t.Fatal("connection still open after close")
	}

	// Closing a pending connect drops the stream too.
	pending, conn, _ := leafWsRawServer(t)
	leafWsOK(t, "websocket:close", pending.id)
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	if _, err := pending.br.ReadByte(); err == nil {
		t.Fatal("pending connection still open after close")
	}
}

func TestLeafWsReceiveFaults(t *testing.T) {
	cases := []struct {
		name  string
		frame []byte
	}{
		{"oversize frame", []byte{0x82, 0x7f, 0, 0, 0, 0, 0x02, 0, 0, 0}},
		{"masked frame from a server", leafWsEncodeFrame(true, leafWsOpText, []byte("x"), &[4]byte{1, 2, 3, 4})},
		{"reserved bits", []byte{0xC1, 0x00}},
		{"invalid UTF-8 text", leafWsEncodeFrame(true, leafWsOpText, []byte{0xff, 0xfe}, nil)},
		{"stray continuation", leafWsEncodeFrame(true, leafWsOpContinuation, []byte("x"), nil)},
		{"close with one byte", leafWsEncodeFrame(true, leafWsOpClose, []byte{0x03}, nil)},
		{"truncated frame", []byte{0x81, 0x05, 'a'}},
	}
	for _, c := range cases {
		peer := leafWsRawClientPeer(t)
		peer.write(t, c.frame)
		if c.name == "truncated frame" {
			_ = peer.conn.Close()
		}
		reply, fault := leafWsCall("websocket:receive", peer.id)
		if fault == nil || fault.Kind != LeafKindIo || fault.Path != "" {
			t.Errorf("%s: receive = %v, %v; want Io with no path", c.name, reply, fault)
		}
	}
	// EOF with no close handshake is Io, not a clean done.
	peer := leafWsRawClientPeer(t)
	_ = peer.conn.Close()
	reply, fault := leafWsCall("websocket:receive", peer.id)
	leafWsWantFault(t, LeafKindIo, reply, fault)
}

func TestLeafWsDataFrameInsideFragmentedMessageIsFault(t *testing.T) {
	peer := leafWsRawClientPeer(t)
	peer.write(t, leafWsEncodeFrame(false, leafWsOpText, []byte("a"), nil))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpText, []byte("b"), nil))
	reply, fault := leafWsCall("websocket:receive", peer.id)
	leafWsWantFault(t, LeafKindIo, reply, fault)
}

// --------------------------------------------- frame level, leaf as the server

func TestLeafWsServerReadsMaskedAndWritesUnmasked(t *testing.T) {
	peer := leafWsRawServerPeer(t)
	// The RFC 6455 section 5.7 masked "Hello".
	peer.write(t, []byte{0x81, 0x85, 0x37, 0xfa, 0x21, 0x3d, 0x7f, 0x9f, 0x4d, 0x51, 0x58})
	want := map[string]interface{}{"kind": "text", "text": "Hello", "done": false}
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, want) {
		t.Fatalf("receive = %#v, want %#v", got, want)
	}
	leafWsOK(t, "websocket:send", peer.id, "Hello")
	_ = peer.conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	raw := make([]byte, 7)
	if _, err := io.ReadFull(peer.br, raw); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(raw, []byte{0x81, 0x05, 0x48, 0x65, 0x6c, 0x6c, 0x6f}) {
		t.Fatalf("server frame = % x, want the unmasked RFC \"Hello\"", raw)
	}
	// Ping from the client: the pong comes back unmasked.
	peer.write(t, leafWsEncodeFrame(true, leafWsOpPing, []byte("hi"), &leafWsTestMask))
	peer.write(t, leafWsEncodeFrame(true, leafWsOpText, nil, &leafWsTestMask))
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, map[string]interface{}{"kind": "text", "text": "", "done": false}) {
		t.Fatalf("ping receive = %#v", got)
	}
	if pong := peer.read(t, false); pong.op != leafWsOpPong || string(pong.payload) != "hi" {
		t.Fatalf("pong = %+v", pong)
	}
	// A server sends large frames with the 16- and 64-bit lengths.
	for _, size := range []int{300, 70000} {
		payload := bytes.Repeat([]byte{7}, size)
		leafWsOK(t, "websocket:send_bytes", peer.id, payload)
		frame := peer.read(t, false)
		if frame.op != leafWsOpBinary || !bytes.Equal(frame.payload, payload) {
			t.Fatalf("size %d frame mismatch", size)
		}
	}
}

func TestLeafWsServerRejectsUnmaskedClientFrame(t *testing.T) {
	peer := leafWsRawServerPeer(t)
	peer.write(t, []byte{0x81, 0x05, 'H', 'e', 'l', 'l', 'o'})
	reply, fault := leafWsCall("websocket:receive", peer.id)
	leafWsWantFault(t, LeafKindIo, reply, fault)
}

func TestLeafWsServerCloseFromClient(t *testing.T) {
	peer := leafWsRawServerPeer(t)
	peer.write(t, leafWsEncodeFrame(true, leafWsOpClose, []byte{0x03, 0xe8}, &leafWsTestMask))
	if got := leafWsOK(t, "websocket:receive", peer.id); !reflect.DeepEqual(got, map[string]interface{}{"kind": "close", "text": "", "done": true}) {
		t.Fatalf("receive = %#v", got)
	}
	echo := peer.read(t, false)
	if echo.op != leafWsOpClose || !bytes.Equal(echo.payload, []byte{0x03, 0xe8}) {
		t.Fatalf("echo = %+v", echo)
	}
}

// ------------------------------------------------------- handshake failures

func TestLeafWsConnectFinishFaults(t *testing.T) {
	cases := []struct {
		name  string
		reply string
		kind  string
	}{
		{"bad accept key", "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: bogus\r\n\r\n", LeafKindUnavailable},
		{"non-101", "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", LeafKindUnavailable},
		{"no accept header", "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\r\n", LeafKindInvalidArgument},
		{"malformed status", "garbage\r\n\r\n", LeafKindInvalidArgument},
		{"malformed header", "HTTP/1.1 101 X\r\nnocolon\r\n\r\n", LeafKindInvalidArgument},
		{"huge head", "HTTP/1.1 101 X\r\n" + strings.Repeat("X-Pad: "+strings.Repeat("a", 1000)+"\r\n", 100) + "\r\n", LeafKindInvalidArgument},
	}
	for _, c := range cases {
		peer, _, _ := leafWsRawServer(t)
		peer.write(t, []byte(c.reply))
		reply, fault := leafWsCall("websocket:connect_finish", peer.id)
		if fault == nil || fault.Kind != c.kind || fault.Path != "" {
			t.Errorf("%s: = %v, %v; want %s", c.name, reply, fault, c.kind)
		}
		// The handle is consumed by the failed finish.
		_, again := leafWsCall("websocket:send", peer.id, "x")
		leafWsWantFault(t, LeafKindClosed, nil, again)
	}
	// The peer hanging up before any reply is Closed.
	peer, conn, _ := leafWsRawServer(t)
	_ = conn.Close()
	reply, fault := leafWsCall("websocket:connect_finish", peer.id)
	leafWsWantFault(t, LeafKindClosed, reply, fault)
}

func TestLeafWsConnectOpenRequestHead(t *testing.T) {
	ln, port := leafWsListen(t)
	t.Cleanup(leafWsResetHandles)
	id := leafWsID(t, leafWsOK(t, "websocket:connect_open", fmt.Sprintf("ws://127.0.0.1:%d/chat?room=1", port)))
	conn, err := ln.Accept()
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	br := bufio.NewReader(conn)
	budget := leafWsMaxHead
	var lines []string
	for {
		line, fault := leafWsReadLine(br, &budget)
		if fault != nil {
			t.Fatalf("fault = %+v", *fault)
		}
		if line == "" {
			break
		}
		lines = append(lines, line)
	}
	text := strings.Join(lines, "\n")
	for _, want := range []string{
		"GET /chat?room=1 HTTP/1.1", "Host: 127.0.0.1:" + strconv.Itoa(port),
		"Upgrade: websocket", "Connection: Upgrade", "Sec-WebSocket-Version: 13",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("request lacks %q:\n%s", want, text)
		}
	}
	key := ""
	for _, line := range lines {
		if name, value, ok := strings.Cut(line, ":"); ok && name == "Sec-WebSocket-Key" {
			key = strings.TrimSpace(value)
		}
	}
	if raw, err := leafWsDecodeKey(key); err != nil || len(raw) != 16 {
		t.Errorf("Sec-WebSocket-Key = %q (%v), want base64 of 16 bytes", key, err)
	}
	// The pending client cannot send or receive yet.
	_, fault := leafWsCall("websocket:send", id, "x")
	leafWsWantFault(t, LeafKindInvalidArgument, nil, fault)
	_, fault = leafWsCall("websocket:receive", id)
	leafWsWantFault(t, LeafKindInvalidArgument, nil, fault)
}

func leafWsDecodeKey(key string) ([]byte, error) {
	return base64.StdEncoding.DecodeString(key)
}

func TestLeafWsConnectHandshakeFaultsAreUnavailable(t *testing.T) {
	// A server that answers 200 instead of switching protocols.
	ln, port := leafWsListen(t)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		br := bufio.NewReader(conn)
		budget := leafWsMaxHead
		for {
			line, fault := leafWsReadLine(br, &budget)
			if fault != nil || line == "" {
				break
			}
		}
		_, _ = conn.Write([]byte("HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n"))
	}()
	reply, fault := leafWsCall("websocket:connect", fmt.Sprintf("ws://127.0.0.1:%d/", port))
	leafWsWantFault(t, LeafKindUnavailable, reply, fault)

	// A server that hangs up mid-handshake.
	ln2, port2 := leafWsListen(t)
	go func() {
		if conn, err := ln2.Accept(); err == nil {
			_ = conn.Close()
		}
	}()
	reply, fault = leafWsCall("websocket:connect", fmt.Sprintf("ws://127.0.0.1:%d/", port2))
	leafWsWantFault(t, LeafKindUnavailable, reply, fault)

	// A target with a space cannot be a request line.
	ln3, port3 := leafWsListen(t)
	go func() {
		if conn, err := ln3.Accept(); err == nil {
			defer conn.Close()
			time.Sleep(200 * time.Millisecond)
		}
	}()
	reply, fault = leafWsCall("websocket:connect", fmt.Sprintf("ws://127.0.0.1:%d/a b", port3))
	leafWsWantFault(t, LeafKindInvalidArgument, reply, fault)
}

// ---------------------------------------------------------- connect faults

func TestLeafWsConnectRefused(t *testing.T) {
	port := leafWsClosedPort(t)
	for _, route := range []string{"websocket:connect", "websocket:connect_open"} {
		reply, fault := leafWsCall(route, fmt.Sprintf("ws://127.0.0.1:%d/", port))
		leafWsWantFault(t, LeafKindConnectionRefused, reply, fault)
		if fault.Path != fmt.Sprintf("127.0.0.1:%d", port) {
			t.Errorf("%s fault path = %q", route, fault.Path)
		}
	}
}

func TestLeafWsConnectRejectsNonWsURL(t *testing.T) {
	for _, url := range []string{"http://127.0.0.1:1/", "127.0.0.1:1", "ws://127.0.0.1:99999/"} {
		reply, fault := leafWsCall("websocket:connect", url)
		leafWsWantFault(t, LeafKindInvalidArgument, reply, fault)
	}
}

func TestLeafWsConnectTLSFaults(t *testing.T) {
	missing := "/nonexistent/websocket-refused-ca.pem"
	// A live listener: the TCP connect succeeds, then the missing CA file is
	// NotFound with the file path, before any TLS handshake.
	_, port := leafWsListen(t)
	reply, fault := leafWsCall("websocket:connect", fmt.Sprintf("wss://127.0.0.1:%d/", port), missing)
	leafWsWantFault(t, LeafKindNotFound, reply, fault)
	if fault.Path != missing {
		t.Errorf("CA fault path = %q, want %q", fault.Path, missing)
	}
	// The connect runs before the CA read, so a closed port is refused first.
	closed := leafWsClosedPort(t)
	reply, fault = leafWsCall("websocket:connect", fmt.Sprintf("wss://127.0.0.1:%d/", closed), missing)
	leafWsWantFault(t, LeafKindConnectionRefused, reply, fault)

	// A CA file holding a malformed certificate is InvalidArgument.
	bad := filepath.Join(t.TempDir(), "bad.pem")
	if err := os.WriteFile(bad, []byte("-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	reply, fault = leafWsCall("websocket:connect", fmt.Sprintf("wss://127.0.0.1:%d/", port), bad)
	leafWsWantFault(t, LeafKindInvalidArgument, reply, fault)

	// A peer that does not speak TLS fails the handshake: Unavailable.
	ln, port2 := leafWsListen(t)
	go func() {
		if conn, err := ln.Accept(); err == nil {
			_ = conn.Close()
		}
	}()
	reply, fault = leafWsCall("websocket:connect", fmt.Sprintf("wss://127.0.0.1:%d/", port2))
	leafWsWantFault(t, LeafKindUnavailable, reply, fault)
}
