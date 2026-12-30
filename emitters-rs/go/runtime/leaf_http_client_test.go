package rt

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"
)

// leafHttpTestReset drops every handle and pending request, closing what they
// own, so one test's state never reaches the next.
func leafHttpTestReset() {
	leafHttpMu.Lock()
	handles := leafHttpHandles
	requests := leafHttpRequests
	leafHttpHandles = make(map[int64]interface{})
	leafHttpRequests = make(map[string]*leafHttpRequest)
	leafHttpMu.Unlock()
	for _, handle := range handles {
		leafHttpCloseHandle(handle)
	}
	for _, slot := range requests {
		_ = slot.conn.Close()
	}
}

func leafHttpTestCall(t *testing.T, route string, args ...interface{}) interface{} {
	t.Helper()
	handler := leafRoutes[route]
	if handler == nil {
		t.Fatalf("%s is not registered", route)
	}
	reply, fault := handler(args)
	if fault != nil {
		t.Fatalf("%s fault = %+v", route, fault)
	}
	return reply
}

func leafHttpTestFault(t *testing.T, route string, args ...interface{}) *LeafError {
	t.Helper()
	handler := leafRoutes[route]
	if handler == nil {
		t.Fatalf("%s is not registered", route)
	}
	reply, fault := handler(args)
	if fault == nil {
		t.Fatalf("%s = %#v, want a fault", route, reply)
	}
	return fault
}

func leafHttpTestKind(t *testing.T, fault *LeafError, kind, path string) {
	t.Helper()
	if fault.Kind != kind || fault.Path != path {
		t.Fatalf("fault = {%s, %q}, want {%s, %q}", fault.Kind, fault.Path, kind, path)
	}
}

func leafHttpTestMap(t *testing.T, reply interface{}) map[string]interface{} {
	t.Helper()
	fields, ok := reply.(map[string]interface{})
	if !ok {
		t.Fatalf("reply = %#v, want a map", reply)
	}
	return fields
}

func leafHttpTestHeader(headers interface{}, name string) (string, bool) {
	rows, _ := headers.([]interface{})
	for _, row := range rows {
		fields := row.(map[string]interface{})
		if strings.EqualFold(fields["name"].(string), name) {
			return fields["value"].(string), true
		}
	}
	return "", false
}

func leafHttpTestHeaders(pairs ...string) []interface{} {
	rows := []interface{}{}
	for i := 0; i+1 < len(pairs); i += 2 {
		rows = append(rows, map[string]interface{}{"name": pairs[i], "value": pairs[i+1]})
	}
	return rows
}

// leafHttpTestRawListener binds a plain loopback listener for tests that
// script the server side byte by byte.
func leafHttpTestRawListener(t *testing.T) (net.Listener, string) {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	return ln, "http://" + ln.Addr().String()
}

// leafHttpTestReadHead reads a request head off a raw connection.
func leafHttpTestReadHead(t *testing.T, conn net.Conn) string {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	var head []byte
	one := make([]byte, 1)
	for !strings.HasSuffix(string(head), "\r\n\r\n") {
		n, err := conn.Read(one)
		if n > 0 {
			head = append(head, one[0])
		}
		if err != nil {
			t.Fatalf("read head: %v (have %q)", err, head)
		}
	}
	return string(head)
}

// leafHttpTestScript serves one raw connection: it reads the request head and
// then runs script on the connection.
func leafHttpTestScript(t *testing.T, ln net.Listener, script func(conn net.Conn, head string)) <-chan struct{} {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		script(conn, leafHttpTestReadHead(t, conn))
	}()
	return done
}

// leafHttpTestDrain reads an open reader to its end.
func leafHttpTestDrain(t *testing.T, reader int64) []byte {
	t.Helper()
	var body []byte
	for i := 0; i < 1000; i++ {
		chunk := leafHttpTestMap(t, leafHttpTestCall(t, "http:read", reader))
		body = append(body, chunk["bytes"].([]byte)...)
		if chunk["done"].(bool) {
			return body
		}
	}
	t.Fatal("reader never finished")
	return nil
}

// leafHttpTestServer serves `count` requests on a route-built listener on a
// goroutine: each request is recorded and answered by respond.
type leafHttpTestServer struct {
	port     int64
	handle   int64
	mu       sync.Mutex
	requests []map[string]interface{}
	done     chan struct{}
}

func leafHttpTestServe(t *testing.T, count int, respond func(req map[string]interface{}) []interface{}) *leafHttpTestServer {
	t.Helper()
	handle := leafHttpTestCall(t, "http:listen", int64(0), "127.0.0.1").(int64)
	server := &leafHttpTestServer{
		port:   leafHttpTestCall(t, "http:port", handle).(int64),
		handle: handle,
		done:   make(chan struct{}),
	}
	go func() {
		defer close(server.done)
		for i := 0; i < count; i++ {
			reply, fault := leafRoutes["http:accept"]([]interface{}{handle})
			if fault != nil {
				t.Errorf("accept fault = %+v", fault)
				return
			}
			req := reply.(map[string]interface{})
			server.mu.Lock()
			server.requests = append(server.requests, req)
			server.mu.Unlock()
			args := append([]interface{}{req["id"]}, respond(req)...)
			if _, fault := leafRoutes["http:respond"](args); fault != nil {
				t.Errorf("respond fault = %+v", fault)
				return
			}
		}
	}()
	return server
}

func (s *leafHttpTestServer) url(path string) string {
	return fmt.Sprintf("http://127.0.0.1:%d%s", s.port, path)
}

func (s *leafHttpTestServer) wait(t *testing.T) []map[string]interface{} {
	t.Helper()
	select {
	case <-s.done:
	case <-time.After(10 * time.Second):
		t.Fatal("server did not finish")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.requests
}

func TestLeafHttpClientRoutesRegistered(t *testing.T) {
	for _, route := range []string{
		"http:agent", "http:get", "http:delete", "http:post", "http:put", "http:patch",
		"http:request", "http:request_open", "http:read", "http:request_send",
		"http:upload_open", "http:upload_chunk", "http:upload_finish", "http:request_head",
	} {
		if leafRoutes[route] == nil {
			t.Errorf("leaf route %q is not registered", route)
		}
	}
}

func TestLeafHttpSplitURL(t *testing.T) {
	parts, fault := leafHttpSplitURL("http://[::1]:8080/path?q=1")
	if fault != nil || parts.host != "[::1]" || parts.port != 8080 || parts.target != "/path?q=1" || parts.https {
		t.Fatalf("ipv6 with port = %+v, %v", parts, fault)
	}
	parts, _ = leafHttpSplitURL("https://[::1]")
	if parts.host != "[::1]" || parts.port != 443 || parts.target != "/" || !parts.https {
		t.Fatalf("ipv6 literal = %+v", parts)
	}
	parts, _ = leafHttpSplitURL("http://example.com:8000/p")
	if parts.host != "example.com" || parts.port != 8000 {
		t.Fatalf("named host = %+v", parts)
	}
	parts, _ = leafHttpSplitURL("http://example.com/p")
	if parts.host != "example.com" || parts.port != 80 {
		t.Fatalf("default port = %+v", parts)
	}
	parts, _ = leafHttpSplitURL("http://example.com?x=1")
	if parts.host != "example.com" || parts.target != "?x=1" {
		t.Fatalf("query without path = %+v", parts)
	}
	for _, bad := range []string{"example.com/x", "ftp://example.com/", "http://example.com:99999/", "http://example.com:abc/"} {
		if _, fault := leafHttpSplitURL(bad); fault == nil || fault.Kind != LeafKindInvalidArgument {
			t.Errorf("split %q fault = %v, want InvalidArgument", bad, fault)
		}
	}
}

func TestLeafHttpVerbsRoundTripAgainstOwnServer(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	server := leafHttpTestServe(t, 6, func(req map[string]interface{}) []interface{} {
		return []interface{}{
			int64(201),
			leafHttpTestHeaders("x-echo-method", req["method"].(string)),
			req["method"].(string) + " " + req["path"].(string) + " " + req["body"].(string),
		}
	})
	cases := []struct {
		route string
		args  []interface{}
		want  string
	}{
		{"http:get", []interface{}{server.url("/g?a=1")}, "GET /g?a=1 "},
		{"http:delete", []interface{}{server.url("/d")}, "DELETE /d "},
		{"http:post", []interface{}{server.url("/p"), "hello"}, "POST /p hello"},
		{"http:put", []interface{}{server.url("/u"), leafHttpTestHeaders("x-k", "v"), []byte("bytes")}, "PUT /u bytes"},
		{"http:patch", []interface{}{server.url("/c"), "patched"}, "PATCH /c patched"},
		{"http:request", []interface{}{"OPTIONS", server.url("/o"), leafHttpTestHeaders(), ""}, "OPTIONS /o "},
	}
	for _, test := range cases {
		reply := leafHttpTestMap(t, leafHttpTestCall(t, test.route, test.args...))
		if reply["status"] != int64(201) || reply["body"] != test.want {
			t.Errorf("%s = %#v, want status 201 body %q", test.route, reply, test.want)
		}
		if _, ok := leafHttpTestHeader(reply["headers"], "x-echo-method"); !ok {
			t.Errorf("%s reply carries no x-echo-method header: %#v", test.route, reply["headers"])
		}
	}
	requests := server.wait(t)
	if got, _ := leafHttpTestHeader(requests[3]["headers"], "x-k"); got != "v" {
		t.Errorf("PUT request header x-k = %q, want v", got)
	}
	if got, _ := leafHttpTestHeader(requests[0]["headers"], "connection"); got != "close" {
		t.Errorf("Connection = %q, want close", got)
	}
	if got, _ := leafHttpTestHeader(requests[0]["headers"], "host"); !strings.HasPrefix(got, "127.0.0.1:") {
		t.Errorf("Host = %q, want 127.0.0.1:port", got)
	}
	if got, _ := leafHttpTestHeader(requests[2]["headers"], "content-length"); got != "5" {
		t.Errorf("POST Content-Length = %q, want 5", got)
	}
}

func TestLeafHttpHeaderCarriers(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	server := leafHttpTestServe(t, 5, func(map[string]interface{}) []interface{} {
		return []interface{}{int64(200), []interface{}{}, "ok"}
	})
	leafHttpTestCall(t, "http:get", server.url("/list"), leafHttpTestHeaders("x-a", "1", "x-b", "2"))
	leafHttpTestCall(t, "http:get", server.url("/map"), map[string]interface{}{"x-m": "9", "x-n": int64(3)})
	leafHttpTestCall(t, "http:get", server.url("/strmap"), map[string]string{"x-s": "7"})
	leafHttpTestCall(t, "http:get", server.url("/none"), nil)
	leafHttpTestCall(t, "http:get", server.url("/empty"), []interface{}{})
	requests := server.wait(t)
	if a, _ := leafHttpTestHeader(requests[0]["headers"], "x-a"); a != "1" {
		t.Errorf("list header x-a = %q", a)
	}
	if b, _ := leafHttpTestHeader(requests[0]["headers"], "x-b"); b != "2" {
		t.Errorf("list header x-b = %q", b)
	}
	if m, _ := leafHttpTestHeader(requests[1]["headers"], "x-m"); m != "9" {
		t.Errorf("map header x-m = %q", m)
	}
	if _, ok := leafHttpTestHeader(requests[1]["headers"], "x-n"); ok {
		t.Error("a non-text map value must not become a header")
	}
	if s, _ := leafHttpTestHeader(requests[2]["headers"], "x-s"); s != "7" {
		t.Errorf("string map header x-s = %q", s)
	}
	// A headers slot of the wrong shape is a bad argument.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", "http://127.0.0.1:1/", int64(5)), LeafKindInvalidArgument, "")
}

func TestLeafHttpPostBodyShiftsWhenSecondSlotIsNotHeaders(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	server := leafHttpTestServe(t, 3, func(req map[string]interface{}) []interface{} {
		return []interface{}{int64(200), []interface{}{}, req["body"]}
	})
	for _, args := range [][]interface{}{
		{server.url("/a"), "text-body"},
		{server.url("/b"), []byte("byte-body")},
		{server.url("/c"), leafHttpTestHeaders("x", "y"), "with-headers"},
	} {
		leafHttpTestCall(t, "http:post", args...)
	}
	requests := server.wait(t)
	for i, want := range []string{"text-body", "byte-body", "with-headers"} {
		if requests[i]["body"] != want {
			t.Errorf("post %d body = %q, want %q", i, requests[i]["body"], want)
		}
	}
}

func TestLeafHttpAgentTimeoutAndCarrier(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	agent := leafHttpTestCall(t, "http:agent", int64(150)).(int64)
	if agent <= 0 {
		t.Fatalf("agent handle = %d", agent)
	}
	// A silent server: the agent's timeout, not the 60 second default, bounds
	// the wait.
	ln, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) { time.Sleep(800 * time.Millisecond) })
	started := time.Now()
	fault := leafHttpTestFault(t, "http:get", agent, base+"/slow")
	leafHttpTestKind(t, fault, LeafKindTimedOut, "")
	if elapsed := time.Since(started); elapsed > 5*time.Second {
		t.Errorf("timeout took %s, want about 150ms", elapsed)
	}
	<-done
	// An unknown agent id falls back to the defaults, and a good agent works
	// for the generic route too.
	server := leafHttpTestServe(t, 2, func(map[string]interface{}) []interface{} {
		return []interface{}{int64(200), []interface{}{}, "agented"}
	})
	reply := leafHttpTestMap(t, leafHttpTestCall(t, "http:get", int64(987654), server.url("/")))
	if reply["body"] != "agented" {
		t.Errorf("unknown-agent get = %#v", reply)
	}
	reply = leafHttpTestMap(t, leafHttpTestCall(t, "http:request", agent, "GET", server.url("/"), []interface{}{}, ""))
	if reply["body"] != "agented" {
		t.Errorf("agent request = %#v", reply)
	}
	server.wait(t)
	// Non-positive timeouts mean the default.
	if leafHttpTestCall(t, "http:agent", int64(0)).(int64) <= 0 || leafHttpTestCall(t, "http:agent").(int64) <= 0 {
		t.Error("agent with no usable timeout must still answer a handle")
	}
}

func TestLeafHttpAgainstNetHTTPServer(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	mux := http.NewServeMux()
	mux.HandleFunc("/echo", func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		w.Header().Set("X-Seen-Method", r.Method)
		w.Header().Set("X-Seen-Header", r.Header.Get("X-Probe"))
		w.WriteHeader(http.StatusAccepted)
		_, _ = w.Write(body)
	})
	mux.HandleFunc("/redirect", func(w http.ResponseWriter, r *http.Request) {
		http.Redirect(w, r, "/echo", http.StatusFound)
	})
	mux.HandleFunc("/empty", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNoContent) })
	mux.HandleFunc("/stream", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, part := range []string{"one", "two", "three"} {
			_, _ = w.Write([]byte(part))
			w.(http.Flusher).Flush()
		}
	})
	mux.HandleFunc("/binary", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte{'o', 'k', 0xff, 0xfe, '!'})
	})
	mux.HandleFunc("/big", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(strings.Repeat("x", 2<<20)))
	})
	ts := httptest.NewServer(mux)
	defer ts.Close()

	reply := leafHttpTestMap(t, leafHttpTestCall(t, "http:post", ts.URL+"/echo", leafHttpTestHeaders("X-Probe", "yes"), "round-trip"))
	if reply["status"] != int64(202) || reply["body"] != "round-trip" {
		t.Fatalf("post /echo = %#v", reply)
	}
	if v, _ := leafHttpTestHeader(reply["headers"], "x-seen-method"); v != "POST" {
		t.Errorf("server saw method %q", v)
	}
	if v, _ := leafHttpTestHeader(reply["headers"], "x-seen-header"); v != "yes" {
		t.Errorf("server saw header %q", v)
	}
	// A redirect is data: the client does not follow it.
	reply = leafHttpTestMap(t, leafHttpTestCall(t, "http:get", ts.URL+"/redirect"))
	if reply["status"] != int64(302) {
		t.Errorf("redirect status = %v, want 302", reply["status"])
	}
	if loc, _ := leafHttpTestHeader(reply["headers"], "location"); loc != "/echo" {
		t.Errorf("Location = %q", loc)
	}
	reply = leafHttpTestMap(t, leafHttpTestCall(t, "http:get", ts.URL+"/empty"))
	if reply["status"] != int64(204) || reply["body"] != "" {
		t.Errorf("204 = %#v", reply)
	}
	// A chunked response, buffered by http:get and streamed by request_open.
	reply = leafHttpTestMap(t, leafHttpTestCall(t, "http:get", ts.URL+"/stream"))
	if reply["body"] != "onetwothree" {
		t.Errorf("chunked get body = %q", reply["body"])
	}
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", ts.URL+"/stream", []interface{}{}, ""))
	if opened["status"] != int64(200) {
		t.Fatalf("request_open = %#v", opened)
	}
	if got := string(leafHttpTestDrain(t, opened["reader"].(int64))); got != "onetwothree" {
		t.Errorf("chunked stream = %q", got)
	}
	// A non-UTF-8 body comes back as lossy text from the buffered routes.
	reply = leafHttpTestMap(t, leafHttpTestCall(t, "http:get", ts.URL+"/binary"))
	if reply["body"] != "ok��!" {
		t.Errorf("lossy body = %q", reply["body"])
	}
	// A body over the 1 MiB cap is refused on the buffered route.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", ts.URL+"/big"), LeafKindInvalidArgument, "")
}

func TestLeafHttpRequestOpenReadsContentLengthAcrossSegments(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
		_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nContent-Length: 10\r\nConnection: close\r\n\r\n"))
		time.Sleep(60 * time.Millisecond)
		_, _ = conn.Write([]byte("12345"))
		time.Sleep(60 * time.Millisecond)
		_, _ = conn.Write([]byte("67890"))
	})
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", base+"/body", []interface{}{}, ""))
	if got := string(leafHttpTestDrain(t, opened["reader"].(int64))); got != "1234567890" {
		t.Errorf("body = %q", got)
	}
	<-done
}

func TestLeafHttpReadHonoursTheBound(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	server := leafHttpTestServe(t, 1, func(map[string]interface{}) []interface{} {
		return []interface{}{int64(200), []interface{}{}, "0123456789"}
	})
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", server.url("/"), []interface{}{}, ""))
	reader := opened["reader"].(int64)
	var parts []string
	for _, bound := range []int64{4, 3, 100} {
		chunk := leafHttpTestMap(t, leafHttpTestCall(t, "http:read", reader, bound))
		parts = append(parts, string(chunk["bytes"].([]byte)))
	}
	if strings.Join(parts, "|") != "0123|456|789" {
		t.Errorf("bounded reads = %v", parts)
	}
	// The finished reader stays registered and keeps answering done.
	for i := 0; i < 2; i++ {
		chunk := leafHttpTestMap(t, leafHttpTestCall(t, "http:read", reader))
		if len(chunk["bytes"].([]byte)) != 0 || chunk["done"] != true {
			t.Errorf("read after done = %#v", chunk)
		}
	}
	server.wait(t)
}

func TestLeafHttpRequestSendThenHead(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	var seenHead string
	var seenBody []byte
	done := leafHttpTestScript(t, ln, func(conn net.Conn, head string) {
		seenHead = head
		seenBody = make([]byte, 7)
		_, _ = io.ReadFull(conn, seenBody)
		_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nContent-Length: 5\r\nx-split: yes\r\n\r\nhello"))
	})
	id := leafHttpTestCall(t, "http:request_send", "POST", base+"/split", leafHttpTestHeaders("x-req", "1"), "payload").(int64)
	// A pending request is not a reader.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", id), LeafKindInvalidArgument, "")
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_head", id))
	<-done
	if !strings.HasPrefix(seenHead, "POST /split HTTP/1.1\r\nHost: 127.0.0.1:") ||
		!strings.Contains(seenHead, "Connection: close\r\n") ||
		!strings.Contains(seenHead, "Content-Length: 7\r\n") ||
		!strings.Contains(seenHead, "x-req: 1\r\n") {
		t.Errorf("request head = %q", seenHead)
	}
	if string(seenBody) != "payload" {
		t.Errorf("request body = %q", seenBody)
	}
	if opened["status"] != int64(200) {
		t.Errorf("status = %v", opened["status"])
	}
	if v, _ := leafHttpTestHeader(opened["headers"], "x-split"); v != "yes" {
		t.Errorf("x-split = %q", v)
	}
	if got := string(leafHttpTestDrain(t, opened["reader"].(int64))); got != "hello" {
		t.Errorf("body = %q", got)
	}
	// The pending id was consumed.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_head", id), LeafKindClosed, "")
}

func TestLeafHttpRequestHeadRefusesOtherHandles(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	agent := leafHttpTestCall(t, "http:agent").(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_head", agent), LeafKindInvalidArgument, "")
	// A refusal leaves the handle where it was.
	if _, ok := leafHttpPeek(agent); !ok {
		t.Error("request_head removed a handle it did not own")
	}
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_head", int64(424242)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_head"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", agent), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", int64(424242)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", "not-an-id"), LeafKindInvalidArgument, "")
}

func TestLeafHttpClientFaults(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()

	// Refused: nothing listens on the port; the fault carries the address.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", "http://"+addr+"/"), LeafKindConnectionRefused, addr)

	// A peer that closes without answering.
	raw, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, raw, func(net.Conn, string) {})
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", base+"/gone"), LeafKindClosed, "")
	<-done

	// Bad URLs and arguments.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", "no-scheme"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", "ftp://example.test/"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", int64(3)), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:post", int64(3), int64(4)), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request", "GET"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_open", int64(1), "GET"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:request_send", "GET", int64(1)), LeafKindInvalidArgument, "")
}

func TestLeafHttpMalformedAndOversizeResponses(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	cases := []struct {
		name     string
		response string
		kind     string
	}{
		{"garbage status line", "NOT HTTP AT ALL\r\n\r\n", LeafKindInvalidArgument},
		{"bad version", "HTTP/2.0 200 OK\r\n\r\n", LeafKindInvalidArgument},
		{"two digit status", "HTTP/1.1 20 OK\r\n\r\n", LeafKindInvalidArgument},
		{"bad header name", "HTTP/1.1 200 OK\r\nbad header: x\r\n\r\n", LeafKindInvalidArgument},
		{"too many headers", "HTTP/1.1 200 OK\r\n" + strings.Repeat("a: b\r\n", 65) + "\r\n", LeafKindInvalidArgument},
		{"content length over the cap", "HTTP/1.1 200 OK\r\nContent-Length: 2000000\r\n\r\n", LeafKindInvalidArgument},
		{"truncated length body", "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\nabc", LeafKindIo},
		{"head that never ends", "HTTP/1.1 200 OK\r\nx: " + strings.Repeat("a", 70000), LeafKindInvalidArgument},
		{"truncated chunked body", "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nab", LeafKindClosed},
		{"chunked body over the cap", "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" +
			fmt.Sprintf("%x\r\n", 900000) + strings.Repeat("x", 900000) + "\r\n" +
			fmt.Sprintf("%x\r\n", 900000) + strings.Repeat("x", 900000) + "\r\n0\r\n\r\n", LeafKindInvalidArgument},
	}
	for _, test := range cases {
		ln, base := leafHttpTestRawListener(t)
		done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
			_, _ = conn.Write([]byte(test.response))
		})
		fault := leafHttpTestFault(t, "http:get", base+"/")
		if fault.Kind != test.kind || fault.Path != "" {
			t.Errorf("%s: fault = %+v, want {%s, \"\"}", test.name, fault, test.kind)
		}
		<-done
	}
}

func TestLeafHttpResponseWithoutLengthReadsToEnd(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
		_, _ = conn.Write([]byte("HTTP/1.0 200\r\nX-One: 1\r\n\r\nuntil-close"))
	})
	reply := leafHttpTestMap(t, leafHttpTestCall(t, "http:get", base+"/"))
	if reply["status"] != int64(200) || reply["body"] != "until-close" {
		t.Errorf("reply = %#v", reply)
	}
	<-done
}

func TestLeafHttpReaderRefusesHostileChunks(t *testing.T) {
	for _, header := range []string{"ffffffffffffffff", "7fffffffffffffff", "zzzz", strings.Repeat("a", 4096)} {
		leafHttpTestReset()
		ln, base := leafHttpTestRawListener(t)
		done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
			_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + header + "\r\n"))
			time.Sleep(150 * time.Millisecond)
		})
		opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", base+"/hostile", []interface{}{}, ""))
		reader := opened["reader"].(int64)
		fault := leafHttpTestFault(t, "http:read", reader, int64(65536))
		leafHttpTestKind(t, fault, LeafKindInvalidArgument, "")
		// The failed reader is gone.
		leafHttpTestKind(t, leafHttpTestFault(t, "http:read", reader), LeafKindClosed, "")
		<-done
	}
	leafHttpTestReset()
}

func TestLeafHttpReaderRefusesAChunkLargerThanTheReadBound(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
		_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n01234567\r\n0\r\n\r\n"))
		time.Sleep(100 * time.Millisecond)
	})
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", base+"/", []interface{}{}, ""))
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", opened["reader"].(int64), int64(4)), LeafKindInvalidArgument, "")
	<-done
}

func TestLeafHttpStopClosesAReader(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	done := leafHttpTestScript(t, ln, func(conn net.Conn, _ string) {
		_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc"))
		time.Sleep(100 * time.Millisecond)
	})
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_open", "GET", base+"/", []interface{}{}, ""))
	reader := opened["reader"].(int64)
	leafHttpTestCall(t, "http:stop", reader)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:read", reader), LeafKindClosed, "")
	<-done
}

func leafHttpTestReadChunkedBody(t *testing.T, conn net.Conn) (string, bool) {
	t.Helper()
	_ = conn.SetReadDeadline(time.Now().Add(5 * time.Second))
	var raw []byte
	buf := make([]byte, 1024)
	for {
		n, err := conn.Read(buf)
		if n > 0 {
			raw = append(raw, buf[:n]...)
		}
		if err != nil {
			break
		}
	}
	var body []byte
	pos := 0
	for pos < len(raw) {
		rel := strings.Index(string(raw[pos:]), "\r\n")
		if rel < 0 {
			return string(body), false
		}
		var size int
		if _, err := fmt.Sscanf(strings.TrimSpace(string(raw[pos:pos+rel])), "%x", &size); err != nil {
			t.Fatalf("bad chunk size %q: %v", raw[pos:pos+rel], err)
		}
		pos += rel + 2
		if size == 0 {
			return string(body), true
		}
		if pos+size+2 > len(raw) {
			return string(body), false
		}
		body = append(body, raw[pos:pos+size]...)
		pos += size + 2
	}
	return string(body), false
}

func TestLeafHttpUploadStreamedAndAborted(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	ln, base := leafHttpTestRawListener(t)
	type seen struct {
		head     string
		body     string
		complete bool
	}
	results := make(chan seen, 2)
	go func() {
		for i := 0; i < 2; i++ {
			conn, err := ln.Accept()
			if err != nil {
				t.Errorf("accept %d: %v", i, err)
				return
			}
			head := leafHttpTestReadHead(t, conn)
			if i == 0 {
				var body []byte
				readLine := func() (string, bool) {
					var line []byte
					one := make([]byte, 1)
					for {
						n, err := conn.Read(one)
						if n > 0 {
							line = append(line, one[0])
							if len(line) >= 2 && line[len(line)-2] == '\r' && line[len(line)-1] == '\n' {
								return string(line[:len(line)-2]), true
							}
						}
						if err != nil {
							return "", false
						}
					}
				}
				complete := false
				for {
					sizeLine, ok := readLine()
					if !ok {
						break
					}
					var size int
					if _, err := fmt.Sscanf(strings.TrimSpace(sizeLine), "%x", &size); err != nil {
						t.Errorf("chunk size %q: %v", sizeLine, err)
						break
					}
					if size == 0 {
						_, _ = io.ReadFull(conn, make([]byte, 2))
						complete = true
						break
					}
					chunk := make([]byte, size+2)
					if _, err := io.ReadFull(conn, chunk); err != nil {
						break
					}
					body = append(body, chunk[:size]...)
				}
				_, _ = conn.Write([]byte("HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok"))
				_ = conn.Close()
				results <- seen{head: head, body: string(body), complete: complete}
			} else {
				body, complete := leafHttpTestReadChunkedBody(t, conn)
				_ = conn.Close()
				results <- seen{head: head, body: body, complete: complete}
			}
		}
	}()

	upload := leafHttpTestCall(t, "http:upload_open", "POST", base+"/up", leafHttpTestHeaders("X-Up", "yes")).(int64)
	leafHttpTestCall(t, "http:upload_chunk", upload, []byte{})
	leafHttpTestCall(t, "http:upload_chunk", upload, []byte("one"))
	leafHttpTestCall(t, "http:upload_chunk", upload, "")
	leafHttpTestCall(t, "http:upload_chunk", upload, []byte("two"))
	leafHttpTestCall(t, "http:upload_chunk", upload, []byte("three"))
	pending := leafHttpTestCall(t, "http:upload_finish", upload).(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_chunk", upload, []byte("late")), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_finish", upload), LeafKindClosed, "")
	opened := leafHttpTestMap(t, leafHttpTestCall(t, "http:request_head", pending))
	if got := string(leafHttpTestDrain(t, opened["reader"].(int64))); got != "ok" {
		t.Fatalf("upload reply = %q, want ok", got)
	}
	first := <-results
	if !strings.Contains(first.head, "Transfer-Encoding: chunked\r\n") ||
		strings.Contains(strings.ToLower(first.head), "content-length:") ||
		!strings.Contains(first.head, "X-Up: yes\r\n") {
		t.Fatalf("upload head = %q", first.head)
	}
	if first.body != "onetwothree" || !first.complete {
		t.Fatalf("streamed upload = %+v, want onetwothree complete", first)
	}

	aborted := leafHttpTestCall(t, "http:upload_open", "POST", base+"/abort").(int64)
	for _, chunk := range [][]byte{[]byte("one"), []byte("two"), []byte("three")} {
		leafHttpTestCall(t, "http:upload_chunk", aborted, chunk)
	}
	leafHttpTestCall(t, "http:stop", aborted)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_chunk", aborted, []byte("late")), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_finish", aborted), LeafKindClosed, "")
	second := <-results
	if second.body != "onetwothree" || second.complete {
		t.Fatalf("aborted upload = %+v, want onetwothree unterminated", second)
	}
}

func TestLeafHttpUploadRejectsFramingWrongKindsAndOversizedChunk(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	url := "http://127.0.0.1:1/"
	for _, body := range []interface{}{"hello", []byte{1, 2, 3}} {
		leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_open", "POST", url, nil, body), LeafKindInvalidArgument, "")
	}
	for _, header := range []leafHttpHeader{
		{"Content-Length", "0"},
		{"content-length", "5"},
		{"CoNtEnT-lEnGtH", "1"},
		{"Transfer-Encoding", "chunked"},
		{"transfer-encoding", "gzip"},
		{"TRANSFER-ENCODING", "chunked"},
	} {
		leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_open", "POST", url, map[string]string{header.name: header.value}), LeafKindInvalidArgument, "")
		leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_open", "POST", url, leafHttpTestHeaders(header.name, header.value)), LeafKindInvalidArgument, "")
	}

	agent := leafHttpTestCall(t, "http:agent").(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_chunk", agent, []byte("x")), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_finish", agent), LeafKindInvalidArgument, "")
	if _, ok := leafHttpPeek(agent); !ok {
		t.Fatal("upload rejected a foreign handle by removing it")
	}
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_chunk", int64(987654), []byte("x")), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_finish", int64(987654)), LeafKindClosed, "")

	ln, base := leafHttpTestRawListener(t)
	result := make(chan struct {
		body     string
		complete bool
	}, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		defer conn.Close()
		_ = leafHttpTestReadHead(t, conn)
		body, complete := leafHttpTestReadChunkedBody(t, conn)
		result <- struct {
			body     string
			complete bool
		}{body: body, complete: complete}
	}()
	id := leafHttpTestCall(t, "http:upload_open", "POST", base+"/big").(int64)
	leafHttpTestCall(t, "http:upload_chunk", id, []byte("before"))
	oversized := make([]byte, leafHttpDefaultMaxBody+1)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:upload_chunk", id, oversized), LeafKindInvalidArgument, "")
	leafHttpTestCall(t, "http:upload_chunk", id, []byte("-after"))
	pending := leafHttpTestCall(t, "http:upload_finish", id).(int64)
	leafHttpTestCall(t, "http:stop", pending)
	got := <-result
	if got.body != "before-after" || !got.complete {
		t.Fatalf("oversized chunk broke upload: got %+v, want before-after complete", got)
	}
}
