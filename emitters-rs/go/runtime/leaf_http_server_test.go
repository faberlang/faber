package rt

import (
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"fmt"
	"io"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"
)

type leafHttpTestAccepted struct {
	reply interface{}
	fault *LeafError
}

// leafHttpTestAcceptAsync runs one `http:accept` on a goroutine.
func leafHttpTestAcceptAsync(handle int64) <-chan leafHttpTestAccepted {
	out := make(chan leafHttpTestAccepted, 1)
	go func() {
		reply, fault := leafRoutes["http:accept"]([]interface{}{handle})
		out <- leafHttpTestAccepted{reply, fault}
	}()
	return out
}

func leafHttpTestAwait(t *testing.T, ch <-chan leafHttpTestAccepted) leafHttpTestAccepted {
	t.Helper()
	select {
	case got := <-ch:
		return got
	case <-time.After(10 * time.Second):
		t.Fatal("accept did not return")
	}
	return leafHttpTestAccepted{}
}

// leafHttpTestListen binds a loopback listener through the routes.
func leafHttpTestListen(t *testing.T, extra ...interface{}) (handle int64, addr string) {
	t.Helper()
	args := append([]interface{}{int64(0), "127.0.0.1"}, extra...)
	handle = leafHttpTestCall(t, "http:listen", args...).(int64)
	port := leafHttpTestCall(t, "http:port", handle).(int64)
	return handle, fmt.Sprintf("127.0.0.1:%d", port)
}

// leafHttpTestRawExchange writes raw bytes to addr and reads the reply to EOF.
func leafHttpTestRawExchange(t *testing.T, addr string, request string) string {
	t.Helper()
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	_ = conn.SetDeadline(time.Now().Add(5 * time.Second))
	if _, err := conn.Write([]byte(request)); err != nil {
		t.Fatal(err)
	}
	reply, err := io.ReadAll(conn)
	if err != nil {
		t.Fatalf("read reply: %v (have %q)", err, reply)
	}
	return string(reply)
}

func TestLeafHttpRoutesRegistered(t *testing.T) {
	for _, route := range []string{
		"http:agent", "http:get", "http:delete", "http:post", "http:put", "http:patch",
		"http:request", "http:request_open", "http:read", "http:request_send", "http:request_head",
		"http:listen", "http:listen_tls", "http:accept", "http:respond", "http:respond_open",
		"http:respond_chunk", "http:respond_finish", "http:stop", "http:port",
	} {
		if leafRoutes[route] == nil {
			t.Errorf("leaf route %q is not registered", route)
		}
	}
}

func TestLeafHttpPlaintextGetRoundTrips(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	accepted := leafHttpTestAcceptAsync(listener)
	replyCh := make(chan string, 1)
	go func() {
		replyCh <- leafHttpTestRawExchange(t, addr, "GET /health?x=1 HTTP/1.1\r\nHost: localhost\r\nX-Probe: seen\r\n\r\n")
	}()
	got := leafHttpTestAwait(t, accepted)
	if got.fault != nil {
		t.Fatalf("accept fault = %+v", got.fault)
	}
	req := leafHttpTestMap(t, got.reply)
	if req["method"] != "GET" || req["path"] != "/health?x=1" || req["body"] != "" {
		t.Errorf("accept = %#v", req)
	}
	if _, ok := req["id"].(string); !ok {
		t.Errorf("id = %#v, want text", req["id"])
	}
	if connection, ok := req["connection"].(int64); !ok || connection <= 0 {
		t.Errorf("connection = %#v, want a positive integer", req["connection"])
	}
	if v, _ := leafHttpTestHeader(req["headers"], "x-probe"); v != "seen" {
		t.Errorf("x-probe = %q", v)
	}
	leafHttpTestCall(t, "http:respond", req["id"], int64(200), []interface{}{}, "ok GET /health")
	reply := <-replyCh
	if !strings.HasPrefix(reply, "HTTP/1.1 200 OK\r\n") || !strings.HasSuffix(reply, "\r\n\r\nok GET /health") ||
		!strings.Contains(reply, "Content-Length: 14\r\n") {
		t.Errorf("reply = %q", reply)
	}
	// Answering twice finds the request gone.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond", req["id"], int64(200)), LeafKindClosed, "")
}

func TestLeafHttpRespondStatusHeadersAndBody(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	cases := []struct {
		status   int64
		headers  interface{}
		body     interface{}
		wantHead string
		wantBody string
	}{
		{201, leafHttpTestHeaders("X-A", "1", "X-B", "2"), "made", "HTTP/1.1 201 Created\r\nContent-Length: 4\r\nX-A: 1\r\nX-B: 2\r\n\r\n", "made"},
		{418, nil, []byte{1, 2, 3}, "HTTP/1.1 418 \r\nContent-Length: 3\r\n\r\n", "\x01\x02\x03"},
		{99999, []interface{}{}, nil, "HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n", ""},
		{-5, map[string]interface{}{"x-m": "v"}, "", "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nx-m: v\r\n\r\n", ""},
		{404, []interface{}{}, "nope", "HTTP/1.1 404 Not Found\r\nContent-Length: 4\r\n\r\n", "nope"},
	}
	for _, test := range cases {
		accepted := leafHttpTestAcceptAsync(listener)
		replyCh := make(chan string, 1)
		go func() { replyCh <- leafHttpTestRawExchange(t, addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n") }()
		req := leafHttpTestMap(t, leafHttpTestAwait(t, accepted).reply)
		leafHttpTestCall(t, "http:respond", req["id"], test.status, test.headers, test.body)
		if reply := <-replyCh; reply != test.wantHead+test.wantBody {
			t.Errorf("status %d: reply = %q, want %q", test.status, reply, test.wantHead+test.wantBody)
		}
	}
}

func TestLeafHttpAcceptReadsRequestBodies(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	requests := []struct{ raw, body string }{
		{"POST /a HTTP/1.1\r\nHost: x\r\nContent-Length: 5\r\n\r\nhello", "hello"},
		{"POST /b HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n3;ext=1\r\nabc\r\n2\r\nde\r\n0\r\n\r\n", "abcde"},
		{"POST /c HTTP/1.1\r\nHost: x\r\n\r\nignored", "ignored"},
	}
	for _, test := range requests {
		accepted := leafHttpTestAcceptAsync(listener)
		conn, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = conn.Write([]byte(test.raw))
		got := leafHttpTestAwait(t, accepted)
		if got.fault != nil {
			t.Fatalf("accept fault = %+v", got.fault)
		}
		req := leafHttpTestMap(t, got.reply)
		if req["body"] != test.body {
			t.Errorf("%s body = %q, want %q", req["path"], req["body"], test.body)
		}
		leafHttpTestCall(t, "http:respond", req["id"], int64(204))
		_ = conn.Close()
	}
}

func TestLeafHttpAcceptRefusesOversizeAndHostileRequests(t *testing.T) {
	cases := []struct {
		name string
		args []interface{}
		raw  string
		kind string
	}{
		{"oversize length", []interface{}{int64(4)}, "POST /big HTTP/1.1\r\nHost: x\r\nContent-Length: 9\r\n\r\n123456789", LeafKindInvalidArgument},
		{"oversize length, host first", []interface{}{"127.0.0.1", int64(4)}, "POST /big HTTP/1.1\r\nHost: x\r\nContent-Length: 9\r\n\r\n123456789", LeafKindInvalidArgument},
		{"oversize chunked", []interface{}{int64(4)}, "POST /big HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n3\r\nabc\r\n0\r\n\r\n", LeafKindInvalidArgument},
		{"overflowing chunk size", nil, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nffffffffffffffff\r\n", LeafKindInvalidArgument},
		{"huge chunk size", nil, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n7fffffffffffffff\r\n", LeafKindInvalidArgument},
		{"non-hex chunk size", nil, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\nzzzz\r\n", LeafKindInvalidArgument},
		{"endless chunk size line", nil, "POST /c HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n" + strings.Repeat("a", 4096), LeafKindInvalidArgument},
		{"malformed request line", nil, "GARBAGE\r\n\r\n", LeafKindInvalidArgument},
		{"http 3 request", nil, "GET / HTTP/3.0\r\nHost: x\r\n\r\n", LeafKindInvalidArgument},
		{"head too large", nil, "GET / HTTP/1.1\r\nX: " + strings.Repeat("a", 70000), LeafKindInvalidArgument},
		{"truncated body", nil, "POST / HTTP/1.1\r\nHost: x\r\nContent-Length: 20\r\n\r\nshort", LeafKindIo},
		{"truncated chunked body", nil, "POST / HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked\r\n\r\n8\r\nabc", LeafKindClosed},
		{"closed before a request", nil, "", LeafKindClosed},
	}
	for _, test := range cases {
		leafHttpTestReset()
		args := append([]interface{}{int64(0)}, test.args...)
		listener := leafHttpTestCall(t, "http:listen", args...).(int64)
		addr := fmt.Sprintf("127.0.0.1:%d", leafHttpTestCall(t, "http:port", listener).(int64))
		accepted := leafHttpTestAcceptAsync(listener)
		conn, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = conn.Write([]byte(test.raw))
		if test.name == "truncated body" || test.name == "truncated chunked body" || test.name == "closed before a request" {
			_ = conn.Close()
		}
		got := leafHttpTestAwait(t, accepted)
		if got.fault == nil || got.fault.Kind != test.kind || got.fault.Path != "" {
			t.Errorf("%s: accept = %#v fault %+v, want {%s, \"\"}", test.name, got.reply, got.fault, test.kind)
		}
		_ = conn.Close()
		// The listener survives a refused request.
		again := leafHttpTestAcceptAsync(listener)
		good, err := net.Dial("tcp", addr)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = good.Write([]byte("GET /after HTTP/1.1\r\nHost: x\r\n\r\n"))
		next := leafHttpTestAwait(t, again)
		if next.fault != nil || leafHttpTestMap(t, next.reply)["path"] != "/after" {
			t.Errorf("%s: accept after a refusal = %#v fault %+v", test.name, next.reply, next.fault)
		}
		_ = good.Close()
	}
	leafHttpTestReset()
}

func TestLeafHttpChunkedResponseFraming(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	accepted := leafHttpTestAcceptAsync(listener)
	replyCh := make(chan string, 1)
	go func() { replyCh <- leafHttpTestRawExchange(t, addr, "GET /sse HTTP/1.1\r\nHost: x\r\n\r\n") }()
	req := leafHttpTestMap(t, leafHttpTestAwait(t, accepted).reply)
	writer := leafHttpTestCall(t, "http:respond_open", req["id"], int64(200), leafHttpTestHeaders("Content-Type", "text/event-stream")).(int64)
	leafHttpTestCall(t, "http:respond_chunk", writer, "one")
	leafHttpTestCall(t, "http:respond_chunk", writer, []byte("two!"))
	// The finish flag is accepted and ignored: the connection always closes.
	leafHttpTestCall(t, "http:respond_finish", writer, false)
	want := "HTTP/1.1 200 OK\r\ntransfer-encoding: chunked\r\nContent-Type: text/event-stream\r\n\r\n" +
		"3\r\none\r\n4\r\ntwo!\r\n0\r\n\r\n"
	if reply := <-replyCh; reply != want {
		t.Errorf("reply = %q, want %q", reply, want)
	}
	// The finished writer is gone.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_chunk", writer, "late"), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_finish", writer), LeafKindClosed, "")
}

func TestLeafHttpRespondFaults(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond", "nope", int64(200)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_open", "nope", int64(200)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond", int64(1), int64(200)), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond", "1", "200"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_chunk"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_chunk", int64(31337), "x"), LeafKindClosed, "")
	// A listener id is not a writer, and the refusal leaves it in place.
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_chunk", listener, "x"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond_finish", listener), LeafKindInvalidArgument, "")
	if _, ok := leafHttpPeek(listener); !ok {
		t.Fatal("a refused call removed the listener")
	}
	// A refused argument leaves the pending request answerable.
	accepted := leafHttpTestAcceptAsync(listener)
	replyCh := make(chan string, 1)
	go func() { replyCh <- leafHttpTestRawExchange(t, addr, "GET / HTTP/1.1\r\nHost: x\r\n\r\n") }()
	req := leafHttpTestMap(t, leafHttpTestAwait(t, accepted).reply)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:respond", req["id"], int64(200), int64(7)), LeafKindInvalidArgument, "")
	leafHttpTestCall(t, "http:respond", req["id"], int64(200), nil, "still here")
	if reply := <-replyCh; !strings.HasSuffix(reply, "still here") {
		t.Errorf("reply = %q", reply)
	}
}

func TestLeafHttpListenAndPortFaults(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen", "80"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen", int64(-1)), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen", int64(65536)), LeafKindInvalidArgument, "")
	// A port already bound.
	listener, addr := leafHttpTestListen(t)
	port := leafHttpTestCall(t, "http:port", listener).(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen", port, "127.0.0.1"), LeafKindAddrInUse, "127.0.0.1")
	_ = addr
	// Port and accept refuse what is not a listener or no longer exists.
	agent := leafHttpTestCall(t, "http:agent").(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:port", agent), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:accept", agent), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:port", int64(31337)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:accept", int64(31337)), LeafKindClosed, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:accept"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:stop"), LeafKindInvalidArgument, "")
	// Stop is not a fault for an id that is already gone.
	leafHttpTestCall(t, "http:stop", int64(31337))
	leafHttpTestCall(t, "http:stop", listener)
	leafHttpTestCall(t, "http:stop", listener)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:port", listener), LeafKindClosed, "")
	// The port is free again once the listener is stopped.
	again := leafHttpTestCall(t, "http:listen", port, "127.0.0.1").(int64)
	leafHttpTestCall(t, "http:stop", again)
}

func TestLeafHttpStopWakesABlockedAccept(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, _ := leafHttpTestListen(t)
	accepted := leafHttpTestAcceptAsync(listener)
	time.Sleep(50 * time.Millisecond)
	leafHttpTestCall(t, "http:stop", listener)
	got := leafHttpTestAwait(t, accepted)
	if got.fault == nil || got.fault.Kind != LeafKindClosed {
		t.Fatalf("accept after stop = %#v fault %+v, want Closed", got.reply, got.fault)
	}
}

func TestLeafHttpServerSpeaksToNetHTTPClients(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	const clients = 4
	var served sync.WaitGroup
	served.Add(1)
	go func() {
		defer served.Done()
		for i := 0; i < clients; i++ {
			reply, fault := leafRoutes["http:accept"]([]interface{}{listener})
			if fault != nil {
				t.Errorf("accept fault = %+v", fault)
				return
			}
			req := reply.(map[string]interface{})
			switch req["path"] {
			case "/stream":
				writer, fault := leafRoutes["http:respond_open"]([]interface{}{req["id"], int64(200), leafHttpTestHeaders("X-Mode", "stream")})
				if fault != nil {
					t.Errorf("respond_open fault = %+v", fault)
					return
				}
				for _, part := range []string{"alpha-", "beta-", "gamma"} {
					if _, fault := leafRoutes["http:respond_chunk"]([]interface{}{writer, part}); fault != nil {
						t.Errorf("respond_chunk fault = %+v", fault)
					}
				}
				_, _ = leafRoutes["http:respond_finish"]([]interface{}{writer, false})
			default:
				_, _ = leafRoutes["http:respond"]([]interface{}{req["id"], int64(200), leafHttpTestHeaders("X-Path", req["path"].(string)),
					req["method"].(string) + ":" + req["body"].(string)})
			}
		}
	}()
	client := &http.Client{Transport: &http.Transport{DisableKeepAlives: true}, Timeout: 10 * time.Second}
	read := func(resp *http.Response, err error) (string, http.Header) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		defer resp.Body.Close()
		body, err := io.ReadAll(resp.Body)
		if err != nil {
			t.Fatal(err)
		}
		return string(body), resp.Header
	}
	body, header := read(client.Get("http://" + addr + "/plain?q=1"))
	if body != "GET:" || header.Get("X-Path") != "/plain?q=1" {
		t.Errorf("get = %q %v", body, header)
	}
	body, _ = read(client.Post("http://"+addr+"/post", "text/plain", strings.NewReader("sized body")))
	if body != "POST:sized body" {
		t.Errorf("post = %q", body)
	}
	// An unknown-length body goes out chunked; the server reads it whole.
	body, _ = read(client.Post("http://"+addr+"/chunked", "text/plain", io.NopCloser(strings.NewReader("streamed body"))))
	if body != "POST:streamed body" {
		t.Errorf("chunked post = %q", body)
	}
	body, header = read(client.Get("http://" + addr + "/stream"))
	if body != "alpha-beta-gamma" || header.Get("X-Mode") != "stream" {
		t.Errorf("stream = %q %v", body, header)
	}
	served.Wait()
}

func TestLeafHttpClientAndServerRoutesTalkToEachOtherConcurrently(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	listener, addr := leafHttpTestListen(t)
	const calls = 6
	go func() {
		for i := 0; i < calls; i++ {
			reply, fault := leafRoutes["http:accept"]([]interface{}{listener})
			if fault != nil {
				t.Errorf("accept fault = %+v", fault)
				return
			}
			req := reply.(map[string]interface{})
			go func() {
				_, _ = leafRoutes["http:respond"]([]interface{}{req["id"], int64(200), []interface{}{}, "echo:" + req["body"].(string)})
			}()
		}
	}()
	var group sync.WaitGroup
	for i := 0; i < calls; i++ {
		group.Add(1)
		go func(i int) {
			defer group.Done()
			want := fmt.Sprintf("payload-%d", i)
			reply, fault := leafRoutes["http:post"]([]interface{}{"http://" + addr + "/", want})
			if fault != nil {
				t.Errorf("post %d fault = %+v", i, fault)
				return
			}
			if body := reply.(map[string]interface{})["body"]; body != "echo:"+want {
				t.Errorf("post %d body = %q", i, body)
			}
		}(i)
	}
	group.Wait()
}

// leafHttpTestCert writes a self-signed certificate for 127.0.0.1 and its key.
func leafHttpTestCert(t *testing.T) (certPath, keyPath string) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "127.0.0.1"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		BasicConstraintsValid: true,
		IsCA:                  true,
		IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	keyDER, err := x509.MarshalPKCS8PrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	certPath, keyPath = filepath.Join(dir, "cert.pem"), filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyPath, pem.EncodeToMemory(&pem.Block{Type: "PRIVATE KEY", Bytes: keyDER}), 0o600); err != nil {
		t.Fatal(err)
	}
	return certPath, keyPath
}

func TestLeafHttpListenTLSFaults(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	certPath, keyPath := leafHttpTestCert(t)
	missing := filepath.Join(t.TempDir(), "absent.pem")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), missing, keyPath, "127.0.0.1"), LeafKindNotFound, missing)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), certPath, missing, "127.0.0.1"), LeafKindNotFound, missing)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0)), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), certPath), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(70000), certPath, keyPath), LeafKindInvalidArgument, "")
	// A file that holds no PEM is a bad argument; a key that does not belong to
	// the certificate is unavailable.
	junk := filepath.Join(t.TempDir(), "junk.pem")
	if err := os.WriteFile(junk, []byte("not pem"), 0o600); err != nil {
		t.Fatal(err)
	}
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), junk, keyPath, "127.0.0.1"), LeafKindInvalidArgument, "")
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), certPath, junk, "127.0.0.1"), LeafKindInvalidArgument, "")
	_, otherKey := leafHttpTestCert(t)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:listen_tls", int64(0), certPath, otherKey, "127.0.0.1"), LeafKindUnavailable, "")
	// A refused configuration leaves no listener bound: the handle table holds
	// nothing.
	leafHttpMu.Lock()
	defer leafHttpMu.Unlock()
	if len(leafHttpHandles) != 0 {
		t.Errorf("handles after refused listen_tls = %d, want 0", len(leafHttpHandles))
	}
}

func TestLeafHttpTLSRoundTripWithAgentCA(t *testing.T) {
	leafHttpTestReset()
	defer leafHttpTestReset()
	certPath, keyPath := leafHttpTestCert(t)
	listener := leafHttpTestCall(t, "http:listen_tls", int64(0), certPath, keyPath, "127.0.0.1", int64(4096)).(int64)
	port := leafHttpTestCall(t, "http:port", listener).(int64)
	url := fmt.Sprintf("https://127.0.0.1:%d/secure", port)

	// An agent trusting the certificate gets through, over both halves.
	accepted := leafHttpTestAcceptAsync(listener)
	agent := leafHttpTestCall(t, "http:agent", int64(5000), certPath).(int64)
	replyCh := make(chan interface{}, 1)
	go func() {
		reply, fault := leafRoutes["http:post"]([]interface{}{agent, url, leafHttpTestHeaders("X-Tls", "1"), "sealed"})
		if fault != nil {
			t.Errorf("https post fault = %+v", fault)
		}
		replyCh <- reply
	}()
	got := leafHttpTestAwait(t, accepted)
	if got.fault != nil {
		t.Fatalf("tls accept fault = %+v", got.fault)
	}
	req := leafHttpTestMap(t, got.reply)
	if req["method"] != "POST" || req["path"] != "/secure" || req["body"] != "sealed" {
		t.Errorf("tls request = %#v", req)
	}
	leafHttpTestCall(t, "http:respond", req["id"], int64(200), []interface{}{}, "over tls")
	reply := leafHttpTestMap(t, <-replyCh)
	if reply["status"] != int64(200) || reply["body"] != "over tls" {
		t.Errorf("tls reply = %#v", reply)
	}

	// A chunked reply over TLS, read through the streaming route.
	accepted = leafHttpTestAcceptAsync(listener)
	streamCh := make(chan []byte, 1)
	go func() {
		opened, fault := leafRoutes["http:request_open"]([]interface{}{agent, "GET", url, []interface{}{}, ""})
		if fault != nil {
			t.Errorf("https open fault = %+v", fault)
			streamCh <- nil
			return
		}
		streamCh <- leafHttpTestDrain(t, opened.(map[string]interface{})["reader"].(int64))
	}()
	req = leafHttpTestMap(t, leafHttpTestAwait(t, accepted).reply)
	writer := leafHttpTestCall(t, "http:respond_open", req["id"], int64(200)).(int64)
	leafHttpTestCall(t, "http:respond_chunk", writer, "sealed-")
	leafHttpTestCall(t, "http:respond_chunk", writer, "stream")
	leafHttpTestCall(t, "http:respond_finish", writer)
	if body := <-streamCh; string(body) != "sealed-stream" {
		t.Errorf("tls stream = %q", body)
	}

	// Without the certificate in its roots, the client refuses the peer; the
	// server hears the failed handshake.
	accepted = leafHttpTestAcceptAsync(listener)
	fault := leafHttpTestFault(t, "http:get", url)
	if fault.Kind != LeafKindIo || fault.Path != fmt.Sprintf("127.0.0.1:%d", port) {
		t.Errorf("untrusted fault = %+v, want Io at the address", fault)
	}
	if got := leafHttpTestAwait(t, accepted); got.fault == nil {
		t.Errorf("server accepted an untrusted client: %#v", got.reply)
	}

	// An agent naming a CA file that does not exist fails on that path.
	missing := filepath.Join(t.TempDir(), "ca.pem")
	bad := leafHttpTestCall(t, "http:agent", int64(5000), missing).(int64)
	leafHttpTestKind(t, leafHttpTestFault(t, "http:get", bad, url), LeafKindNotFound, missing)
}
