package rt

import (
	"bytes"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"testing"
	"time"
)

// leafTcpCall runs one registered caelum route directly.
func leafTcpCall(t *testing.T, route string, args ...interface{}) (interface{}, *LeafError) {
	t.Helper()
	handler, ok := leafRoutes[route]
	if !ok {
		t.Fatalf("route %s not registered", route)
	}
	return handler(args)
}

// leafTcpRaw runs one route without a testing.T, for goroutines.
func leafTcpRaw(route string, args ...interface{}) (interface{}, *LeafError) {
	return leafRoutes[route](args)
}

// leafTcpMust runs a route that must succeed.
func leafTcpMust(t *testing.T, route string, args ...interface{}) interface{} {
	t.Helper()
	reply, fault := leafTcpCall(t, route, args...)
	if fault != nil {
		t.Fatalf("%s(%v) fault = %+v", route, args, *fault)
	}
	return reply
}

// leafTcpExpectKind runs a route that must fault with the given kind.
func leafTcpExpectKind(t *testing.T, kind, route string, args ...interface{}) *LeafError {
	t.Helper()
	reply, fault := leafTcpCall(t, route, args...)
	if fault == nil {
		t.Fatalf("%s(%v) = %#v, want fault %s", route, args, reply, kind)
	}
	if fault.Kind != kind {
		t.Fatalf("%s(%v) fault kind = %s, want %s", route, args, fault.Kind, kind)
	}
	return fault
}

func leafTcpInt(t *testing.T, v interface{}) int64 {
	t.Helper()
	n, ok := v.(int64)
	if !ok {
		t.Fatalf("reply %#v is not int64", v)
	}
	return n
}

func leafTcpBytes(t *testing.T, v interface{}) []byte {
	t.Helper()
	b, ok := v.([]byte)
	if !ok {
		t.Fatalf("reply %#v is not []byte", v)
	}
	return b
}

// leafTcpListener opens a plaintext listener on an ephemeral port.
func leafTcpListener(t *testing.T) (id, port int64) {
	t.Helper()
	t.Cleanup(leafTcpResetHandles)
	id = leafTcpInt(t, leafTcpMust(t, "caelum:ausculta", int64(0)))
	port = leafTcpInt(t, leafTcpMust(t, "caelum:portus", id))
	if id <= 0 || port <= 0 {
		t.Fatalf("listener id %d port %d", id, port)
	}
	return id, port
}

// leafTcpPair connects a client to a listener and accepts the peer; the
// kernel backlog completes the connect before accept, so one goroutine is
// enough.
func leafTcpPair(t *testing.T, listener, port int64, secure bool) (client, peer int64) {
	t.Helper()
	client = leafTcpInt(t, leafTcpMust(t, "caelum:necte", "127.0.0.1", port, secure))
	peer = leafTcpInt(t, leafTcpMust(t, "caelum:accipe", listener))
	return client, peer
}

func TestLeafTcpRoutesRegistered(t *testing.T) {
	want := []string{
		"caelum:ausculta", "caelum:auscultabit", "caelum:necte", "caelum:nectet",
		"caelum:accipe", "caelum:accipiet", "caelum:hauri", "caelum:hauriet",
		"caelum:funde", "caelum:fundet", "caelum:claude", "caelum:portus",
		"caelum:remotus", "caelum:locus",
	}
	var got []string
	for route := range leafRoutes {
		if strings.HasPrefix(route, "caelum:") {
			got = append(got, route)
		}
	}
	sort.Strings(got)
	sort.Strings(want)
	if strings.Join(got, ",") != strings.Join(want, ",") {
		t.Fatalf("caelum routes = %v, want %v", got, want)
	}
	if _, ok := leafRoutes["caelum:nope"]; ok {
		t.Fatal("unknown caelum route registered")
	}
}

func TestLeafTcpEmptyArgsAreInvalid(t *testing.T) {
	for route := range leafRoutes {
		if !strings.HasPrefix(route, "caelum:") {
			continue
		}
		leafTcpExpectKind(t, LeafKindInvalidArgument, route)
	}
}

func TestLeafTcpListenRejectsBadPort(t *testing.T) {
	t.Cleanup(leafTcpResetHandles)
	for _, port := range []int64{-1, 65_536} {
		leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", port)
	}
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", "80")
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", 3.5)
}

func TestLeafTcpConnectRejectsBadArguments(t *testing.T) {
	for _, port := range []int64{0, -1, 65_536} {
		leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:necte", "127.0.0.1", port, false)
	}
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:necte", int64(1), int64(80), false)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:necte", "127.0.0.1", "80", false)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:necte", "127.0.0.1")
}

func TestLeafTcpPlaintextEcho(t *testing.T) {
	listener, port := leafTcpListener(t)
	server := make(chan string, 1)
	go func() {
		peer, fault := leafTcpRaw("caelum:accipe", listener)
		if fault != nil {
			server <- "accept fault " + fault.Kind
			return
		}
		got, fault := leafTcpRaw("caelum:hauri", peer, int64(5))
		if fault != nil || string(got.([]byte)) != "hello" {
			server <- "read mismatch"
			return
		}
		if _, fault := leafTcpRaw("caelum:funde", peer, []byte("world")); fault != nil {
			server <- "write fault " + fault.Kind
			return
		}
		leafTcpRaw("caelum:claude", peer)
		server <- ""
	}()
	client := leafTcpInt(t, leafTcpMust(t, "caelum:necte", "127.0.0.1", port, false))

	remote := leafTcpMust(t, "caelum:remotus", client).(map[string]interface{})
	if remote["host"] != "127.0.0.1" || remote["port"] != port {
		t.Fatalf("remotus = %#v, want 127.0.0.1:%d", remote, port)
	}
	local := leafTcpMust(t, "caelum:locus", client).(map[string]interface{})
	if local["host"] != "127.0.0.1" || leafTcpInt(t, local["port"]) <= 0 {
		t.Fatalf("locus = %#v", local)
	}
	leafTcpMust(t, "caelum:funde", client, []byte("hello"))
	if got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", client, int64(5))); string(got) != "world" {
		t.Fatalf("client read %q, want world", got)
	}
	if msg := <-server; msg != "" {
		t.Fatalf("server: %s", msg)
	}
	// The peer closed: the next read is an empty reply, not a fault.
	if got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", client, int64(1))); len(got) != 0 {
		t.Fatalf("read after peer close = %q, want empty", got)
	}
	leafTcpMust(t, "caelum:claude", client)
	leafTcpExpectKind(t, LeafKindClosed, "caelum:hauri", client, int64(1))
}

func TestLeafTcpAsyncRoutesShareHandlers(t *testing.T) {
	t.Cleanup(leafTcpResetHandles)
	listener := leafTcpInt(t, leafTcpMust(t, "caelum:auscultabit", int64(0)))
	port := leafTcpInt(t, leafTcpMust(t, "caelum:portus", listener))
	client := leafTcpInt(t, leafTcpMust(t, "caelum:nectet", "127.0.0.1", port, false))
	peer := leafTcpInt(t, leafTcpMust(t, "caelum:accipiet", listener))
	leafTcpMust(t, "caelum:fundet", client, []byte("tcp-async"))
	got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauriet", peer, int64(9)))
	if string(got) != "tcp-async" {
		t.Fatalf("async read %q", got)
	}
}

func TestLeafTcpReadLimits(t *testing.T) {
	listener, port := leafTcpListener(t)
	client, peer := leafTcpPair(t, listener, port, false)
	leafTcpMust(t, "caelum:funde", client, []byte("0123456789"))
	if got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", peer, int64(4))); string(got) != "0123" {
		t.Fatalf("limited read %q, want 0123", got)
	}
	// No limit, a zero limit and a negative limit all read with the default size.
	if got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", peer)); string(got) != "456789" {
		t.Fatalf("unlimited read %q, want 456789", got)
	}
	for _, limit := range []int64{0, -5} {
		leafTcpMust(t, "caelum:funde", client, []byte("ab"))
		if got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", peer, limit)); string(got) != "ab" {
			t.Fatalf("read with limit %d = %q, want ab", limit, got)
		}
	}
}

func TestLeafTcpLargeTransfer(t *testing.T) {
	listener, port := leafTcpListener(t)
	client, peer := leafTcpPair(t, listener, port, false)
	payload := bytes.Repeat([]byte("faber"), 200_000)
	done := make(chan *LeafError, 1)
	go func() {
		_, fault := leafTcpRaw("caelum:funde", client, payload)
		done <- fault
	}()
	var got []byte
	for len(got) < len(payload) {
		got = append(got, leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", peer, int64(1<<20)))...)
	}
	if fault := <-done; fault != nil {
		t.Fatalf("write fault %+v", *fault)
	}
	if !bytes.Equal(got, payload) {
		t.Fatal("large transfer corrupted")
	}
}

func TestLeafTcpConnectionRefused(t *testing.T) {
	listener, port := leafTcpListener(t)
	leafTcpMust(t, "caelum:claude", listener)
	fault := leafTcpExpectKind(t, LeafKindConnectionRefused, "caelum:necte", "127.0.0.1", port, false)
	if fault.Path != "127.0.0.1:"+strconv.FormatInt(port, 10) {
		t.Fatalf("fault path %q", fault.Path)
	}
}

func TestLeafTcpAddressInUse(t *testing.T) {
	_, port := leafTcpListener(t)
	fault := leafTcpExpectKind(t, LeafKindAddrInUse, "caelum:ausculta", port)
	if fault.Path == "" {
		t.Fatal("AddrInUse fault carries no path")
	}
}

func TestLeafTcpHandleMisuse(t *testing.T) {
	listener, port := leafTcpListener(t)
	client, _ := leafTcpPair(t, listener, port, false)

	// A listener is not a stream; a stream is not a listener.
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:hauri", listener, int64(1))
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:funde", listener, []byte("x"))
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:remotus", listener)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:locus", listener)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:accipe", client)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:portus", client)

	// An unknown id is a closed handle.
	for _, route := range []string{"caelum:hauri", "caelum:accipe", "caelum:portus", "caelum:remotus", "caelum:locus"} {
		leafTcpExpectKind(t, LeafKindClosed, route, int64(987_654))
	}
	leafTcpExpectKind(t, LeafKindClosed, "caelum:funde", int64(987_654), []byte("x"))

	// Write data must be bytes.
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:funde", client, "text")
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:funde", client)

	// Closing is idempotent and an unknown id is not a fault.
	leafTcpMust(t, "caelum:claude", client)
	leafTcpMust(t, "caelum:claude", client)
	leafTcpMust(t, "caelum:claude", int64(987_654))
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:claude", "1")
}

func TestLeafTcpCloseListener(t *testing.T) {
	listener, port := leafTcpListener(t)
	leafTcpMust(t, "caelum:claude", listener)
	leafTcpExpectKind(t, LeafKindClosed, "caelum:accipe", listener)
	leafTcpExpectKind(t, LeafKindClosed, "caelum:portus", listener)
	leafTcpExpectKind(t, LeafKindConnectionRefused, "caelum:necte", "127.0.0.1", port, false)
}

func TestLeafTcpCloseUnblocksAccept(t *testing.T) {
	listener, _ := leafTcpListener(t)
	done := make(chan *LeafError, 1)
	go func() {
		_, fault := leafTcpRaw("caelum:accipe", listener)
		done <- fault
	}()
	time.Sleep(50 * time.Millisecond)
	leafTcpMust(t, "caelum:claude", listener)
	select {
	case fault := <-done:
		if fault == nil || fault.Kind != LeafKindClosed {
			t.Fatalf("blocked accept after close = %+v, want Closed", fault)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("close did not unblock accept")
	}
}

func TestLeafTcpReadTimesOut(t *testing.T) {
	old := leafTcpTimeout
	leafTcpTimeout = 100 * time.Millisecond
	t.Cleanup(func() { leafTcpTimeout = old })
	listener, port := leafTcpListener(t)
	client, _ := leafTcpPair(t, listener, port, false)
	leafTcpExpectKind(t, LeafKindTimedOut, "caelum:hauri", client, int64(1))
	// The stream survives a timeout.
	leafTcpMust(t, "caelum:funde", client, []byte("x"))
}

func TestLeafTcpResetIsConnectionReset(t *testing.T) {
	listener, port := leafTcpListener(t)
	client, peer := leafTcpPair(t, listener, port, false)
	// Unread data plus an abortive close makes the kernel send RST.
	leafTcpMust(t, "caelum:funde", client, []byte("unread"))
	time.Sleep(50 * time.Millisecond)
	h := leafTcpLookup(peer)
	if tcp, ok := h.conn.(*net.TCPConn); ok {
		_ = tcp.SetLinger(0)
	}
	leafTcpMust(t, "caelum:claude", peer)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		_, fault := leafTcpCall(t, "caelum:hauri", client, int64(16))
		if fault != nil {
			if fault.Kind != LeafKindConnectionReset {
				t.Fatalf("read after reset kind = %s, want ConnectionReset", fault.Kind)
			}
			return
		}
	}
	t.Fatal("no reset observed")
}

func TestLeafTcpBridgeReply(t *testing.T) {
	t.Cleanup(leafTcpResetHandles)
	s := openWith("caelum:ausculta", int64(0))
	id, err := SermoReadNumerus(&s)
	if err != nil || id <= 0 {
		t.Fatalf("caelum:ausculta over the bridge = %d, %v", id, err)
	}
	port := leafTcpInt(t, leafTcpMust(t, "caelum:portus", int64(id)))
	if port <= 0 {
		t.Fatalf("bridge listener port %d", port)
	}
}

func TestLeafTcpServerNameValidation(t *testing.T) {
	good := []string{"127.0.0.1", "::1", "localhost", "example.com", "a-b.c_d.example", "a1"}
	bad := []string{"", "-a.com", "a-.com", "a..com", "a.com.", "a b.com", "a!.com", strings.Repeat("a", 64) + ".com", "[::1]"}
	for _, host := range good {
		if !leafTcpValidServerName(host) {
			t.Errorf("%q rejected, want valid", host)
		}
	}
	for _, host := range bad {
		if leafTcpValidServerName(host) {
			t.Errorf("%q accepted, want invalid", host)
		}
	}
}

// leafTcpWriteCerts writes a throwaway self-signed server certificate for
// 127.0.0.1 and the PEM key block of the given type, and returns the paths and
// the certificate for trust.
func leafTcpWriteCerts(t *testing.T, ecKey bool) (certPath, keyPath string, cert *x509.Certificate) {
	t.Helper()
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	template := &x509.Certificate{
		SerialNumber: big.NewInt(1),
		Subject:      pkix.Name{CommonName: "localhost"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames:     []string{"localhost"},
		IPAddresses:  []net.IP{net.ParseIP("127.0.0.1")},
	}
	der, err := x509.CreateCertificate(rand.Reader, template, template, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	cert, err = x509.ParseCertificate(der)
	if err != nil {
		t.Fatal(err)
	}
	var keyBlock *pem.Block
	if ecKey {
		raw, err := x509.MarshalECPrivateKey(key)
		if err != nil {
			t.Fatal(err)
		}
		keyBlock = &pem.Block{Type: "EC PRIVATE KEY", Bytes: raw}
	} else {
		raw, err := x509.MarshalPKCS8PrivateKey(key)
		if err != nil {
			t.Fatal(err)
		}
		keyBlock = &pem.Block{Type: "PRIVATE KEY", Bytes: raw}
	}
	dir := t.TempDir()
	certPath = filepath.Join(dir, "cert.pem")
	keyPath = filepath.Join(dir, "key.pem")
	if err := os.WriteFile(certPath, pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der}), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyPath, pem.EncodeToMemory(keyBlock), 0o600); err != nil {
		t.Fatal(err)
	}
	return certPath, keyPath, cert
}

func TestLeafTcpTLSRoundTrip(t *testing.T) {
	for _, ecKey := range []bool{false, true} {
		certPath, keyPath, cert := leafTcpWriteCerts(t, ecKey)
		pool := x509.NewCertPool()
		pool.AddCert(cert)
		leafTcpClientRoots = pool
		t.Cleanup(func() { leafTcpClientRoots = nil })
		t.Cleanup(leafTcpResetHandles)

		listener := leafTcpInt(t, leafTcpMust(t, "caelum:ausculta", int64(0), certPath, keyPath, "127.0.0.1"))
		if got := leafTcpLookup(listener).listener.Addr().(*net.TCPAddr).IP.String(); got != "127.0.0.1" {
			t.Fatalf("bind host = %s", got)
		}
		port := leafTcpInt(t, leafTcpMust(t, "caelum:portus", listener))
		server := make(chan string, 1)
		go func() {
			peer, fault := leafTcpRaw("caelum:accipe", listener)
			if fault != nil {
				server <- "accept fault " + fault.Kind
				return
			}
			got, fault := leafTcpRaw("caelum:hauri", peer, int64(64))
			if fault != nil || string(got.([]byte)) != "ping" {
				server <- "server read mismatch"
				return
			}
			if name := leafTcpLookup(peer.(int64)).conn.(*tls.Conn).ConnectionState().ServerName; name != "localhost" {
				server <- "unexpected TLS server name: " + name
				return
			}
			if _, fault := leafTcpRaw("caelum:funde", peer, []byte("pong")); fault != nil {
				server <- "server write fault " + fault.Kind
				return
			}
			leafTcpRaw("caelum:claude", peer)
			server <- ""
		}()
		client := leafTcpInt(t, leafTcpMust(t, "caelum:necte", "127.0.0.1", port, true, "localhost"))
		leafTcpMust(t, "caelum:funde", client, []byte("ping"))
		got := leafTcpBytes(t, leafTcpMust(t, "caelum:hauri", client, int64(64)))
		if string(got) != "pong" {
			t.Fatalf("ecKey=%v tls client read %q, want pong", ecKey, got)
		}
		if msg := <-server; msg != "" {
			t.Fatalf("ecKey=%v tls server: %s", ecKey, msg)
		}
		remote := leafTcpMust(t, "caelum:remotus", client).(map[string]interface{})
		if remote["host"] != "127.0.0.1" || remote["port"] != port {
			t.Fatalf("tls remotus = %#v", remote)
		}
		leafTcpMust(t, "caelum:claude", client)
		leafTcpMust(t, "caelum:claude", listener)
	}
}

func TestLeafTcpTLSRejectsUntrustedServer(t *testing.T) {
	certPath, keyPath, _ := leafTcpWriteCerts(t, false)
	leafTcpClientRoots = x509.NewCertPool() // trusts nothing
	t.Cleanup(func() { leafTcpClientRoots = nil })
	t.Cleanup(leafTcpResetHandles)

	listener := leafTcpInt(t, leafTcpMust(t, "caelum:ausculta", int64(0), certPath, keyPath))
	port := leafTcpInt(t, leafTcpMust(t, "caelum:portus", listener))
	// The server side handshakes lazily too: it must read for the handshake to run.
	go func() {
		if peer, fault := leafTcpRaw("caelum:accipe", listener); fault == nil {
			leafTcpRaw("caelum:hauri", peer, int64(1))
		}
	}()
	// The handshake is lazy: connect succeeds and the first write fails it.
	client := leafTcpInt(t, leafTcpMust(t, "caelum:necte", "127.0.0.1", port, true))
	_, fault := leafTcpCall(t, "caelum:funde", client, []byte("x"))
	if fault == nil {
		t.Fatal("write over an untrusted TLS server succeeded")
	}
	if fault.Kind != LeafKindIo {
		t.Fatalf("untrusted server fault = %s, want Io", fault.Kind)
	}
}

func TestLeafTcpListenTLSFaults(t *testing.T) {
	t.Cleanup(leafTcpResetHandles)
	certPath, keyPath, _ := leafTcpWriteCerts(t, false)

	// Absent PEM files fault NotFound with the missing path.
	fault := leafTcpExpectKind(t, LeafKindNotFound, "caelum:ausculta", int64(0), "/nonexistent/cert.pem", keyPath)
	if fault.Path != "/nonexistent/cert.pem" {
		t.Fatalf("cert fault path %q", fault.Path)
	}
	fault = leafTcpExpectKind(t, LeafKindNotFound, "caelum:ausculta", int64(0), certPath, "/nonexistent/key.pem")
	if fault.Path != "/nonexistent/key.pem" {
		t.Fatalf("key fault path %q", fault.Path)
	}

	// A certificate without a key, or the reverse, is an invalid argument.
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", int64(0), certPath)
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", int64(0), nil, keyPath)

	// A key file with no private key is an invalid argument.
	empty := filepath.Join(t.TempDir(), "empty.pem")
	if err := os.WriteFile(empty, []byte("not pem\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:ausculta", int64(0), certPath, empty)

	// A certificate file with no certificate cannot configure TLS.
	leafTcpExpectKind(t, LeafKindUnavailable, "caelum:ausculta", int64(0), empty, keyPath)

	// Binding comes first: a busy port faults AddrInUse before the PEM paths are read.
	_, port := leafTcpListener(t)
	leafTcpExpectKind(t, LeafKindAddrInUse, "caelum:ausculta", port, "/nonexistent/cert.pem", "/nonexistent/key.pem")
}

func TestLeafTcpFailedTLSListenReleasesPort(t *testing.T) {
	t.Cleanup(leafTcpResetHandles)
	probe, err := net.Listen("tcp4", "0.0.0.0:0")
	if err != nil {
		t.Fatal(err)
	}
	port := int64(probe.Addr().(*net.TCPAddr).Port)
	_ = probe.Close()
	leafTcpExpectKind(t, LeafKindNotFound, "caelum:ausculta", port, "/nonexistent/cert.pem", "/nonexistent/key.pem")
	leafTcpMust(t, "caelum:ausculta", port)
}

func TestLeafTcpOptionalAddresses(t *testing.T) {
	defer leafTcpResetHandles()
	for _, host := range []string{"", "localhost", "::1", "::ffff:127.0.0.1", "::FFFF:127.0.0.1", "127.0.0.999"} {
		fault := leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:auscultabit", 0, nil, nil, host)
		if fault.Path != "" {
			t.Fatalf("bind path = %q", fault.Path)
		}
	}
	for _, name := range []string{"", "bad name", "-bad", "a..b"} {
		fault := leafTcpExpectKind(t, LeafKindInvalidArgument, "caelum:nectet", "127.0.0.1", 1, true, name)
		if fault.Path != "" {
			t.Fatalf("server name path = %q", fault.Path)
		}
	}
	id := leafTcpInt(t, leafTcpMust(t, "caelum:ausculta", 0, nil, nil, 42))
	if got := leafTcpLookup(id).listener.Addr().(*net.TCPAddr).IP.String(); got != "0.0.0.0" {
		t.Fatalf("default host = %s", got)
	}
}
