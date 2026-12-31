package main

import (
	"bufio"
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/pem"
	"math/big"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	return filepath.Clean(filepath.Join(wd, "..", "..", ".."))
}

func TestGoCheckerSingleAndMultiFile(t *testing.T) {
	rtDir := filepath.Join(repoRoot(t), "emitters-rs", "go", "runtime")
	if _, err := os.Stat(filepath.Join(rtDir, "go.mod")); err != nil {
		rtDir = ""
	}
	gc, err := newGoChecker(GoConfig{RuntimeDir: rtDir})
	if err != nil {
		t.Fatalf("newGoChecker: %v", err)
	}

	// Single-file valid.
	okSingle := gc.Check(context.Background(), TargetJobRequest{
		JobID: "go-1", CaseID: "single-ok", Target: "go", Tier: "check", Entry: "main.go",
		Files: []ArtifactFile{{Path: "main.go", Content: TextContent("package main\nimport \"fmt\"\nfunc main() { fmt.Println(42) }\n")}},
	})
	if !okSingle.Ok {
		t.Fatalf("expected single-file Go ok, got diag: %s", okSingle.Diagnostics)
	}

	// Single-file invalid.
	badSingle := gc.Check(context.Background(), TargetJobRequest{
		JobID: "go-2", CaseID: "single-bad", Target: "go", Tier: "check", Entry: "main.go",
		Files: []ArtifactFile{{Path: "main.go", Content: TextContent("package main\nfunc main() { var x int = \"oops\"; _ = x }\n")}},
	})
	if badSingle.Ok || badSingle.Diagnostics == "" {
		t.Fatalf("expected single-file Go error, got: %+v", badSingle)
	}

	// Multi-file valid (helper defined in helper.go, called from main.go).
	okMulti := gc.Check(context.Background(), TargetJobRequest{
		JobID: "go-3", CaseID: "multi-ok", Target: "go", Tier: "check", Entry: "main.go",
		Files: []ArtifactFile{
			{Path: "main.go", Content: TextContent("package main\nfunc main() { _ = add(1, 2) }\n")},
			{Path: "helper.go", Content: TextContent("package main\nfunc add(a, b int) int { return a + b }\n")},
		},
	})
	if !okMulti.Ok {
		t.Fatalf("expected multi-file Go ok, got diag: %s", okMulti.Diagnostics)
	}

	// Multi-file invalid (type mismatch across files).
	badMulti := gc.Check(context.Background(), TargetJobRequest{
		JobID: "go-4", CaseID: "multi-bad", Target: "go", Tier: "check", Entry: "main.go",
		Files: []ArtifactFile{
			{Path: "main.go", Content: TextContent("package main\nfunc main() { _ = add(\"x\", 2) }\n")},
			{Path: "helper.go", Content: TextContent("package main\nfunc add(a, b int) int { return a + b }\n")},
		},
	})
	if badMulti.Ok || badMulti.Diagnostics == "" {
		t.Fatalf("expected multi-file Go error, got: %+v", badMulti)
	}

	// faber/rt import check when repository runtime is present.
	if rtDir != "" {
		okRT := gc.Check(context.Background(), TargetJobRequest{
			JobID: "go-5", CaseID: "rt-ok", Target: "go", Tier: "check", Entry: "main.go",
			Files: []ArtifactFile{
				{Path: "main.go", Content: TextContent("package main\nimport _ \"faber/rt\"\nfunc main() {}\n")},
			},
		})
		if !okRT.Ok {
			t.Fatalf("expected faber/rt import ok, got diag: %s", okRT.Diagnostics)
		}
	}
}

func TestCCheckerSingleAndMultiTU(t *testing.T) {
	incDir := filepath.Join(repoRoot(t), "emitters-rs", "c", "runtime", "c")
	if _, err := os.Stat(filepath.Join(incDir, "faber.h")); err != nil {
		incDir = ""
	}
	cc, err := newCChecker(CConfig{IncludeDir: incDir, Slots: 2})
	if err != nil {
		t.Fatalf("newCChecker: %v", err)
	}
	defer cc.Close()

	// Single-file valid.
	okSingle := cc.Check(context.Background(), TargetJobRequest{
		JobID: "c-1", CaseID: "single-ok", Target: "c", Tier: "check", Entry: "main.c",
		Files: []ArtifactFile{{Path: "main.c", Content: TextContent("int main(void) { return 0; }\n")}},
	})
	if !okSingle.Ok {
		t.Fatalf("expected single-file C ok, got diag: %s", okSingle.Diagnostics)
	}

	// Single-file invalid.
	badSingle := cc.Check(context.Background(), TargetJobRequest{
		JobID: "c-2", CaseID: "single-bad", Target: "c", Tier: "check", Entry: "main.c",
		Files: []ArtifactFile{{Path: "main.c", Content: TextContent("int main(void) { return missing_sym; }\n")}},
	})
	if badSingle.Ok || badSingle.Diagnostics == "" {
		t.Fatalf("expected single-file C error, got: %+v", badSingle)
	}

	// Multi-TU valid (header + helper.c + main.c).
	okMulti := cc.Check(context.Background(), TargetJobRequest{
		JobID: "c-3", CaseID: "multi-ok", Target: "c", Tier: "check", Entry: "main.c",
		Files: []ArtifactFile{
			{Path: "helper.h", Content: TextContent("#ifndef HELPER_H\n#define HELPER_H\nint helper_add(int a, int b);\n#endif\n")},
			{Path: "helper.c", Content: TextContent("#include \"helper.h\"\nint helper_add(int a, int b) { return a + b; }\n")},
			{Path: "main.c", Content: TextContent("#include \"helper.h\"\nint main(void) { return helper_add(1, 2) - 3; }\n")},
		},
	})
	if !okMulti.Ok {
		t.Fatalf("expected multi-TU C ok, got diag: %s", okMulti.Diagnostics)
	}

	// Multi-TU invalid (error in second TU helper.c).
	badMulti := cc.Check(context.Background(), TargetJobRequest{
		JobID: "c-4", CaseID: "multi-bad", Target: "c", Tier: "check", Entry: "main.c",
		Files: []ArtifactFile{
			{Path: "helper.h", Content: TextContent("#ifndef HELPER_H\n#define HELPER_H\nint helper_add(int a, int b);\n#endif\n")},
			{Path: "helper.c", Content: TextContent("#include \"helper.h\"\nint helper_add(int a, int b) { return undefined_var; }\n")},
			{Path: "main.c", Content: TextContent("#include \"helper.h\"\nint main(void) { return helper_add(1, 2); }\n")},
		},
	})
	if badMulti.Ok || badMulti.Diagnostics == "" {
		t.Fatalf("expected multi-TU C error, got: %+v", badMulti)
	}

	// faber.h + PCH check when repository runtime is present.
	if incDir != "" {
		okFaber := cc.Check(context.Background(), TargetJobRequest{
			JobID: "c-5", CaseID: "faber-h-ok", Target: "c", Tier: "check", Entry: "main.c",
			Files: []ArtifactFile{
				{Path: "main.c", Content: TextContent("#include \"faber.h\"\nint main(void) { int64_t x = 7; return (int)(x - 7); }\n")},
			},
		})
		if !okFaber.Ok {
			t.Fatalf("expected faber.h C ok, got diag: %s", okFaber.Diagnostics)
		}
	}
}

func TestLoopbackMockCoordinatorUnixSocket(t *testing.T) {
	// Keep path short enough for macOS sockaddr_un (SUN_LEN <= 104 bytes).
	tmpDir, err := os.MkdirTemp("/tmp", "fch1-*")
	if err != nil {
		t.Fatalf("mkdtemp: %v", err)
	}
	defer os.RemoveAll(tmpDir)
	sockPath := filepath.Join(tmpDir, "m.sock")
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("listen unix: %v", err)
	}
	defer ln.Close()

	cc, err := newCChecker(CConfig{Slots: 2})
	if err != nil {
		t.Fatalf("newCChecker: %v", err)
	}
	defer cc.Close()
	gc, err := newGoChecker(GoConfig{})
	if err != nil {
		t.Fatalf("newGoChecker: %v", err)
	}

	coordErrCh := make(chan error, 1)
	var gotReg RegisterRequest
	var gotDrain DrainNotice
	var gotPong bool
	var mu sync.Mutex
	responses := make(map[string]TargetJobResponse)

	go func() {
		conn, err := ln.Accept()
		if err != nil {
			coordErrCh <- err
			return
		}
		defer conn.Close()
		var dec FrameDecoder
		send := func(f RawFrame) error {
			raw, err := EncodeFrame(f, nil)
			if err != nil {
				return err
			}
			_, err = conn.Write(raw)
			return err
		}

		// 1. Receive worker Hello, reply Hello + LSA advertising coord routes.
		hello, err := readOneFrame(conn, &dec, 5*time.Second)
		if err != nil {
			coordErrCh <- err
			return
		}
		if hello.Kind != FrameHello {
			coordErrCh <- errBadMagic
			return
		}
		if err := send(NewValueFrame(FrameHello, 0, 1, 0, 0, "", MapValue(
			MapEntry{Key: "kind", Val: StrValue("mesh")},
			MapEntry{Key: "lsa_endpoints", Val: IntValue(1)},
			MapEntry{Key: "node_id", Val: IntValue(65000)},
		))); err != nil {
			coordErrCh <- err
			return
		}
		if err := send(RawFrame{
			Kind:    FrameLsa,
			TTL:     1,
			Payload: EncodeLsa(65000, 1, 1, []uint16{1}, []string{CoordRegisterRoute, CoordDrainRoute}),
		}); err != nil {
			coordErrCh <- err
			return
		}

		// 2. Send Ping to verify Pong keepalive.
		if err := send(RawFrame{Kind: FramePing, TTL: 1, Seq: 77}); err != nil {
			coordErrCh <- err
			return
		}

		// 3. Process frames until RegisterRequest arrives.
		workerRoute := ""
		for {
			f, err := readOneFrame(conn, &dec, 5*time.Second)
			if err != nil {
				coordErrCh <- err
				return
			}
			switch f.Kind {
			case FramePong:
				if f.Seq == 77 {
					mu.Lock()
					gotPong = true
					mu.Unlock()
				}
			case FrameOpen:
				if f.Route == CoordRegisterRoute {
					v, err := f.DecodePayload()
					if err != nil {
						coordErrCh <- err
						return
					}
					req, err := DecodeRegisterRequest(v)
					if err != nil {
						coordErrCh <- err
						return
					}
					mu.Lock()
					gotReg = req
					workerRoute = req.Route
					mu.Unlock()
					ack := RegisterAck{Accepted: true}
					if err := send(NewValueFrame(FrameItem, FlagEndStream, DefaultTTL, f.ConvID, f.Seq+1, "", ack.Encode())); err != nil {
						coordErrCh <- err
						return
					}
				}
			}
			if workerRoute != "" {
				break
			}
		}

		// 4. Dispatch C + Go jobs (valid & invalid).
		jobs := []TargetJobRequest{
			{
				JobID: "j-c-ok", CaseID: "c-ok", Target: "c", Tier: "check", Entry: "main.c",
				Files: []ArtifactFile{{Path: "main.c", Content: TextContent("int main(void) { return 0; }\n")}},
			},
			{
				JobID: "j-c-bad", CaseID: "c-bad", Target: "c", Tier: "check", Entry: "main.c",
				Files: []ArtifactFile{{Path: "main.c", Content: TextContent("int main(void) { return nope; }\n")}},
			},
			{
				JobID: "j-go-ok", CaseID: "go-ok", Target: "go", Tier: "check", Entry: "main.go",
				Files: []ArtifactFile{
					{Path: "main.go", Content: TextContent("package main\nfunc main() { _ = f() }\n")},
					{Path: "f.go", Content: TextContent("package main\nfunc f() int { return 1 }\n")},
				},
			},
			{
				JobID: "j-go-bad", CaseID: "go-bad", Target: "go", Tier: "check", Entry: "main.go",
				Files: []ArtifactFile{{Path: "main.go", Content: TextContent("package main\nfunc main() { var x int = \"bad\"; _ = x }\n")}},
			},
		}
		for i, job := range jobs {
			v, err := job.Encode()
			if err != nil {
				coordErrCh <- err
				return
			}
			convID := uint32(2 + i*2)
			if err := send(NewValueFrame(FrameOpen, FlagEndStream, DefaultTTL, convID, 0, workerRoute, v)); err != nil {
				coordErrCh <- err
				return
			}
		}

		for len(responses) < len(jobs) {
			f, err := readOneFrame(conn, &dec, 10*time.Second)
			if err != nil {
				coordErrCh <- err
				return
			}
			if f.Kind == FramePong && f.Seq == 77 {
				mu.Lock()
				gotPong = true
				mu.Unlock()
				continue
			}
			if f.Kind == FrameItem {
				v, err := f.DecodePayload()
				if err != nil {
					coordErrCh <- err
					return
				}
				resp, err := DecodeTargetJobResponse(v)
				if err != nil {
					coordErrCh <- err
					return
				}
				mu.Lock()
				responses[resp.JobID] = resp
				mu.Unlock()
			}
		}

		// 5. Wait for DrainNotice after test cancels worker context.
		for {
			f, err := readOneFrame(conn, &dec, 5*time.Second)
			if err != nil {
				break
			}
			if f.Kind == FrameOpen && f.Route == CoordDrainRoute {
				v, err := f.DecodePayload()
				if err == nil {
					if dn, err := DecodeDrainNotice(v); err == nil {
						mu.Lock()
						gotDrain = dn
						mu.Unlock()
						_ = send(NewValueFrame(FrameDone, FlagEndStream, DefaultTTL, f.ConvID, f.Seq+1, "", NilValue()))
						break
					}
				}
			}
		}
		coordErrCh <- nil
	}()

	ctx, cancel := context.WithCancel(context.Background())
	workerDone := make(chan struct{})
	var stats WorkerStats
	var werr error
	go func() {
		defer close(workerDone)
		stats, werr = runWorker(ctx, WorkerConfig{
			ConnectEndpoint:      "unix://" + sockPath,
			WorkerID:             "test-c-go",
			NodeID:               1,
			CoordNodeID:          65000,
			Slots:                2,
			MaxInflightBytes:     16 << 20,
			MaxReconnectAttempts: 0,
			LinkTimeout:          5 * time.Second,
		}, []TargetChecker{cc, gc})
	}()

	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		mu.Lock()
		n := len(responses)
		mu.Unlock()
		if n == 4 {
			break
		}
		time.Sleep(15 * time.Millisecond)
	}
	cancel()
	<-workerDone
	if werr != nil {
		t.Fatalf("runWorker error: %v", werr)
	}
	if err := <-coordErrCh; err != nil {
		t.Fatalf("mock coordinator error: %v", err)
	}

	mu.Lock()
	defer mu.Unlock()
	if gotReg.WorkerID != "test-c-go" || gotReg.Route != "corpus:w/test-c-go" || gotReg.Kind != "target" {
		t.Fatalf("unexpected RegisterRequest: %+v", gotReg)
	}
	if !gotPong {
		t.Fatal("expected Pong reply to Ping")
	}
	if gotDrain.WorkerID != "test-c-go" {
		t.Fatalf("expected DrainNotice on cancel, got: %+v", gotDrain)
	}
	if !stats.DrainSent || stats.Registrations != 1 || stats.JobsCompleted != 2 || stats.JobsFailed != 2 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	if !responses["j-c-ok"].Ok || responses["j-c-bad"].Ok || !responses["j-go-ok"].Ok || responses["j-go-bad"].Ok {
		t.Fatalf("unexpected job verdicts: %+v", responses)
	}
}

func TestWebSocketTransportBinaryChunkingAndTextRejection(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	var authHeader string
	srvErr := make(chan error, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			srvErr <- err
			return
		}
		defer conn.Close()
		br := bufio.NewReader(conn)
		req, err := http.ReadRequest(br)
		if err != nil {
			srvErr <- err
			return
		}
		authHeader = req.Header.Get("Authorization")
		accept := wsAcceptKey(req.Header.Get("Sec-WebSocket-Key"))
		_, _ = conn.Write([]byte("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n"))

		ws := newWSStreamConn(conn, br, false)
		// Read >512 KiB payload reassembled from chunked binary frames.
		buf := make([]byte, 700*1024)
		if _, err := readFullExact(ws, buf); err != nil {
			srvErr <- err
			return
		}
		// Echo back.
		if _, err := ws.Write(buf); err != nil {
			srvErr <- err
			return
		}
		// Send a forbidden text frame; client must reject it.
		_ = ws.writeRawWSFrame(wsOpText, []byte("nope"))
		srvErr <- nil
	}()

	headers := http.Header{}
	headers.Set("Authorization", "Bearer test-token")
	conn, err := dialFCH1(context.Background(), "ws://"+ln.Addr().String()+"/mesh", DialOptions{WSHeaders: headers})
	if err != nil {
		t.Fatalf("dialFCH1 ws: %v", err)
	}
	defer conn.Close()

	payload := bytes.Repeat([]byte{0x5A}, 700*1024)
	if _, err := conn.Write(payload); err != nil {
		t.Fatalf("ws write: %v", err)
	}
	echo := make([]byte, len(payload))
	if _, err := readFullExact(conn, echo); err != nil {
		t.Fatalf("ws read echo: %v", err)
	}
	if !bytes.Equal(echo, payload) {
		t.Fatal("ws echo mismatch")
	}
	var junk [8]byte
	if _, err := conn.Read(junk[:]); err == nil || !strings.Contains(err.Error(), "text frames") {
		t.Fatalf("expected text frame rejection, got: %v", err)
	}
	if err := <-srvErr; err != nil {
		t.Fatalf("ws server error: %v", err)
	}
	if authHeader != "Bearer test-token" {
		t.Fatalf("auth header = %q, want Bearer test-token", authHeader)
	}
}

func readFullExact(conn net.Conn, buf []byte) (int, error) {
	total := 0
	for total < len(buf) {
		n, err := conn.Read(buf[total:])
		total += n
		if err != nil {
			return total, err
		}
	}
	return total, nil
}

func TestTLS13LoopbackHandshake(t *testing.T) {
	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	tmpl := &x509.Certificate{
		SerialNumber:          big.NewInt(1),
		Subject:               pkix.Name{CommonName: "localhost"},
		NotBefore:             time.Now().Add(-time.Hour),
		NotAfter:              time.Now().Add(time.Hour),
		KeyUsage:              x509.KeyUsageDigitalSignature | x509.KeyUsageCertSign,
		ExtKeyUsage:           []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth, x509.ExtKeyUsageClientAuth},
		IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
		IsCA:                  true,
		BasicConstraintsValid: true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatal(err)
	}
	certPEM := pem.EncodeToMemory(&pem.Block{Type: "CERTIFICATE", Bytes: der})
	keyDER, err := x509.MarshalECPrivateKey(key)
	if err != nil {
		t.Fatal(err)
	}
	keyPEM := pem.EncodeToMemory(&pem.Block{Type: "EC PRIVATE KEY", Bytes: keyDER})

	tmp := t.TempDir()
	certFile := filepath.Join(tmp, "cert.pem")
	keyFile := filepath.Join(tmp, "key.pem")
	if err := os.WriteFile(certFile, certPEM, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(keyFile, keyPEM, 0o600); err != nil {
		t.Fatal(err)
	}
	tlsCert, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		t.Fatal(err)
	}
	caPool := x509.NewCertPool()
	caPool.AppendCertsFromPEM(certPEM)
	srvCfg := &tls.Config{
		MinVersion:   tls.VersionTLS13,
		Certificates: []tls.Certificate{tlsCert},
		ClientAuth:   tls.RequireAndVerifyClientCert,
		ClientCAs:    caPool,
	}
	ln, err := tls.Listen("tcp", "127.0.0.1:0", srvCfg)
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()

	done := make(chan error, 1)
	go func() {
		c, err := ln.Accept()
		if err != nil {
			done <- err
			return
		}
		defer c.Close()
		var dec FrameDecoder
		f, err := readOneFrame(c, &dec, 5*time.Second)
		if err != nil {
			done <- err
			return
		}
		raw, err := EncodeFrame(f, nil)
		if err != nil {
			done <- err
			return
		}
		_, err = c.Write(raw)
		done <- err
	}()

	conn, err := dialFCH1(context.Background(), "tls://"+ln.Addr().String(), DialOptions{
		TLS: TLSOptions{
			CAFile:     certFile,
			CertFile:   certFile,
			KeyFile:    keyFile,
			ServerName: "127.0.0.1",
		},
	})
	if err != nil {
		t.Fatalf("dialFCH1 tls: %v", err)
	}
	defer conn.Close()

	msg := NewValueFrame(FramePing, 0, 1, 0, 9, "", BytesValue([]byte{1, 2, 3}))
	raw, _ := EncodeFrame(msg, nil)
	if _, err := conn.Write(raw); err != nil {
		t.Fatal(err)
	}
	var dec FrameDecoder
	got, err := readOneFrame(conn, &dec, 5*time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got.Payload, msg.Payload) || got.Seq != 9 {
		t.Fatalf("tls echo mismatch: %+v", got)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
}

func TestNormalizeEndpointAndBareUnixDial(t *testing.T) {
	cases := []struct {
		in   string
		want string
	}{
		{"/var/folders/abc/coord.sock", "unix:///var/folders/abc/coord.sock"},
		{"unix:///tmp/coord.sock", "unix:///tmp/coord.sock"},
		{"tcp://127.0.0.1:9000", "tcp://127.0.0.1:9000"},
		{"ws://127.0.0.1:9000/mesh", "ws://127.0.0.1:9000/mesh"},
		{"relative.sock", "relative.sock"},
	}
	for _, tc := range cases {
		if got := normalizeEndpoint(tc.in); got != tc.want {
			t.Fatalf("normalizeEndpoint(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}

	tmpDir, err := os.MkdirTemp("/tmp", "fch1-bare-*")
	if err != nil {
		t.Fatalf("mkdtemp: %v", err)
	}
	defer os.RemoveAll(tmpDir)
	sockPath := filepath.Join(tmpDir, "coord.sock")
	ln, err := net.Listen("unix", sockPath)
	if err != nil {
		t.Fatalf("listen unix: %v", err)
	}
	defer ln.Close()
	go func() {
		if c, err := ln.Accept(); err == nil {
			_ = c.Close()
		}
	}()
	conn, err := dialFCH1(context.Background(), sockPath, DialOptions{})
	if err != nil {
		t.Fatalf("dialFCH1 bare unix path %q failed: %v", sockPath, err)
	}
	_ = conn.Close()
}

func TestGoCheckerSharesCanonicalStdPackagesAcrossJobs(t *testing.T) {
	rtDir := filepath.Join(repoRoot(t), "emitters-rs", "go", "runtime")
	if _, err := os.Stat(filepath.Join(rtDir, "go.mod")); err != nil {
		t.Skip("faber/rt go runtime not present")
	}
	gc, err := newGoChecker(GoConfig{RuntimeDir: rtDir})
	if err != nil {
		t.Fatalf("newGoChecker: %v", err)
	}

	// Job 1 populates pkgCache["faber/rt"] referencing canonical math/big.
	first := gc.Check(context.Background(), TargetJobRequest{
		JobID: "rt-1", CaseID: "rt-first", Target: "go", Tier: "check", Entry: "main.go",
		Files: []ArtifactFile{{Path: "main.go", Content: TextContent("package main\nimport rt \"faber/rt\"\nfunc main() { _ = rt.InfI(0) }\n")}},
	})
	if !first.Ok {
		t.Fatalf("job 1 failed: %s", first.Diagnostics)
	}

	// Subsequent sequential and concurrent jobs import both faber/rt and math/big
	// and must agree on *big.Int type identity.
	src := "package main\nimport (\n\t\"math/big\"\n\trt \"faber/rt\"\n)\nfunc main() {\n\tvar x *big.Int = rt.InfI(0)\n\t_ = x\n}\n"
	var wg sync.WaitGroup
	errs := make(chan string, 8)
	for i := 0; i < 8; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			resp := gc.Check(context.Background(), TargetJobRequest{
				JobID: "rt-big", CaseID: "rt-big", Target: "go", Tier: "check", Entry: "main.go",
				Files: []ArtifactFile{{Path: "main.go", Content: TextContent(src)}},
			})
			if !resp.Ok {
				errs <- resp.Diagnostics
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for msg := range errs {
		t.Fatalf("concurrent faber/rt + math/big check failed: %s", msg)
	}
}
