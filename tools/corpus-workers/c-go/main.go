// Command c-go is a persistent native FCH1 worker that checks emitted C
// (libclang + cached faber.h.pch, or clang -fsyntax-only fallback) and Go
// (go/types + cached go list -deps -export importer for std + faber/rt).
package main

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"runtime"
	"strings"
	"syscall"
)

type headerSlice []string

func (h *headerSlice) String() string { return strings.Join(*h, ", ") }
func (h *headerSlice) Set(v string) error {
	*h = append(*h, v)
	return nil
}

func main() {
	var (
		connect     = flag.String("connect", "", "Coordinator mesh endpoint (unix://, tcp://, tls://, ws://, wss://)")
		workerID    = flag.String("worker-id", fmt.Sprintf("c-go-%d", os.Getpid()), "Unique worker ID (advertises corpus:w/<id>)")
		nodeID      = flag.Uint("node-id", 1, "Mesh node ID (0..65535; must be < coord-node-id for non-WS links)")
		coordNodeID = flag.Uint("coord-node-id", 65000, "Coordinator mesh node ID")
		slots       = flag.Int("slots", runtime.NumCPU(), "Concurrent check slots")
		maxInflight = flag.Uint64("max-inflight-bytes", 64<<20, "Maximum in-flight request bytes")
		maxReconn   = flag.Int("max-reconnect-attempts", 5, "Maximum reconnect attempts on link drop")
		cIncludeDir = flag.String("c-include-dir", "", "Path to Faber C runtime include directory (enables C checker)")
		cPCH        = flag.String("c-pch", "", "Path to prebuilt faber.h.pch (auto-built when omitted and --c-include-dir is set)")
		cSysroot    = flag.String("c-sysroot", "", "SDK/sysroot path for C checking (auto-detected when omitted)")
		cResource   = flag.String("c-resource-dir", "", "Clang resource directory (auto-detected when omitted)")
		goRuntime   = flag.String("go-runtime-dir", "", "Path to faber/rt Go runtime module (optional; std always enabled when Go enabled)")
		goVersion   = flag.String("go-version", "", "Go language version for go/types (default: runtime.Version())")
		goArch      = flag.String("go-arch", runtime.GOARCH, "Target GOARCH for go/types sizing and export data")
		enableC     = flag.Bool("enable-c", true, "Enable the C check target")
		enableGo    = flag.Bool("enable-go", true, "Enable the Go check target")
		tlsCA       = flag.String("tls-ca", "", "PEM CA bundle for tls:// / wss://")
		tlsCert     = flag.String("tls-cert", "", "PEM client certificate for mTLS")
		tlsKey      = flag.String("tls-key", "", "PEM client private key for mTLS")
		tlsServer   = flag.String("tls-server-name", "", "Override TLS SNI server name")
		wsHeaders   headerSlice
	)
	flag.Var(&wsHeaders, "ws-header", "Custom WebSocket Upgrade header 'Key: Value' (repeatable)")
	flag.Parse()

	if *connect == "" {
		fmt.Fprintln(os.Stderr, "error: --connect is required")
		os.Exit(64)
	}
	if *nodeID > 65535 || *coordNodeID > 65535 {
		fmt.Fprintln(os.Stderr, "error: --node-id and --coord-node-id must be within 0..65535")
		os.Exit(64)
	}
	headers := make(http.Header)
	for _, raw := range wsHeaders {
		k, v, err := parseHeaderValue(raw)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(64)
		}
		headers.Add(k, v)
	}

	var checkers []TargetChecker
	var closers []func()
	defer func() {
		for _, fn := range closers {
			fn()
		}
	}()

	if *enableC {
		cc, err := newCChecker(CConfig{
			IncludeDir:  *cIncludeDir,
			PCHPath:     *cPCH,
			Sysroot:     *cSysroot,
			ResourceDir: *cResource,
			Slots:       *slots,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: init C checker: %v\n", err)
			os.Exit(1)
		}
		checkers = append(checkers, cc)
		closers = append(closers, cc.Close)
	}
	if *enableGo {
		gc, err := newGoChecker(GoConfig{
			RuntimeDir: *goRuntime,
			GoVersion:  *goVersion,
			GoArch:     *goArch,
		})
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: init Go checker: %v\n", err)
			os.Exit(1)
		}
		checkers = append(checkers, gc)
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	stats, err := runWorker(ctx, WorkerConfig{
		ConnectEndpoint:      *connect,
		WorkerID:             *workerID,
		NodeID:               uint16(*nodeID),
		CoordNodeID:          uint16(*coordNodeID),
		Slots:                *slots,
		MaxInflightBytes:     *maxInflight,
		MaxReconnectAttempts: *maxReconn,
		Dial: DialOptions{
			TLS: TLSOptions{
				CAFile:     *tlsCA,
				CertFile:   *tlsCert,
				KeyFile:    *tlsKey,
				ServerName: *tlsServer,
			},
			WSHeaders: headers,
		},
	}, checkers)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: worker exited: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "worker %s stopped: targets=%v completed=%d failed=%d rejected=%d timed_out=%d drain_sent=%v\n",
		*workerID, stats.AdvertisedTargets, stats.JobsCompleted, stats.JobsFailed, stats.JobsRejected, stats.JobsTimedOut, stats.DrainSent)
}
