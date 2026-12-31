package main

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"strings"
	"sync"
	"time"
)

const (
	// maxWSFramePayload matches crates/faber-leaf/src/channel/ws.rs (512 KiB).
	maxWSFramePayload = 512 * 1024
	wsGUID            = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
	wsOpContinuation  = 0x0
	wsOpText          = 0x1
	wsOpBinary        = 0x2
	wsOpClose         = 0x8
	wsOpPing          = 0x9
	wsOpPong          = 0xA
)

// TLSOptions configures TLS 1.3 and optional mTLS for tls:// and wss:// links.
type TLSOptions struct {
	CAFile     string
	CertFile   string
	KeyFile    string
	ServerName string
}

// DialOptions configures outbound FCH1 connections.
type DialOptions struct {
	TLS       TLSOptions
	WSHeaders http.Header
	Timeout   time.Duration
}

// normalizeEndpoint prefixes bare absolute socket paths with unix:// so endpoints
// returned by mesh:addr without a scheme dial cleanly.
func normalizeEndpoint(endpoint string) string {
	if !strings.Contains(endpoint, "://") && strings.HasPrefix(endpoint, "/") {
		return "unix://" + endpoint
	}
	return endpoint
}

// dialFCH1 connects over unix://, tcp://, tls://, ws://, or wss://.
func dialFCH1(ctx context.Context, endpoint string, opts DialOptions) (net.Conn, error) {
	endpoint = normalizeEndpoint(endpoint)
	u, err := url.Parse(endpoint)
	if err != nil {
		return nil, fmt.Errorf("parse endpoint %q: %w", endpoint, err)
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = 10 * time.Second
	}
	dialer := &net.Dialer{Timeout: timeout}

	switch u.Scheme {
	case "unix":
		path := u.Path
		if u.Host != "" {
			path = u.Host + path
		}
		if path == "" {
			return nil, fmt.Errorf("unix endpoint %q missing socket path", endpoint)
		}
		return dialer.DialContext(ctx, "unix", path)
	case "tcp":
		if u.Host == "" {
			return nil, fmt.Errorf("tcp endpoint %q missing host:port", endpoint)
		}
		return dialer.DialContext(ctx, "tcp", u.Host)
	case "tls":
		if u.Host == "" {
			return nil, fmt.Errorf("tls endpoint %q missing host:port", endpoint)
		}
		tlsCfg, err := buildTLSConfig(opts.TLS, u.Hostname())
		if err != nil {
			return nil, err
		}
		rawConn, err := dialer.DialContext(ctx, "tcp", u.Host)
		if err != nil {
			return nil, err
		}
		tconn := tls.Client(rawConn, tlsCfg)
		if err := tconn.HandshakeContext(ctx); err != nil {
			_ = rawConn.Close()
			return nil, err
		}
		return tconn, nil
	case "ws", "wss":
		if u.Host == "" {
			return nil, fmt.Errorf("%s endpoint %q missing host:port", u.Scheme, endpoint)
		}
		addr := u.Host
		if u.Port() == "" {
			if u.Scheme == "wss" {
				addr += ":443"
			} else {
				addr += ":80"
			}
		}
		rawConn, err := dialer.DialContext(ctx, "tcp", addr)
		if err != nil {
			return nil, err
		}
		if u.Scheme == "wss" {
			tlsCfg, err := buildTLSConfig(opts.TLS, u.Hostname())
			if err != nil {
				_ = rawConn.Close()
				return nil, err
			}
			tconn := tls.Client(rawConn, tlsCfg)
			if err := tconn.HandshakeContext(ctx); err != nil {
				_ = rawConn.Close()
				return nil, err
			}
			rawConn = tconn
		}
		wsConn, err := wsClientHandshake(rawConn, u, opts.WSHeaders)
		if err != nil {
			_ = rawConn.Close()
			return nil, err
		}
		return wsConn, nil
	default:
		return nil, fmt.Errorf("unsupported endpoint scheme %q (expected unix, tcp, tls, ws, or wss)", u.Scheme)
	}
}

func buildTLSConfig(opts TLSOptions, defaultServerName string) (*tls.Config, error) {
	cfg := &tls.Config{
		MinVersion: tls.VersionTLS13,
		ServerName: defaultServerName,
	}
	if opts.ServerName != "" {
		cfg.ServerName = opts.ServerName
	}
	if opts.CAFile != "" {
		pemBytes, err := os.ReadFile(opts.CAFile)
		if err != nil {
			return nil, fmt.Errorf("read tls ca %q: %w", opts.CAFile, err)
		}
		pool := x509.NewCertPool()
		if !pool.AppendCertsFromPEM(pemBytes) {
			return nil, fmt.Errorf("parse tls ca %q: no valid certificates", opts.CAFile)
		}
		cfg.RootCAs = pool
	}
	if opts.CertFile != "" || opts.KeyFile != "" {
		if opts.CertFile == "" || opts.KeyFile == "" {
			return nil, errors.New("both --tls-cert and --tls-key are required for mTLS")
		}
		cert, err := tls.LoadX509KeyPair(opts.CertFile, opts.KeyFile)
		if err != nil {
			return nil, fmt.Errorf("load tls client cert/key: %w", err)
		}
		cfg.Certificates = []tls.Certificate{cert}
	}
	return cfg, nil
}

func wsAcceptKey(clientKey string) string {
	h := sha1.New()
	_, _ = io.WriteString(h, clientKey)
	_, _ = io.WriteString(h, wsGUID)
	return base64.StdEncoding.EncodeToString(h.Sum(nil))
}

func wsClientHandshake(conn net.Conn, u *url.URL, extraHeaders http.Header) (*wsStreamConn, error) {
	var nonce [16]byte
	if _, err := rand.Read(nonce[:]); err != nil {
		return nil, err
	}
	key := base64.StdEncoding.EncodeToString(nonce[:])
	target := u.RequestURI()
	if target == "" {
		target = "/"
	}

	var req strings.Builder
	fmt.Fprintf(&req, "GET %s HTTP/1.1\r\n", target)
	fmt.Fprintf(&req, "Host: %s\r\n", u.Host)
	req.WriteString("Upgrade: websocket\r\n")
	req.WriteString("Connection: Upgrade\r\n")
	fmt.Fprintf(&req, "Sec-WebSocket-Key: %s\r\n", key)
	req.WriteString("Sec-WebSocket-Version: 13\r\n")
	for k, vals := range extraHeaders {
		for _, v := range vals {
			fmt.Fprintf(&req, "%s: %s\r\n", k, v)
		}
	}
	req.WriteString("\r\n")

	if _, err := io.WriteString(conn, req.String()); err != nil {
		return nil, fmt.Errorf("ws upgrade write: %w", err)
	}
	br := bufio.NewReader(conn)
	resp, err := http.ReadResponse(br, &http.Request{Method: http.MethodGet})
	if err != nil {
		return nil, fmt.Errorf("ws upgrade read: %w", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusSwitchingProtocols {
		return nil, fmt.Errorf("ws upgrade rejected: HTTP %s", resp.Status)
	}
	if !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") {
		return nil, fmt.Errorf("ws upgrade missing Upgrade: websocket header")
	}
	if got, want := resp.Header.Get("Sec-WebSocket-Accept"), wsAcceptKey(key); got != want {
		return nil, fmt.Errorf("ws upgrade bad Sec-WebSocket-Accept")
	}
	return newWSStreamConn(conn, br, true), nil
}

// wsStreamConn adapts an RFC 6455 binary WebSocket connection to net.Conn.
// Writes are chunked at maxWSFramePayload (512 KiB). Text frames are rejected.
type wsStreamConn struct {
	net.Conn
	br     *bufio.Reader
	client bool

	rmu        sync.Mutex
	rxBuf      []byte
	rxHead     int
	inBinFrag  bool
	wmu        sync.Mutex
	closeSent  bool
	maxMsgSize int
}

func newWSStreamConn(conn net.Conn, br *bufio.Reader, client bool) *wsStreamConn {
	if br == nil {
		br = bufio.NewReader(conn)
	}
	return &wsStreamConn{
		Conn:       conn,
		br:         br,
		client:     client,
		maxMsgSize: MaxPayloadBytes + MaxRouteBytes + HeaderLen,
	}
}

func (c *wsStreamConn) Read(p []byte) (int, error) {
	c.rmu.Lock()
	defer c.rmu.Unlock()
	for c.rxHead >= len(c.rxBuf) {
		c.rxBuf = c.rxBuf[:0]
		c.rxHead = 0
		if err := c.readNextDataFrame(); err != nil {
			return 0, err
		}
	}
	n := copy(p, c.rxBuf[c.rxHead:])
	c.rxHead += n
	if c.rxHead == len(c.rxBuf) {
		c.rxHead = 0
		if cap(c.rxBuf) > DecoderShrinkThreshold {
			c.rxBuf = make([]byte, 0, DecoderShrinkThreshold)
		} else {
			c.rxBuf = c.rxBuf[:0]
		}
	}
	return n, nil
}

func (c *wsStreamConn) readNextDataFrame() error {
	for {
		fin, op, payload, err := c.readRawWSFrame()
		if err != nil {
			return err
		}
		switch op {
		case wsOpBinary:
			if c.inBinFrag {
				return errors.New("ws protocol error: unexpected binary frame inside continuation")
			}
			if !fin {
				c.inBinFrag = true
			}
			if len(payload) == 0 {
				continue
			}
			c.rxBuf = append(c.rxBuf, payload...)
			return nil
		case wsOpContinuation:
			if !c.inBinFrag {
				return errors.New("ws protocol error: unexpected continuation frame")
			}
			if fin {
				c.inBinFrag = false
			}
			if len(payload) == 0 {
				continue
			}
			c.rxBuf = append(c.rxBuf, payload...)
			return nil
		case wsOpText:
			return errors.New("ws protocol error: text frames are rejected on FCH1 transport")
		case wsOpPing:
			_ = c.writeRawWSFrame(wsOpPong, payload)
		case wsOpPong:
			// Ignore keepalive pong.
		case wsOpClose:
			c.wmu.Lock()
			if !c.closeSent {
				c.closeSent = true
				_ = c.writeRawWSFrameLocked(wsOpClose, nil)
			}
			c.wmu.Unlock()
			return io.EOF
		default:
			return fmt.Errorf("ws protocol error: unknown opcode %d", op)
		}
	}
}

func (c *wsStreamConn) readRawWSFrame() (bool, byte, []byte, error) {
	var hdr [2]byte
	if _, err := io.ReadFull(c.br, hdr[:]); err != nil {
		return false, 0, nil, err
	}
	if hdr[0]&0x70 != 0 {
		return false, 0, nil, errors.New("ws protocol error: unexpected RSV bits")
	}
	fin := (hdr[0] & 0x80) != 0
	op := hdr[0] & 0x0F
	masked := (hdr[1] & 0x80) != 0
	if c.client && masked {
		return false, 0, nil, errors.New("ws protocol error: server frame must not be masked")
	}
	if !c.client && !masked {
		return false, 0, nil, errors.New("ws protocol error: client frame must be masked")
	}
	length := uint64(hdr[1] & 0x7F)
	switch length {
	case 126:
		var ext [2]byte
		if _, err := io.ReadFull(c.br, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = uint64(binary.BigEndian.Uint16(ext[:]))
	case 127:
		var ext [8]byte
		if _, err := io.ReadFull(c.br, ext[:]); err != nil {
			return false, 0, nil, err
		}
		length = binary.BigEndian.Uint64(ext[:])
		if length&(1<<63) != 0 {
			return false, 0, nil, errors.New("ws protocol error: invalid 64-bit length")
		}
	}
	if length > uint64(c.maxMsgSize) {
		return false, 0, nil, fmt.Errorf("ws frame exceeds max size: %d", length)
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(c.br, mask[:]); err != nil {
			return false, 0, nil, err
		}
	}
	payload := make([]byte, length)
	if length > 0 {
		if _, err := io.ReadFull(c.br, payload); err != nil {
			return false, 0, nil, err
		}
		if masked {
			for i := range payload {
				payload[i] ^= mask[i&3]
			}
		}
	}
	return fin, op, payload, nil
}

func (c *wsStreamConn) Write(p []byte) (int, error) {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	written := 0
	for len(p) > 0 {
		chunk := p
		if len(chunk) > maxWSFramePayload {
			chunk = chunk[:maxWSFramePayload]
		}
		if err := c.writeRawWSFrameLocked(wsOpBinary, chunk); err != nil {
			return written, err
		}
		written += len(chunk)
		p = p[len(chunk):]
	}
	return written, nil
}

func (c *wsStreamConn) writeRawWSFrame(op byte, payload []byte) error {
	c.wmu.Lock()
	defer c.wmu.Unlock()
	return c.writeRawWSFrameLocked(op, payload)
}

func (c *wsStreamConn) writeRawWSFrameLocked(op byte, payload []byte) error {
	hdr := make([]byte, 0, 14)
	hdr = append(hdr, 0x80|op)
	var maskBit byte
	if c.client {
		maskBit = 0x80
	}
	n := len(payload)
	switch {
	case n <= 125:
		hdr = append(hdr, maskBit|byte(n))
	case n <= 65535:
		hdr = append(hdr, maskBit|126, byte(n>>8), byte(n))
	default:
		var ext [8]byte
		binary.BigEndian.PutUint64(ext[:], uint64(n))
		hdr = append(hdr, maskBit|127)
		hdr = append(hdr, ext[:]...)
	}
	var out []byte
	if c.client {
		var mask [4]byte
		if _, err := rand.Read(mask[:]); err != nil {
			return err
		}
		hdr = append(hdr, mask[:]...)
		out = make([]byte, len(hdr)+len(payload))
		copy(out, hdr)
		for i, b := range payload {
			out[len(hdr)+i] = b ^ mask[i&3]
		}
	} else {
		out = make([]byte, len(hdr)+len(payload))
		copy(out, hdr)
		copy(out[len(hdr):], payload)
	}
	_, err := c.Conn.Write(out)
	return err
}

func (c *wsStreamConn) Close() error {
	c.wmu.Lock()
	if !c.closeSent {
		c.closeSent = true
		_ = c.writeRawWSFrameLocked(wsOpClose, nil)
	}
	c.wmu.Unlock()
	return c.Conn.Close()
}
