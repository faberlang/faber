package rt

import (
	"bufio"
	"crypto/rand"
	"crypto/sha1"
	"crypto/tls"
	"crypto/x509"
	"encoding/base64"
	"encoding/binary"
	"encoding/pem"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"net"
	"os"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
	"unicode/utf8"
)

// The websocket leaf bridge for generated Go programs: a Go port of the Norma
// websocket leaf (crates/faber-leaf/src/websocket.rs). It serves the eight
// `websocket:*` routes over a hand-written RFC 6455 implementation on the
// standard library: the HTTP/1.1 upgrade handshake (Sec-WebSocket-Key and
// Sec-WebSocket-Accept), frame encode and decode with masking (client frames
// masked, server frames not), 7/16/64-bit payload lengths, fragmentation,
// ping/pong, the close handshake and text versus binary messages.
//
// Peers live in a process-wide handle table keyed by an integer id. As in the
// Rust leaf, a call takes its socket out of the table for its duration and
// puts it back afterwards, so a second caller on the same id meanwhile sees
// `Closed`.

const (
	leafWsGUID       = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
	leafWsTimeout    = 60 * time.Second
	leafWsMaxFrame   = 16 << 20 // largest accepted frame payload (tungstenite default)
	leafWsMaxMessage = 64 << 20 // largest accepted reassembled message (tungstenite default)
	leafWsMaxHead    = 64 * 1024

	leafWsOpContinuation = 0x0
	leafWsOpText         = 0x1
	leafWsOpBinary       = 0x2
	leafWsOpClose        = 0x8
	leafWsOpPing         = 0x9
	leafWsOpPong         = 0xA
)

func init() {
	registerLeaf("websocket:connect", leafWsConnect)
	registerLeaf("websocket:connect_open", leafWsConnectOpen)
	registerLeaf("websocket:connect_finish", leafWsConnectFinish)
	registerLeaf("websocket:accept", leafWsAccept)
	registerLeaf("websocket:send", leafWsSendText)
	registerLeaf("websocket:send_bytes", leafWsSendBytes)
	registerLeaf("websocket:receive", leafWsReceive)
	registerLeaf("websocket:close", leafWsClose)
}

// leafWsUpgrade is one pending HTTP request taken over for a WebSocket
// accept: the connection, any bytes already read past the request head, and
// the request headers in arrival order.
type leafWsUpgrade struct {
	conn     net.Conn
	buffered []byte
	headers  [][2]string
}

// leafWsTakeUpgrade is the seam to the http leaf, the Go counterpart of the
// Rust `http::take_upgrade`: it removes the pending request named by
// `requestID` from the http leaf's request table and returns its stream. An
// unknown request id answers a `Closed` fault. The http leaf port installs
// this from its own init(); while it is nil `websocket:accept` faults
// `Unavailable`.
var leafWsTakeUpgrade func(requestID string) (*leafWsUpgrade, *LeafError)

// leafWsEntry is one handle-table slot: a finished socket, or a client
// connection whose upgrade request is written but whose 101 is not yet read.
type leafWsEntry struct {
	sock *leafWsSocket
	conn net.Conn // pending client connection
	key  string   // pending client Sec-WebSocket-Key
}

var (
	leafWsMu     sync.Mutex
	leafWsTable        = map[int64]*leafWsEntry{}
	leafWsNextID int64 = 1
)

func leafWsInsert(entry *leafWsEntry) int64 {
	leafWsMu.Lock()
	defer leafWsMu.Unlock()
	id := leafWsNextID
	leafWsNextID++
	leafWsTable[id] = entry
	return id
}

func leafWsPut(id int64, entry *leafWsEntry) {
	leafWsMu.Lock()
	leafWsTable[id] = entry
	leafWsMu.Unlock()
}

func leafWsRemove(id int64) *leafWsEntry {
	leafWsMu.Lock()
	defer leafWsMu.Unlock()
	entry := leafWsTable[id]
	delete(leafWsTable, id)
	return entry
}

// leafWsResetHandles drops every WebSocket so a later program does not
// inherit peers.
func leafWsResetHandles() {
	leafWsMu.Lock()
	entries := leafWsTable
	leafWsTable = map[int64]*leafWsEntry{}
	leafWsMu.Unlock()
	for _, entry := range entries {
		leafWsDrop(entry)
	}
}

func leafWsDrop(entry *leafWsEntry) {
	switch {
	case entry == nil:
	case entry.sock != nil:
		_ = entry.sock.conn.Close()
	case entry.conn != nil:
		_ = entry.conn.Close()
	}
}

// leafWsFromNet maps a network or OS error onto the fixed kind words, the
// Go counterpart of the Rust `LeafError::from_io`.
func leafWsFromNet(err error, path string) *LeafError {
	var netErr net.Error
	switch {
	case err == nil:
		return nil
	case errors.Is(err, syscall.ECONNREFUSED):
		return leafError(LeafKindConnectionRefused, path)
	case errors.Is(err, syscall.ECONNRESET):
		return leafError(LeafKindConnectionReset, path)
	case errors.Is(err, syscall.EADDRINUSE):
		return leafError(LeafKindAddrInUse, path)
	case errors.Is(err, syscall.EPIPE):
		return leafError(LeafKindClosed, path)
	case errors.Is(err, os.ErrDeadlineExceeded):
		return leafError(LeafKindTimedOut, path)
	case errors.Is(err, fs.ErrNotExist):
		return leafError(LeafKindNotFound, path)
	case errors.Is(err, fs.ErrPermission):
		return leafError(LeafKindPermission, path)
	case errors.Is(err, fs.ErrExist):
		return leafError(LeafKindAlreadyExists, path)
	case errors.As(err, &netErr) && netErr.Timeout():
		return leafError(LeafKindTimedOut, path)
	default:
		return leafError(LeafKindIo, path)
	}
}

// leafWsIoFault is the fault of every framing, read and write failure on a
// live socket: the Rust leaf wraps the framing stack's error as an opaque
// io::Error, which maps to `Io`.
func leafWsIoFault() *LeafError { return leafError(LeafKindIo, "") }

// ---------------------------------------------------------------- URL and TLS

// leafWsSplitURL splits a `ws` or `wss` URL into (secure, host, port, target);
// the host keeps IPv6 brackets and the port defaults from the scheme.
func leafWsSplitURL(url string) (bool, string, int, string, *LeafError) {
	scheme, rest, ok := strings.Cut(url, "://")
	if !ok {
		return false, "", 0, "", leafError(LeafKindInvalidArgument, "")
	}
	var secure bool
	switch scheme {
	case "wss":
		secure = true
	case "ws":
	default:
		return false, "", 0, "", leafError(LeafKindInvalidArgument, "")
	}
	authority, target := rest, "/"
	if index := strings.IndexAny(rest, "/?"); index >= 0 {
		authority, target = rest[:index], rest[index:]
	}
	// An IPv6 literal carries colons of its own, so the port separator is only
	// a colon after the closing bracket.
	portColon := -1
	if closeBracket := strings.LastIndexByte(authority, ']'); closeBracket >= 0 {
		if offset := strings.IndexByte(authority[closeBracket:], ':'); offset >= 0 {
			portColon = closeBracket + offset
		}
	} else {
		portColon = strings.LastIndexByte(authority, ':')
	}
	defaultPort := 80
	if secure {
		defaultPort = 443
	}
	if portColon > 0 {
		portText := authority[portColon+1:]
		port, err := strconv.ParseUint(portText, 10, 16)
		if err != nil {
			return false, "", 0, "", leafError(LeafKindInvalidArgument, "")
		}
		return secure, authority[:portColon], int(port), target, nil
	}
	return secure, authority, defaultPort, target, nil
}

// leafWsTLSConfig builds the client TLS configuration: the system roots plus
// every certificate in the optional PEM file at `caPath`.
func leafWsTLSConfig(host, caPath string, hasCA bool) (*tls.Config, *LeafError) {
	roots, err := x509.SystemCertPool()
	if err != nil || roots == nil {
		roots = x509.NewCertPool()
	}
	if hasCA {
		data, err := os.ReadFile(caPath)
		if err != nil {
			return nil, leafWsFromNet(err, caPath)
		}
		for {
			var block *pem.Block
			block, data = pem.Decode(data)
			if block == nil {
				break
			}
			if block.Type != "CERTIFICATE" {
				continue
			}
			cert, err := x509.ParseCertificate(block.Bytes)
			if err != nil {
				return nil, leafError(LeafKindInvalidArgument, "")
			}
			roots.AddCert(cert)
		}
	}
	// The URL host keeps its brackets for the address and request, but a TLS
	// server name is the bare IP literal.
	bare := strings.TrimSuffix(strings.TrimPrefix(host, "["), "]")
	if bare == "" {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return &tls.Config{RootCAs: roots, ServerName: bare, MinVersion: tls.VersionTLS12}, nil
}

// leafWsPeer is an open peer stream plus the URL pieces its handshake is
// built from.
type leafWsPeer struct {
	conn   net.Conn
	addr   string
	host   string
	port   int
	target string
}

// leafWsOpenPeer opens the TCP or TLS stream for the URL in args[0]; args[1],
// when text, is the CA file path.
func leafWsOpenPeer(args []interface{}) (*leafWsPeer, *LeafError) {
	url, fault := leafArgString("websocket", args, 0)
	if fault != nil {
		return nil, fault
	}
	caPath, hasCA := "", false
	if len(args) > 1 {
		if text, ok := args[1].(string); ok {
			caPath, hasCA = text, true
		}
	}
	secure, host, port, target, fault := leafWsSplitURL(url)
	if fault != nil {
		return nil, fault
	}
	if host == "" {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	addr := net.JoinHostPort(strings.TrimSuffix(strings.TrimPrefix(host, "["), "]"), strconv.Itoa(port))
	tcp, err := net.Dial("tcp", addr)
	if err != nil {
		return nil, leafWsFromNet(err, addr)
	}
	var conn net.Conn = tcp
	if secure {
		config, fault := leafWsTLSConfig(host, caPath, hasCA)
		if fault != nil {
			_ = tcp.Close()
			return nil, fault
		}
		conn = tls.Client(tcp, config)
	}
	return &leafWsPeer{conn: conn, addr: addr, host: host, port: port, target: target}, nil
}

// ------------------------------------------------------------------ handshake

func leafWsAcceptKey(key string) string {
	sum := sha1.Sum([]byte(key + leafWsGUID))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func leafWsNewKey() (string, *LeafError) {
	var random [16]byte
	if _, err := rand.Read(random[:]); err != nil {
		return "", leafWsIoFault()
	}
	return base64.StdEncoding.EncodeToString(random[:]), nil
}

func leafWsUpgradeRequest(peer *leafWsPeer, key string) string {
	return fmt.Sprintf("GET %s HTTP/1.1\r\nHost: %s:%d\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n",
		peer.target, peer.host, peer.port, key)
}

func leafWsHeader(headers [][2]string, name string) (string, bool) {
	for _, header := range headers {
		if strings.EqualFold(header[0], name) {
			return header[1], true
		}
	}
	return "", false
}

// leafWsReadLine reads one line (without its terminator), charging its length
// against budget. EOF is a `Closed` fault, an oversize head `InvalidArgument`.
func leafWsReadLine(br *bufio.Reader, budget *int) (string, *LeafError) {
	var line []byte
	for {
		part, err := br.ReadSlice('\n')
		*budget -= len(part)
		if *budget < 0 {
			return "", leafError(LeafKindInvalidArgument, "")
		}
		line = append(line, part...)
		switch {
		case err == nil:
			return strings.TrimRight(string(line), "\r\n"), nil
		case errors.Is(err, bufio.ErrBufferFull):
		case errors.Is(err, io.EOF):
			return "", leafError(LeafKindClosed, "")
		default:
			return "", leafWsFromNet(err, "")
		}
	}
}

// leafWsReadHead reads an HTTP response head: the status code and headers.
func leafWsReadHead(br *bufio.Reader) (int, [][2]string, *LeafError) {
	budget := leafWsMaxHead
	status, fault := leafWsReadLine(br, &budget)
	if fault != nil {
		return 0, nil, fault
	}
	fields := strings.SplitN(status, " ", 3)
	if len(fields) < 2 || !strings.HasPrefix(fields[0], "HTTP/1.") {
		return 0, nil, leafError(LeafKindInvalidArgument, "")
	}
	code, err := strconv.Atoi(fields[1])
	if err != nil {
		return 0, nil, leafError(LeafKindInvalidArgument, "")
	}
	var headers [][2]string
	for {
		line, fault := leafWsReadLine(br, &budget)
		if fault != nil {
			return 0, nil, fault
		}
		if line == "" {
			return code, headers, nil
		}
		colon := strings.IndexByte(line, ':')
		if colon <= 0 {
			return 0, nil, leafError(LeafKindInvalidArgument, "")
		}
		headers = append(headers, [2]string{line[:colon], strings.TrimSpace(line[colon+1:])})
	}
}

// leafWsFinishHandshake reads and checks the 101 reply for `key`. The kinds
// follow the Rust connect_finish: transport faults map by kind, a malformed or
// headerless reply is InvalidArgument, a refusal or key mismatch Unavailable.
func leafWsFinishHandshake(br *bufio.Reader, key string) *LeafError {
	status, headers, fault := leafWsReadHead(br)
	if fault != nil {
		return fault
	}
	if status != 101 {
		return leafError(LeafKindUnavailable, "")
	}
	accept, ok := leafWsHeader(headers, "Sec-WebSocket-Accept")
	if !ok {
		return leafError(LeafKindInvalidArgument, "")
	}
	if accept != leafWsAcceptKey(key) {
		return leafError(LeafKindUnavailable, "")
	}
	return nil
}

// leafWsValidTarget reports whether a request target is safe to put on the
// request line.
func leafWsValidTarget(target string) bool {
	for i := 0; i < len(target); i++ {
		if target[i] <= 0x20 || target[i] == 0x7f {
			return false
		}
	}
	return true
}

// leafWsConnect answers `websocket:connect`: open, handshake and register a
// client socket, blocking until the server's 101.
func leafWsConnect(args []interface{}) (interface{}, *LeafError) {
	peer, fault := leafWsOpenPeer(args)
	if fault != nil {
		return nil, fault
	}
	target := peer.target
	if !strings.HasPrefix(target, "/") {
		target = "/" + target
	}
	if !leafWsValidTarget(target) {
		_ = peer.conn.Close()
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	peer.target = target
	key, fault := leafWsNewKey()
	if fault != nil {
		_ = peer.conn.Close()
		return nil, fault
	}
	_ = peer.conn.SetDeadline(time.Now().Add(leafWsTimeout))
	if err := leafWsWriteAll(peer.conn, []byte(leafWsUpgradeRequest(peer, key))); err != nil {
		_ = peer.conn.Close()
		return nil, leafError(LeafKindUnavailable, "")
	}
	br := bufio.NewReader(peer.conn)
	if fault := leafWsFinishHandshake(br, key); fault != nil {
		_ = peer.conn.Close()
		return nil, leafError(LeafKindUnavailable, "")
	}
	return leafWsInsert(&leafWsEntry{sock: newLeafWsSocket(peer.conn, br, true)}), nil
}

// leafWsConnectOpen answers `websocket:connect_open`: write the upgrade
// request and keep the stream pending until `websocket:connect_finish`.
func leafWsConnectOpen(args []interface{}) (interface{}, *LeafError) {
	peer, fault := leafWsOpenPeer(args)
	if fault != nil {
		return nil, fault
	}
	key, fault := leafWsNewKey()
	if fault != nil {
		_ = peer.conn.Close()
		return nil, fault
	}
	_ = peer.conn.SetDeadline(time.Now().Add(leafWsTimeout))
	if err := leafWsWriteAll(peer.conn, []byte(leafWsUpgradeRequest(peer, key))); err != nil {
		_ = peer.conn.Close()
		return nil, leafWsFromNet(err, peer.addr)
	}
	return leafWsInsert(&leafWsEntry{conn: peer.conn, key: key}), nil
}

// leafWsConnectFinish answers `websocket:connect_finish`: read the 101 for a
// pending connection and turn it into a ready socket. The id leaves the table
// for the duration, as in the Rust leaf, so a failure drops the connection.
func leafWsConnectFinish(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("websocket:connect_finish", args, 0)
	if fault != nil {
		return nil, fault
	}
	entry := leafWsRemove(id)
	switch {
	case entry == nil:
		return nil, leafError(LeafKindClosed, "")
	case entry.sock != nil:
		leafWsPut(id, entry)
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	_ = entry.conn.SetReadDeadline(time.Now().Add(leafWsTimeout))
	br := bufio.NewReader(entry.conn)
	if fault := leafWsFinishHandshake(br, entry.key); fault != nil {
		_ = entry.conn.Close()
		return nil, fault
	}
	leafWsPut(id, &leafWsEntry{sock: newLeafWsSocket(entry.conn, br, true)})
	return nil, nil
}

// leafWsAccept answers `websocket:accept`: take the pending HTTP request named
// by args[0], write the 101 and register a server socket.
func leafWsAccept(args []interface{}) (interface{}, *LeafError) {
	requestID, fault := leafArgString("websocket:accept", args, 0)
	if fault != nil {
		return nil, fault
	}
	take := leafWsTakeUpgrade
	if take == nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	upgrade, fault := take(requestID)
	if fault != nil {
		return nil, fault
	}
	key, ok := leafWsHeader(upgrade.headers, "Sec-WebSocket-Key")
	if !ok {
		_ = upgrade.conn.Close()
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	reply := "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " +
		leafWsAcceptKey(key) + "\r\n\r\n"
	_ = upgrade.conn.SetWriteDeadline(time.Now().Add(leafWsTimeout))
	if err := leafWsWriteAll(upgrade.conn, []byte(reply)); err != nil {
		_ = upgrade.conn.Close()
		return nil, leafWsFromNet(err, "")
	}
	var source io.Reader = upgrade.conn
	if len(upgrade.buffered) > 0 {
		source = io.MultiReader(strings.NewReader(string(upgrade.buffered)), upgrade.conn)
	}
	sock := newLeafWsSocket(upgrade.conn, bufio.NewReader(source), false)
	return leafWsInsert(&leafWsEntry{sock: sock}), nil
}

func leafWsWriteAll(conn net.Conn, data []byte) error {
	_, err := conn.Write(data)
	return err
}

// --------------------------------------------------------------------- frames

// leafWsEncodeFrame builds one wire frame. A non-nil mask is the client
// direction: the mask bit is set, the key follows the length and the payload is
// XORed with it.
func leafWsEncodeFrame(fin bool, op byte, payload []byte, mask *[4]byte) []byte {
	n := len(payload)
	out := make([]byte, 0, 14+n)
	first := op
	if fin {
		first |= 0x80
	}
	out = append(out, first)
	var maskBit byte
	if mask != nil {
		maskBit = 0x80
	}
	switch {
	case n < 126:
		out = append(out, maskBit|byte(n))
	case n <= 0xFFFF:
		out = append(out, maskBit|126)
		out = binary.BigEndian.AppendUint16(out, uint16(n))
	default:
		out = append(out, maskBit|127)
		out = binary.BigEndian.AppendUint64(out, uint64(n))
	}
	if mask == nil {
		return append(out, payload...)
	}
	out = append(out, mask[:]...)
	for i, b := range payload {
		out = append(out, b^mask[i%4])
	}
	return out
}

type leafWsFrame struct {
	fin     bool
	op      byte
	payload []byte
}

var (
	errLeafWsProtocol = errors.New("websocket protocol violation")
	errLeafWsTooLarge = errors.New("websocket frame too large")
)

// leafWsReadFrame reads and unmasks one frame. `wantMasked` is the direction
// rule: a server reads masked frames, a client unmasked ones; anything else is
// a protocol violation, as are reserved bits, unknown opcodes, a fragmented or
// oversize control frame and a payload past the frame limit.
func leafWsReadFrame(br *bufio.Reader, wantMasked bool) (leafWsFrame, error) {
	var head [2]byte
	if _, err := io.ReadFull(br, head[:]); err != nil {
		return leafWsFrame{}, err
	}
	frame := leafWsFrame{fin: head[0]&0x80 != 0, op: head[0] & 0x0f}
	if head[0]&0x70 != 0 {
		return leafWsFrame{}, errLeafWsProtocol
	}
	switch frame.op {
	case leafWsOpContinuation, leafWsOpText, leafWsOpBinary, leafWsOpClose, leafWsOpPing, leafWsOpPong:
	default:
		return leafWsFrame{}, errLeafWsProtocol
	}
	if (head[1]&0x80 != 0) != wantMasked {
		return leafWsFrame{}, errLeafWsProtocol
	}
	short := head[1] & 0x7f
	if frame.op >= leafWsOpClose && (!frame.fin || short > 125) {
		return leafWsFrame{}, errLeafWsProtocol
	}
	length := uint64(short)
	switch short {
	case 126:
		var ext [2]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return leafWsFrame{}, err
		}
		length = uint64(binary.BigEndian.Uint16(ext[:]))
	case 127:
		var ext [8]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return leafWsFrame{}, err
		}
		length = binary.BigEndian.Uint64(ext[:])
		if length>>63 != 0 {
			return leafWsFrame{}, errLeafWsProtocol
		}
	}
	if length > leafWsMaxFrame {
		return leafWsFrame{}, errLeafWsTooLarge
	}
	var mask [4]byte
	if wantMasked {
		if _, err := io.ReadFull(br, mask[:]); err != nil {
			return leafWsFrame{}, err
		}
	}
	frame.payload = make([]byte, length)
	if _, err := io.ReadFull(br, frame.payload); err != nil {
		return leafWsFrame{}, err
	}
	if wantMasked {
		for i := range frame.payload {
			frame.payload[i] ^= mask[i%4]
		}
	}
	return frame, nil
}

// ---------------------------------------------------------------- socket state

// leafWsSocket is one finished WebSocket: the connection, its buffered reader
// and the role. `client` decides masking in both directions.
type leafWsSocket struct {
	conn   net.Conn
	br     *bufio.Reader
	client bool
	wmu    sync.Mutex
	closed bool // a close frame crossed in either direction

	fragOp byte // opcode of the data message being reassembled, 0 when none
	frag   []byte
}

func newLeafWsSocket(conn net.Conn, br *bufio.Reader, client bool) *leafWsSocket {
	return &leafWsSocket{conn: conn, br: br, client: client}
}

// writeFrame sends one final frame, masked when this end is the client.
func (s *leafWsSocket) writeFrame(op byte, payload []byte) error {
	var mask *[4]byte
	if s.client {
		var key [4]byte
		if _, err := rand.Read(key[:]); err != nil {
			return err
		}
		mask = &key
	}
	frame := leafWsEncodeFrame(true, op, payload, mask)
	s.wmu.Lock()
	defer s.wmu.Unlock()
	_ = s.conn.SetWriteDeadline(time.Now().Add(leafWsTimeout))
	return leafWsWriteAll(s.conn, frame)
}

// next returns the next complete message or control frame: reassembled text
// (validated UTF-8) and binary messages, or one close, ping or pong frame.
func (s *leafWsSocket) next() (byte, []byte, error) {
	for {
		frame, err := leafWsReadFrame(s.br, !s.client)
		if err != nil {
			return 0, nil, err
		}
		switch frame.op {
		case leafWsOpClose, leafWsOpPing, leafWsOpPong:
			return frame.op, frame.payload, nil
		case leafWsOpText, leafWsOpBinary:
			if s.fragOp != 0 {
				return 0, nil, errLeafWsProtocol
			}
			if frame.fin {
				return s.finish(frame.op, frame.payload)
			}
			s.fragOp, s.frag = frame.op, frame.payload
		default: // continuation
			if s.fragOp == 0 {
				return 0, nil, errLeafWsProtocol
			}
			if len(s.frag)+len(frame.payload) > leafWsMaxMessage {
				return 0, nil, errLeafWsTooLarge
			}
			s.frag = append(s.frag, frame.payload...)
			if frame.fin {
				op, data := s.fragOp, s.frag
				s.fragOp, s.frag = 0, nil
				return s.finish(op, data)
			}
		}
	}
}

func (s *leafWsSocket) finish(op byte, data []byte) (byte, []byte, error) {
	if op == leafWsOpText && !utf8.Valid(data) {
		return 0, nil, errLeafWsProtocol
	}
	return op, data, nil
}

// leafWsWithSocket runs f with the socket taken out of the table, then puts it
// back. The id is absent for the call, so a second caller on the same id sees
// `Closed`; a pending (unfinished) connection is `InvalidArgument`.
func leafWsWithSocket(id int64, f func(*leafWsSocket) (interface{}, *LeafError)) (interface{}, *LeafError) {
	entry := leafWsRemove(id)
	switch {
	case entry == nil:
		return nil, leafError(LeafKindClosed, "")
	case entry.sock == nil:
		leafWsPut(id, entry)
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	reply, fault := f(entry.sock)
	leafWsPut(id, entry)
	return reply, fault
}

// ---------------------------------------------------------------------- routes

func leafWsSend(route string, args []interface{}, op byte, payload func() ([]byte, *LeafError)) (interface{}, *LeafError) {
	id, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	data, fault := payload()
	if fault != nil {
		return nil, fault
	}
	return leafWsWithSocket(id, func(s *leafWsSocket) (interface{}, *LeafError) {
		if s.closed {
			return nil, leafWsIoFault()
		}
		if err := s.writeFrame(op, data); err != nil {
			return nil, leafWsIoFault()
		}
		return nil, nil
	})
}

// leafWsSendText answers `websocket:send`: one text message.
func leafWsSendText(args []interface{}) (interface{}, *LeafError) {
	const route = "websocket:send"
	return leafWsSend(route, args, leafWsOpText, func() ([]byte, *LeafError) {
		text, fault := leafArgString(route, args, 1)
		return []byte(text), fault
	})
}

// leafWsSendBytes answers `websocket:send_bytes`: one binary message from a
// bytes or text argument.
func leafWsSendBytes(args []interface{}) (interface{}, *LeafError) {
	const route = "websocket:send_bytes"
	return leafWsSend(route, args, leafWsOpBinary, func() ([]byte, *LeafError) {
		if len(args) > 1 {
			switch data := args[1].(type) {
			case []byte:
				return data, nil
			case string:
				return []byte(data), nil
			}
		}
		return nil, leafError(LeafKindInvalidArgument, "")
	})
}

func leafWsCloseFrame() map[string]interface{} {
	return map[string]interface{}{"kind": "close", "text": "", "done": true}
}

// leafWsReceive answers `websocket:receive`: the next message as a carrier. A
// text or binary message carries its kind and payload; close carries done.
// Control frames are skipped, with pings answered by pongs.
func leafWsReceive(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("websocket:receive", args, 0)
	if fault != nil {
		return nil, fault
	}
	return leafWsWithSocket(id, func(s *leafWsSocket) (interface{}, *LeafError) {
		if s.closed {
			return leafWsCloseFrame(), nil
		}
		_ = s.conn.SetReadDeadline(time.Now().Add(leafWsTimeout))
		for {
			op, data, err := s.next()
			if err != nil {
				return nil, leafWsIoFault()
			}
			switch op {
			case leafWsOpText:
				return map[string]interface{}{"kind": "text", "text": string(data), "done": false}, nil
			case leafWsOpBinary:
				return map[string]interface{}{"kind": "binary", "text": "", "bytes": data, "done": false}, nil
			case leafWsOpClose:
				if len(data) == 1 || (len(data) > 2 && !utf8.Valid(data[2:])) {
					return nil, leafWsIoFault()
				}
				s.closed = true
				// Answer the close handshake best-effort, echoing the status.
				_ = s.writeFrame(leafWsOpClose, data)
				return leafWsCloseFrame(), nil
			case leafWsOpPing:
				if err := s.writeFrame(leafWsOpPong, data); err != nil {
					return nil, leafWsIoFault()
				}
			}
		}
	})
}

// leafWsClose answers `websocket:close`: best-effort teardown. A close frame
// is sent and the connection dropped; an unknown id is not an error.
func leafWsClose(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("websocket:close", args, 0)
	if fault != nil {
		return nil, fault
	}
	entry := leafWsRemove(id)
	if entry != nil && entry.sock != nil && !entry.sock.closed {
		_ = entry.sock.writeFrame(leafWsOpClose, nil)
	}
	leafWsDrop(entry)
	return nil, nil
}
