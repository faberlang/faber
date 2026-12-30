package rt

import (
	"crypto/tls"
	"crypto/x509"
	"encoding/pem"
	"errors"
	"io"
	"io/fs"
	"net"
	"net/netip"
	"os"
	"strconv"
	"sync"
	"syscall"
	"time"
)

// Go port of the shared TCP/TLS leaf (crates/faber-leaf/src/tcp.rs): the
// fourteen `caelum:*` routes. Listener and stream handles live in a
// process-global table keyed by integer id; Norma's `Listener` and `Socket`
// carry only the id. The async routes (`auscultabit`, `nectet`, `accipiet`,
// `hauriet`, `fundet`) share their sync twin's handler.
//
// TLS is crypto/tls. A server loads one certificate chain and key from PEM
// paths; a client verifies the peer against leafTcpClientRoots (nil: the
// system roots) and the dialed host name. Handshakes are lazy, as in Rust: the
// first read or write on a TLS stream performs it.

// leafTcpTimeout bounds one blocking read or write so a stalled peer fails
// the call instead of holding the caller forever. A variable so tests can
// shorten it.
var leafTcpTimeout = 60 * time.Second

// leafTcpClientRoots is the trust anchor set for TLS clients. Nil means the
// system roots; tests install a pool holding their throwaway certificate.
var leafTcpClientRoots *x509.CertPool

const (
	// leafTcpDefaultRead is the read size when the caller gives no positive limit.
	leafTcpDefaultRead = 65_536
	// leafTcpMaxRead caps the read buffer; a read returns at most what is
	// available anyway, so an enormous limit only bounds the allocation.
	leafTcpMaxRead = 1 << 24
)

// leafTcpHandle is one entry of the handle table: a listener (with the TLS
// config when it accepts TLS) or a connected stream.
type leafTcpHandle struct {
	listener net.Listener
	tlsConf  *tls.Config
	conn     net.Conn
}

var (
	leafTcpMu     sync.Mutex
	leafTcpNextID int64 = 1
	leafTcpTable        = make(map[int64]*leafTcpHandle)
)

func init() {
	registerLeaf("caelum:ausculta", leafTcpListen)
	registerLeaf("caelum:auscultabit", leafTcpListen)
	registerLeaf("caelum:necte", leafTcpConnect)
	registerLeaf("caelum:nectet", leafTcpConnect)
	registerLeaf("caelum:accipe", leafTcpAccept)
	registerLeaf("caelum:accipiet", leafTcpAccept)
	registerLeaf("caelum:hauri", leafTcpRead)
	registerLeaf("caelum:hauriet", leafTcpRead)
	registerLeaf("caelum:funde", leafTcpWrite)
	registerLeaf("caelum:fundet", leafTcpWrite)
	registerLeaf("caelum:claude", leafTcpClose)
	registerLeaf("caelum:portus", leafTcpPort)
	registerLeaf("caelum:remotus", leafTcpRemote)
	registerLeaf("caelum:locus", leafTcpLocal)
}

func leafTcpInsert(h *leafTcpHandle) int64 {
	leafTcpMu.Lock()
	defer leafTcpMu.Unlock()
	id := leafTcpNextID
	leafTcpNextID++
	leafTcpTable[id] = h
	return id
}

func leafTcpLookup(id int64) *leafTcpHandle {
	leafTcpMu.Lock()
	defer leafTcpMu.Unlock()
	return leafTcpTable[id]
}

// leafTcpResetHandles drops every socket so a later program does not inherit
// listeners; the Go twin of the Rust leaf's reset_handles.
func leafTcpResetHandles() {
	leafTcpMu.Lock()
	table := leafTcpTable
	leafTcpTable = make(map[int64]*leafTcpHandle)
	leafTcpMu.Unlock()
	for _, h := range table {
		leafTcpCloseHandle(h)
	}
}

func leafTcpCloseHandle(h *leafTcpHandle) {
	if h.listener != nil {
		_ = h.listener.Close()
	}
	if h.conn != nil {
		_ = h.conn.Close()
	}
}

// leafTcpFault maps a network or file error onto the kind words, the Go twin
// of the Rust leaf's from_io. The path is the only text that crosses.
func leafTcpFault(err error, path string) *LeafError {
	switch {
	case errors.Is(err, fs.ErrNotExist):
		return leafError(LeafKindNotFound, path)
	case errors.Is(err, fs.ErrPermission):
		return leafError(LeafKindPermission, path)
	case errors.Is(err, syscall.EPIPE):
		// The host reports a stream the peer closed as a broken pipe.
		return leafError(LeafKindClosed, path)
	case errors.Is(err, fs.ErrExist):
		return leafError(LeafKindAlreadyExists, path)
	case errors.Is(err, syscall.EINVAL):
		return leafError(LeafKindInvalidArgument, path)
	case errors.Is(err, os.ErrDeadlineExceeded), errors.Is(err, syscall.ETIMEDOUT):
		return leafError(LeafKindTimedOut, path)
	case errors.Is(err, syscall.ECONNREFUSED):
		return leafError(LeafKindConnectionRefused, path)
	case errors.Is(err, syscall.ECONNRESET):
		return leafError(LeafKindConnectionReset, path)
	case errors.Is(err, syscall.EADDRINUSE):
		return leafError(LeafKindAddrInUse, path)
	case errors.Is(err, syscall.EISDIR):
		return leafError(LeafKindIsADirectory, path)
	case errors.Is(err, syscall.ENOTDIR):
		return leafError(LeafKindNotADirectory, path)
	case errors.Is(err, net.ErrClosed):
		return leafError(LeafKindClosed, path)
	default:
		return leafError(LeafKindIo, path)
	}
}

// leafTcpOptString reads an optional text argument: absent or non-text is none.
func leafTcpOptString(args []interface{}, i int) (string, bool) {
	if i < len(args) {
		if value, ok := args[i].(string); ok {
			return value, true
		}
	}
	return "", false
}

// leafTcpOptBool reads an optional flag: a bool, or an integer that is non-zero.
func leafTcpOptBool(args []interface{}, i int) bool {
	if i >= len(args) {
		return false
	}
	if value, ok := args[i].(bool); ok {
		return value
	}
	if value, fault := leafArgInt("caelum", args, i); fault == nil {
		return value != 0
	}
	return false
}

// leafTcpListen answers `caelum:ausculta`/`auscultabit`: bind 0.0.0.0:port
// (port 0 picks one) and answer the listener id. With a certificate and key
// path the listener accepts TLS.
func leafTcpListen(args []interface{}) (interface{}, *LeafError) {
	port, fault := leafArgInt("caelum:ausculta", args, 0)
	if fault != nil {
		return nil, fault
	}
	if port < 0 || port > 65_535 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	bindHost, ok := leafTcpOptString(args, 3)
	if !ok {
		bindHost = "0.0.0.0"
	}
	if ip, err := netip.ParseAddr(bindHost); err != nil || !ip.Is4() {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	addr := bindHost + ":" + strconv.FormatInt(port, 10)
	listener, err := net.Listen("tcp4", addr)
	if err != nil {
		return nil, leafTcpFault(err, addr)
	}
	cert, hasCert := leafTcpOptString(args, 1)
	key, hasKey := leafTcpOptString(args, 2)
	handle := &leafTcpHandle{listener: listener}
	switch {
	case hasCert && hasKey:
		conf, fault := leafTcpServerConfig(cert, key)
		if fault != nil {
			_ = listener.Close()
			return nil, fault
		}
		handle.tlsConf = conf
	case !hasCert && !hasKey:
	default:
		_ = listener.Close()
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return leafTcpInsert(handle), nil
}

// leafTcpServerConfig loads one certificate chain and private key from PEM
// paths. A file that cannot be read faults with its own path.
func leafTcpServerConfig(certPath, keyPath string) (*tls.Config, *LeafError) {
	certPEM, err := os.ReadFile(certPath)
	if err != nil {
		return nil, leafTcpFault(err, certPath)
	}
	keyPEM, err := os.ReadFile(keyPath)
	if err != nil {
		return nil, leafTcpFault(err, keyPath)
	}
	if !leafTcpHasPrivateKey(keyPEM) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	pair, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	return &tls.Config{Certificates: []tls.Certificate{pair}, MinVersion: tls.VersionTLS12}, nil
}

// leafTcpHasPrivateKey reports whether the PEM holds a PKCS#8, PKCS#1 or SEC1
// private key block, the forms the Rust leaf accepts.
func leafTcpHasPrivateKey(data []byte) bool {
	for {
		var block *pem.Block
		block, data = pem.Decode(data)
		if block == nil {
			return false
		}
		switch block.Type {
		case "PRIVATE KEY", "RSA PRIVATE KEY", "EC PRIVATE KEY":
			return true
		}
	}
}

// leafTcpValidServerName reports whether host is an IP address or a DNS name
// a TLS client may present: dot-separated labels of 1 to 63 letters, digits,
// hyphens or underscores, none starting or ending with a hyphen.
func leafTcpValidServerName(host string) bool {
	if net.ParseIP(host) != nil {
		return true
	}
	if host == "" || len(host) > 253 {
		return false
	}
	labelLen := 0
	var prev byte
	for i := 0; i < len(host); i++ {
		c := host[i]
		switch {
		case c == '.':
			if labelLen == 0 || prev == '-' {
				return false
			}
			labelLen = 0
		case c >= 'a' && c <= 'z', c >= 'A' && c <= 'Z', c >= '0' && c <= '9', c == '_':
			labelLen++
		case c == '-':
			if labelLen == 0 {
				return false
			}
			labelLen++
		default:
			return false
		}
		if labelLen > 63 {
			return false
		}
		prev = c
	}
	return labelLen > 0 && prev != '-'
}

// leafTcpConnect answers `caelum:necte`/`nectet`: connect to host:port and
// answer the stream id. With `secure` the stream speaks TLS.
func leafTcpConnect(args []interface{}) (interface{}, *LeafError) {
	host, fault := leafArgString("caelum:necte", args, 0)
	if fault != nil {
		return nil, fault
	}
	port, fault := leafArgInt("caelum:necte", args, 1)
	if fault != nil {
		return nil, fault
	}
	if port < 1 || port > 65_535 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	secure := leafTcpOptBool(args, 2)
	serverName, ok := leafTcpOptString(args, 3)
	if !ok {
		serverName = host
	}
	if secure && !leafTcpValidServerName(serverName) {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	addr := host + ":" + strconv.FormatInt(port, 10)
	conn, err := net.Dial("tcp", addr)
	if err != nil {
		return nil, leafTcpFault(err, addr)
	}
	if !secure {
		return leafTcpInsert(&leafTcpHandle{conn: conn}), nil
	}
	client := tls.Client(conn, &tls.Config{
		ServerName: serverName,
		RootCAs:    leafTcpClientRoots,
		MinVersion: tls.VersionTLS12,
	})
	return leafTcpInsert(&leafTcpHandle{conn: client}), nil
}

// leafTcpAccept answers `caelum:accipe`/`accipiet`: block for the next
// connection on a listener and answer its stream id.
func leafTcpAccept(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("caelum:accipe", args, 0)
	if fault != nil {
		return nil, fault
	}
	h := leafTcpLookup(id)
	if h == nil {
		return nil, leafError(LeafKindClosed, "")
	}
	if h.listener == nil {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	conn, err := h.listener.Accept()
	if err != nil {
		return nil, leafTcpFault(err, "")
	}
	if h.tlsConf != nil {
		conn = tls.Server(conn, h.tlsConf)
	}
	return leafTcpInsert(&leafTcpHandle{conn: conn}), nil
}

// leafTcpStream finds a connected stream: a missing id is Closed, a listener
// is an invalid argument.
func leafTcpStream(id int64) (net.Conn, *LeafError) {
	h := leafTcpLookup(id)
	if h == nil {
		return nil, leafError(LeafKindClosed, "")
	}
	if h.conn == nil {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	return h.conn, nil
}

// leafTcpRead answers `caelum:hauri`/`hauriet`: one read of up to `limit`
// bytes (65536 when absent or not positive). An empty reply is a closed peer.
func leafTcpRead(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("caelum:hauri", args, 0)
	if fault != nil {
		return nil, fault
	}
	limit := int64(leafTcpDefaultRead)
	if value, fault := leafArgInt("caelum:hauri", args, 1); fault == nil && value > 0 {
		limit = value
	}
	if limit > leafTcpMaxRead {
		limit = leafTcpMaxRead
	}
	conn, fault := leafTcpStream(id)
	if fault != nil {
		return nil, fault
	}
	_ = conn.SetReadDeadline(time.Now().Add(leafTcpTimeout))
	buf := make([]byte, limit)
	n, err := conn.Read(buf)
	if n == 0 && err != nil {
		if errors.Is(err, io.EOF) {
			return []byte{}, nil
		}
		return nil, leafTcpFault(err, "")
	}
	out := make([]byte, n)
	copy(out, buf[:n])
	return out, nil
}

// leafTcpWrite answers `caelum:funde`/`fundet`: write every byte of the data.
func leafTcpWrite(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("caelum:funde", args, 0)
	if fault != nil {
		return nil, fault
	}
	data, fault := leafArgBytes("caelum:funde", args, 1)
	if fault != nil {
		return nil, fault
	}
	conn, fault := leafTcpStream(id)
	if fault != nil {
		return nil, fault
	}
	_ = conn.SetWriteDeadline(time.Now().Add(leafTcpTimeout))
	if _, err := conn.Write(data); err != nil {
		return nil, leafTcpFault(err, "")
	}
	return nil, nil
}

// leafTcpClose answers `caelum:claude`: drop a listener or stream. An unknown
// id is not a fault; closing is best-effort teardown.
func leafTcpClose(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("caelum:claude", args, 0)
	if fault != nil {
		return nil, fault
	}
	leafTcpMu.Lock()
	h := leafTcpTable[id]
	delete(leafTcpTable, id)
	leafTcpMu.Unlock()
	if h != nil {
		leafTcpCloseHandle(h)
	}
	return nil, nil
}

// leafTcpPort answers `caelum:portus`: the port a listener is bound to.
func leafTcpPort(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("caelum:portus", args, 0)
	if fault != nil {
		return nil, fault
	}
	h := leafTcpLookup(id)
	if h == nil {
		return nil, leafError(LeafKindClosed, "")
	}
	if h.listener == nil {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	tcp, ok := h.listener.Addr().(*net.TCPAddr)
	if !ok {
		return nil, leafError(LeafKindIo, "")
	}
	return int64(tcp.Port), nil
}

func leafTcpRemote(args []interface{}) (interface{}, *LeafError) {
	return leafTcpEndpoint("caelum:remotus", args, true)
}

func leafTcpLocal(args []interface{}) (interface{}, *LeafError) {
	return leafTcpEndpoint("caelum:locus", args, false)
}

// leafTcpEndpoint answers `remotus`/`locus`: the `{host, port}` record of one
// end of a stream.
func leafTcpEndpoint(route string, args []interface{}, remote bool) (interface{}, *LeafError) {
	id, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	conn, fault := leafTcpStream(id)
	if fault != nil {
		return nil, fault
	}
	addr := conn.LocalAddr()
	if remote {
		addr = conn.RemoteAddr()
	}
	tcp, ok := addr.(*net.TCPAddr)
	if !ok {
		return nil, leafError(LeafKindIo, "")
	}
	return map[string]interface{}{
		"host": tcp.IP.String(),
		"port": int64(tcp.Port),
	}, nil
}
