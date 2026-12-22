package rt

import (
	"bytes"
	"crypto/tls"
	"net"
	"os"
	"strconv"
	"strings"
)

// The http server half of the leaf (crates/faber-leaf/src/http.rs): bind a
// listener, accept one request at a time, answer it whole or as a chunked
// stream, and stop. `http:accept` blocks until a request has arrived and has
// been read in full; every response closes its connection.

func init() {
	registerLeaf("http:listen", leafHttpListen)
	registerLeaf("http:listen_tls", leafHttpListenTLS)
	registerLeaf("http:accept", leafHttpAccept)
	registerLeaf("http:respond", leafHttpRespond)
	registerLeaf("http:respond_open", leafHttpRespondOpen)
	registerLeaf("http:respond_chunk", leafHttpRespondChunk)
	registerLeaf("http:respond_finish", leafHttpRespondFinish)
	registerLeaf("http:stop", leafHttpStop)
	registerLeaf("http:port", leafHttpPort)
}

// leafHttpListener is one bound listener: its request body cap and, for a TLS
// listener, the server configuration.
type leafHttpListener struct {
	ln      net.Listener
	maxBody int
	tlsCfg  *tls.Config
}

func leafHttpListenWith(route string, args []interface{}, withTLS bool) (interface{}, *LeafError) {
	port, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	if port < 0 || port > 65535 {
		return nil, leafHttpInvalid()
	}
	host, maxBody := "0.0.0.0", leafHttpDefaultMaxBody
	var certPath, keyPath string
	setMax := func(value int64) {
		maxBody = leafHttpDefaultMaxBody
		if value >= 0 {
			maxBody = int(value)
		}
	}
	if withTLS {
		if certPath, fault = leafArgString(route, args, 1); fault != nil {
			return nil, fault
		}
		if keyPath, fault = leafArgString(route, args, 2); fault != nil {
			return nil, fault
		}
		if len(args) > 3 {
			if text, ok := args[3].(string); ok {
				host = text
			}
		}
		if len(args) > 4 {
			if value, ok := leafHttpInt(args[4]); ok {
				setMax(value)
			}
		}
	} else {
		for index := 1; index <= 2 && index < len(args); index++ {
			if text, ok := args[index].(string); ok {
				host = text
			} else if value, ok := leafHttpInt(args[index]); ok {
				setMax(value)
			}
		}
	}
	ln, err := net.Listen("tcp", net.JoinHostPort(host, strconv.FormatInt(port, 10)))
	if err != nil {
		return nil, leafHttpIoFault(err, host)
	}
	listener := &leafHttpListener{ln: ln, maxBody: maxBody}
	if withTLS {
		cfg, fault := leafHttpServerTLS(certPath, keyPath)
		if fault != nil {
			_ = ln.Close()
			return nil, fault
		}
		listener.tlsCfg = cfg
	}
	return leafHttpInsert(listener), nil
}

// leafHttpListen answers `http:listen`: `[port]`, `[port, host]`,
// `[port, max_body_bytes]` or both after the port, in either order.
func leafHttpListen(args []interface{}) (interface{}, *LeafError) {
	return leafHttpListenWith("http:listen", args, false)
}

// leafHttpListenTLS answers `http:listen_tls`:
// `[port, cert_pem_path, key_pem_path, host?, max_body_bytes?]`.
func leafHttpListenTLS(args []interface{}) (interface{}, *LeafError) {
	return leafHttpListenWith("http:listen_tls", args, true)
}

func leafHttpServerTLS(certPath, keyPath string) (*tls.Config, *LeafError) {
	certPEM, err := os.ReadFile(certPath)
	if err != nil {
		return nil, leafHttpIoFault(err, certPath)
	}
	keyPEM, err := os.ReadFile(keyPath)
	if err != nil {
		return nil, leafHttpIoFault(err, keyPath)
	}
	if !bytes.Contains(certPEM, []byte("-----BEGIN CERTIFICATE-----")) ||
		!strings.Contains(string(keyPEM), "PRIVATE KEY-----") {
		return nil, leafHttpInvalid()
	}
	pair, err := tls.X509KeyPair(certPEM, keyPEM)
	if err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	return &tls.Config{Certificates: []tls.Certificate{pair}, MinVersion: tls.VersionTLS12}, nil
}

// leafHttpListenerOf looks a listener handle up.
func leafHttpListenerOf(args []interface{}, route string) (*leafHttpListener, *LeafError) {
	id, fault := leafArgInt(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	handle, ok := leafHttpPeek(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	listener, ok := handle.(*leafHttpListener)
	if !ok {
		return nil, leafHttpInvalid()
	}
	return listener, nil
}

// leafHttpAccept answers `http:accept`: it blocks for one connection, reads
// the whole request, parks the connection under a fresh request id, and
// answers `{id, connection, method, path, headers, body}`.
func leafHttpAccept(args []interface{}) (interface{}, *LeafError) {
	const route = "http:accept"
	listener, fault := leafHttpListenerOf(args, route)
	if fault != nil {
		return nil, fault
	}
	tcp, err := listener.ln.Accept()
	if err != nil {
		return nil, leafHttpIoFault(err, "")
	}
	var conn net.Conn = &leafHttpConn{Conn: tcp, timeout: leafHttpDefaultTimeout}
	if listener.tlsCfg != nil {
		conn = tls.Server(conn, listener.tlsCfg)
	}
	msg, fault := leafHttpReadMessage(conn, listener.maxBody, false, true)
	if fault != nil {
		_ = conn.Close()
		return nil, fault
	}
	connection := leafHttpNextConn.Add(1) - 1
	requestID := strconv.FormatInt(connection, 10)
	leafHttpMu.Lock()
	leafHttpRequests[requestID] = &leafHttpRequest{conn: conn, headers: msg.headers}
	leafHttpMu.Unlock()
	return map[string]interface{}{
		"id":         requestID,
		"connection": connection,
		"method":     msg.method,
		"path":       msg.target,
		"headers":    leafHttpHeadersReply(msg.headers),
		"body":       leafHttpText(msg.body),
	}, nil
}

// leafHttpRespond answers `http:respond`: `[request_id, status, headers?,
// body?]`, written whole; the connection closes after it.
func leafHttpRespond(args []interface{}) (interface{}, *LeafError) {
	const route = "http:respond"
	id, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	status, fault := leafArgInt(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	headers, fault := leafHttpHeadersAt(args, 2)
	if fault != nil {
		return nil, fault
	}
	body := leafHttpBodyAt(args, 3)
	slot, ok := leafHttpTakeRequest(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	defer slot.conn.Close()
	if err := leafHttpWriteResponse(slot.conn, status, headers, body, true, false); err != nil {
		return nil, leafHttpIoFault(err, "")
	}
	return nil, nil
}

// leafHttpRespondOpen answers `http:respond_open`: `[request_id, status,
// headers?]` writes the head of a chunked response and answers its writer.
func leafHttpRespondOpen(args []interface{}) (interface{}, *LeafError) {
	const route = "http:respond_open"
	id, fault := leafArgString(route, args, 0)
	if fault != nil {
		return nil, fault
	}
	status, fault := leafArgInt(route, args, 1)
	if fault != nil {
		return nil, fault
	}
	headers, fault := leafHttpHeadersAt(args, 2)
	if fault != nil {
		return nil, fault
	}
	slot, ok := leafHttpTakeRequest(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	if err := leafHttpWriteResponse(slot.conn, status, headers, nil, false, true); err != nil {
		_ = slot.conn.Close()
		return nil, leafHttpIoFault(err, "")
	}
	return leafHttpInsert(&leafHttpWriter{conn: slot.conn}), nil
}

func leafHttpWriteChunk(conn net.Conn, data []byte) error {
	frame := append([]byte(strconv.FormatInt(int64(len(data)), 16)+"\r\n"), data...)
	frame = append(frame, '\r', '\n')
	_, err := conn.Write(frame)
	return err
}

func leafHttpTakeWriter(id int64) (*leafHttpWriter, *LeafError) {
	handle, ok := leafHttpTake(id)
	if !ok {
		return nil, leafHttpClosed()
	}
	writer, ok := handle.(*leafHttpWriter)
	if !ok {
		leafHttpRestore(id, handle)
		return nil, leafHttpInvalid()
	}
	return writer, nil
}

// leafHttpRespondChunk answers `http:respond_chunk`: `[writer, data]` frames
// one payload as a chunk and waits while the peer is not reading.
func leafHttpRespondChunk(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:respond_chunk", args, 0)
	if fault != nil {
		return nil, fault
	}
	data := leafHttpBodyAt(args, 1)
	writer, fault := leafHttpTakeWriter(id)
	if fault != nil {
		return nil, fault
	}
	err := leafHttpWriteChunk(writer.conn, data)
	leafHttpRestore(id, writer)
	if err != nil {
		return nil, leafHttpIoFault(err, "")
	}
	return nil, nil
}

// leafHttpRespondFinish answers `http:respond_finish`: `[writer, keep_alive]`
// writes the terminating chunk and closes the connection.
func leafHttpRespondFinish(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:respond_finish", args, 0)
	if fault != nil {
		return nil, fault
	}
	writer, fault := leafHttpTakeWriter(id)
	if fault != nil {
		return nil, fault
	}
	defer writer.conn.Close()
	if err := leafHttpWriteChunk(writer.conn, nil); err != nil {
		return nil, leafHttpIoFault(err, "")
	}
	return nil, nil
}

// leafHttpStop answers `http:stop`: it releases whatever handle the id names.
// An unknown id is not a fault.
func leafHttpStop(args []interface{}) (interface{}, *LeafError) {
	id, fault := leafArgInt("http:stop", args, 0)
	if fault != nil {
		return nil, fault
	}
	if handle, ok := leafHttpTake(id); ok {
		leafHttpCloseHandle(handle)
	}
	return nil, nil
}

// leafHttpPort answers `http:port`: the port a listener is bound to.
func leafHttpPort(args []interface{}) (interface{}, *LeafError) {
	listener, fault := leafHttpListenerOf(args, "http:port")
	if fault != nil {
		return nil, fault
	}
	addr, ok := listener.ln.Addr().(*net.TCPAddr)
	if !ok {
		return nil, leafError(LeafKindIo, "")
	}
	return int64(addr.Port), nil
}

func init() {
	// The websocket leaf upgrades a pending request: it takes the request out
	// of this table, as the Rust `http::take_upgrade` does.
	leafWsTakeUpgrade = func(requestID string) (*leafWsUpgrade, *LeafError) {
		slot, ok := leafHttpTakeRequest(requestID)
		if !ok {
			return nil, leafError(LeafKindClosed, "websocket:accept")
		}
		headers := make([][2]string, 0, len(slot.headers))
		for _, header := range slot.headers {
			headers = append(headers, [2]string{header.name, header.value})
		}
		return &leafWsUpgrade{conn: slot.conn, headers: headers}, nil
	}
}
