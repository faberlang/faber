// Package main implements a persistent native FCH1 C and Go check worker.
//
// fch1.go implements the canonical 28-byte little-endian FCH1 wire framing,
// 8-tag binary Value codec, compact LSA/DBD routing payloads, and the corpus
// mesh protocol message schema matching crates/faber-channel-wire and
// crates/faber/src/commands/corpus/mesh/protocol.rs.
package main

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"unicode/utf8"
)

const (
	// Magic identifies Faber Channel Wire v1 frames.
	Magic = "FCH1"
	// HeaderLen is the fixed little-endian frame header size in bytes.
	HeaderLen = 28
	// MaxPayloadBytes is the hard ceiling on a single frame's payload (16 MiB).
	MaxPayloadBytes = 16 * 1024 * 1024
	// MaxRouteBytes is the hard ceiling on a single frame's UTF-8 route length.
	MaxRouteBytes = 4096
	// MaxValueDepth is the maximum nesting depth allowed when decoding Value trees.
	MaxValueDepth = 64
	// DecoderShrinkThreshold is the idle capacity ceiling retained after draining.
	DecoderShrinkThreshold = 64 * 1024

	// FlagEndStream piggybacks end-of-stream completion onto Open or Item.
	FlagEndStream uint8 = 1 << 0
	// DefaultTTL is the default hop-limit TTL for multi-hop calls.
	DefaultTTL uint8 = 128

	// ProtocolVersion is the corpus mesh wire protocol version.
	ProtocolVersion uint32 = 1
	// CoordRegisterRoute is the coordinator registration RPC route.
	CoordRegisterRoute = "corpus:coord/register"
	// CoordDrainRoute is the coordinator graceful-drain RPC route.
	CoordDrainRoute = "corpus:coord/drain"
)

// FrameKind is the wire frame discriminator at header offset 4.
type FrameKind uint8

const (
	FrameHello        FrameKind = 1
	FrameLsa          FrameKind = 2
	FrameDbd          FrameKind = 3
	FrameOpen         FrameKind = 4
	FrameSend         FrameKind = 5
	FrameItem         FrameKind = 6
	FrameDone         FrameKind = 7
	FrameError        FrameKind = 8
	FrameCancel       FrameKind = 9
	FramePing         FrameKind = 10
	FramePong         FrameKind = 11
	FrameWindowUpdate FrameKind = 12
)

// Valid reports whether k is a recognized FCH1 frame kind.
func (k FrameKind) Valid() bool {
	return k >= FrameHello && k <= FrameWindowUpdate
}

// RawFrame is a decoded FCH1 frame header with untouched payload bytes.
type RawFrame struct {
	Kind       FrameKind
	Flags      uint8
	TTL        uint8
	Hops       uint8
	ConvID     uint32
	Seq        uint32
	DeadlineMs uint32
	Route      string
	Payload    []byte
}

// NewValueFrame constructs a RawFrame carrying an encoded Value payload.
func NewValueFrame(kind FrameKind, flags, ttl uint8, convID, seq uint32, route string, val Value) RawFrame {
	return RawFrame{
		Kind:    kind,
		Flags:   flags,
		TTL:     ttl,
		ConvID:  convID,
		Seq:     seq,
		Route:   route,
		Payload: EncodeValueBytes(val),
	}
}

// DecodePayload decodes f.Payload as a dynamic binary Value.
func (f *RawFrame) DecodePayload() (Value, error) {
	return DecodeValue(f.Payload)
}

// ValueTag identifies the binary encoding variant for Value.
type ValueTag uint8

const (
	TagNil   ValueTag = 0
	TagBool  ValueTag = 1
	TagInt   ValueTag = 2
	TagStr   ValueTag = 3
	TagBytes ValueTag = 4
	TagList  ValueTag = 5
	TagMap   ValueTag = 6
	TagFloat ValueTag = 7
)

// MapEntry is a single ordered key/value pair inside a Value map.
type MapEntry struct {
	Key string
	Val Value
}

// Value is the dynamic 8-tag binary carrier matching faber_channel_wire::Value.
type Value struct {
	Tag   ValueTag
	Bool  bool
	Int   int64
	Float float64
	Str   string
	Bytes []byte
	List  []Value
	Map   []MapEntry
}

func NilValue() Value              { return Value{Tag: TagNil} }
func BoolValue(v bool) Value       { return Value{Tag: TagBool, Bool: v} }
func IntValue(v int64) Value       { return Value{Tag: TagInt, Int: v} }
func FloatValue(v float64) Value   { return Value{Tag: TagFloat, Float: v} }
func StrValue(v string) Value      { return Value{Tag: TagStr, Str: v} }
func BytesValue(v []byte) Value    { return Value{Tag: TagBytes, Bytes: v} }
func ListValue(v ...Value) Value   { return Value{Tag: TagList, List: v} }
func MapValue(v ...MapEntry) Value { return Value{Tag: TagMap, Map: v} }

// Get returns the first matching entry value in a map Value.
func (v Value) Get(key string) (Value, bool) {
	if v.Tag != TagMap {
		return Value{}, false
	}
	for _, entry := range v.Map {
		if entry.Key == key {
			return entry.Val, true
		}
	}
	return Value{}, false
}

// GetStr reads a string field from a map Value.
func (v Value) GetStr(key string) (string, bool) {
	val, ok := v.Get(key)
	if !ok || val.Tag != TagStr {
		return "", false
	}
	return val.Str, true
}

// GetInt reads an int64 field from a map Value.
func (v Value) GetInt(key string) (int64, bool) {
	val, ok := v.Get(key)
	if !ok || val.Tag != TagInt {
		return 0, false
	}
	return val.Int, true
}

// GetBool reads a bool field from a map Value.
func (v Value) GetBool(key string) (bool, bool) {
	val, ok := v.Get(key)
	if !ok || val.Tag != TagBool {
		return false, false
	}
	return val.Bool, true
}

var (
	errBadMagic        = errors.New("bad channel frame magic")
	errInvalidKind     = errors.New("invalid channel frame kind")
	errRouteTooLong    = errors.New("channel route exceeds limit")
	errPayloadTooLong  = errors.New("channel payload exceeds limit")
	errInvalidUTF8     = errors.New("invalid UTF-8 in channel frame")
	errTruncatedValue  = errors.New("truncated value payload in channel frame")
	errDepthExceeded   = errors.New("value nesting depth exceeded limit")
	errInvalidValueTag = errors.New("invalid value tag in channel frame")
	errTrailingBytes   = errors.New("trailing bytes in channel value payload")
)

func appendLenU32(out []byte, n int) []byte {
	var buf [4]byte
	if n > math.MaxUint32 {
		n = math.MaxUint32
	}
	binary.LittleEndian.PutUint32(buf[:], uint32(n))
	return append(out, buf[:]...)
}

// EncodeValue appends the binary wire encoding of val onto out.
func EncodeValue(val Value, out []byte) []byte {
	switch val.Tag {
	case TagNil:
		return append(out, byte(TagNil))
	case TagBool:
		var b byte
		if val.Bool {
			b = 1
		}
		return append(out, byte(TagBool), b)
	case TagInt:
		var buf [9]byte
		buf[0] = byte(TagInt)
		binary.LittleEndian.PutUint64(buf[1:], uint64(val.Int))
		return append(out, buf[:]...)
	case TagStr:
		out = append(out, byte(TagStr))
		out = appendLenU32(out, len(val.Str))
		return append(out, val.Str...)
	case TagBytes:
		out = append(out, byte(TagBytes))
		out = appendLenU32(out, len(val.Bytes))
		return append(out, val.Bytes...)
	case TagList:
		out = append(out, byte(TagList))
		out = appendLenU32(out, len(val.List))
		for _, item := range val.List {
			out = EncodeValue(item, out)
		}
		return out
	case TagMap:
		out = append(out, byte(TagMap))
		out = appendLenU32(out, len(val.Map))
		for _, entry := range val.Map {
			out = appendLenU32(out, len(entry.Key))
			out = append(out, entry.Key...)
			out = EncodeValue(entry.Val, out)
		}
		return out
	case TagFloat:
		var buf [9]byte
		buf[0] = byte(TagFloat)
		binary.LittleEndian.PutUint64(buf[1:], math.Float64bits(val.Float))
		return append(out, buf[:]...)
	default:
		return append(out, byte(TagNil))
	}
}

// EncodeValueBytes encodes val into a fresh slice (TagNil encodes as empty).
func EncodeValueBytes(val Value) []byte {
	if val.Tag == TagNil {
		return nil
	}
	return EncodeValue(val, make([]byte, 0, 64))
}

func readBytes(src []byte, pos *int, n int) ([]byte, error) {
	if n < 0 || n > len(src)-*pos {
		return nil, errTruncatedValue
	}
	out := src[*pos : *pos+n]
	*pos += n
	return out, nil
}

func readU32(src []byte, pos *int) (uint32, error) {
	raw, err := readBytes(src, pos, 4)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint32(raw), nil
}

func readU64(src []byte, pos *int) (uint64, error) {
	raw, err := readBytes(src, pos, 8)
	if err != nil {
		return 0, err
	}
	return binary.LittleEndian.Uint64(raw), nil
}

func decodeValueAt(src []byte, pos *int, depth int) (Value, error) {
	if depth > MaxValueDepth {
		return Value{}, errDepthExceeded
	}
	tb, err := readBytes(src, pos, 1)
	if err != nil {
		return Value{}, err
	}
	switch ValueTag(tb[0]) {
	case TagNil:
		return NilValue(), nil
	case TagBool:
		b, err := readBytes(src, pos, 1)
		if err != nil {
			return Value{}, err
		}
		return BoolValue(b[0] != 0), nil
	case TagInt:
		u, err := readU64(src, pos)
		if err != nil {
			return Value{}, err
		}
		return IntValue(int64(u)), nil
	case TagStr:
		n, err := readU32(src, pos)
		if err != nil {
			return Value{}, err
		}
		raw, err := readBytes(src, pos, int(n))
		if err != nil {
			return Value{}, err
		}
		if !utf8.Valid(raw) {
			return Value{}, errInvalidUTF8
		}
		return StrValue(string(raw)), nil
	case TagBytes:
		n, err := readU32(src, pos)
		if err != nil {
			return Value{}, err
		}
		raw, err := readBytes(src, pos, int(n))
		if err != nil {
			return Value{}, err
		}
		cp := make([]byte, len(raw))
		copy(cp, raw)
		return BytesValue(cp), nil
	case TagList:
		count, err := readU32(src, pos)
		if err != nil {
			return Value{}, err
		}
		capHint := int(count)
		if capHint > 1024 {
			capHint = 1024
		}
		items := make([]Value, 0, capHint)
		for i := uint32(0); i < count; i++ {
			item, err := decodeValueAt(src, pos, depth+1)
			if err != nil {
				return Value{}, err
			}
			items = append(items, item)
		}
		return Value{Tag: TagList, List: items}, nil
	case TagMap:
		count, err := readU32(src, pos)
		if err != nil {
			return Value{}, err
		}
		capHint := int(count)
		if capHint > 256 {
			capHint = 256
		}
		entries := make([]MapEntry, 0, capHint)
		for i := uint32(0); i < count; i++ {
			klen, err := readU32(src, pos)
			if err != nil {
				return Value{}, err
			}
			kraw, err := readBytes(src, pos, int(klen))
			if err != nil {
				return Value{}, err
			}
			if !utf8.Valid(kraw) {
				return Value{}, errInvalidUTF8
			}
			val, err := decodeValueAt(src, pos, depth+1)
			if err != nil {
				return Value{}, err
			}
			entries = append(entries, MapEntry{Key: string(kraw), Val: val})
		}
		return Value{Tag: TagMap, Map: entries}, nil
	case TagFloat:
		u, err := readU64(src, pos)
		if err != nil {
			return Value{}, err
		}
		return FloatValue(math.Float64frombits(u)), nil
	default:
		return Value{}, fmt.Errorf("%w: %d", errInvalidValueTag, tb[0])
	}
}

// DecodeValue decodes a complete binary Value payload (empty slice decodes to Nil).
func DecodeValue(src []byte) (Value, error) {
	if len(src) == 0 {
		return NilValue(), nil
	}
	pos := 0
	val, err := decodeValueAt(src, &pos, 0)
	if err != nil {
		return Value{}, err
	}
	if pos != len(src) {
		return Value{}, errTrailingBytes
	}
	return val, nil
}

// EncodeWindowUpdate encodes a 4-byte little-endian WindowUpdate credit payload.
func EncodeWindowUpdate(creditBytes uint32) []byte {
	out := make([]byte, 4)
	binary.LittleEndian.PutUint32(out, creditBytes)
	return out
}

// DecodeWindowUpdate decodes a WindowUpdate credit payload.
func DecodeWindowUpdate(payload []byte) (uint32, bool) {
	if len(payload) != 4 {
		return 0, false
	}
	return binary.LittleEndian.Uint32(payload), true
}

// EncodeFrame appends frame encoded with the 28-byte FCH1 header onto out.
func EncodeFrame(frame RawFrame, out []byte) ([]byte, error) {
	if !frame.Kind.Valid() {
		return nil, fmt.Errorf("%w: %d", errInvalidKind, frame.Kind)
	}
	if len(frame.Route) > MaxRouteBytes {
		return nil, fmt.Errorf("%w: %d", errRouteTooLong, len(frame.Route))
	}
	if len(frame.Payload) > MaxPayloadBytes {
		return nil, fmt.Errorf("%w: %d", errPayloadTooLong, len(frame.Payload))
	}
	if !utf8.ValidString(frame.Route) {
		return nil, errInvalidUTF8
	}
	var hdr [HeaderLen]byte
	copy(hdr[0:4], Magic)
	hdr[4] = byte(frame.Kind)
	hdr[5] = frame.Flags
	hdr[6] = frame.TTL
	hdr[7] = frame.Hops
	binary.LittleEndian.PutUint32(hdr[8:12], frame.ConvID)
	binary.LittleEndian.PutUint32(hdr[12:16], frame.Seq)
	binary.LittleEndian.PutUint32(hdr[16:20], frame.DeadlineMs)
	binary.LittleEndian.PutUint16(hdr[20:22], uint16(len(frame.Route)))
	binary.LittleEndian.PutUint16(hdr[22:24], 0)
	binary.LittleEndian.PutUint32(hdr[24:28], uint32(len(frame.Payload)))

	out = append(out, hdr[:]...)
	out = append(out, frame.Route...)
	out = append(out, frame.Payload...)
	return out, nil
}

// FrameDecoder incrementally decodes FCH1 frames and shrinks idle buffers.
type FrameDecoder struct {
	buf  []byte
	head int
}

// Push appends stream bytes into the decoder buffer.
func (d *FrameDecoder) Push(data []byte) {
	if d.head > 0 && d.head == len(d.buf) {
		d.buf = d.buf[:0]
		d.head = 0
	}
	d.buf = append(d.buf, data...)
}

// Cap returns the internal buffer capacity.
func (d *FrameDecoder) Cap() int {
	return cap(d.buf)
}

// NextFrame returns the next complete frame, or (zero, false, nil) if incomplete.
func (d *FrameDecoder) NextFrame() (RawFrame, bool, error) {
	avail := d.buf[d.head:]
	if len(avail) < HeaderLen {
		return RawFrame{}, false, nil
	}
	if string(avail[0:4]) != Magic {
		return RawFrame{}, false, fmt.Errorf("%w: %q", errBadMagic, avail[0:4])
	}
	kind := FrameKind(avail[4])
	if !kind.Valid() {
		return RawFrame{}, false, fmt.Errorf("%w: %d", errInvalidKind, avail[4])
	}
	flags := avail[5]
	ttl := avail[6]
	hops := avail[7]
	convID := binary.LittleEndian.Uint32(avail[8:12])
	seq := binary.LittleEndian.Uint32(avail[12:16])
	deadlineMs := binary.LittleEndian.Uint32(avail[16:20])
	routeLen := int(binary.LittleEndian.Uint16(avail[20:22]))
	if routeLen > MaxRouteBytes {
		return RawFrame{}, false, fmt.Errorf("%w: %d", errRouteTooLong, routeLen)
	}
	payloadLen := uint64(binary.LittleEndian.Uint32(avail[24:28]))
	if payloadLen > MaxPayloadBytes {
		return RawFrame{}, false, fmt.Errorf("%w: %d", errPayloadTooLong, payloadLen)
	}
	routeEnd := HeaderLen + routeLen
	total := routeEnd + int(payloadLen)
	if len(avail) < total {
		return RawFrame{}, false, nil
	}
	routeBytes := avail[HeaderLen:routeEnd]
	if !utf8.Valid(routeBytes) {
		return RawFrame{}, false, errInvalidUTF8
	}
	route := string(routeBytes)
	var payload []byte
	if payloadLen > 0 {
		payload = make([]byte, payloadLen)
		copy(payload, avail[routeEnd:total])
	}

	d.head += total
	if d.head == len(d.buf) {
		d.head = 0
		if cap(d.buf) > DecoderShrinkThreshold {
			d.buf = make([]byte, 0, DecoderShrinkThreshold)
		} else {
			d.buf = d.buf[:0]
		}
	} else if d.head >= DecoderShrinkThreshold {
		rem := copy(d.buf, d.buf[d.head:])
		d.buf = d.buf[:rem]
		d.head = 0
	}

	return RawFrame{
		Kind:       kind,
		Flags:      flags,
		TTL:        ttl,
		Hops:       hops,
		ConvID:     convID,
		Seq:        seq,
		DeadlineMs: deadlineMs,
		Route:      route,
		Payload:    payload,
	}, true, nil
}

// LsaData is a decoded Link-State Advertisement payload.
type LsaData struct {
	Origin      uint16
	Incarnation uint64
	Seq         uint64
	Neighbors   []uint16
	Routes      []string
	Endpoints   []string
}

var endpointTrailer = []byte{'E', 'P', 1}

// EncodeLsa encodes a compact Link-State Advertisement without endpoint trailer.
func EncodeLsa(origin uint16, incarnation, seq uint64, neighbors []uint16, routes []string) []byte {
	out := make([]byte, 0, 22+len(neighbors)*2+len(routes)*24)
	var tmp [8]byte
	binary.LittleEndian.PutUint16(tmp[:2], origin)
	out = append(out, tmp[:2]...)
	binary.LittleEndian.PutUint64(tmp[:8], incarnation)
	out = append(out, tmp[:8]...)
	binary.LittleEndian.PutUint64(tmp[:8], seq)
	out = append(out, tmp[:8]...)
	nc := len(neighbors)
	if nc > math.MaxUint16 {
		nc = math.MaxUint16
	}
	binary.LittleEndian.PutUint16(tmp[:2], uint16(nc))
	out = append(out, tmp[:2]...)
	for i := 0; i < nc; i++ {
		binary.LittleEndian.PutUint16(tmp[:2], neighbors[i])
		out = append(out, tmp[:2]...)
	}
	rc := len(routes)
	if rc > math.MaxUint16 {
		rc = math.MaxUint16
	}
	binary.LittleEndian.PutUint16(tmp[:2], uint16(rc))
	out = append(out, tmp[:2]...)
	for i := 0; i < rc; i++ {
		rb := routes[i]
		rlen := len(rb)
		if rlen > math.MaxUint16 {
			rlen = math.MaxUint16
		}
		binary.LittleEndian.PutUint16(tmp[:2], uint16(rlen))
		out = append(out, tmp[:2]...)
		out = append(out, rb[:rlen]...)
	}
	return out
}

// DecodeLsa decodes an LSA payload with an optional EP v1 endpoint trailer.
func DecodeLsa(payload []byte) (LsaData, bool) {
	pos := 0
	if len(payload) < 22 {
		return LsaData{}, false
	}
	origin := binary.LittleEndian.Uint16(payload[pos : pos+2])
	pos += 2
	inc := binary.LittleEndian.Uint64(payload[pos : pos+8])
	pos += 8
	seq := binary.LittleEndian.Uint64(payload[pos : pos+8])
	pos += 8
	nbrCount := int(binary.LittleEndian.Uint16(payload[pos : pos+2]))
	pos += 2
	if len(payload)-pos < nbrCount*2+2 {
		return LsaData{}, false
	}
	nbrs := make([]uint16, nbrCount)
	for i := 0; i < nbrCount; i++ {
		nbrs[i] = binary.LittleEndian.Uint16(payload[pos : pos+2])
		pos += 2
	}
	routeCount := int(binary.LittleEndian.Uint16(payload[pos : pos+2]))
	pos += 2
	routes := make([]string, 0, routeCount)
	for i := 0; i < routeCount; i++ {
		if len(payload)-pos < 2 {
			return LsaData{}, false
		}
		rlen := int(binary.LittleEndian.Uint16(payload[pos : pos+2]))
		pos += 2
		if len(payload)-pos < rlen || !utf8.Valid(payload[pos:pos+rlen]) {
			return LsaData{}, false
		}
		routes = append(routes, string(payload[pos:pos+rlen]))
		pos += rlen
	}
	var endpoints []string
	if pos < len(payload) {
		if len(payload)-pos < 4 || payload[pos] != 'E' || payload[pos+1] != 'P' || payload[pos+2] != 1 {
			return LsaData{}, false
		}
		pos += 3
		ec := int(payload[pos])
		pos++
		endpoints = make([]string, 0, ec)
		for i := 0; i < ec; i++ {
			if len(payload)-pos < 2 {
				return LsaData{}, false
			}
			elen := int(binary.LittleEndian.Uint16(payload[pos : pos+2]))
			pos += 2
			if len(payload)-pos < elen || !utf8.Valid(payload[pos:pos+elen]) {
				return LsaData{}, false
			}
			endpoints = append(endpoints, string(payload[pos:pos+elen]))
			pos += elen
		}
		if pos != len(payload) {
			return LsaData{}, false
		}
	}
	return LsaData{
		Origin:      origin,
		Incarnation: inc,
		Seq:         seq,
		Neighbors:   nbrs,
		Routes:      routes,
		Endpoints:   endpoints,
	}, true
}

// DbdEntry is one entry in a Link-State Database Description summary.
type DbdEntry struct {
	Origin       uint16
	Incarnation  uint64
	Seq          uint64
	HasEndpoints bool
}

// EncodeDbdSummary encodes a legacy DBD summary payload.
func EncodeDbdSummary(entries []DbdEntry) []byte {
	count := len(entries)
	if count > math.MaxUint16 {
		count = math.MaxUint16
	}
	out := make([]byte, 2+count*18)
	binary.LittleEndian.PutUint16(out[0:2], uint16(count))
	pos := 2
	for i := 0; i < count; i++ {
		e := entries[i]
		binary.LittleEndian.PutUint16(out[pos:pos+2], e.Origin)
		binary.LittleEndian.PutUint64(out[pos+2:pos+10], e.Incarnation)
		binary.LittleEndian.PutUint64(out[pos+10:pos+18], e.Seq)
		pos += 18
	}
	return out
}

// EncodeEndpointDbd encodes a DBD summary with an optional EP v1 bitmap trailer.
func EncodeEndpointDbd(entries []DbdEntry) []byte {
	out := EncodeDbdSummary(entries)
	count := len(entries)
	if count > math.MaxUint16 {
		count = math.MaxUint16
	}
	anyEP := false
	for i := 0; i < count; i++ {
		if entries[i].HasEndpoints {
			anyEP = true
			break
		}
	}
	if !anyEP {
		return out
	}
	bitmapLen := (count + 7) / 8
	bitmap := make([]byte, bitmapLen)
	for i := 0; i < count; i++ {
		if entries[i].HasEndpoints {
			bitmap[i/8] |= 1 << (uint(i) % 8)
		}
	}
	out = append(out, endpointTrailer...)
	out = append(out, bitmap...)
	return out
}

// DecodeDbdSummary decodes a DBD summary with or without the EP v1 bitmap trailer.
func DecodeDbdSummary(payload []byte) ([]DbdEntry, bool) {
	if len(payload) < 2 {
		return nil, false
	}
	count := int(binary.LittleEndian.Uint16(payload[0:2]))
	bodyLen := 2 + count*18
	if len(payload) < bodyLen {
		return nil, false
	}
	entries := make([]DbdEntry, count)
	pos := 2
	for i := 0; i < count; i++ {
		entries[i] = DbdEntry{
			Origin:      binary.LittleEndian.Uint16(payload[pos : pos+2]),
			Incarnation: binary.LittleEndian.Uint64(payload[pos+2 : pos+10]),
			Seq:         binary.LittleEndian.Uint64(payload[pos+10 : pos+18]),
		}
		pos += 18
	}
	if pos < len(payload) {
		bitmapLen := (count + 7) / 8
		if len(payload)-pos != 3+bitmapLen || payload[pos] != 'E' || payload[pos+1] != 'P' || payload[pos+2] != 1 {
			return nil, false
		}
		bitmap := payload[pos+3:]
		for i := 0; i < count; i++ {
			if bitmap[i/8]&(1<<(uint(i)%8)) != 0 {
				entries[i].HasEndpoints = true
			}
		}
	}
	return entries, true
}

// ---- Corpus mesh protocol schema (crates/faber/src/commands/corpus/mesh/protocol.rs) ----

func WorkerRoute(id string) string        { return "corpus:w/" + id }
func CompileWorkerRoute(id string) string { return "corpus:compile/" + id }

// ValidateWorkerID matches protocol::validate_worker_id.
func ValidateWorkerID(id string) error {
	if id == "" {
		return errors.New("invalid worker_id: must not be empty")
	}
	if len(id) > 128 {
		return errors.New("invalid worker_id: exceeds 128 bytes")
	}
	for i := 0; i < len(id); i++ {
		b := id[i]
		ok := (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9') || b == '-' || b == '_' || b == '.'
		if !ok {
			return fmt.Errorf("invalid worker_id %q: contains disallowed characters", id)
		}
	}
	return nil
}

// ArtifactContent carries either UTF-8 text or raw bytes on the wire.
type ArtifactContent struct {
	IsBytes bool
	Text    string
	Bytes   []byte
}

func TextContent(s string) ArtifactContent  { return ArtifactContent{Text: s} }
func BytesContent(b []byte) ArtifactContent { return ArtifactContent{IsBytes: true, Bytes: b} }

func (c ArtifactContent) RawBytes() []byte {
	if c.IsBytes {
		return c.Bytes
	}
	return []byte(c.Text)
}

func (c ArtifactContent) ByteLen() int {
	if c.IsBytes {
		return len(c.Bytes)
	}
	return len(c.Text)
}

func (c ArtifactContent) Encode() (Value, error) {
	if c.ByteLen() > MaxPayloadBytes {
		return Value{}, fmt.Errorf("artifact exceeds MAX_WIRE_PAYLOAD_BYTES (%d > %d)", c.ByteLen(), MaxPayloadBytes)
	}
	if c.IsBytes {
		return BytesValue(c.Bytes), nil
	}
	return StrValue(c.Text), nil
}

func decodeArtifactContent(field string, v Value) (ArtifactContent, error) {
	switch v.Tag {
	case TagStr:
		if len(v.Str) > MaxPayloadBytes {
			return ArtifactContent{}, fmt.Errorf("%s exceeds MAX_WIRE_PAYLOAD_BYTES", field)
		}
		return TextContent(v.Str), nil
	case TagBytes:
		if len(v.Bytes) > MaxPayloadBytes {
			return ArtifactContent{}, fmt.Errorf("%s exceeds MAX_WIRE_PAYLOAD_BYTES", field)
		}
		return BytesContent(v.Bytes), nil
	default:
		return ArtifactContent{}, fmt.Errorf("%s expected str or bytes", field)
	}
}

type ArtifactFile struct {
	Path    string
	Content ArtifactContent
}

func (f ArtifactFile) Encode() (Value, error) {
	if f.Path == "" {
		return Value{}, errors.New("ArtifactFile.path must not be empty")
	}
	content, err := f.Content.Encode()
	if err != nil {
		return Value{}, err
	}
	return MapValue(
		MapEntry{Key: "path", Val: StrValue(f.Path)},
		MapEntry{Key: "content", Val: content},
	), nil
}

func decodeArtifactFile(v Value) (ArtifactFile, error) {
	if v.Tag != TagMap {
		return ArtifactFile{}, errors.New("invalid ArtifactFile shape")
	}
	path, err := reqStr(v, "ArtifactFile", "path")
	if err != nil {
		return ArtifactFile{}, err
	}
	if path == "" {
		return ArtifactFile{}, errors.New("ArtifactFile.path must not be empty")
	}
	cv, ok := v.Get("content")
	if !ok {
		return ArtifactFile{}, errors.New("missing content in ArtifactFile")
	}
	content, err := decodeArtifactContent("content", cv)
	if err != nil {
		return ArtifactFile{}, err
	}
	return ArtifactFile{Path: path, Content: content}, nil
}

type TargetCapability struct {
	Target          string
	Tiers           []string
	ToolchainID     string
	MaxPayloadBytes uint64
}

func (c TargetCapability) Validate() error {
	if c.Target == "" {
		return errors.New("field `target` must not be empty")
	}
	if c.ToolchainID == "" {
		return errors.New("field `toolchain_id` must not be empty")
	}
	if len(c.Tiers) == 0 {
		return errors.New("field `tiers` must not be empty")
	}
	for _, t := range c.Tiers {
		if t != "check" && t != "run" {
			return fmt.Errorf("invalid %q for `tier`", t)
		}
	}
	if c.MaxPayloadBytes == 0 || c.MaxPayloadBytes > MaxPayloadBytes {
		return fmt.Errorf("max_payload_bytes out of range: %d", c.MaxPayloadBytes)
	}
	return nil
}

func (c TargetCapability) Encode() (Value, error) {
	if err := c.Validate(); err != nil {
		return Value{}, err
	}
	tiers := make([]Value, len(c.Tiers))
	for i, t := range c.Tiers {
		tiers[i] = StrValue(t)
	}
	return MapValue(
		MapEntry{Key: "target", Val: StrValue(c.Target)},
		MapEntry{Key: "tiers", Val: Value{Tag: TagList, List: tiers}},
		MapEntry{Key: "toolchain_id", Val: StrValue(c.ToolchainID)},
		MapEntry{Key: "max_payload_bytes", Val: IntValue(int64(c.MaxPayloadBytes))},
	), nil
}

func decodeTargetCapability(v Value) (TargetCapability, error) {
	if v.Tag != TagMap {
		return TargetCapability{}, errors.New("invalid TargetCapability shape")
	}
	target, err := reqStr(v, "TargetCapability", "target")
	if err != nil {
		return TargetCapability{}, err
	}
	tiers, err := reqStrList(v, "TargetCapability", "tiers")
	if err != nil {
		return TargetCapability{}, err
	}
	toolchainID, err := reqStr(v, "TargetCapability", "toolchain_id")
	if err != nil {
		return TargetCapability{}, err
	}
	maxPayload, err := reqUint64(v, "TargetCapability", "max_payload_bytes")
	if err != nil {
		return TargetCapability{}, err
	}
	cap := TargetCapability{
		Target:          target,
		Tiers:           tiers,
		ToolchainID:     toolchainID,
		MaxPayloadBytes: maxPayload,
	}
	if err := cap.Validate(); err != nil {
		return TargetCapability{}, err
	}
	return cap, nil
}

type RegisterRequest struct {
	ProtocolVersion  uint32
	WorkerID         string
	NodeID           string
	Route            string
	Kind             string
	Slots            uint32
	MaxInflightBytes uint64
	Capabilities     []TargetCapability
}

func (r RegisterRequest) Validate() error {
	if r.ProtocolVersion != ProtocolVersion {
		return fmt.Errorf("unsupported version %d (expected %d)", r.ProtocolVersion, ProtocolVersion)
	}
	if err := ValidateWorkerID(r.WorkerID); err != nil {
		return err
	}
	if r.NodeID == "" {
		return errors.New("field `node_id` must not be empty")
	}
	if len(r.Route) > MaxRouteBytes {
		return fmt.Errorf("route exceeds MAX_ROUTE_BYTES: %d", len(r.Route))
	}
	var expected string
	switch r.Kind {
	case "target":
		expected = WorkerRoute(r.WorkerID)
	case "compile":
		expected = CompileWorkerRoute(r.WorkerID)
	default:
		return fmt.Errorf("invalid %q for `kind`", r.Kind)
	}
	if r.Route != expected {
		return fmt.Errorf("invalid route %q: expected %q", r.Route, expected)
	}
	if r.Slots == 0 {
		return errors.New("slots must be > 0")
	}
	if r.MaxInflightBytes == 0 {
		return errors.New("max_inflight_bytes must be > 0")
	}
	for _, c := range r.Capabilities {
		if err := c.Validate(); err != nil {
			return err
		}
	}
	return nil
}

func (r RegisterRequest) Encode() (Value, error) {
	if err := r.Validate(); err != nil {
		return Value{}, err
	}
	caps := make([]Value, len(r.Capabilities))
	for i, c := range r.Capabilities {
		enc, err := c.Encode()
		if err != nil {
			return Value{}, err
		}
		caps[i] = enc
	}
	return MapValue(
		MapEntry{Key: "protocol_version", Val: IntValue(int64(r.ProtocolVersion))},
		MapEntry{Key: "worker_id", Val: StrValue(r.WorkerID)},
		MapEntry{Key: "node_id", Val: StrValue(r.NodeID)},
		MapEntry{Key: "route", Val: StrValue(r.Route)},
		MapEntry{Key: "kind", Val: StrValue(r.Kind)},
		MapEntry{Key: "slots", Val: IntValue(int64(r.Slots))},
		MapEntry{Key: "max_inflight_bytes", Val: IntValue(int64(r.MaxInflightBytes))},
		MapEntry{Key: "capabilities", Val: Value{Tag: TagList, List: caps}},
	), nil
}

func DecodeRegisterRequest(v Value) (RegisterRequest, error) {
	if v.Tag != TagMap {
		return RegisterRequest{}, errors.New("invalid RegisterRequest shape")
	}
	pv, err := reqUint64(v, "RegisterRequest", "protocol_version")
	if err != nil || pv > math.MaxUint32 {
		return RegisterRequest{}, fmt.Errorf("invalid protocol_version: %v", err)
	}
	workerID, err := reqStr(v, "RegisterRequest", "worker_id")
	if err != nil {
		return RegisterRequest{}, err
	}
	nodeID, err := reqStr(v, "RegisterRequest", "node_id")
	if err != nil {
		return RegisterRequest{}, err
	}
	route, err := reqStr(v, "RegisterRequest", "route")
	if err != nil {
		return RegisterRequest{}, err
	}
	kind, err := reqStr(v, "RegisterRequest", "kind")
	if err != nil {
		return RegisterRequest{}, err
	}
	slots, err := reqUint64(v, "RegisterRequest", "slots")
	if err != nil || slots > math.MaxUint32 {
		return RegisterRequest{}, fmt.Errorf("invalid slots: %v", err)
	}
	maxInflight, err := reqUint64(v, "RegisterRequest", "max_inflight_bytes")
	if err != nil {
		return RegisterRequest{}, err
	}
	capsVal, ok := v.Get("capabilities")
	if !ok || capsVal.Tag != TagList {
		return RegisterRequest{}, errors.New("missing or invalid capabilities in RegisterRequest")
	}
	caps := make([]TargetCapability, len(capsVal.List))
	for i, item := range capsVal.List {
		c, err := decodeTargetCapability(item)
		if err != nil {
			return RegisterRequest{}, err
		}
		caps[i] = c
	}
	req := RegisterRequest{
		ProtocolVersion:  uint32(pv),
		WorkerID:         workerID,
		NodeID:           nodeID,
		Route:            route,
		Kind:             kind,
		Slots:            uint32(slots),
		MaxInflightBytes: maxInflight,
		Capabilities:     caps,
	}
	if err := req.Validate(); err != nil {
		return RegisterRequest{}, err
	}
	return req, nil
}

type RegisterAck struct {
	Accepted bool
	Reason   *string
}

func (a RegisterAck) Encode() Value {
	return MapValue(
		MapEntry{Key: "accepted", Val: BoolValue(a.Accepted)},
		MapEntry{Key: "reason", Val: optStrValue(a.Reason)},
	)
}

func DecodeRegisterAck(v Value) (RegisterAck, error) {
	if v.Tag != TagMap {
		return RegisterAck{}, errors.New("invalid RegisterAck shape")
	}
	acc, ok := v.GetBool("accepted")
	if !ok {
		return RegisterAck{}, errors.New("missing or invalid `accepted` in RegisterAck")
	}
	reason, err := optStr(v, "RegisterAck", "reason")
	if err != nil {
		return RegisterAck{}, err
	}
	return RegisterAck{Accepted: acc, Reason: reason}, nil
}

type DrainNotice struct {
	WorkerID string
	Reason   string
}

func (d DrainNotice) Encode() (Value, error) {
	if err := ValidateWorkerID(d.WorkerID); err != nil {
		return Value{}, err
	}
	return MapValue(
		MapEntry{Key: "worker_id", Val: StrValue(d.WorkerID)},
		MapEntry{Key: "reason", Val: StrValue(d.Reason)},
	), nil
}

func DecodeDrainNotice(v Value) (DrainNotice, error) {
	if v.Tag != TagMap {
		return DrainNotice{}, errors.New("invalid DrainNotice shape")
	}
	workerID, err := reqStr(v, "DrainNotice", "worker_id")
	if err != nil {
		return DrainNotice{}, err
	}
	if err := ValidateWorkerID(workerID); err != nil {
		return DrainNotice{}, err
	}
	reason, err := reqStr(v, "DrainNotice", "reason")
	if err != nil {
		return DrainNotice{}, err
	}
	return DrainNotice{WorkerID: workerID, Reason: reason}, nil
}

type TargetJobRequest struct {
	JobID     string
	CaseID    string
	Target    string
	Tier      string
	Entry     string
	Files     []ArtifactFile
	Args      []string
	Stdin     *ArtifactContent
	TimeoutMs uint64
}

func (r TargetJobRequest) Encode() (Value, error) {
	if r.JobID == "" || r.CaseID == "" || r.Target == "" {
		return Value{}, errors.New("job_id, case_id, and target must not be empty")
	}
	if r.Tier != "check" && r.Tier != "run" {
		return Value{}, fmt.Errorf("invalid tier %q", r.Tier)
	}
	totalFiles := 0
	files := make([]Value, len(r.Files))
	for i, f := range r.Files {
		totalFiles += f.Content.ByteLen()
		if totalFiles > MaxPayloadBytes {
			return Value{}, errors.New("files exceed MAX_WIRE_PAYLOAD_BYTES")
		}
		enc, err := f.Encode()
		if err != nil {
			return Value{}, err
		}
		files[i] = enc
	}
	args := make([]Value, len(r.Args))
	for i, a := range r.Args {
		args[i] = StrValue(a)
	}
	stdinVal := NilValue()
	if r.Stdin != nil {
		sv, err := r.Stdin.Encode()
		if err != nil {
			return Value{}, err
		}
		stdinVal = sv
	}
	return MapValue(
		MapEntry{Key: "job_id", Val: StrValue(r.JobID)},
		MapEntry{Key: "case_id", Val: StrValue(r.CaseID)},
		MapEntry{Key: "target", Val: StrValue(r.Target)},
		MapEntry{Key: "tier", Val: StrValue(r.Tier)},
		MapEntry{Key: "entry", Val: StrValue(r.Entry)},
		MapEntry{Key: "files", Val: Value{Tag: TagList, List: files}},
		MapEntry{Key: "args", Val: Value{Tag: TagList, List: args}},
		MapEntry{Key: "stdin", Val: stdinVal},
		MapEntry{Key: "timeout_ms", Val: IntValue(int64(r.TimeoutMs))},
	), nil
}

func DecodeTargetJobRequest(v Value) (TargetJobRequest, error) {
	if v.Tag != TagMap {
		return TargetJobRequest{}, errors.New("invalid TargetJobRequest shape")
	}
	jobID, err := reqStr(v, "TargetJobRequest", "job_id")
	if err != nil {
		return TargetJobRequest{}, err
	}
	caseID, err := reqStr(v, "TargetJobRequest", "case_id")
	if err != nil {
		return TargetJobRequest{}, err
	}
	target, err := reqStr(v, "TargetJobRequest", "target")
	if err != nil {
		return TargetJobRequest{}, err
	}
	tier, err := reqStr(v, "TargetJobRequest", "tier")
	if err != nil {
		return TargetJobRequest{}, err
	}
	if tier != "check" && tier != "run" {
		return TargetJobRequest{}, fmt.Errorf("invalid %q for `tier`", tier)
	}
	entry, err := reqStr(v, "TargetJobRequest", "entry")
	if err != nil {
		return TargetJobRequest{}, err
	}
	if jobID == "" || caseID == "" || target == "" {
		return TargetJobRequest{}, errors.New("job_id, case_id, and target must not be empty")
	}
	filesVal, ok := v.Get("files")
	if !ok || filesVal.Tag != TagList {
		return TargetJobRequest{}, errors.New("missing or invalid `files` in TargetJobRequest")
	}
	files := make([]ArtifactFile, len(filesVal.List))
	totalFiles := 0
	for i, item := range filesVal.List {
		f, err := decodeArtifactFile(item)
		if err != nil {
			return TargetJobRequest{}, err
		}
		totalFiles += f.Content.ByteLen()
		if totalFiles > MaxPayloadBytes {
			return TargetJobRequest{}, errors.New("files exceed MAX_WIRE_PAYLOAD_BYTES")
		}
		files[i] = f
	}
	args, err := reqStrList(v, "TargetJobRequest", "args")
	if err != nil {
		return TargetJobRequest{}, err
	}
	stdinVal, ok := v.Get("stdin")
	if !ok {
		return TargetJobRequest{}, errors.New("missing `stdin` in TargetJobRequest")
	}
	var stdin *ArtifactContent
	if stdinVal.Tag != TagNil {
		sc, err := decodeArtifactContent("stdin", stdinVal)
		if err != nil {
			return TargetJobRequest{}, err
		}
		stdin = &sc
	}
	timeoutMs, err := reqUint64(v, "TargetJobRequest", "timeout_ms")
	if err != nil {
		return TargetJobRequest{}, err
	}
	return TargetJobRequest{
		JobID:     jobID,
		CaseID:    caseID,
		Target:    target,
		Tier:      tier,
		Entry:     entry,
		Files:     files,
		Args:      args,
		Stdin:     stdin,
		TimeoutMs: timeoutMs,
	}, nil
}

type TargetJobResponse struct {
	JobID          string
	Ok             bool
	Phase          string
	RefusalClass   *string
	RefusalFeature *string
	Diagnostics    string
	ExitCode       *int32
	Stdout         []byte
	Stderr         []byte
	Files          []ArtifactFile
	TimingMs       uint64
}

func (r TargetJobResponse) Encode() (Value, error) {
	if r.JobID == "" {
		return Value{}, errors.New("field `job_id` must not be empty")
	}
	if len(r.Stdout) > MaxPayloadBytes || len(r.Stderr) > MaxPayloadBytes {
		return Value{}, errors.New("stdout/stderr exceeds MAX_WIRE_PAYLOAD_BYTES")
	}
	total := len(r.Stdout) + len(r.Stderr)
	files := make([]Value, len(r.Files))
	for i, f := range r.Files {
		total += f.Content.ByteLen()
		if total > MaxPayloadBytes {
			return Value{}, errors.New("response exceeds MAX_WIRE_PAYLOAD_BYTES")
		}
		enc, err := f.Encode()
		if err != nil {
			return Value{}, err
		}
		files[i] = enc
	}
	exitVal := NilValue()
	if r.ExitCode != nil {
		exitVal = IntValue(int64(*r.ExitCode))
	}
	return MapValue(
		MapEntry{Key: "job_id", Val: StrValue(r.JobID)},
		MapEntry{Key: "ok", Val: BoolValue(r.Ok)},
		MapEntry{Key: "phase", Val: StrValue(r.Phase)},
		MapEntry{Key: "refusal_class", Val: optStrValue(r.RefusalClass)},
		MapEntry{Key: "refusal_feature", Val: optStrValue(r.RefusalFeature)},
		MapEntry{Key: "diagnostics", Val: StrValue(r.Diagnostics)},
		MapEntry{Key: "exit_code", Val: exitVal},
		MapEntry{Key: "stdout", Val: BytesValue(r.Stdout)},
		MapEntry{Key: "stderr", Val: BytesValue(r.Stderr)},
		MapEntry{Key: "files", Val: Value{Tag: TagList, List: files}},
		MapEntry{Key: "timing_ms", Val: IntValue(int64(r.TimingMs))},
	), nil
}

func DecodeTargetJobResponse(v Value) (TargetJobResponse, error) {
	if v.Tag != TagMap {
		return TargetJobResponse{}, errors.New("invalid TargetJobResponse shape")
	}
	jobID, err := reqStr(v, "TargetJobResponse", "job_id")
	if err != nil || jobID == "" {
		return TargetJobResponse{}, errors.New("missing or empty `job_id` in TargetJobResponse")
	}
	okVal, ok := v.GetBool("ok")
	if !ok {
		return TargetJobResponse{}, errors.New("missing or invalid `ok` in TargetJobResponse")
	}
	phase, err := reqStr(v, "TargetJobResponse", "phase")
	if err != nil {
		return TargetJobResponse{}, err
	}
	refClass, err := optStr(v, "TargetJobResponse", "refusal_class")
	if err != nil {
		return TargetJobResponse{}, err
	}
	refFeat, err := optStr(v, "TargetJobResponse", "refusal_feature")
	if err != nil {
		return TargetJobResponse{}, err
	}
	diag, err := reqStr(v, "TargetJobResponse", "diagnostics")
	if err != nil {
		return TargetJobResponse{}, err
	}
	ev, ok := v.Get("exit_code")
	if !ok {
		return TargetJobResponse{}, errors.New("missing `exit_code` in TargetJobResponse")
	}
	var exitCode *int32
	if ev.Tag != TagNil {
		if ev.Tag != TagInt || ev.Int < math.MinInt32 || ev.Int > math.MaxInt32 {
			return TargetJobResponse{}, errors.New("invalid `exit_code` in TargetJobResponse")
		}
		ec := int32(ev.Int)
		exitCode = &ec
	}
	stdout, err := reqBytes(v, "TargetJobResponse", "stdout")
	if err != nil {
		return TargetJobResponse{}, err
	}
	stderr, err := reqBytes(v, "TargetJobResponse", "stderr")
	if err != nil {
		return TargetJobResponse{}, err
	}
	fv, ok := v.Get("files")
	if !ok || fv.Tag != TagList {
		return TargetJobResponse{}, errors.New("missing or invalid `files` in TargetJobResponse")
	}
	files := make([]ArtifactFile, len(fv.List))
	total := len(stdout) + len(stderr)
	for i, item := range fv.List {
		f, err := decodeArtifactFile(item)
		if err != nil {
			return TargetJobResponse{}, err
		}
		total += f.Content.ByteLen()
		if total > MaxPayloadBytes {
			return TargetJobResponse{}, errors.New("response exceeds MAX_WIRE_PAYLOAD_BYTES")
		}
		files[i] = f
	}
	timingMs, err := reqUint64(v, "TargetJobResponse", "timing_ms")
	if err != nil {
		return TargetJobResponse{}, err
	}
	return TargetJobResponse{
		JobID:          jobID,
		Ok:             okVal,
		Phase:          phase,
		RefusalClass:   refClass,
		RefusalFeature: refFeat,
		Diagnostics:    diag,
		ExitCode:       exitCode,
		Stdout:         stdout,
		Stderr:         stderr,
		Files:          files,
		TimingMs:       timingMs,
	}, nil
}

func reqStr(m Value, msg, field string) (string, error) {
	v, ok := m.Get(field)
	if !ok {
		return "", fmt.Errorf("missing `%s` in %s", field, msg)
	}
	if v.Tag != TagStr {
		return "", fmt.Errorf("`%s` expected str", field)
	}
	return v.Str, nil
}

func optStr(m Value, msg, field string) (*string, error) {
	v, ok := m.Get(field)
	if !ok {
		return nil, fmt.Errorf("missing `%s` in %s", field, msg)
	}
	if v.Tag == TagNil {
		return nil, nil
	}
	if v.Tag != TagStr {
		return nil, fmt.Errorf("`%s` expected str or nil", field)
	}
	s := v.Str
	return &s, nil
}

func optStrValue(s *string) Value {
	if s == nil {
		return NilValue()
	}
	return StrValue(*s)
}

func reqBytes(m Value, msg, field string) ([]byte, error) {
	v, ok := m.Get(field)
	if !ok {
		return nil, fmt.Errorf("missing `%s` in %s", field, msg)
	}
	if v.Tag != TagBytes {
		return nil, fmt.Errorf("`%s` expected bytes", field)
	}
	if len(v.Bytes) > MaxPayloadBytes {
		return nil, fmt.Errorf("`%s` exceeds MAX_WIRE_PAYLOAD_BYTES", field)
	}
	return v.Bytes, nil
}

func reqUint64(m Value, msg, field string) (uint64, error) {
	v, ok := m.Get(field)
	if !ok {
		return 0, fmt.Errorf("missing `%s` in %s", field, msg)
	}
	if v.Tag != TagInt {
		return 0, fmt.Errorf("`%s` expected int", field)
	}
	if v.Int < 0 {
		return 0, fmt.Errorf("%d out of range for `%s`", v.Int, field)
	}
	return uint64(v.Int), nil
}

func reqStrList(m Value, msg, field string) ([]string, error) {
	v, ok := m.Get(field)
	if !ok {
		return nil, fmt.Errorf("missing `%s` in %s", field, msg)
	}
	if v.Tag != TagList {
		return nil, fmt.Errorf("`%s` expected list<str>", field)
	}
	out := make([]string, len(v.List))
	for i, item := range v.List {
		if item.Tag != TagStr {
			return nil, fmt.Errorf("`%s` expected list<str>", field)
		}
		out[i] = item.Str
	}
	return out, nil
}

func parseHeaderValue(raw string) (string, string, error) {
	idx := strings.IndexByte(raw, ':')
	if idx <= 0 {
		return "", "", fmt.Errorf("invalid header %q (expected Key: Value)", raw)
	}
	k := strings.TrimSpace(raw[:idx])
	v := strings.TrimSpace(raw[idx+1:])
	if k == "" || strings.ContainsAny(k+v, "\r\n") {
		return "", "", fmt.Errorf("invalid header %q", raw)
	}
	return k, v, nil
}
