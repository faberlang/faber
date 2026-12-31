package main

import (
	"bytes"
	"encoding/binary"
	"math"
	"reflect"
	"testing"
)

// TestFCH1GoldenHeaderAndValueBytes verifies byte-for-byte parity with
// crates/faber-channel-wire/src/protocol.rs.
func TestFCH1GoldenHeaderAndValueBytes(t *testing.T) {
	// Value::Nil standalone encodes as empty bytes.
	if got := EncodeValueBytes(NilValue()); len(got) != 0 {
		t.Fatalf("Nil standalone len = %d, want 0", len(got))
	}
	if v, err := DecodeValue(nil); err != nil || v.Tag != TagNil {
		t.Fatalf("DecodeValue(nil) = (%+v, %v), want Nil", v, err)
	}

	// Exact wire bytes for each tag.
	cases := []struct {
		name string
		val  Value
		want []byte
	}{
		{"nil-nested", NilValue(), []byte{0}},
		{"bool-false", BoolValue(false), []byte{1, 0}},
		{"bool-true", BoolValue(true), []byte{1, 1}},
		{"int-neg", IntValue(-42_000_000_000), func() []byte {
			n := int64(-42_000_000_000)
			b := []byte{2, 0, 0, 0, 0, 0, 0, 0, 0}
			binary.LittleEndian.PutUint64(b[1:], uint64(n))
			return b
		}()},
		{"str", StrValue("hi"), []byte{3, 2, 0, 0, 0, 'h', 'i'}},
		{"bytes", BytesValue([]byte{0, 1, 127, 255}), []byte{4, 4, 0, 0, 0, 0, 1, 127, 255}},
		{"list", ListValue(IntValue(1), BoolValue(false)), []byte{
			5, 2, 0, 0, 0,
			2, 1, 0, 0, 0, 0, 0, 0, 0,
			1, 0,
		}},
		{"map", MapValue(MapEntry{Key: "k", Val: IntValue(99)}), []byte{
			6, 1, 0, 0, 0,
			1, 0, 0, 0, 'k',
			2, 99, 0, 0, 0, 0, 0, 0, 0,
		}},
		{"float-3.5", FloatValue(3.5), func() []byte {
			b := []byte{7, 0, 0, 0, 0, 0, 0, 0, 0}
			binary.LittleEndian.PutUint64(b[1:], math.Float64bits(3.5))
			return b
		}()},
	}
	for _, tc := range cases {
		got := EncodeValue(tc.val, nil)
		if !bytes.Equal(got, tc.want) {
			t.Fatalf("%s: encode = %x, want %x", tc.name, got, tc.want)
		}
		dec, err := DecodeValue(got)
		if err != nil {
			t.Fatalf("%s: decode err = %v", tc.name, err)
		}
		if !reflect.DeepEqual(dec, tc.val) {
			t.Fatalf("%s: decode = %+v, want %+v", tc.name, dec, tc.val)
		}
	}

	// Exact 28-byte header layout matching encode_raw_frame in protocol.rs.
	frame := NewValueFrame(FrameOpen, FlagEndStream, DefaultTTL, 7, 3, "@org/svc:op", IntValue(42))
	frame.Hops = 2
	frame.DeadlineMs = 5000
	wire, err := EncodeFrame(frame, nil)
	if err != nil {
		t.Fatalf("EncodeFrame: %v", err)
	}
	if string(wire[0:4]) != "FCH1" {
		t.Fatalf("magic = %q, want FCH1", wire[0:4])
	}
	if wire[4] != byte(FrameOpen) || wire[5] != FlagEndStream || wire[6] != DefaultTTL || wire[7] != 2 {
		t.Fatalf("hdr[4..8] = %x", wire[4:8])
	}
	if got := binary.LittleEndian.Uint32(wire[8:12]); got != 7 {
		t.Fatalf("conv_id = %d, want 7", got)
	}
	if got := binary.LittleEndian.Uint32(wire[12:16]); got != 3 {
		t.Fatalf("seq = %d, want 3", got)
	}
	if got := binary.LittleEndian.Uint32(wire[16:20]); got != 5000 {
		t.Fatalf("deadline_ms = %d, want 5000", got)
	}
	if got := binary.LittleEndian.Uint16(wire[20:22]); got != uint16(len("@org/svc:op")) {
		t.Fatalf("route_len = %d", got)
	}
	if got := binary.LittleEndian.Uint16(wire[22:24]); got != 0 {
		t.Fatalf("reserved = %d, want 0", got)
	}
	if got := binary.LittleEndian.Uint32(wire[24:28]); got != 9 {
		t.Fatalf("payload_len = %d, want 9", got)
	}
}

func TestFCH1ChunkedDecoderAndShrink(t *testing.T) {
	val := MapValue(
		MapEntry{Key: "nil", Val: NilValue()},
		MapEntry{Key: "bool", Val: BoolValue(true)},
		MapEntry{Key: "int", Val: IntValue(-42_000_000_000)},
		MapEntry{Key: "float", Val: FloatValue(3.5)},
		MapEntry{Key: "str", Val: StrValue("hello channel")},
		MapEntry{Key: "bytes", Val: BytesValue([]byte{0, 1, 127, 255})},
		MapEntry{Key: "list", Val: ListValue(IntValue(1), StrValue("two"), BoolValue(false))},
		MapEntry{Key: "nested", Val: MapValue(MapEntry{Key: "k", Val: IntValue(99)})},
	)
	f1 := NewValueFrame(FrameOpen, FlagEndStream, DefaultTTL, 7, 0, "corpus:w/alpha", val)
	f2 := RawFrame{Kind: FrameWindowUpdate, TTL: 1, ConvID: 7, Seq: 1, DeadlineMs: 5000, Payload: EncodeWindowUpdate(262_144)}
	f3 := RawFrame{Kind: FrameDone, TTL: 1, Hops: 3, ConvID: 7, Seq: 2}

	var wire []byte
	var err error
	for _, f := range []RawFrame{f1, f2, f3} {
		wire, err = EncodeFrame(f, wire)
		if err != nil {
			t.Fatalf("EncodeFrame: %v", err)
		}
	}

	var dec FrameDecoder
	var out []RawFrame
	for i := 0; i < len(wire); i += 5 {
		end := i + 5
		if end > len(wire) {
			end = len(wire)
		}
		dec.Push(wire[i:end])
		for {
			f, ok, err := dec.NextFrame()
			if err != nil {
				t.Fatalf("NextFrame: %v", err)
			}
			if !ok {
				break
			}
			out = append(out, f)
		}
	}
	if len(out) != 3 {
		t.Fatalf("got %d frames, want 3", len(out))
	}
	dv, err := out[0].DecodePayload()
	if err != nil || !reflect.DeepEqual(dv, val) {
		t.Fatalf("f1 payload mismatch: err=%v got=%+v", err, dv)
	}
	if cr, ok := DecodeWindowUpdate(out[1].Payload); !ok || cr != 262_144 {
		t.Fatalf("f2 window update = (%d, %v), want 262144", cr, ok)
	}
	if dv3, err := out[2].DecodePayload(); err != nil || dv3.Tag != TagNil {
		t.Fatalf("f3 payload = (%+v, %v), want Nil", dv3, err)
	}

	// Verify idle buffer shrinks after a large frame.
	big := RawFrame{Kind: FrameItem, TTL: 16, Hops: 1, ConvID: 1, Payload: bytes.Repeat([]byte{0xAB}, 256*1024)}
	bigWire, err := EncodeFrame(big, nil)
	if err != nil {
		t.Fatalf("EncodeFrame big: %v", err)
	}
	dec.Push(bigWire)
	got, ok, err := dec.NextFrame()
	if err != nil || !ok || len(got.Payload) != 256*1024 {
		t.Fatalf("big frame decode failed: ok=%v err=%v len=%d", ok, err, len(got.Payload))
	}
	if dec.Cap() > DecoderShrinkThreshold*2 {
		t.Fatalf("decoder capacity did not shrink: %d", dec.Cap())
	}
}

func TestFCH1RejectsMalformedFramesAndDeepValues(t *testing.T) {
	badMagic := make([]byte, HeaderLen)
	copy(badMagic, "BAD!")
	var dec FrameDecoder
	dec.Push(badMagic)
	if _, _, err := dec.NextFrame(); err == nil {
		t.Fatal("expected error for bad magic")
	}

	badKind := make([]byte, HeaderLen)
	copy(badKind, Magic)
	badKind[4] = 250
	var dec2 FrameDecoder
	dec2.Push(badKind)
	if _, _, err := dec2.NextFrame(); err == nil {
		t.Fatal("expected error for invalid frame kind")
	}

	// Nest 70 lists (> MaxValueDepth = 64).
	v := NilValue()
	for i := 0; i < 70; i++ {
		v = ListValue(v)
	}
	raw := EncodeValueBytes(v)
	if _, err := DecodeValue(raw); err == nil {
		t.Fatal("expected depth exceeded error")
	}

	// Trailing bytes rejected.
	if _, err := DecodeValue([]byte{1, 1, 0}); err == nil {
		t.Fatal("expected trailing bytes error")
	}
}

func TestLsaAndDbdRoundTrip(t *testing.T) {
	rawLsa := EncodeLsa(7, 12345, 9, []uint16{1, 65000}, []string{"corpus:w/w1", "corpus:w/w2"})
	lsa, ok := DecodeLsa(rawLsa)
	if !ok {
		t.Fatal("DecodeLsa failed")
	}
	if lsa.Origin != 7 || lsa.Incarnation != 12345 || lsa.Seq != 9 {
		t.Fatalf("unexpected lsa header: %+v", lsa)
	}
	if !reflect.DeepEqual(lsa.Neighbors, []uint16{1, 65000}) {
		t.Fatalf("unexpected neighbors: %v", lsa.Neighbors)
	}
	if !reflect.DeepEqual(lsa.Routes, []string{"corpus:w/w1", "corpus:w/w2"}) {
		t.Fatalf("unexpected routes: %v", lsa.Routes)
	}

	// Endpoint trailer round-trip via DecodeLsa.
	withEP := append([]byte{}, rawLsa...)
	ep := "wss://relay.example.com:8443/mesh"
	withEP = append(withEP, 'E', 'P', 1, 1, byte(len(ep)), byte(len(ep)>>8))
	withEP = append(withEP, ep...)
	lsaEP, ok := DecodeLsa(withEP)
	if !ok || !reflect.DeepEqual(lsaEP.Endpoints, []string{ep}) {
		t.Fatalf("DecodeLsa endpoint trailer failed: ok=%v got=%+v", ok, lsaEP.Endpoints)
	}

	entries := []DbdEntry{
		{Origin: 1, Incarnation: 10, Seq: 2, HasEndpoints: false},
		{Origin: 2, Incarnation: 20, Seq: 5, HasEndpoints: true},
	}
	rawDbd := EncodeEndpointDbd(entries)
	gotDbd, ok := DecodeDbdSummary(rawDbd)
	if !ok || !reflect.DeepEqual(gotDbd, entries) {
		t.Fatalf("DBD round-trip mismatch: ok=%v got=%+v want=%+v", ok, gotDbd, entries)
	}
}

func TestCorpusMeshProtocolRoundTripAndValidation(t *testing.T) {
	reg := RegisterRequest{
		ProtocolVersion:  ProtocolVersion,
		WorkerID:         "c-go-01.local_a",
		NodeID:           "1",
		Route:            WorkerRoute("c-go-01.local_a"),
		Kind:             "target",
		Slots:            4,
		MaxInflightBytes: 8 << 20,
		Capabilities: []TargetCapability{{
			Target:          "c",
			Tiers:           []string{"check"},
			ToolchainID:     "clang-23",
			MaxPayloadBytes: MaxPayloadBytes,
		}},
	}
	v, err := reg.Encode()
	if err != nil {
		t.Fatalf("reg.Encode: %v", err)
	}
	gotReg, err := DecodeRegisterRequest(v)
	if err != nil || !reflect.DeepEqual(gotReg, reg) {
		t.Fatalf("RegisterRequest round-trip mismatch: err=%v got=%+v", err, gotReg)
	}

	// Reject non-unique route and invalid worker_id.
	bad := reg
	bad.Route = "corpus:w/other"
	if _, err := bad.Encode(); err == nil {
		t.Fatal("expected error for mismatched route")
	}
	if err := ValidateWorkerID("bad/id"); err == nil {
		t.Fatal("expected error for slash in worker_id")
	}

	// RegisterAck & DrainNotice.
	reason := "capacity full"
	ack := RegisterAck{Accepted: false, Reason: &reason}
	gotAck, err := DecodeRegisterAck(ack.Encode())
	if err != nil || !reflect.DeepEqual(gotAck, ack) {
		t.Fatalf("RegisterAck round-trip mismatch: err=%v got=%+v", err, gotAck)
	}

	drain := DrainNotice{WorkerID: "w-2", Reason: "shutdown"}
	dv, err := drain.Encode()
	if err != nil {
		t.Fatalf("drain.Encode: %v", err)
	}
	gotDrain, err := DecodeDrainNotice(dv)
	if err != nil || !reflect.DeepEqual(gotDrain, drain) {
		t.Fatalf("DrainNotice round-trip mismatch: err=%v got=%+v", err, gotDrain)
	}

	// TargetJobRequest & TargetJobResponse with binary + optional fields.
	stdin := BytesContent([]byte{0, 1, 2, 255})
	jreq := TargetJobRequest{
		JobID:  "j-42",
		CaseID: "corpus/product/demo",
		Target: "go",
		Tier:   "check",
		Entry:  "main.go",
		Files: []ArtifactFile{
			{Path: "main.go", Content: TextContent("package main\nfunc main() {}\n")},
			{Path: "blob.bin", Content: BytesContent([]byte{0xDE, 0xAD, 0xBE, 0xEF})},
		},
		Args:      []string{"--flag"},
		Stdin:     &stdin,
		TimeoutMs: 5000,
	}
	jv, err := jreq.Encode()
	if err != nil {
		t.Fatalf("jreq.Encode: %v", err)
	}
	gotJReq, err := DecodeTargetJobRequest(jv)
	if err != nil || !reflect.DeepEqual(gotJReq, jreq) {
		t.Fatalf("TargetJobRequest round-trip mismatch: err=%v got=%+v", err, gotJReq)
	}

	ec := int32(0)
	jresp := TargetJobResponse{
		JobID:       "j-42",
		Ok:          true,
		Phase:       "check",
		Diagnostics: "",
		ExitCode:    &ec,
		Stdout:      []byte{0, 0xff, 'A'},
		Stderr:      []byte("err"),
		Files:       []ArtifactFile{},
		TimingMs:    3,
	}
	rv, err := jresp.Encode()
	if err != nil {
		t.Fatalf("jresp.Encode: %v", err)
	}
	gotJResp, err := DecodeTargetJobResponse(rv)
	if err != nil || !reflect.DeepEqual(gotJResp, jresp) {
		t.Fatalf("TargetJobResponse round-trip mismatch: err=%v got=%+v", err, gotJResp)
	}
}
