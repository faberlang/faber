package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// TargetChecker handles check-tier jobs for one or more targets.
type TargetChecker interface {
	Capabilities() []TargetCapability
	Check(ctx context.Context, req TargetJobRequest) TargetJobResponse
}

// WorkerConfig configures a persistent FCH1 target worker.
type WorkerConfig struct {
	ConnectEndpoint      string
	WorkerID             string
	NodeID               uint16
	CoordNodeID          uint16
	Slots                int
	MaxInflightBytes     uint64
	MaxReconnectAttempts int
	Dial                 DialOptions
	LinkTimeout          time.Duration
}

// WorkerStats summarizes work performed by runWorker.
type WorkerStats struct {
	JobsCompleted     uint64
	JobsFailed        uint64
	JobsRejected      uint64
	JobsTimedOut      uint64
	Registrations     uint64
	Reconnects        uint64
	DrainSent         bool
	AdvertisedTargets []string
}

type jobEntry struct {
	inID   uint32
	reqSeq uint32
	hops   uint8
	req    TargetJobRequest
	chk    TargetChecker
	bytes  uint64
	ctx    context.Context
	cancel context.CancelFunc
	done   atomic.Bool
}

type peerSession struct {
	cfg           WorkerConfig
	route         string
	caps          []TargetCapability
	checkers      map[string]TargetChecker
	conn          net.Conn
	wmu           sync.Mutex
	incarnation   uint64
	lsaSeq        uint64
	peerID        uint16
	peerEndpoints bool
	nextConv      uint32
	mu            sync.Mutex
	coordRoutes   map[string]bool
	regConv       uint32
	drainConv     uint32
	regAckCh      chan regAckResult
	drainAckCh    chan struct{}
	inflight      map[uint32]*jobEntry
	inflightBytes uint64
	draining      atomic.Bool
	stats         WorkerStats
	jobQueue      chan *jobEntry
	wg            sync.WaitGroup
}

type regAckResult struct {
	ack RegisterAck
	err error
}

func runWorker(ctx context.Context, cfg WorkerConfig, checkerList []TargetChecker) (WorkerStats, error) {
	if err := ValidateWorkerID(cfg.WorkerID); err != nil {
		return WorkerStats{}, err
	}
	if cfg.Slots <= 0 {
		return WorkerStats{}, errors.New("slots must be > 0")
	}
	if cfg.MaxInflightBytes == 0 {
		cfg.MaxInflightBytes = 64 << 20
	}
	if cfg.LinkTimeout <= 0 {
		cfg.LinkTimeout = 5 * time.Second
	}
	if cfg.NodeID == cfg.CoordNodeID {
		return WorkerStats{}, errors.New("node_id must differ from coord_node_id")
	}
	isWS := strings.HasPrefix(cfg.ConnectEndpoint, "ws://") || strings.HasPrefix(cfg.ConnectEndpoint, "wss://")
	if !isWS && cfg.NodeID >= cfg.CoordNodeID {
		return WorkerStats{}, errors.New("node_id must be < coord_node_id for unix://, tcp://, and tls:// dials")
	}

	var caps []TargetCapability
	checkers := make(map[string]TargetChecker)
	var stats WorkerStats
	for _, chk := range checkerList {
		for _, c := range chk.Capabilities() {
			if err := c.Validate(); err != nil {
				return stats, err
			}
			if _, dup := checkers[c.Target]; dup {
				return stats, fmt.Errorf("duplicate capability for target %q", c.Target)
			}
			checkers[c.Target] = chk
			caps = append(caps, c)
			stats.AdvertisedTargets = append(stats.AdvertisedTargets, c.Target)
		}
	}
	if len(caps) == 0 {
		return stats, nil
	}

	route := WorkerRoute(cfg.WorkerID)
	attempts := 0
	for {
		sessionStats, fatal, err := runSingleSession(ctx, cfg, route, caps, checkers)
		stats.JobsCompleted += sessionStats.JobsCompleted
		stats.JobsFailed += sessionStats.JobsFailed
		stats.JobsRejected += sessionStats.JobsRejected
		stats.JobsTimedOut += sessionStats.JobsTimedOut
		stats.Registrations += sessionStats.Registrations
		if sessionStats.DrainSent {
			stats.DrainSent = true
		}
		if ctx.Err() != nil {
			return stats, nil
		}
		if fatal || err == nil {
			return stats, err
		}
		if attempts >= cfg.MaxReconnectAttempts {
			return stats, fmt.Errorf("%w (reconnect budget exhausted)", err)
		}
		attempts++
		stats.Reconnects++
		select {
		case <-ctx.Done():
			return stats, nil
		case <-time.After(100 * time.Millisecond):
		}
	}
}

func runSingleSession(
	ctx context.Context,
	cfg WorkerConfig,
	route string,
	caps []TargetCapability,
	checkers map[string]TargetChecker,
) (WorkerStats, bool, error) {
	conn, err := dialFCH1(ctx, cfg.ConnectEndpoint, cfg.Dial)
	if err != nil {
		return WorkerStats{}, false, err
	}
	inc := uint64(time.Now().UnixNano())
	if inc == 0 {
		inc = 1
	}
	s := &peerSession{
		cfg:         cfg,
		route:       route,
		caps:        caps,
		checkers:    checkers,
		conn:        conn,
		incarnation: inc,
		lsaSeq:      1,
		coordRoutes: make(map[string]bool),
		regAckCh:    make(chan regAckResult, 1),
		drainAckCh:  make(chan struct{}, 1),
		inflight:    make(map[uint32]*jobEntry),
		jobQueue:    make(chan *jobEntry, cfg.Slots*4),
	}
	// Match crates/faber-channel-wire link-local conv_id parity.
	if cfg.NodeID < cfg.CoordNodeID {
		s.nextConv = 1
	} else {
		s.nextConv = 2
	}

	readErrCh := make(chan error, 1)
	if err := s.sendHello(); err != nil {
		_ = conn.Close()
		return s.stats, false, err
	}
	// Read peer Hello before starting full dispatch.
	dec := &FrameDecoder{}
	helloFrame, err := readOneFrame(conn, dec, cfg.LinkTimeout)
	if err != nil {
		_ = conn.Close()
		return s.stats, false, fmt.Errorf("mesh hello read: %w", err)
	}
	if err := s.handleHello(helloFrame); err != nil {
		_ = conn.Close()
		return s.stats, true, err
	}

	// Advertise our worker route and neighbor so symmetric SPF admits us immediately.
	if err := s.sendDbd(); err != nil {
		_ = conn.Close()
		return s.stats, false, err
	}
	if err := s.sendLsa(); err != nil {
		_ = conn.Close()
		return s.stats, false, err
	}

	workerCtx, cancelWorkers := context.WithCancel(ctx)
	var stopWorkersOnce sync.Once
	stopWorkers := func() {
		stopWorkersOnce.Do(func() {
			_ = conn.Close()
			cancelWorkers()
			s.wg.Wait()
		})
	}
	defer stopWorkers()
	for i := 0; i < cfg.Slots; i++ {
		s.wg.Add(1)
		go s.workerLoop(workerCtx)
	}

	go func() {
		readErrCh <- s.readLoop(workerCtx, dec)
	}()

	// Wait until coordinator advertises corpus:coord/register, then register.
	regDeadline := time.NewTimer(cfg.LinkTimeout)
	defer regDeadline.Stop()
	registered := false
	for !registered {
		if s.hasCoordRoute(CoordRegisterRoute) {
			if err := s.sendRegister(); err != nil {
				_ = conn.Close()
				return s.snapshotStats(), false, err
			}
			select {
			case res := <-s.regAckCh:
				if res.err != nil {
					_ = conn.Close()
					return s.snapshotStats(), false, res.err
				}
				if !res.ack.Accepted {
					reason := "rejected"
					if res.ack.Reason != nil {
						reason = *res.ack.Reason
					}
					_ = conn.Close()
					return s.snapshotStats(), true, fmt.Errorf("registration rejected: %s", reason)
				}
				s.mu.Lock()
				s.stats.Registrations++
				s.mu.Unlock()
				registered = true
			case err := <-readErrCh:
				_ = conn.Close()
				return s.snapshotStats(), false, err
			case <-regDeadline.C:
				_ = conn.Close()
				return s.snapshotStats(), false, errors.New("registration ack timed out")
			case <-ctx.Done():
				_ = conn.Close()
				return s.snapshotStats(), false, nil
			}
			break
		}
		select {
		case err := <-readErrCh:
			_ = conn.Close()
			return s.snapshotStats(), false, err
		case <-regDeadline.C:
			_ = conn.Close()
			return s.snapshotStats(), false, errors.New("timed out waiting for coordinator route")
		case <-ctx.Done():
			_ = conn.Close()
			return s.snapshotStats(), false, nil
		case <-time.After(10 * time.Millisecond):
		}
	}

	select {
	case err := <-readErrCh:
		stopWorkers()
		return s.snapshotStats(), false, err
	case <-ctx.Done():
		s.draining.Store(true)
		if s.hasCoordRoute(CoordDrainRoute) {
			if s.sendDrain() == nil {
				s.mu.Lock()
				s.stats.DrainSent = true
				s.mu.Unlock()
				select {
				case <-s.drainAckCh:
				case <-time.After(500 * time.Millisecond):
				}
			}
		}
		// Give in-flight jobs a brief window to finish cleanly.
		waitDrain := time.NewTimer(2 * time.Second)
		ticker := time.NewTicker(10 * time.Millisecond)
	drainLoop:
		for {
			s.mu.Lock()
			empty := len(s.inflight) == 0
			s.mu.Unlock()
			if empty {
				break
			}
			select {
			case <-waitDrain.C:
				break drainLoop
			case <-ticker.C:
			}
		}
		waitDrain.Stop()
		ticker.Stop()
		stopWorkers()
		select {
		case <-readErrCh:
		case <-time.After(500 * time.Millisecond):
		}
		return s.snapshotStats(), false, nil
	}
}

func readOneFrame(conn net.Conn, dec *FrameDecoder, timeout time.Duration) (RawFrame, error) {
	if timeout > 0 {
		_ = conn.SetReadDeadline(time.Now().Add(timeout))
		defer conn.SetReadDeadline(time.Time{})
	}
	buf := make([]byte, 16*1024)
	for {
		if frame, ok, err := dec.NextFrame(); err != nil {
			return RawFrame{}, err
		} else if ok {
			return frame, nil
		}
		n, err := conn.Read(buf)
		if n > 0 {
			dec.Push(buf[:n])
		}
		if err != nil {
			return RawFrame{}, err
		}
	}
}

func (s *peerSession) sendFrame(frame RawFrame) error {
	raw, err := EncodeFrame(frame, make([]byte, 0, HeaderLen+len(frame.Route)+len(frame.Payload)))
	if err != nil {
		return err
	}
	s.wmu.Lock()
	defer s.wmu.Unlock()
	_, err = s.conn.Write(raw)
	return err
}

func (s *peerSession) sendHello() error {
	val := MapValue(
		MapEntry{Key: "kind", Val: StrValue("mesh")},
		MapEntry{Key: "lsa_endpoints", Val: IntValue(1)},
		MapEntry{Key: "node_id", Val: IntValue(int64(s.cfg.NodeID))},
	)
	return s.sendFrame(NewValueFrame(FrameHello, 0, 1, 0, 0, "", val))
}

func (s *peerSession) handleHello(frame RawFrame) error {
	if frame.Kind != FrameHello {
		return fmt.Errorf("expected Hello frame, got kind %d", frame.Kind)
	}
	val, err := frame.DecodePayload()
	if err != nil {
		return err
	}
	kind, ok := val.GetStr("kind")
	if !ok || kind != "mesh" {
		return fmt.Errorf("unexpected Hello kind %q", kind)
	}
	peerID, ok := val.GetInt("node_id")
	if !ok || peerID < 0 || peerID > 65535 || uint16(peerID) == s.cfg.NodeID {
		return fmt.Errorf("invalid peer node_id %d", peerID)
	}
	ep, _ := val.GetInt("lsa_endpoints")
	s.peerID = uint16(peerID)
	s.peerEndpoints = ep == 1
	// Recompute conv_id parity against actual peer ID.
	if s.cfg.NodeID < s.peerID {
		s.nextConv = 1
	} else {
		s.nextConv = 2
	}
	return nil
}

func (s *peerSession) sendDbd() error {
	entries := []DbdEntry{{
		Origin:      s.cfg.NodeID,
		Incarnation: s.incarnation,
		Seq:         s.lsaSeq,
	}}
	var payload []byte
	if s.peerEndpoints {
		payload = EncodeEndpointDbd(entries)
	} else {
		payload = EncodeDbdSummary(entries)
	}
	return s.sendFrame(RawFrame{
		Kind:    FrameDbd,
		TTL:     1,
		Payload: payload,
	})
}

func (s *peerSession) sendLsa() error {
	payload := EncodeLsa(s.cfg.NodeID, s.incarnation, s.lsaSeq, []uint16{s.peerID}, []string{s.route})
	return s.sendFrame(RawFrame{
		Kind:    FrameLsa,
		TTL:     1,
		Payload: payload,
	})
}

func (s *peerSession) allocConv() uint32 {
	s.mu.Lock()
	defer s.mu.Unlock()
	id := s.nextConv
	s.nextConv += 2
	return id
}

func (s *peerSession) hasCoordRoute(route string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.coordRoutes[route]
}

func (s *peerSession) sendRegister() error {
	req := RegisterRequest{
		ProtocolVersion:  ProtocolVersion,
		WorkerID:         s.cfg.WorkerID,
		NodeID:           strconv.Itoa(int(s.cfg.NodeID)),
		Route:            s.route,
		Kind:             "target",
		Slots:            uint32(s.cfg.Slots),
		MaxInflightBytes: s.cfg.MaxInflightBytes,
		Capabilities:     s.caps,
	}
	val, err := req.Encode()
	if err != nil {
		return err
	}
	convID := s.allocConv()
	s.mu.Lock()
	s.regConv = convID
	s.mu.Unlock()
	return s.sendFrame(NewValueFrame(FrameOpen, FlagEndStream, DefaultTTL, convID, 0, CoordRegisterRoute, val))
}

func (s *peerSession) sendDrain() error {
	notice := DrainNotice{
		WorkerID: s.cfg.WorkerID,
		Reason:   "shutdown",
	}
	val, err := notice.Encode()
	if err != nil {
		return err
	}
	convID := s.allocConv()
	s.mu.Lock()
	s.drainConv = convID
	s.mu.Unlock()
	return s.sendFrame(NewValueFrame(FrameOpen, FlagEndStream, DefaultTTL, convID, 0, CoordDrainRoute, val))
}

func (s *peerSession) readLoop(ctx context.Context, dec *FrameDecoder) error {
	buf := make([]byte, 32*1024)
	for {
		for {
			frame, ok, err := dec.NextFrame()
			if err != nil {
				return err
			}
			if !ok {
				break
			}
			s.handleFrame(ctx, frame)
		}
		n, err := s.conn.Read(buf)
		if n > 0 {
			dec.Push(buf[:n])
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				return errors.New("peer_disconnected")
			}
			return err
		}
	}
}

func (s *peerSession) handleFrame(ctx context.Context, frame RawFrame) {
	switch frame.Kind {
	case FramePing:
		_ = s.sendFrame(RawFrame{Kind: FramePong, TTL: 1, Seq: frame.Seq, Payload: frame.Payload})
	case FrameDbd:
		entries, ok := DecodeDbdSummary(frame.Payload)
		if !ok {
			return
		}
		hasMine := false
		for _, e := range entries {
			if e.Origin == s.cfg.NodeID && (e.Incarnation > s.incarnation || (e.Incarnation == s.incarnation && e.Seq >= s.lsaSeq)) {
				hasMine = true
				break
			}
		}
		if !hasMine {
			_ = s.sendLsa()
		}
	case FrameLsa:
		lsa, ok := DecodeLsa(frame.Payload)
		if !ok {
			return
		}
		if lsa.Origin == s.cfg.NodeID {
			if lsa.Incarnation > s.incarnation || (lsa.Incarnation == s.incarnation && lsa.Seq > s.lsaSeq) {
				s.incarnation = lsa.Incarnation + 1
				s.lsaSeq = 1
				_ = s.sendLsa()
			}
			return
		}
		s.mu.Lock()
		for _, r := range lsa.Routes {
			if r == CoordRegisterRoute || r == CoordDrainRoute {
				s.coordRoutes[r] = true
			}
		}
		s.mu.Unlock()
	case FrameItem:
		s.handleConvReply(frame, false)
	case FrameError:
		s.handleConvReply(frame, true)
	case FrameOpen:
		s.handleOpen(ctx, frame)
	case FrameCancel:
		s.mu.Lock()
		if job, ok := s.inflight[frame.ConvID]; ok {
			job.done.Store(true)
			job.cancel()
		}
		s.mu.Unlock()
	}
}

func (s *peerSession) handleConvReply(frame RawFrame, isErr bool) {
	s.mu.Lock()
	regConv := s.regConv
	drainConv := s.drainConv
	s.mu.Unlock()

	if frame.ConvID == regConv && regConv != 0 {
		val, err := frame.DecodePayload()
		if isErr {
			msg := "register_error"
			if err == nil && val.Tag == TagStr {
				msg = val.Str
			}
			select {
			case s.regAckCh <- regAckResult{err: errors.New(msg)}:
			default:
			}
			return
		}
		if err != nil {
			select {
			case s.regAckCh <- regAckResult{err: err}:
			default:
			}
			return
		}
		ack, err := DecodeRegisterAck(val)
		select {
		case s.regAckCh <- regAckResult{ack: ack, err: err}:
		default:
		}
		return
	}
	if frame.ConvID == drainConv && drainConv != 0 {
		select {
		case s.drainAckCh <- struct{}{}:
		default:
		}
	}
}

func (s *peerSession) handleOpen(ctx context.Context, frame RawFrame) {
	if frame.Route != s.route {
		s.sendError(frame.ConvID, frame.Hops, "no_route")
		return
	}
	if s.draining.Load() {
		s.reject(frame.ConvID, frame.Hops, "worker draining")
		return
	}
	val, err := frame.DecodePayload()
	if err != nil {
		s.reject(frame.ConvID, frame.Hops, err.Error())
		return
	}
	req, err := DecodeTargetJobRequest(val)
	if err != nil {
		s.reject(frame.ConvID, frame.Hops, err.Error())
		return
	}
	chk, ok := s.checkers[req.Target]
	if !ok {
		s.reject(frame.ConvID, frame.Hops, fmt.Sprintf("unknown target %q", req.Target))
		return
	}
	if req.Tier != "check" {
		s.reject(frame.ConvID, frame.Hops, fmt.Sprintf("unsupported tier %q for %q", req.Tier, req.Target))
		return
	}
	reqBytes := uint64(0)
	for _, f := range req.Files {
		reqBytes += uint64(f.Content.ByteLen())
	}
	if req.Stdin != nil {
		reqBytes += uint64(req.Stdin.ByteLen())
	}

	s.mu.Lock()
	if s.inflightBytes+reqBytes > s.cfg.MaxInflightBytes {
		s.mu.Unlock()
		s.reject(frame.ConvID, frame.Hops, "overloaded: max_inflight_bytes exceeded")
		return
	}
	jobCtx := ctx
	var cancel context.CancelFunc
	if req.TimeoutMs > 0 {
		jobCtx, cancel = context.WithTimeout(ctx, time.Duration(req.TimeoutMs)*time.Millisecond)
	} else {
		jobCtx, cancel = context.WithCancel(ctx)
	}
	entry := &jobEntry{
		inID:   frame.ConvID,
		reqSeq: frame.Seq,
		hops:   frame.Hops,
		req:    req,
		chk:    chk,
		bytes:  reqBytes,
		ctx:    jobCtx,
		cancel: cancel,
	}
	s.inflightBytes += reqBytes
	s.inflight[frame.ConvID] = entry
	s.mu.Unlock()

	select {
	case s.jobQueue <- entry:
	default:
		s.reject(frame.ConvID, frame.Hops, "overloaded: job queue full")
		s.releaseJob(entry)
	}
}

func (s *peerSession) workerLoop(ctx context.Context) {
	defer s.wg.Done()
	for {
		select {
		case <-ctx.Done():
			return
		case job, ok := <-s.jobQueue:
			if !ok {
				return
			}
			if job.done.Load() {
				s.releaseJob(job)
				continue
			}
			start := time.Now()
			resp := job.chk.Check(job.ctx, job.req)
			if resp.TimingMs == 0 {
				resp.TimingMs = uint64(time.Since(start).Milliseconds())
			}
			if errors.Is(job.ctx.Err(), context.DeadlineExceeded) && !resp.Ok {
				resp = timeoutResponse(job.req.JobID, job.req.TimeoutMs, resp.TimingMs)
			}
			s.finishJob(job, job.reqSeq, job.hops, resp)
		}
	}
}

func (s *peerSession) releaseJob(job *jobEntry) {
	job.cancel()
	s.mu.Lock()
	delete(s.inflight, job.inID)
	if s.inflightBytes >= job.bytes {
		s.inflightBytes -= job.bytes
	} else {
		s.inflightBytes = 0
	}
	s.mu.Unlock()
}

func (s *peerSession) finishJob(job *jobEntry, reqSeq uint32, hops uint8, resp TargetJobResponse) {
	job.cancel()
	s.mu.Lock()
	delete(s.inflight, job.inID)
	if s.inflightBytes >= job.bytes {
		s.inflightBytes -= job.bytes
	} else {
		s.inflightBytes = 0
	}
	already := job.done.Swap(true)
	if !already {
		if resp.Phase == "timeout" {
			s.stats.JobsTimedOut++
		} else if resp.Ok {
			s.stats.JobsCompleted++
		} else {
			s.stats.JobsFailed++
		}
	}
	s.mu.Unlock()
	if already {
		return
	}
	val, err := resp.Encode()
	if err != nil {
		s.sendError(job.inID, hops, err.Error())
		return
	}
	_ = s.sendFrame(NewValueFrame(FrameItem, FlagEndStream, DefaultTTL, job.inID, reqSeq+1, "", val))
}

func (s *peerSession) reject(convID uint32, hops uint8, msg string) {
	s.mu.Lock()
	s.stats.JobsRejected++
	s.mu.Unlock()
	s.sendError(convID, hops, msg)
}

func (s *peerSession) sendError(convID uint32, hops uint8, msg string) {
	_ = s.sendFrame(NewValueFrame(FrameError, FlagEndStream, DefaultTTL, convID, 0, "", StrValue(msg)))
}

func (s *peerSession) snapshotStats() WorkerStats {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.stats
}

func okResponse(jobID, phase string, timingMs uint64) TargetJobResponse {
	ec := int32(0)
	return TargetJobResponse{
		JobID:    jobID,
		Ok:       true,
		Phase:    phase,
		ExitCode: &ec,
		TimingMs: timingMs,
	}
}

func errResponse(jobID, phase, diagnostics string, timingMs uint64) TargetJobResponse {
	return TargetJobResponse{
		JobID:       jobID,
		Ok:          false,
		Phase:       phase,
		Diagnostics: diagnostics,
		TimingMs:    timingMs,
	}
}

func timeoutResponse(jobID string, timeoutMs, timingMs uint64) TargetJobResponse {
	return errResponse(jobID, "timeout", fmt.Sprintf("job exceeded timeout_ms=%d", timeoutMs), timingMs)
}
