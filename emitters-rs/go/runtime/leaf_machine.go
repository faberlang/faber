package rt

import (
	"math"
	"math/bits"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Go port of the shared machine leaf (crates/faber-leaf/src/machine.rs): the
// one `machina:specimen` route. Faber is one thread, so a host call blocks the
// program until it returns; the read therefore runs on its own goroutine, the
// call waits at most `deadline_ms`, and a straggler is never cancelled: it
// keeps running and lands in the previous slot when it finishes. A deadline of
// 0 means never wait: the reply is the previous slot, with no read started.
//
// The host read itself is per platform (leaf_machine_linux.go,
// leaf_machine_darwin.go, leaf_machine_other.go): each defines
// leafMachineHostRead. This file owns the slot, the differencing, the
// ordering rules and the reply shape, plus the pure /proc parsers the linux
// read uses (kept here so they build and test on every platform).

// leafMachineMaxProcs is the process-table cap for one snapshot; the sampler
// keeps the busiest rows.
const leafMachineMaxProcs = 64

// leafMachineCore is one core's finite-width CPU state counters from one
// host sample. The counters are 32-bit and differenced with wrap-around, so
// one state's rollover cannot erase progress in another.
type leafMachineCore struct {
	name        string
	userTicks   uint32
	systemTicks uint32
	idleTicks   uint32
	niceTicks   uint32
	tickHz      uint64
}

// leafMachineProc is one process row's absolute CPU and resident-memory
// figures.
type leafMachineProc struct {
	pid      int64
	command  string
	cpuNs    uint64
	memBytes uint64
}

// leafMachineCollected is one host read, stamped when it completed.
type leafMachineCollected struct {
	takenAt    time.Time
	cores      []leafMachineCore
	usedBytes  uint64
	totalBytes uint64
	procs      []leafMachineProc
}

// leafMachineIntervalCore is one core's busy/total nanoseconds across the
// sampling interval.
type leafMachineIntervalCore struct {
	name    string
	busyNs  int64
	totalNs int64
}

// leafMachineIntervalProc is one process row's CPU and memory across the
// sampling interval.
type leafMachineIntervalProc struct {
	pid      int64
	command  string
	cpuNs    int64
	memBytes int64
}

// leafMachineRendered is the snapshot a reply replays, in interval units.
type leafMachineRendered struct {
	cores      []leafMachineIntervalCore
	usedBytes  int64
	totalBytes int64
	procs      []leafMachineIntervalProc
}

// leafMachinePrevious is the last completed sample: absolutes for
// differencing, render for replay.
type leafMachinePrevious struct {
	// generation is the issue order of the read that produced this snapshot.
	// A straggler whose generation is older than the slot's is rejected on
	// arrival.
	generation uint64
	takenAt    time.Time
	cores      []leafMachineCore
	procs      []leafMachineProc
	rendered   leafMachineRendered
}

var (
	leafMachineMu       sync.Mutex
	leafMachineSlot     *leafMachinePrevious
	leafMachineGenerate atomic.Uint64
)

// leafMachineReadHost is the reader goroutine's host read. Tests substitute
// it so they can drive the reader deterministically on any platform.
var leafMachineReadHost = leafMachineHostRead

func init() {
	registerLeaf("machina:specimen", leafMachineSpecimen)
}

// leafMachineReset drops the previous sample. Test isolation only.
func leafMachineReset() {
	leafMachineMu.Lock()
	leafMachineSlot = nil
	leafMachineMu.Unlock()
}

// leafMachineSpecimen answers `machina:specimen`: one host snapshot, bounded
// by a deadline in milliseconds.
func leafMachineSpecimen(args []interface{}) (interface{}, *LeafError) {
	if len(args) != 1 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	deadlineMs, fault := leafArgInt("machina:specimen", args, 0)
	if fault != nil {
		return nil, fault
	}
	if deadlineMs < 0 {
		return nil, leafError(LeafKindInvalidArgument, "")
	}
	// 0 means "never wait": no goroutine is started, so the reply is the
	// slot's contents by construction and deadline 0 stays deterministic.
	if deadlineMs == 0 {
		return leafMachinePreviousReply(), nil
	}
	// The generation is taken before the read starts, so a straggler that
	// started first can never outrank a snapshot that started later.
	generation := leafMachineGenerate.Add(1)
	type outcome struct {
		collected *leafMachineCollected
		fault     *LeafError
	}
	results := make(chan outcome, 1)
	read := leafMachineReadHost
	go func() {
		collected, fault := read()
		// Buffered: a late value is held for the watcher without blocking
		// the read.
		results <- outcome{collected, fault}
	}()
	timer := time.NewTimer(leafMachineWait(deadlineMs))
	defer timer.Stop()
	select {
	case result := <-results:
		if result.fault != nil {
			return nil, result.fault
		}
		return leafMachineStoreAndRender(generation, result.collected), nil
	case <-timer.C:
		// The earlier read is never cancelled: it keeps running and its
		// late value becomes the next previous slot.
		go func() {
			if late := <-results; late.fault == nil {
				leafMachineStoreLate(generation, late.collected)
			}
		}()
		return leafMachinePreviousReply(), nil
	}
}

// leafMachineWait converts a millisecond deadline to a Duration, saturating
// at the largest representable duration.
func leafMachineWait(ms int64) time.Duration {
	if ms > int64(math.MaxInt64)/int64(time.Millisecond) {
		return time.Duration(math.MaxInt64)
	}
	return time.Duration(ms) * time.Millisecond
}

// leafMachineStoreAndRender differences a fresh read against the slot's
// snapshot, stores it if it is newer than the slot, and returns its reply.
func leafMachineStoreAndRender(generation uint64, fresh *leafMachineCollected) interface{} {
	leafMachineMu.Lock()
	defer leafMachineMu.Unlock()
	rendered := leafMachineRender(leafMachineBaseline(fresh), fresh)
	leafMachineStoreIfNewerLocked(leafMachineMakePrevious(generation, fresh, &rendered))
	return leafMachineSnapshotReply(&rendered, false, 0)
}

// leafMachineBaseline is the slot's snapshot when it can serve as the
// interval base for fresh: one sampled after fresh is not a prefix of its
// counters. The caller holds leafMachineMu.
func leafMachineBaseline(fresh *leafMachineCollected) *leafMachinePrevious {
	if leafMachineSlot != nil && !leafMachineSlot.takenAt.After(fresh.takenAt) {
		return leafMachineSlot
	}
	return nil
}

// leafMachineStoreIfNewer stores previous only if it is newer than the
// slot's current snapshot.
func leafMachineStoreIfNewer(previous *leafMachinePrevious) {
	leafMachineMu.Lock()
	leafMachineStoreIfNewerLocked(previous)
	leafMachineMu.Unlock()
}

func leafMachineStoreIfNewerLocked(previous *leafMachinePrevious) {
	if leafMachineSlot == nil || leafMachineSlot.generation < previous.generation {
		leafMachineSlot = previous
	}
}

// leafMachineStoreLate stores a late collection against the snapshot that is
// current when it lands. A late read never had a slot of its own, so the
// stored snapshot is the only interval baseline available; rendering against
// nothing would drop the CPU signal from every replay even though the
// counters moved. A slot with a newer generation rejects the straggler
// outright.
func leafMachineStoreLate(generation uint64, collected *leafMachineCollected) {
	leafMachineMu.Lock()
	defer leafMachineMu.Unlock()
	if leafMachineSlot != nil && leafMachineSlot.generation >= generation {
		return
	}
	rendered := leafMachineRender(leafMachineBaseline(collected), collected)
	leafMachineSlot = leafMachineMakePrevious(generation, collected, &rendered)
}

func leafMachineMakePrevious(generation uint64, collected *leafMachineCollected, rendered *leafMachineRendered) *leafMachinePrevious {
	if rendered == nil {
		fresh := leafMachineRender(nil, collected)
		rendered = &fresh
	}
	return &leafMachinePrevious{
		generation: generation,
		takenAt:    collected.takenAt,
		cores:      collected.cores,
		procs:      collected.procs,
		rendered:   *rendered,
	}
}

func leafMachineRender(old *leafMachinePrevious, fresh *leafMachineCollected) leafMachineRendered {
	return leafMachineRendered{
		cores:      leafMachineIntervalCores(old, fresh),
		usedBytes:  leafMachineClampInt64(fresh.usedBytes),
		totalBytes: leafMachineClampInt64(fresh.totalBytes),
		procs:      leafMachineIntervalProcs(old, fresh),
	}
}

func leafMachineClampInt64(value uint64) int64 {
	if value > math.MaxInt64 {
		return math.MaxInt64
	}
	return int64(value)
}

// leafMachineScale returns ticks*mul/div, saturating at the largest uint64
// and 0 when div is zero (a host that publishes no scale reports 0 instead
// of dividing).
func leafMachineScale(ticks, mul, div uint64) uint64 {
	if div == 0 {
		return 0
	}
	hi, lo := bits.Mul64(ticks, mul)
	if hi >= div {
		return math.MaxUint64
	}
	quotient, _ := bits.Div64(hi, lo, div)
	return quotient
}

// leafMachineTicksToNs converts host processor counters, whose unit is one
// scheduling tick at hz per second, to nanoseconds.
func leafMachineTicksToNs(ticks, hz uint64) uint64 {
	return leafMachineScale(ticks, 1_000_000_000, hz)
}

func leafMachineIntervalCores(old *leafMachinePrevious, fresh *leafMachineCollected) []leafMachineIntervalCore {
	rows := make([]leafMachineIntervalCore, 0, len(fresh.cores))
	for _, core := range fresh.cores {
		var busyNs, totalNs uint64
		if old != nil {
			for _, previous := range old.cores {
				if previous.name != core.name {
					continue
				}
				// Difference each state before summing so one state's
				// rollover cannot erase progress in another (or make
				// total < busy). uint32 subtraction wraps.
				user := core.userTicks - previous.userTicks
				system := core.systemTicks - previous.systemTicks
				idle := core.idleTicks - previous.idleTicks
				nice := core.niceTicks - previous.niceTicks
				busy := uint64(user) + uint64(system) + uint64(nice)
				total := busy + uint64(idle)
				busyNs = leafMachineTicksToNs(busy, core.tickHz)
				totalNs = leafMachineTicksToNs(total, core.tickHz)
				break
			}
		}
		rows = append(rows, leafMachineIntervalCore{
			name:    core.name,
			busyNs:  leafMachineClampInt64(busyNs),
			totalNs: leafMachineClampInt64(totalNs),
		})
	}
	return rows
}

func leafMachineIntervalProcs(old *leafMachinePrevious, fresh *leafMachineCollected) []leafMachineIntervalProc {
	rows := make([]leafMachineIntervalProc, 0, len(fresh.procs))
	for _, row := range fresh.procs {
		var cpuNs uint64
		if old != nil {
			for _, previous := range old.procs {
				if previous.pid != row.pid {
					continue
				}
				// Subtract the unsigned counters before converting, so a
				// counter above the signed range still differences.
				if row.cpuNs > previous.cpuNs {
					cpuNs = row.cpuNs - previous.cpuNs
				}
				break
			}
		}
		rows = append(rows, leafMachineIntervalProc{
			pid:      row.pid,
			command:  row.command,
			cpuNs:    leafMachineClampInt64(cpuNs),
			memBytes: leafMachineClampInt64(row.memBytes),
		})
	}
	sort.SliceStable(rows, func(i, j int) bool {
		if rows[i].cpuNs != rows[j].cpuNs {
			return rows[i].cpuNs > rows[j].cpuNs
		}
		return rows[i].pid < rows[j].pid
	})
	if len(rows) > leafMachineMaxProcs {
		rows = rows[:leafMachineMaxProcs]
	}
	return rows
}

// leafMachinePreviousReply replays the slot, stale, with its age; an empty
// slot replays an empty snapshot.
func leafMachinePreviousReply() interface{} {
	leafMachineMu.Lock()
	defer leafMachineMu.Unlock()
	if leafMachineSlot == nil {
		return leafMachineSnapshotReply(&leafMachineRendered{}, true, 0)
	}
	return leafMachineSnapshotReply(&leafMachineSlot.rendered, true, time.Since(leafMachineSlot.takenAt).Milliseconds())
}

func leafMachineSnapshotReply(rendered *leafMachineRendered, stale bool, ageMs int64) interface{} {
	cores := make([]interface{}, 0, len(rendered.cores))
	for _, core := range rendered.cores {
		cores = append(cores, map[string]interface{}{
			"name":     core.name,
			"busy_ns":  core.busyNs,
			"total_ns": core.totalNs,
		})
	}
	procs := make([]interface{}, 0, len(rendered.procs))
	for _, row := range rendered.procs {
		procs = append(procs, map[string]interface{}{
			"pid":       row.pid,
			"command":   row.command,
			"cpu_ns":    row.cpuNs,
			"mem_bytes": row.memBytes,
		})
	}
	return map[string]interface{}{
		"stale":  stale,
		"age_ms": ageMs,
		"cores":  cores,
		"memory": map[string]interface{}{
			"used_bytes":  rendered.usedBytes,
			"total_bytes": rendered.totalBytes,
		},
		"procs": procs,
	}
}

// leafMachineParseProcStat reads the per-core `cpuN` rows of /proc/stat
// (the aggregate `cpu` row is skipped). Counters are USER_HZ ticks; they are
// kept modulo 2^32, which the interval differencing wraps over.
// busy states are user, nice and system (plus irq, softirq and steal); idle
// is idle plus iowait.
func leafMachineParseProcStat(content string, hz uint64) []leafMachineCore {
	var cores []leafMachineCore
	for _, line := range strings.Split(content, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 5 || !strings.HasPrefix(fields[0], "cpu") || len(fields[0]) == 3 {
			continue
		}
		if _, err := strconv.ParseUint(fields[0][3:], 10, 32); err != nil {
			continue
		}
		value := func(index int) uint64 {
			if index >= len(fields) {
				return 0
			}
			parsed, err := strconv.ParseUint(fields[index], 10, 64)
			if err != nil {
				return 0
			}
			return parsed
		}
		// cpuN user nice system idle iowait irq softirq steal ...
		cores = append(cores, leafMachineCore{
			name:        fields[0],
			userTicks:   uint32(value(1)),
			niceTicks:   uint32(value(2)),
			systemTicks: uint32(value(3) + value(6) + value(7) + value(8)),
			idleTicks:   uint32(value(4) + value(5)),
			tickHz:      hz,
		})
	}
	return cores
}

// leafMachineParseMeminfo reads /proc/meminfo: total memory and used memory,
// used being total less MemAvailable (the kernel's own estimate of what can
// be given out without swapping); a kernel without MemAvailable falls back to
// free + buffers + cached.
func leafMachineParseMeminfo(content string) (used, total uint64, ok bool) {
	figures := map[string]uint64{}
	for _, line := range strings.Split(content, "\n") {
		name, rest, found := strings.Cut(line, ":")
		if !found {
			continue
		}
		fields := strings.Fields(rest)
		if len(fields) == 0 {
			continue
		}
		parsed, err := strconv.ParseUint(fields[0], 10, 64)
		if err != nil {
			continue
		}
		if len(fields) > 1 && strings.EqualFold(fields[1], "kB") {
			parsed *= 1024
		}
		figures[name] = parsed
	}
	total, ok = figures["MemTotal"]
	if !ok || total == 0 {
		return 0, 0, false
	}
	available, haveAvailable := figures["MemAvailable"]
	if !haveAvailable {
		available = figures["MemFree"] + figures["Buffers"] + figures["Cached"]
	}
	if available > total {
		available = total
	}
	return total - available, total, true
}

// leafMachineParsePidStat reads one /proc/<pid>/stat line: the command (the
// text between the first '(' and the last ')', which may itself hold spaces
// and parentheses), cumulative user+system CPU ticks and the resident page
// count.
func leafMachineParsePidStat(content string) (command string, cpuTicks, rssPages uint64, ok bool) {
	open := strings.IndexByte(content, '(')
	closing := strings.LastIndexByte(content, ')')
	if open < 0 || closing < open {
		return "", 0, 0, false
	}
	command = content[open+1 : closing]
	// After the command: state(3) ppid(4) ... utime(14) stime(15) ...
	// rss(24); fields[0] here is field 3.
	fields := strings.Fields(content[closing+1:])
	if len(fields) < 22 {
		return "", 0, 0, false
	}
	utime, err1 := strconv.ParseUint(fields[11], 10, 64)
	stime, err2 := strconv.ParseUint(fields[12], 10, 64)
	rss, err3 := strconv.ParseInt(fields[21], 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return "", 0, 0, false
	}
	if rss < 0 {
		rss = 0
	}
	return command, utime + stime, uint64(rss), true
}
