package rt

import (
	"os"
	"reflect"
	"runtime"
	"strconv"
	"sync"
	"testing"
	"time"
)

// Tests for the machine leaf port (`machina:specimen`). The interval and
// ordering tests drive the pure functions and a substituted host read, so
// they hold on every platform; the live-host tests run where a host read
// exists (linux, darwin).

func leafMachineHasHost() bool {
	return runtime.GOOS == "linux" || runtime.GOOS == "darwin"
}

// leafMachineCall runs the registered route.
func leafMachineCall(t *testing.T, args ...interface{}) map[string]interface{} {
	t.Helper()
	handler := leafRoutes["machina:specimen"]
	if handler == nil {
		t.Fatal("machina:specimen is not registered")
	}
	reply, fault := handler(args)
	if fault != nil {
		t.Fatalf("machina:specimen fault = %v", *fault)
	}
	fields, ok := reply.(map[string]interface{})
	if !ok {
		t.Fatalf("reply = %#v, want map", reply)
	}
	return fields
}

// leafMachineUsed reads memory.used_bytes out of a reply.
func leafMachineUsed(t *testing.T, reply map[string]interface{}) int64 {
	t.Helper()
	memory, ok := reply["memory"].(map[string]interface{})
	if !ok {
		t.Fatalf("memory = %#v", reply["memory"])
	}
	used, ok := memory["used_bytes"].(int64)
	if !ok {
		t.Fatalf("used_bytes = %#v", memory["used_bytes"])
	}
	return used
}

type leafMachineCoreRow struct {
	name            string
	busyNs, totalNs int64
}

func leafMachineCoreRows(t *testing.T, reply map[string]interface{}) []leafMachineCoreRow {
	t.Helper()
	list, ok := reply["cores"].([]interface{})
	if !ok {
		t.Fatalf("cores = %#v", reply["cores"])
	}
	rows := []leafMachineCoreRow{}
	for _, item := range list {
		row := item.(map[string]interface{})
		rows = append(rows, leafMachineCoreRow{row["name"].(string), row["busy_ns"].(int64), row["total_ns"].(int64)})
	}
	return rows
}

type leafMachineProcRow struct {
	pid      int64
	command  string
	cpuNs    int64
	memBytes int64
}

func leafMachineProcRows(t *testing.T, reply map[string]interface{}) []leafMachineProcRow {
	t.Helper()
	list, ok := reply["procs"].([]interface{})
	if !ok {
		t.Fatalf("procs = %#v", reply["procs"])
	}
	rows := []leafMachineProcRow{}
	for _, item := range list {
		row := item.(map[string]interface{})
		rows = append(rows, leafMachineProcRow{row["pid"].(int64), row["command"].(string), row["cpu_ns"].(int64), row["mem_bytes"].(int64)})
	}
	return rows
}

func leafMachineProcTicks(pid int64, cpuNs, memBytes uint64) leafMachineProc {
	return leafMachineProc{pid: pid, command: "proc" + strconv.FormatInt(pid, 10), cpuNs: cpuNs, memBytes: memBytes}
}

func leafMachineCoreStates(name string, user, system, idle, nice uint32) leafMachineCore {
	return leafMachineCore{name: name, userTicks: user, systemTicks: system, idleTicks: idle, niceTicks: nice, tickHz: 1_000_000_000}
}

func leafMachineCoreTicks(name string, busy, total uint32) leafMachineCore {
	return leafMachineCoreStates(name, busy, 0, total-busy, 0)
}

func leafMachineProcsOnly(procs []leafMachineProc) *leafMachineCollected {
	return &leafMachineCollected{takenAt: time.Now(), procs: procs}
}

func leafMachineBare(usedBytes uint64) *leafMachineCollected {
	return &leafMachineCollected{takenAt: time.Now(), usedBytes: usedBytes}
}

// leafMachineSubstitute swaps the host read and restores it on cleanup.
func leafMachineSubstitute(t *testing.T, read func() (*leafMachineCollected, *LeafError)) {
	t.Helper()
	saved := leafMachineReadHost
	leafMachineReadHost = read
	t.Cleanup(func() { leafMachineReadHost = saved })
}

func TestLeafMachineRouteRegistered(t *testing.T) {
	if leafRoutes["machina:specimen"] == nil {
		t.Fatal("machina:specimen is not registered")
	}
	if leafRoutes["machina:nope"] != nil {
		t.Fatal("machina:nope must not be registered")
	}
}

func TestLeafMachineSpecimenRejectsBadDeadlines(t *testing.T) {
	cases := [][]interface{}{
		nil,
		{"x"},
		{int64(-1)},
		{int64(1), int64(2)},
	}
	for _, args := range cases {
		reply, fault := leafRoutes["machina:specimen"](args)
		if fault == nil || fault.Kind != LeafKindInvalidArgument || fault.Path != "" || reply != nil {
			t.Errorf("args %#v: reply %#v fault %v, want InvalidArgument", args, reply, fault)
		}
	}
}

func TestLeafMachineDeadlineZeroWithoutPreviousIsStaleAndEmpty(t *testing.T) {
	leafMachineReset()
	got := leafMachineCall(t, int64(0))
	want := map[string]interface{}{
		"stale":  true,
		"age_ms": int64(0),
		"cores":  []interface{}{},
		"memory": map[string]interface{}{"used_bytes": int64(0), "total_bytes": int64(0)},
		"procs":  []interface{}{},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("reply = %#v, want %#v", got, want)
	}
}

func TestLeafMachineFreshSnapshotReportsMemory(t *testing.T) {
	if !leafMachineHasHost() {
		t.Skip("no host read on " + runtime.GOOS)
	}
	leafMachineReset()
	reply := leafMachineCall(t, int64(5000))
	if reply["stale"] != false || reply["age_ms"] != int64(0) {
		t.Fatalf("stale/age = %v/%v, want false/0", reply["stale"], reply["age_ms"])
	}
	for _, core := range leafMachineCoreRows(t, reply) {
		if core.totalNs < core.busyNs || core.busyNs < 0 {
			t.Errorf("core %+v: total below busy", core)
		}
	}
	memory := reply["memory"].(map[string]interface{})
	total, used := memory["total_bytes"].(int64), memory["used_bytes"].(int64)
	if total <= 0 {
		t.Errorf("total_bytes = %d, want positive", total)
	}
	if used < 0 || used > total {
		t.Errorf("used_bytes = %d, total_bytes = %d", used, total)
	}
}

// TestLeafMachineLinuxReportsEveryCore pins that the linux read carries the
// per-core rows; darwin reports none (see leaf_machine_darwin.go).
func TestLeafMachineLinuxReportsEveryCore(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("per-core CPU is a linux figure")
	}
	collected, fault := leafMachineHostRead()
	if fault != nil || len(collected.cores) == 0 {
		t.Fatalf("cores = %v, fault %v", collected, fault)
	}
}

func TestLeafMachineIntervalCoresStateRolloverPreservesInterval(t *testing.T) {
	old := leafMachineMakePrevious(1, &leafMachineCollected{
		takenAt: time.Now(),
		cores:   []leafMachineCore{leafMachineCoreStates("cpu0", 100, 10, ^uint32(0)-5, 20)},
	}, nil)
	fresh := &leafMachineCollected{
		takenAt: old.takenAt.Add(time.Nanosecond),
		cores:   []leafMachineCore{leafMachineCoreStates("cpu0", 105, 12, 2, 21)},
	}
	rows := leafMachineIntervalCores(old, fresh)
	if rows[0].busyNs != 8 || rows[0].totalNs != 16 {
		t.Fatalf("busy/total = %d/%d, want 8/16", rows[0].busyNs, rows[0].totalNs)
	}
}

func TestLeafMachineIntervalCoresDifferencesByName(t *testing.T) {
	old := leafMachineMakePrevious(1, &leafMachineCollected{
		takenAt: time.Now(),
		cores: []leafMachineCore{
			leafMachineCoreTicks("cpu0", 100, 400),
			leafMachineCoreTicks("cpu1", 50, 200),
			leafMachineCoreTicks("cpu9", 1, 2),
		},
	}, nil)
	fresh := &leafMachineCollected{
		takenAt: old.takenAt.Add(time.Nanosecond),
		cores:   []leafMachineCore{leafMachineCoreTicks("cpu1", 80, 260), leafMachineCoreTicks("cpu0", 160, 500)},
	}
	got := leafMachineIntervalCores(old, fresh)
	want := []leafMachineIntervalCore{{"cpu1", 30, 60}, {"cpu0", 60, 100}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %+v, want %+v", got, want)
	}
}

func TestLeafMachineIntervalCoresFirstSnapshotIsZero(t *testing.T) {
	fresh := &leafMachineCollected{
		takenAt: time.Now(),
		cores:   []leafMachineCore{leafMachineCoreTicks("cpu1", 80, 260), leafMachineCoreTicks("cpu0", 160, 500)},
	}
	got := leafMachineIntervalCores(nil, fresh)
	want := []leafMachineIntervalCore{{"cpu1", 0, 0}, {"cpu0", 0, 0}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %+v, want %+v", got, want)
	}
}

type leafMachineProcFigures struct{ pid, cpuNs, memBytes int64 }

func leafMachineProcFiguresOf(rows []leafMachineIntervalProc) []leafMachineProcFigures {
	out := []leafMachineProcFigures{}
	for _, row := range rows {
		out = append(out, leafMachineProcFigures{row.pid, row.cpuNs, row.memBytes})
	}
	return out
}

func TestLeafMachineIntervalProcsDifferencesByPid(t *testing.T) {
	old := leafMachineMakePrevious(1, leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(1, 0, 100), leafMachineProcTicks(2, 500, 200),
	}), nil)
	fresh := leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(2, 900, 220), leafMachineProcTicks(1, 300, 150), leafMachineProcTicks(3, 7, 50),
	})
	got := leafMachineProcFiguresOf(leafMachineIntervalProcs(old, fresh))
	want := []leafMachineProcFigures{{2, 400, 220}, {1, 300, 150}, {3, 0, 50}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %+v, want %+v", got, want)
	}
}

func TestLeafMachineIntervalProcsSubtractsUnsignedBeforeConversion(t *testing.T) {
	aboveInt64Max := uint64(1) << 63
	old := leafMachineMakePrevious(1, leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(1, 500, 0), leafMachineProcTicks(2, aboveInt64Max+100, 0),
	}), nil)
	fresh := leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(1, 100, 0), leafMachineProcTicks(2, aboveInt64Max+500, 0),
	})
	rows := leafMachineIntervalProcs(old, fresh)
	if len(rows) != 2 || rows[0].pid != 2 || rows[0].cpuNs != 400 || rows[1].pid != 1 || rows[1].cpuNs != 0 {
		t.Fatalf("rows = %+v, want pid 2 at 400 then pid 1 at 0", rows)
	}
}

func TestLeafMachineIntervalProcsDropsExitedPid(t *testing.T) {
	old := leafMachineMakePrevious(1, leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(1, 100, 100), leafMachineProcTicks(2, 200, 200),
	}), nil)
	fresh := leafMachineProcsOnly([]leafMachineProc{leafMachineProcTicks(1, 150, 120)})
	got := leafMachineProcFiguresOf(leafMachineIntervalProcs(old, fresh))
	if want := []leafMachineProcFigures{{1, 50, 120}}; !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %+v, want %+v", got, want)
	}
}

func TestLeafMachineIntervalProcsCapsAtMax(t *testing.T) {
	var before, after []leafMachineProc
	for pid := int64(1); pid <= 80; pid++ {
		before = append(before, leafMachineProcTicks(pid, 0, 0))
		after = append(after, leafMachineProcTicks(pid, uint64(pid*1000), 1))
	}
	old := leafMachineMakePrevious(1, leafMachineProcsOnly(before), nil)
	rows := leafMachineIntervalProcs(old, leafMachineProcsOnly(after))
	if len(rows) != leafMachineMaxProcs {
		t.Fatalf("len = %d, want %d", len(rows), leafMachineMaxProcs)
	}
	if rows[0].pid != 80 || rows[0].cpuNs != 80_000 {
		t.Errorf("first = %+v, want pid 80 at 80000", rows[0])
	}
	last := rows[leafMachineMaxProcs-1]
	if last.pid != 17 || last.cpuNs != 17_000 {
		t.Errorf("last = %+v, want pid 17 at 17000", last)
	}
}

func TestLeafMachineIntervalProcsFirstSnapshotIsZeroCpu(t *testing.T) {
	fresh := leafMachineProcsOnly([]leafMachineProc{
		leafMachineProcTicks(3, 700, 30), leafMachineProcTicks(1, 100, 10), leafMachineProcTicks(2, 400, 20),
	})
	got := leafMachineProcFiguresOf(leafMachineIntervalProcs(nil, fresh))
	want := []leafMachineProcFigures{{1, 0, 10}, {2, 0, 20}, {3, 0, 30}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("rows = %+v, want %+v", got, want)
	}
}

func TestLeafMachineScale(t *testing.T) {
	if got := leafMachineTicksToNs(100, 100); got != 1_000_000_000 {
		t.Errorf("100 ticks at 100 Hz = %d", got)
	}
	if got := leafMachineTicksToNs(0, 100); got != 0 {
		t.Errorf("0 ticks = %d", got)
	}
	if got := leafMachineTicksToNs(5, 0); got != 0 {
		t.Errorf("5 ticks at 0 Hz = %d, want 0", got)
	}
	// Four wrapped CPU-state counters can sum past u32; the scale still holds.
	if got := leafMachineTicksToNs(uint64(^uint32(0))+1, 1_000_000_000); got != 4_294_967_296 {
		t.Errorf("2^32 ticks at 1 GHz = %d", got)
	}
	// Apple Silicon timebase: 125/3 ns per tick, 24 MHz.
	if got := leafMachineScale(1000, 1_000_000_000, 24_000_000); got != 41666 {
		t.Errorf("1000 ticks at 24 MHz = %d, want 41666", got)
	}
	// A product past u64 saturates instead of wrapping.
	if got := leafMachineScale(^uint64(0), 1_000_000_000, 1); got != ^uint64(0) {
		t.Errorf("saturating scale = %d", got)
	}
}

func TestLeafMachineCollectSeesOwnProcess(t *testing.T) {
	if !leafMachineHasHost() {
		t.Skip("no host read on " + runtime.GOOS)
	}
	collected, fault := leafMachineHostRead()
	if fault != nil {
		t.Fatalf("host read fault = %v", *fault)
	}
	own := int64(os.Getpid())
	for _, row := range collected.procs {
		if row.pid == own {
			if row.command == "" || row.memBytes == 0 {
				t.Fatalf("own row = %+v, want a command and resident memory", row)
			}
			return
		}
	}
	t.Fatalf("no row for own pid %d among %d rows", own, len(collected.procs))
}

func TestLeafMachineFreshSnapshotReportsProcesses(t *testing.T) {
	if !leafMachineHasHost() {
		t.Skip("no host read on " + runtime.GOOS)
	}
	leafMachineReset()
	leafMachineCall(t, int64(5000))
	fresh := leafMachineProcRows(t, leafMachineCall(t, int64(5000)))
	replay := leafMachineProcRows(t, leafMachineCall(t, int64(0)))
	if len(fresh) == 0 || len(replay) == 0 || len(fresh) > leafMachineMaxProcs || len(replay) > leafMachineMaxProcs {
		t.Fatalf("rows fresh %d replay %d", len(fresh), len(replay))
	}
	pids := func(rows []leafMachineProcRow) []int64 {
		out := []int64{}
		for _, row := range rows {
			out = append(out, row.pid)
		}
		return out
	}
	if !reflect.DeepEqual(pids(fresh), pids(replay)) {
		t.Errorf("replay pids differ from fresh")
	}
	for _, rows := range [][]leafMachineProcRow{fresh, replay} {
		for i, row := range rows {
			if row.command == "" {
				t.Errorf("row %+v has no command", row)
			}
			if i > 0 && rows[i-1].cpuNs < row.cpuNs {
				t.Errorf("rows not sorted by cpu_ns at %d", i)
			}
		}
	}
}

func TestLeafMachineFreshSnapshotCoresAreStable(t *testing.T) {
	if !leafMachineHasHost() {
		t.Skip("no host read on " + runtime.GOOS)
	}
	leafMachineReset()
	first := leafMachineCoreRows(t, leafMachineCall(t, int64(5000)))
	second := leafMachineCoreRows(t, leafMachineCall(t, int64(5000)))
	replay := leafMachineCoreRows(t, leafMachineCall(t, int64(0)))
	if runtime.GOOS == "linux" && len(first) == 0 {
		t.Fatal("linux reports no cores")
	}
	names := func(rows []leafMachineCoreRow) []string {
		out := []string{}
		for _, row := range rows {
			out = append(out, row.name)
		}
		return out
	}
	if !reflect.DeepEqual(names(second), names(first)) || !reflect.DeepEqual(names(replay), names(first)) {
		t.Errorf("core names drift: %v %v %v", names(first), names(second), names(replay))
	}
	for _, rows := range [][]leafMachineCoreRow{first, second, replay} {
		for _, row := range rows {
			if row.totalNs < row.busyNs || row.busyNs < 0 {
				t.Errorf("core %+v: bad interval", row)
			}
		}
	}
}

func TestLeafMachineOutOfOrderGuardRejectsOlderGeneration(t *testing.T) {
	leafMachineReset()
	leafMachineStoreIfNewer(leafMachineMakePrevious(2, leafMachineBare(222), nil))
	// The late straggler of an earlier read: it started first, so its
	// generation is behind the slot's even though its takenAt is newer.
	leafMachineStoreIfNewer(leafMachineMakePrevious(1, leafMachineBare(111), nil))
	reply := leafMachineCall(t, int64(0))
	if reply["stale"] != true || leafMachineUsed(t, reply) != 222 {
		t.Fatalf("reply = %#v, want stale 222", reply)
	}
	leafMachineStoreIfNewer(leafMachineMakePrevious(3, leafMachineBare(333), nil))
	if used := leafMachineUsed(t, leafMachineCall(t, int64(0))); used != 333 {
		t.Fatalf("used = %d, want 333 after a newer generation", used)
	}
}

// A late read lands with no slot of its own, so its intervals are measured
// against the snapshot already in the slot; rendering against nothing would
// report zero CPU even though the counters moved. The poll waits for the late
// snapshot to become visible instead of sleeping a fixed time.
func TestLeafMachineLateResultRendersIntervalsAgainstPreviousSnapshot(t *testing.T) {
	leafMachineReset()
	leafMachineStoreIfNewer(leafMachineMakePrevious(0, &leafMachineCollected{
		takenAt:    time.Now(),
		cores:      []leafMachineCore{leafMachineCoreTicks("cpu0", 100, 400), leafMachineCoreTicks("cpu1", 50, 200)},
		usedBytes:  111,
		totalBytes: 1000,
		procs:      []leafMachineProc{leafMachineProcTicks(7, 1000, 500), leafMachineProcTicks(8, 2000, 600)},
	}, nil))

	release := make(chan struct{})
	leafMachineSubstitute(t, func() (*leafMachineCollected, *LeafError) {
		<-release
		return &leafMachineCollected{
			takenAt:    time.Now(),
			cores:      []leafMachineCore{leafMachineCoreTicks("cpu0", 160, 500), leafMachineCoreTicks("cpu1", 80, 260)},
			usedBytes:  222,
			totalBytes: 1000,
			procs: []leafMachineProc{
				leafMachineProcTicks(7, 1400, 520), leafMachineProcTicks(8, 2300, 610), leafMachineProcTicks(9, 99, 70),
			},
		}, nil
	})

	// The read times out while the substitute blocks; the seeded snapshot is
	// the only baseline it can difference against.
	timedOut := leafMachineCall(t, int64(1))
	close(release)

	var late map[string]interface{}
	for i := 0; i < 400; i++ {
		reply := leafMachineCall(t, int64(0))
		if leafMachineUsed(t, reply) == 222 {
			late = reply
			break
		}
		time.Sleep(5 * time.Millisecond)
	}
	if late == nil {
		t.Fatal("late snapshot never landed in the slot")
	}
	if timedOut["stale"] != true || leafMachineUsed(t, timedOut) != 111 {
		t.Fatalf("timed-out reply = %#v, want stale 111", timedOut)
	}
	wantCores := []leafMachineCoreRow{{"cpu0", 60, 100}, {"cpu1", 30, 60}}
	if got := leafMachineCoreRows(t, late); !reflect.DeepEqual(got, wantCores) {
		t.Errorf("cores = %+v, want %+v", got, wantCores)
	}
	wantProcs := []leafMachineProcRow{{7, "proc7", 400, 520}, {8, "proc8", 300, 610}, {9, "proc9", 0, 70}}
	if gotProcs := leafMachineProcRows(t, late); !reflect.DeepEqual(gotProcs, wantProcs) {
		t.Errorf("procs = %+v, want %+v", gotProcs, wantProcs)
	}

	// A straggler that is not newer than the stored one is still rejected.
	leafMachineStoreLate(1, leafMachineBare(333))
	if used := leafMachineUsed(t, leafMachineCall(t, int64(0))); used != 222 {
		t.Fatalf("used = %d after a stale straggler, want 222", used)
	}
}

// On correct code the final assertion is timing-independent: the stored
// generation 2 is ahead of the timed-out read's generation 1, so the late
// value can never land. The bounded wait gives a regression (an
// unconditional slot write) time to fire.
func TestLeafMachineLateWatcherResultDoesNotOverwriteNewerSuccess(t *testing.T) {
	leafMachineReset()
	release := make(chan struct{})
	var mu sync.Mutex
	calls := 0
	leafMachineSubstitute(t, func() (*leafMachineCollected, *LeafError) {
		mu.Lock()
		calls++
		first := calls == 1
		mu.Unlock()
		if first {
			<-release
			return leafMachineBare(111), nil
		}
		return leafMachineBare(222), nil
	})

	timedOut := leafMachineCall(t, int64(1))
	fresh := leafMachineCall(t, int64(5000))
	close(release)
	time.Sleep(500 * time.Millisecond)
	after := leafMachineCall(t, int64(0))

	if timedOut["stale"] != true || leafMachineUsed(t, timedOut) != 0 {
		t.Errorf("timed-out reply = %#v, want stale 0", timedOut)
	}
	if fresh["stale"] != false || leafMachineUsed(t, fresh) != 222 {
		t.Errorf("fresh reply = %#v, want fresh 222", fresh)
	}
	if after["stale"] != true || leafMachineUsed(t, after) != 222 {
		t.Errorf("replay = %#v, want stale 222", after)
	}
}

func TestLeafMachineHostReadFaultPropagates(t *testing.T) {
	leafMachineReset()
	leafMachineSubstitute(t, func() (*leafMachineCollected, *LeafError) {
		return nil, leafError(LeafKindUnavailable, "")
	})
	reply, fault := leafRoutes["machina:specimen"]([]interface{}{int64(5000)})
	if fault == nil || fault.Kind != LeafKindUnavailable || fault.Path != "" || reply != nil {
		t.Fatalf("reply %#v fault %v, want Unavailable", reply, fault)
	}
}

func TestLeafMachineSubstitutedReadFeedsReply(t *testing.T) {
	leafMachineReset()
	leafMachineSubstitute(t, func() (*leafMachineCollected, *LeafError) {
		return leafMachineBare(777), nil
	})
	reply := leafMachineCall(t, int64(5000))
	if reply["stale"] != false || leafMachineUsed(t, reply) != 777 {
		t.Fatalf("reply = %#v, want fresh 777", reply)
	}
}

func TestLeafMachineParseProcStat(t *testing.T) {
	content := "cpu  100 5 50 1000 20 3 4 1 0 0\n" +
		"cpu0 40 2 20 500 10 1 2 1 0 0\n" +
		"cpu1 60 3 30 500 10 2 2 0 0 0\n" +
		"intr 123\n"
	got := leafMachineParseProcStat(content, 100)
	want := []leafMachineCore{
		{name: "cpu0", userTicks: 40, niceTicks: 2, systemTicks: 24, idleTicks: 510, tickHz: 100},
		{name: "cpu1", userTicks: 60, niceTicks: 3, systemTicks: 34, idleTicks: 510, tickHz: 100},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("cores = %+v, want %+v", got, want)
	}
}

func TestLeafMachineParseMeminfo(t *testing.T) {
	used, total, ok := leafMachineParseMeminfo("MemTotal:  1000 kB\nMemFree: 100 kB\nMemAvailable: 400 kB\n")
	if !ok || total != 1000*1024 || used != 600*1024 {
		t.Fatalf("used %d total %d ok %v", used, total, ok)
	}
	used, total, ok = leafMachineParseMeminfo("MemTotal: 1000 kB\nMemFree: 100 kB\nBuffers: 50 kB\nCached: 150 kB\n")
	if !ok || total != 1000*1024 || used != 700*1024 {
		t.Fatalf("fallback used %d total %d ok %v", used, total, ok)
	}
	if _, _, ok = leafMachineParseMeminfo("MemFree: 100 kB\n"); ok {
		t.Fatal("meminfo without MemTotal must fail")
	}
}

func TestLeafMachineParsePidStat(t *testing.T) {
	line := "42 (my (weird) cmd) S 1 42 42 0 -1 4194560 100 0 0 0 7 3 0 0 20 0 1 0 100 1000000 250 18446744073709551615 0\n"
	command, ticks, rss, ok := leafMachineParsePidStat(line)
	if !ok || command != "my (weird) cmd" || ticks != 10 || rss != 250 {
		t.Fatalf("got %q ticks %d rss %d ok %v", command, ticks, rss, ok)
	}
	if _, _, _, ok = leafMachineParsePidStat("42 (short) S 1"); ok {
		t.Fatal("truncated stat line must fail")
	}
}
