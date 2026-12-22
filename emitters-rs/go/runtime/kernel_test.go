package rt

import (
	"errors"
	"fmt"
	"reflect"
	"runtime"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func TestKernelLaunchChunkRangesMatchWorkgroupPartition(t *testing.T) {
	for _, tc := range []struct {
		lanes   int
		workers int
	}{
		{1, 1}, {3, 4}, {16, 4}, {17, 4}, {1000, 18}, {0, 3},
	} {
		count := max(1, min(tc.lanes, 4*tc.workers))
		ranges := make([][2]int, count)
		err := KernelLaunch(tc.lanes, tc.workers, func(chunk, lo, hi int) *LaneFault {
			ranges[chunk] = [2]int{lo, hi}
			return nil
		})
		if err != nil {
			t.Fatalf("KernelLaunch(%d, %d): %v", tc.lanes, tc.workers, err)
		}
		if len(ranges) != count {
			t.Fatalf("KernelLaunch(%d, %d) got %d chunks, want %d", tc.lanes, tc.workers, len(ranges), count)
		}
		total := max(0, tc.lanes)
		next := 0
		for chunk, got := range ranges {
			base, extra := total/count, total%count
			wantLo := chunk*base + min(chunk, extra)
			wantHi := wantLo + base
			if chunk < extra {
				wantHi++
			}
			if got != [2]int{wantLo, wantHi} || got[0] != next {
				t.Fatalf("total %d chunk %d range %v, want [%d,%d)", total, chunk, got, wantLo, wantHi)
			}
			next = got[1]
		}
		if next != total {
			t.Fatalf("ranges cover [0,%d), want [0,%d)", next, total)
		}
	}
}

func TestKernelLaunchBoundsConcurrentBodies(t *testing.T) {
	const workers = 3
	var active, peak atomic.Int32
	err := KernelLaunch(500, workers, func(_ int, _, _ int) *LaneFault {
		n := active.Add(1)
		for old := peak.Load(); n > old && !peak.CompareAndSwap(old, n); old = peak.Load() {
		}
		time.Sleep(time.Millisecond)
		active.Add(-1)
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if got := peak.Load(); got > workers {
		t.Fatalf("peak concurrent bodies = %d, workers = %d", got, workers)
	}
}

func TestKernelLaunchDoesNotChangeGOMAXPROCS(t *testing.T) {
	before := runtime.GOMAXPROCS(0)
	if err := KernelLaunch(100, 2, func(_ int, _, _ int) *LaneFault { return nil }); err != nil {
		t.Fatal(err)
	}
	if after := runtime.GOMAXPROCS(0); after != before {
		t.Fatalf("GOMAXPROCS changed from %d to %d", before, after)
	}
}

func TestKernelOutDisjointWritesAreWorkerCountIndependent(t *testing.T) {
	const lanes = 64
	var want []int
	for _, workers := range []int{1, 2, 3, 7, 8} {
		out := NewKernelOut(4, make([]int, lanes))
		err := KernelLaunch(lanes, workers, func(chunk, lo, hi int) *LaneFault {
			for lane := lo; lane < hi; lane++ {
				if err := out.Write(chunk, lane, lane, lane+1); err != nil {
					panic(err)
				}
			}
			return nil
		})
		if err != nil {
			t.Fatalf("workers %d: launch: %v", workers, err)
		}
		got, err := out.Publish(nil)
		if err != nil {
			t.Fatalf("workers %d: publish: %v", workers, err)
		}
		if workers == 1 {
			want = got
		} else if !reflect.DeepEqual(got, want) {
			t.Fatalf("workers %d output differs from workers 1", workers)
		}
	}
}

func TestKernelOutReadsChunkOverlayButNotOtherChunks(t *testing.T) {
	out := NewKernelOut(0, []int{10})
	if err := out.Write(2, 5, 0, 20); err != nil {
		t.Fatal(err)
	}
	if got, err := out.Read(2, 0); err != nil || got != 20 {
		t.Fatalf("same chunk read = %d, %v; want 20", got, err)
	}
	if got, err := out.Read(1, 0); err != nil || got != 10 {
		t.Fatalf("other chunk read = %d, %v; want snapshot 10", got, err)
	}
}

func TestKernelOutDropsSnapshotValuesAndRejectsOverlap(t *testing.T) {
	out := NewKernelOut(7, []int64{11, 22, 33, 44})
	err := KernelLaunch(16, 2, func(chunk, lo, hi int) *LaneFault {
		if chunk == 0 {
			if err := out.Write(chunk, lo, 0, 11); err != nil {
				panic(err)
			}
			if err := out.Write(chunk, lo, 1, 101); err != nil {
				panic(err)
			}
		}
		if chunk == 1 {
			if err := out.Write(chunk, lo, 0, 11); err != nil {
				panic(err)
			}
			if err := out.Write(chunk, lo, 1, 202); err != nil {
				panic(err)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	got, err := out.Publish(nil)
	if err == nil || err.Error() != "buffer 7: chunks 0 and 1 both write bytes 8..16 (lanes must write disjoint ranges)" {
		t.Fatalf("overlap error = %v", err)
	}
	if !reflect.DeepEqual(got, []int64{11, 22, 33, 44}) {
		t.Fatalf("overlap changed output: %v", got)
	}
}

func TestKernelOutFaultPublishesPrefixAndSuppressesLaterChunks(t *testing.T) {
	const lanes = 64
	out := NewKernelOut(2, make([]int, lanes))
	laterFaultFinished := make(chan struct{})
	launchErr := KernelLaunch(lanes, 7, func(chunk, lo, hi int) *LaneFault {
		for lane := lo; lane < hi; lane++ {
			if err := out.Write(chunk, lane, lane, lane+1); err != nil {
				panic(err)
			}
			if lane == 37 {
				<-laterFaultFinished
				return &LaneFault{Lane: lane, Err: errors.New("stopped")}
			}
			if lane == 60 {
				close(laterFaultFinished)
				return &LaneFault{Lane: lane, Err: errors.New("stopped")}
			}
		}
		return nil
	})
	var fault *LaunchFault
	if !errors.As(launchErr, &fault) || fault.Lane != 37 {
		t.Fatalf("launch error = %v, want lane 37 fault", launchErr)
	}
	wantChunk := -1
	count := kernelChunkCount(lanes, 7)
	for chunk := range count {
		lo, hi := kernelChunkRange(lanes, chunk, count)
		if lo <= 37 && 37 < hi {
			wantChunk = chunk
			break
		}
	}
	if fault.Chunk != wantChunk {
		t.Fatalf("fault chunk = %d, want earliest faulting chunk %d", fault.Chunk, wantChunk)
	}
	got, err := out.Publish(launchErr)
	if err != nil {
		t.Fatalf("publish: %v", err)
	}
	for lane, value := range got {
		want := 0
		if lane <= 37 {
			want = lane + 1
		}
		if value != want {
			t.Fatalf("lane %d = %d, want %d (full output %s)", lane, value, want, fmt.Sprint(got))
		}
	}
	if !strings.Contains(launchErr.Error(), "chunk ") {
		t.Fatalf("fault error lacks chunk identity: %v", launchErr)
	}
}

func TestKernelOutSameChunkLastWriteAndEqualSnapshotAreSparse(t *testing.T) {
	out := NewKernelOut(1, []int{5, 6})
	if err := out.Write(0, 0, 0, 9); err != nil {
		t.Fatal(err)
	}
	if err := out.Write(0, 1, 0, 5); err != nil {
		t.Fatal(err)
	}
	got, err := out.Publish(nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(got, []int{5, 6}) {
		t.Fatalf("published %v, want snapshot", got)
	}
}

func TestKernelChunkCountAvoidsWorkerBudgetOverflow(t *testing.T) {
	if got := kernelChunkCount(10, int(^uint(0)>>1)); got != 10 {
		t.Fatalf("chunk count with saturated worker budget = %d, want 10", got)
	}
}

func TestKernelLaunchPropagatesEarliestChunkPanicToCaller(t *testing.T) {
	laterPanicked := make(chan struct{})
	var recovered any
	func() {
		defer func() {
			recovered = recover()
		}()
		_ = KernelLaunch(32, 4, func(chunk, _, _ int) *LaneFault {
			if chunk == 2 {
				<-laterPanicked
				panic(TrapFail("earliest chunk trap"))
			}
			if chunk == 5 {
				close(laterPanicked)
				panic(TrapFail("later chunk trap"))
			}
			return nil
		})
	}()
	trap, ok := recovered.(FaberTrap)
	if !ok {
		t.Fatalf("recovered = %T (%v), want FaberTrap", recovered, recovered)
	}
	if trap.Text != "earliest chunk trap" || trap.Class != ExitProgramLogic {
		t.Fatalf("recovered trap = %+v, want earliest chunk trap (class %d)", trap, ExitProgramLogic)
	}
}
