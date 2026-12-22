package rt

import (
	"os"
	"strconv"
	"time"
)

// The linux host read for `machina:specimen`: per-core CPU from /proc/stat,
// memory from /proc/meminfo, the process table from /proc/<pid>/stat.

// leafMachineLinuxHz is the tick rate /proc publishes its CPU counters
// against (USER_HZ). It is 100 on every Linux architecture Go targets; the
// standard library has no sysconf(_SC_CLK_TCK) to ask.
const leafMachineLinuxHz = 100

func leafMachineHostRead() (*leafMachineCollected, *LeafError) {
	stat, err := os.ReadFile("/proc/stat")
	if err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	meminfo, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return nil, leafError(LeafKindUnavailable, "")
	}
	used, total, ok := leafMachineParseMeminfo(string(meminfo))
	if !ok {
		return nil, leafError(LeafKindUnavailable, "")
	}
	return &leafMachineCollected{
		takenAt:    time.Now(),
		cores:      leafMachineParseProcStat(string(stat), leafMachineLinuxHz),
		usedBytes:  used,
		totalBytes: total,
		procs:      leafMachineLinuxProcs(),
	}, nil
}

// leafMachineLinuxProcs reads every numeric /proc entry. Process rows are
// best-effort: an unreadable listing costs the snapshot its process table,
// and a process that exits mid-read is skipped.
func leafMachineLinuxProcs() []leafMachineProc {
	entries, err := os.ReadDir("/proc")
	if err != nil {
		return nil
	}
	pageSize := uint64(os.Getpagesize())
	procs := make([]leafMachineProc, 0, len(entries))
	for _, entry := range entries {
		pid, err := strconv.ParseInt(entry.Name(), 10, 64)
		if err != nil || pid < 0 {
			continue
		}
		content, err := os.ReadFile("/proc/" + entry.Name() + "/stat")
		if err != nil {
			continue
		}
		command, cpuTicks, rssPages, ok := leafMachineParsePidStat(string(content))
		if !ok {
			continue
		}
		procs = append(procs, leafMachineProc{
			pid:      pid,
			command:  command,
			cpuNs:    leafMachineTicksToNs(cpuTicks, leafMachineLinuxHz),
			memBytes: rssPages * pageSize,
		})
	}
	return procs
}
