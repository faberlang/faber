//go:build darwin

package rt

import (
	"encoding/binary"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

// The darwin host read for `machina:specimen`, without cgo. The standard
// library exposes sysctl by name (string and uint32 results only) and the raw
// BSD syscall entry; the libproc process listing is the `proc_info` BSD
// syscall that libproc itself wraps, called here directly.

const (
	leafMachineProcInfoListPids = 1 // PROC_INFO_CALL_LISTPIDS
	leafMachineProcInfoPidInfo  = 2 // PROC_INFO_CALL_PIDINFO
	leafMachineProcAllPids      = 1 // PROC_ALL_PIDS
	leafMachineProcTaskAllInfo  = 2 // PROC_PIDTASKALLINFO

	// proc_taskallinfo = proc_bsdinfo (136 bytes) then proc_taskinfo.
	leafMachineTaskAllInfoSize = 232
	leafMachineBsdInfoComm     = 48 // pbi_comm[16]
	leafMachineBsdInfoCommLen  = 16
	leafMachineBsdInfoName     = 64 // pbi_name[32]
	leafMachineBsdInfoNameLen  = 32
	leafMachineTaskInfo        = 136
	leafMachineTaskResident    = leafMachineTaskInfo + 8  // pti_resident_size
	leafMachineTaskUser        = leafMachineTaskInfo + 16 // pti_total_user
	leafMachineTaskSystem      = leafMachineTaskInfo + 24 // pti_total_system
)

func leafMachineHostRead() (*leafMachineCollected, *LeafError) {
	total, err := leafMachineSysctlUint64("hw.memsize")
	if err != nil || total == 0 {
		return nil, leafError(LeafKindUnavailable, "")
	}
	used, ok := leafMachineDarwinUsedMemory(total)
	if !ok {
		return nil, leafError(LeafKindUnavailable, "")
	}
	return &leafMachineCollected{
		takenAt: time.Now(),
		// Per-core CPU counters come only from Mach host_processor_info,
		// which needs cgo or the Mach trap interface; no sysctl or
		// standard-library call carries them. Reported as no cores.
		cores:      nil,
		usedBytes:  used,
		totalBytes: total,
		procs:      leafMachineDarwinProcs(),
	}, nil
}

// leafMachineSysctlUint64 reads an integer sysctl by name, 4 or 8 bytes wide
// (the VM page counters are one or the other by OS build, and
// syscall.SysctlUint32 refuses the wide ones). syscall.Sysctl returns the
// value as a string with one trailing NUL byte dropped, so a little-endian
// integer comes back short by its zero high byte: pad it back.
func leafMachineSysctlUint64(name string) (uint64, error) {
	value, err := syscall.Sysctl(name)
	if err != nil {
		return 0, err
	}
	if len(value) > 8 {
		return 0, syscall.EIO
	}
	var raw [8]byte
	copy(raw[:], value)
	return binary.LittleEndian.Uint64(raw[:]), nil
}

// leafMachineDarwinUsedMemory approximates used memory from the VM page
// sysctls: managed memory less the pages the system can hand back at once
// (free, speculative, file-backed, purgeable). Mach's active/wired/compressor
// page counts are only reachable through host_statistics64, which the
// standard library does not expose; this figure takes in inactive anonymous
// pages and the compressor's pages the way Activity Monitor's "Memory Used"
// does. It never exceeds total.
func leafMachineDarwinUsedMemory(total uint64) (uint64, bool) {
	pageSize, err := leafMachineSysctlUint64("vm.pagesize")
	if err != nil || pageSize == 0 {
		return 0, false
	}
	var reclaimable uint64
	for _, name := range []string{
		"vm.page_free_count",
		"vm.page_speculative_count",
		"vm.page_pageable_external_count",
		"vm.page_purgeable_count",
	} {
		pages, err := leafMachineSysctlUint64(name)
		if err != nil {
			return 0, false
		}
		reclaimable += pages
	}
	reclaimable *= pageSize
	if reclaimable >= total {
		return 0, true
	}
	return total - reclaimable, true
}

// leafMachineProcInfo calls the proc_info syscall with an optional output
// buffer and returns the byte count it reports.
func leafMachineProcInfo(call, pid, flavor uintptr, buf []byte) (int, bool) {
	var r1 uintptr
	var errno syscall.Errno
	if len(buf) == 0 {
		r1, _, errno = syscall.Syscall6(syscall.SYS_PROC_INFO, call, pid, flavor, 0, 0, 0)
	} else {
		r1, _, errno = syscall.Syscall6(syscall.SYS_PROC_INFO, call, pid, flavor, 0,
			uintptr(unsafe.Pointer(&buf[0])), uintptr(len(buf)))
	}
	if errno != 0 || int32(r1) < 0 {
		return 0, false
	}
	return int(int32(r1)), true
}

// leafMachineDarwinTimebase is the Mach absolute-time frequency in ticks per
// second. A failed or degenerate query degrades to 1e9 (1:1 with
// nanoseconds, the Intel ratio), which keeps the process table in the
// snapshot at a wrong scale instead of failing the read.
func leafMachineDarwinTimebase() uint64 {
	freq, err := leafMachineSysctlUint64("hw.tbfrequency")
	if err != nil || freq == 0 {
		return 1_000_000_000
	}
	return freq
}

// leafMachineDarwinProcs lists every process through proc_info. Process rows
// are best-effort: a failed listing costs the snapshot its process table,
// not its memory.
func leafMachineDarwinProcs() []leafMachineProc {
	const pidSize = 4
	size, ok := leafMachineProcInfo(leafMachineProcInfoListPids, leafMachineProcAllPids, 0, nil)
	if !ok || size <= 0 {
		return nil
	}
	// A listing that exactly fills the buffer cannot be told apart from a
	// truncated one, so the buffer keeps slack and a full listing is
	// retried larger.
	pids := make([]byte, size+64*pidSize)
	count := 0
	for retries := 0; ; retries++ {
		listed, ok := leafMachineProcInfo(leafMachineProcInfoListPids, leafMachineProcAllPids, 0, pids)
		if !ok {
			return nil
		}
		if listed < len(pids) {
			count = listed / pidSize
			break
		}
		if retries == 3 {
			count = len(pids) / pidSize
			break
		}
		pids = make([]byte, listed+64*pidSize)
	}

	freq := leafMachineDarwinTimebase()
	procs := make([]leafMachineProc, 0, count)
	info := make([]byte, leafMachineTaskAllInfoSize)
	for i := 0; i < count; i++ {
		pid := binary.LittleEndian.Uint32(pids[i*pidSize:])
		read, ok := leafMachineProcInfo(leafMachineProcInfoPidInfo, uintptr(pid), leafMachineProcTaskAllInfo, info)
		if !ok || read != leafMachineTaskAllInfoSize {
			continue
		}
		command := leafMachineCString(info[leafMachineBsdInfoName : leafMachineBsdInfoName+leafMachineBsdInfoNameLen])
		if command == "" {
			command = leafMachineCString(info[leafMachineBsdInfoComm : leafMachineBsdInfoComm+leafMachineBsdInfoCommLen])
		}
		ticks := binary.LittleEndian.Uint64(info[leafMachineTaskUser:]) +
			binary.LittleEndian.Uint64(info[leafMachineTaskSystem:])
		procs = append(procs, leafMachineProc{
			pid:      int64(pid),
			command:  command,
			cpuNs:    leafMachineScale(ticks, 1_000_000_000, freq),
			memBytes: binary.LittleEndian.Uint64(info[leafMachineTaskResident:]),
		})
	}
	return procs
}

// leafMachineCString is the text up to the first NUL, with invalid UTF-8
// replaced.
func leafMachineCString(raw []byte) string {
	for i, b := range raw {
		if b == 0 {
			raw = raw[:i]
			break
		}
	}
	return strings.ToValidUTF8(string(raw), "\uFFFD")
}
