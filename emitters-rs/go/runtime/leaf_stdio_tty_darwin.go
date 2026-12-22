//go:build darwin

package rt

import (
	"syscall"
	"unsafe"
)

func leafStdioHasTermios(fd uintptr) bool {
	var attributes syscall.Termios
	_, _, errno := syscall.Syscall(syscall.SYS_IOCTL, fd, syscall.TIOCGETA, uintptr(unsafe.Pointer(&attributes)))
	return errno == 0
}

// leafStdioSetRawMode saves and restores stdin's original Darwin termios state.
func leafStdioSetRawMode(on bool) *LeafError {
	leafStdioRawMu.Lock()
	defer leafStdioRawMu.Unlock()
	if on {
		if leafStdioRawOriginal != nil {
			return nil
		}
		var original syscall.Termios
		if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, 0, syscall.TIOCGETA, uintptr(unsafe.Pointer(&original))); errno != 0 {
			return leafErrorFromOS(errno, "")
		}
		raw := original
		raw.Iflag &^= syscall.IGNBRK | syscall.BRKINT | syscall.PARMRK | syscall.ISTRIP | syscall.INLCR | syscall.IGNCR | syscall.ICRNL | syscall.IXON
		raw.Oflag &^= syscall.OPOST
		raw.Lflag &^= syscall.ECHO | syscall.ECHONL | syscall.ICANON | syscall.ISIG | syscall.IEXTEN
		raw.Cflag &^= syscall.CSIZE | syscall.PARENB
		raw.Cflag |= syscall.CS8
		raw.Cc[syscall.VMIN] = 1
		raw.Cc[syscall.VTIME] = 0
		if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, 0, syscall.TIOCSETA, uintptr(unsafe.Pointer(&raw))); errno != 0 {
			return leafErrorFromOS(errno, "")
		}
		leafStdioRawOriginal = &original
		return nil
	}
	if leafStdioRawOriginal != nil {
		if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, 0, syscall.TIOCSETA, uintptr(unsafe.Pointer(leafStdioRawOriginal))); errno != 0 {
			return leafErrorFromOS(errno, "")
		}
		leafStdioRawOriginal = nil
	}
	return nil
}

// leafStdioInputReady checks fd 0 with a zero timeout, so it cannot wait for a key.
func leafStdioInputReady() bool {
	var read syscall.FdSet
	read.Bits[0] |= 1
	timeout := syscall.Timeval{}
	err := syscall.Select(1, &read, nil, nil, &timeout)
	return err == nil && read.Bits[0]&1 != 0
}
