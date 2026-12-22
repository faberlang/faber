//go:build linux || darwin

package rt

import (
	"os/exec"
	"syscall"
)

// leafProcessSetNewProcessGroup places the child in a new process group, the
// Go twin of the Rust leaf's `process_group(0)`.
func leafProcessSetNewProcessGroup(cmd *exec.Cmd) error {
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	return nil
}
