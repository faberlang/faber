//go:build !linux && !darwin

package rt

import (
	"errors"
	"os/exec"
)

var errLeafProcessNoGroup = errors.New("new_process_group is not supported on this host")

// leafProcessSetNewProcessGroup refuses the request: process groups are a Unix
// concept, and the host rejects rather than ignores it.
func leafProcessSetNewProcessGroup(cmd *exec.Cmd) error {
	return errLeafProcessNoGroup
}
