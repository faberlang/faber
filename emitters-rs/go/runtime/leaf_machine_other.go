//go:build !linux && !darwin

package rt

// leafMachineHostRead on a platform with no host read: the snapshot is
// unavailable, the way the Rust leaf reports it off macOS.
func leafMachineHostRead() (*leafMachineCollected, *LeafError) {
	return nil, leafError(LeafKindUnavailable, "")
}
