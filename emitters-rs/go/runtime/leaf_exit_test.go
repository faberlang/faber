package rt

import "testing"

func TestLeafProcessExitPassesTheStatus(t *testing.T) {
	previous := leafExit
	defer func() { leafExit = previous }()
	got := -1
	leafExit = func(code int) { got = code }
	if _, fault := leafProcessExit([]interface{}{int64(3)}); fault != nil {
		t.Fatalf("unexpected fault: %v", fault)
	}
	if got != 3 {
		t.Fatalf("exit status = %d, want 3", got)
	}
}

func TestLeafProcessExitRejectsANonInteger(t *testing.T) {
	previous := leafExit
	defer func() { leafExit = previous }()
	leafExit = func(int) { t.Fatal("exit must not run") }
	if _, fault := leafProcessExit([]interface{}{"x"}); fault == nil {
		t.Fatal("expected an invalid-argument fault")
	}
}
