// Shared stdin access for generated Go expressions.
package rt

import (
	"bufio"
	"io"
	"os"
	"strings"
)

// stdinReader is the one process-wide reader over standard input. Every Faber
// `read` shares it: a reader buffers ahead, so a reader per call would discard
// the lines it had already pulled from the pipe.
var stdinReader = bufio.NewReader(os.Stdin)

// SermoReadAll returns all remaining standard input unchanged, or nil if
// already at end of input (Faber `none`). Read failures trap rather than
// masquerading as EOF.
func SermoReadAll() *string {
	data, err := io.ReadAll(stdinReader)
	if err != nil {
		panic(err.Error())
	}
	if len(data) == 0 {
		return nil
	}
	text := string(data)
	return &text
}

// SermoReadLine returns the next line of standard input without its line
// terminator, or nil at end of input (Faber `none`). A final line with no
// terminator is returned; an empty read at end of input is `none`.
func SermoReadLine() *string {
	line, err := stdinReader.ReadString('\n')
	if err != nil && line == "" {
		return nil
	}
	line = strings.TrimSuffix(line, "\n")
	line = strings.TrimSuffix(line, "\r")
	return &line
}
