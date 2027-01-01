package proxy

import (
	"context"
	"errors"
	"log/slog"
	"net/http"
	"runtime/debug"
)

var errStreamPanic = errors.New("stream transformation failed")

// Defer in the worker itself, before it signals completion. A nil error
// closes the pipe normally. A panic must never look like EOF to the peer.
func finishStreamPipe(ctx context.Context, logger *slog.Logger, pipe interface{ CloseWithError(error) error }, err *error) {
	if rec := recover(); rec != nil {
		// net/http uses this sentinel to abort without a stack trace. There
		// is no HTTP handler above this goroutine to catch a re-panic.
		if rec == http.ErrAbortHandler {
			*err = http.ErrAbortHandler
		} else {
			*err = errStreamPanic
			logger.ErrorContext(ctx, "Stream worker panicked", "panic", rec, "stack", string(debug.Stack()))
		}
	}
	_ = pipe.CloseWithError(*err)
}

// Start a new frame even if the transformer stopped midway through a line.
const streamPanicEvent = "\n\nevent: error\ndata: " + `{"type":"error","error":{"type":"api_error","message":"Request failed","code":"api_error"}}` + "\n\n"
