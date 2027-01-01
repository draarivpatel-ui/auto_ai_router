package proxy

import (
	"bytes"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/mixaill76/auto_ai_router/internal/config"
	anthropicconv "github.com/mixaill76/auto_ai_router/internal/converter/anthropic"
	"github.com/mixaill76/auto_ai_router/internal/converter/responses"
	compatlitellm "github.com/mixaill76/auto_ai_router/internal/responsecompat/litellm"
	"github.com/stretchr/testify/require"
)

// The HTTP handler's recover cannot catch a panic on the other side of the pipe.
func TestStreamTransformerPanic(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	var logs bytes.Buffer
	p.logger = slog.New(slog.NewTextHandler(&logs, nil))
	run := func(transform streamTransformer) (*httptest.ResponseRecorder, *RequestLogContext, error) {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
		resp := &http.Response{Request: req, StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(""))}
		logCtx := &RequestLogContext{Request: req}
		w := httptest.NewRecorder()
		err := p.handleTransformedStreaming(w, resp, "test", "model", "test", transform, logCtx, false, false)
		return w, logCtx, err
	}

	const delta = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"
	w, logCtx, err := run(func(_ io.Reader, _ string, out io.Writer) error {
		if _, err := io.WriteString(out, delta); err != nil {
			return err
		}
		panic("private transformer detail")
	})
	require.ErrorIs(t, err, errStreamPanic)
	require.Contains(t, logs.String(), "private transformer detail")
	require.Contains(t, logs.String(), "runtime/debug.Stack")
	require.Equal(t, "stream_error", logCtx.StreamOutcome)
	require.Equal(t, "failure", logCtx.Status)
	require.Contains(t, w.Body.String(), "partial")
	require.Contains(t, w.Body.String(), "event: error")
	require.Contains(t, w.Body.String(), "Request failed")
	require.NotContains(t, w.Body.String(), "[DONE]")
	require.NotContains(t, w.Body.String(), "private transformer detail")

	w, logCtx, err = run(func(_ io.Reader, _ string, out io.Writer) error {
		_, err := io.WriteString(out, delta+"data: [DONE]\n\n")
		return err
	})
	require.NoError(t, err)
	require.Equal(t, "completed", logCtx.StreamOutcome)
	require.Contains(t, w.Body.String(), "[DONE]")
}

type panicStreamReader struct{}

func (panicStreamReader) Read([]byte) (int, error) { panic("private provider detail") }

func TestProviderStreamPanic(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	cred := &config.CredentialConfig{Name: "test", Type: config.ProviderTypeAnthropic}
	for _, endpoint := range []string{"/v1/responses", "/v1/messages"} {
		t.Run(endpoint, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, endpoint, nil)
			resp := &http.Response{Request: req, StatusCode: http.StatusOK, Body: io.NopCloser(panicStreamReader{})}
			logCtx := &RequestLogContext{Request: req, Credential: cred}
			w := httptest.NewRecorder()
			var err error
			if endpoint == "/v1/responses" {
				err = p.handleResponsesAPIStreaming(w, resp, cred, "model", logCtx, nil)
			} else {
				err = p.handleMessagesAPIStreaming(w, resp, cred, "model", logCtx, anthropicconv.MessagesAdapterMetadata{}, false)
			}
			require.ErrorIs(t, err, errStreamPanic)
			require.Equal(t, http.StatusInternalServerError, w.Code)
			require.Equal(t, "stream_error", logCtx.StreamOutcome)
			require.NotContains(t, w.Body.String(), "private provider detail")
		})
	}
}

func TestSimulatedStreamPanic(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	cred := &config.CredentialConfig{Name: "test", Type: config.ProviderTypeAnthropic}
	for _, endpoint := range []string{"/v1/chat/completions", "/v1/responses"} {
		t.Run(endpoint, func(t *testing.T) {
			req := httptest.NewRequest(http.MethodPost, endpoint, nil)
			resp := &http.Response{Request: req, StatusCode: http.StatusOK, Body: io.NopCloser(panicStreamReader{})}
			logCtx := &RequestLogContext{Request: req, Credential: cred}
			prepared := &orchestratedRequest{}
			var result simulatedNonStreamAttemptResult
			if endpoint == "/v1/responses" {
				result = p.attemptSimulatedNativeNonStream(resp, prepared, cred, &errPropagatingProviderResponses{}, "model", logCtx)
			} else {
				result = p.attemptSimulatedNonStream(resp, prepared, cred, "model", logCtx)
			}
			require.ErrorIs(t, result.streamErr, errStreamPanic)
			require.Equal(t, "stream_error", logCtx.StreamOutcome)
			require.Empty(t, result.finalChatBody)
			require.Nil(t, result.captured)
		})
	}
}

type panicStreamWriter struct {
	*httptest.ResponseRecorder
}

func (panicStreamWriter) Write([]byte) (int, error) { panic(http.ErrAbortHandler) }

func TestCompatibilityStreamPanic(t *testing.T) {
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
	w := newResponseCompatibilityWriter(panicStreamWriter{httptest.NewRecorder()}, compatlitellm.New(), req)
	w.Header().Set("Content-Type", "text/event-stream")
	// More than the reader can buffer, so the writer is still waiting
	// when the first frame reaches the panicking target.
	_, err := io.WriteString(w, strings.Repeat("data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\n\n", 1000))
	require.ErrorIs(t, err, http.ErrAbortHandler)
	require.ErrorIs(t, w.Close(), http.ErrAbortHandler)
	require.ErrorIs(t, w.Close(), http.ErrAbortHandler)
}

func TestSecondConverterPanicWithSilentProvider(t *testing.T) {
	p := NewTestProxyBuilder().Build()
	cred := &config.CredentialConfig{Name: "test", Type: config.ProviderTypeAnthropic}
	req := httptest.NewRequest(http.MethodPost, "/v1/responses", nil)
	reader, provider := io.Pipe()
	defer provider.Close()
	resp := &http.Response{Request: req, StatusCode: http.StatusOK, Body: reader}
	logCtx := &RequestLogContext{Request: req, Credential: cred, IsResponsesAPI: true}
	w := httptest.NewRecorder()
	done := make(chan error, 1)
	go func() {
		// ResponseToMap panics when the response header cannot be marshaled.
		meta := &responses.ResponsesMetadata{Text: make(chan int)}
		done <- p.handleResponsesAPIStreaming(w, resp, cred, "model", logCtx, nil, meta)
	}()
	_, err := io.WriteString(provider, "data: {\"type\":\"message_start\"}\n\n")
	require.NoError(t, err)
	// Leave the provider open. The first converter is waiting for another event.
	select {
	case err := <-done:
		require.ErrorIs(t, err, errStreamPanic)
		require.Equal(t, http.StatusInternalServerError, w.Code)
		require.Contains(t, w.Body.String(), "Request failed")
		require.Equal(t, "stream_error", logCtx.StreamOutcome)
	case <-time.After(3 * time.Second):
		t.Fatal("second converter panic did not interrupt the upstream read")
	}
}

type panicOnceStreamWriter struct {
	*httptest.ResponseRecorder
	panicAt int
}

func (w *panicOnceStreamWriter) Write(b []byte) (int, error) {
	w.panicAt--
	if w.panicAt == 0 {
		panic("private compatibility detail")
	}
	return w.ResponseRecorder.Write(b)
}

func TestCompatibilityWorkerPanic(t *testing.T) {
	const delta = "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n"
	for _, tc := range []struct {
		name    string
		panicAt int
		input   string
	}{
		{"before output", 1, strings.Repeat(delta, 1000)},
		{"after output", 2, delta + delta},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := NewTestProxyBuilder().Build()
			req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", nil)
			target := &panicOnceStreamWriter{httptest.NewRecorder(), tc.panicAt}
			w := newResponseCompatibilityWriter(target, compatlitellm.New(), req)
			w.Header().Set("Content-Type", "text/event-stream")
			logCtx := &RequestLogContext{Request: req}
			resp := &http.Response{Request: req, StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader(tc.input))}
			err := p.handleStreamingWithTokens(w, resp, "test", "model", logCtx, false)
			require.ErrorIs(t, err, errStreamPanic)
			require.ErrorIs(t, w.Close(), errStreamPanic)
			require.Equal(t, "stream_error", logCtx.StreamOutcome)
			require.Equal(t, "failure", logCtx.Status)
			body := target.Body.String()
			if tc.panicAt == 1 {
				require.Equal(t, http.StatusInternalServerError, target.Code)
				require.Equal(t, "application/json", target.Header().Get("Content-Type"))
				require.NotContains(t, body, "partial")
			} else {
				require.Equal(t, http.StatusOK, target.Code)
				require.Contains(t, body, "partial")
				require.Equal(t, 1, strings.Count(body, "event: error"))
			}
			require.Equal(t, 1, strings.Count(body, "Request failed"))
			require.NotContains(t, body, "private compatibility detail")
			require.NotContains(t, body, "[DONE]")
		})
	}
}
