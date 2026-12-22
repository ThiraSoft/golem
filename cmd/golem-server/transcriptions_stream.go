package main

// POST /v1/audio/transcriptions/stream, ported from gladyss's flux.go: the
// body is raw PCM sent as the person speaks, the answer NDJSON written as
// the model hears.

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/stt"
)

// streamTranscriber transcribes audio as it arrives.
type streamTranscriber interface {
	// TranscribeStream reads s16le mono PCM at stt.SampleRate to the end of
	// pcm. segment gets each segment, possibly from another goroutine, and
	// is not called after the method returns.
	TranscribeStream(ctx context.Context, pcm io.Reader, segment func(string)) (string, error)
}

var (
	// streamWait is how long a live transcription waits for the one before
	// to end before a 409: one just cancelled to start over takes a moment
	// to close, the model flushing its tail.
	streamWait = 2 * time.Second
	// liveMax bounds one stream.
	liveMax = 10 * time.Minute
	// liveTrailingSilence lets the model flush the last word.
	liveTrailingSilence = time.Second
)

// liveStream is what stt.Live offers a stream.
type liveStream interface {
	Write([]float32)
	Text() <-chan stt.Segment
	Close() error
	Err() error
}

// liveAdapter feeds a body into a model's live stream.
type liveAdapter struct {
	open func(context.Context) (liveStream, error)
	// noTail is for a model that ends its last word without silence after it.
	noTail bool
}

func liveOnModel(m *stt.Model) liveAdapter {
	return liveAdapter{open: func(ctx context.Context) (liveStream, error) { return m.Stream(ctx), nil }}
}

func liveOnGroup(g *stt.Group) liveAdapter {
	return liveAdapter{open: func(ctx context.Context) (liveStream, error) {
		l, err := g.Stream(ctx)
		if err != nil {
			return nil, err
		}
		return l, nil
	}}
}

// TranscribeStream transcribes pcm as it is read. The text returned is the
// segments joined, trimmed. A panic of the model comes back as an error.
func (a liveAdapter) TranscribeStream(ctx context.Context, pcm io.Reader, segment func(string)) (text string, err error) {
	defer func() {
		if r := recover(); r != nil {
			text, err = "", fmt.Errorf("unreadable audio: %v", r)
		}
	}()
	live, err := a.open(ctx)
	if err != nil {
		return "", err
	}
	var sb strings.Builder
	done := make(chan struct{})
	go func() {
		defer close(done)
		for seg := range live.Text() {
			segment(seg.Text)
			sb.WriteString(seg.Text)
		}
	}()
	// Every way out, a panic included, closes the stream and waits for the
	// segments: Close does nothing the second time.
	defer func() {
		_ = live.Close()
		<-done
	}()

	// A read may cut a sample in two: the lone byte waits for the next.
	buf := make([]byte, 2*stt.SampleRate)
	var rest []byte
	limit := int(liveMax.Seconds()) * stt.SampleRate
	total := 0
	for {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		n, rerr := pcm.Read(buf)
		if n > 0 {
			data := append(rest, buf[:n]...)
			whole := len(data) - len(data)%2
			rest = append([]byte(nil), data[whole:]...)
			samples := make([]float32, whole/2)
			for i := range samples {
				samples[i] = float32(int16(binary.LittleEndian.Uint16(data[2*i:]))) / 32768
			}
			total += len(samples)
			if total > limit {
				return "", fmt.Errorf("audio longer than %s", liveMax)
			}
			live.Write(samples)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return "", rerr
		}
	}
	if !a.noTail {
		live.Write(make([]float32, int(liveTrailingSilence.Seconds()*stt.SampleRate)))
	}
	if err := live.Close(); err != nil {
		return "", err
	}
	<-done
	if err := live.Err(); err != nil {
		return "", err
	}
	return strings.TrimSpace(sb.String()), nil
}

func (s *Server) transcribeLive(w http.ResponseWriter, r *http.Request) {
	// The body comes at the model's rate: resampling piece by piece would
	// leave artefacts at every edge.
	if q := r.URL.Query().Get("rate"); q != "" && q != strconv.Itoa(stt.SampleRate) {
		refuse(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("rate must be %d", stt.SampleRate))
		return
	}
	// One at a time: the model barely keeps real time, two streams would
	// fall behind.
	wait := time.NewTimer(streamWait)
	select {
	case s.liveTurn <- struct{}{}:
		wait.Stop()
	case <-wait.C:
		refuse(w, http.StatusConflict, "invalid_request_error", "a live transcription is already running")
		return
	case <-r.Context().Done():
		wait.Stop()
		return
	}
	defer func() { <-s.liveTurn }()
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	rc := http.NewResponseController(w)
	// The body reaches the model through a pipe, so that a cancel from
	// /busy/cancel ends the stream at once: a client holding its body open
	// in silence would otherwise keep it, and the card, until it next
	// sends. The copy left waiting on such a client is cut once the answer
	// is written.
	body, feed := io.Pipe()
	received := make(chan struct{})
	go func() {
		defer close(received)
		_, err := io.Copy(feed, r.Body)
		feed.CloseWithError(err)
	}()
	defer func() {
		// Not once the body is all there: the server then waits for the next
		// request on this connection, and a deadline would kill it.
		select {
		case <-received:
		default:
			_ = rc.SetReadDeadline(time.Now())
		}
	}()
	defer s.act.begin("transcribing", func() {
		cancel()
		body.CloseWithError(context.Canceled)
	})()

	// HTTP/1: without it, writing the answer would end reading the body.
	_ = rc.EnableFullDuplex()
	// A client that asked to be told to go on (curl -T does) is told now:
	// once the answer's headers are out, the server would otherwise take
	// the body as refused and close it.
	if strings.EqualFold(r.Header.Get("Expect"), "100-continue") {
		w.WriteHeader(http.StatusContinue)
	}
	w.Header().Set("Content-Type", "application/x-ndjson")
	w.WriteHeader(http.StatusOK)
	_ = rc.Flush() // the client has the headers before it is done sending

	var mu sync.Mutex
	enc := json.NewEncoder(w)
	write := func(l map[string]string) {
		mu.Lock()
		defer mu.Unlock()
		if enc.Encode(l) == nil {
			_ = rc.Flush()
		}
	}
	text, err := s.live.TranscribeStream(ctx, body, func(seg string) {
		write(map[string]string{"text": seg})
	})
	if r.Context().Err() != nil {
		return
	}
	if ctx.Err() != nil {
		write(map[string]string{"error": "cancelled"})
		return
	}
	if err != nil {
		write(map[string]string{"error": err.Error()})
		return
	}
	write(map[string]string{"final": text})
}
