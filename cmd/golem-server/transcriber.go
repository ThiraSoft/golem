package main

// The two transcribers -stt opens, told apart by what it names: a directory
// is Kyutai's checkpoint, a GGUF file is Voxtral Realtime.

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/audio/resample"
	"github.com/ThiraSoft/golem/stt"
	"github.com/ThiraSoft/golem/voxtral"
)

// Transcriber writes down a sound file.
type Transcriber interface {
	Transcribe(ctx context.Context, file []byte) (string, error)
	// TranscribeStream calls each with the text as it is decided, and not
	// after it returns.
	TranscribeStream(ctx context.Context, file []byte, each func(text string)) error
}

// kyutaiFiles is stt.Model as a Transcriber.
type kyutaiFiles struct{ m *stt.Model }

func (k kyutaiFiles) Transcribe(_ context.Context, file []byte) (string, error) {
	return k.m.Transcribe(file)
}

func (k kyutaiFiles) TranscribeStream(ctx context.Context, file []byte, each func(string)) error {
	return k.m.TranscribeStream(ctx, file, func(s stt.Segment) { each(s.Text) })
}

// kyutaiGroup is stt.Group as a Transcriber.
type kyutaiGroup struct{ g *stt.Group }

func (k kyutaiGroup) Transcribe(ctx context.Context, file []byte) (string, error) {
	return k.g.Transcribe(ctx, file)
}

func (k kyutaiGroup) TranscribeStream(ctx context.Context, file []byte, each func(string)) error {
	return k.g.TranscribeStream(ctx, file, func(s stt.Segment) { each(s.Text) })
}

// voxtralFiles is voxtral.Model as a Transcriber.
type voxtralFiles struct{ m *voxtral.Model }

func (v voxtralFiles) Transcribe(ctx context.Context, file []byte) (string, error) {
	return v.m.Transcribe(ctx, file)
}

func (v voxtralFiles) TranscribeStream(ctx context.Context, file []byte, each func(string)) error {
	return v.m.TranscribeStream(ctx, file, func(s voxtral.Segment) { each(s.Text) })
}

// voxtralLive is a voxtral.Live fed at the live route's rate.
type voxtralLive struct {
	*voxtral.Live
	rate *resample.Stream
	text chan stt.Segment
}

func liveOnVoxtral(m *voxtral.Model) liveAdapter {
	// Voxtral adds the silence it needs at the end itself.
	return liveAdapter{noTail: true, open: func(ctx context.Context) (liveStream, error) {
		live, err := m.Stream(ctx)
		if err != nil {
			return nil, err
		}
		l := &voxtralLive{Live: live, rate: resample.NewStream(stt.SampleRate, voxtral.SampleRate), text: make(chan stt.Segment)}
		go func() {
			defer close(l.text)
			for s := range live.Text() {
				l.text <- stt.Segment{Text: s.Text, Frame: s.Step}
			}
		}()
		return l, nil
	}}
}

func (l *voxtralLive) Write(samples []float32)  { l.Live.Write(l.rate.Push(samples)) }
func (l *voxtralLive) Text() <-chan stt.Segment { return l.text }

// SetVoxtral lets this server answer transcriptions with Voxtral.
func (s *Server) SetVoxtral(m *voxtral.Model) {
	s.files = voxtralFiles{m}
	s.live = liveOnVoxtral(m)
}

// sttOnProcessor is -stt-cpu: transcribe on the processor even with -vulkan.
var sttOnProcessor bool

// openSTT opens what -stt names and gives it to the server. It returns its
// name, how it carries transcriptions, and what closes it.
func openSTT(server *Server, path string, vulkan bool, streams int) (name, carrying string, closeSTT func()) {
	vulkan = vulkan && !sttOnProcessor
	if strings.EqualFold(filepath.Ext(path), ".gguf") {
		return openVoxtral(server, path, vulkan, streams)
	}
	opts, err := stt.Locate(path)
	if err != nil {
		fail(err)
	}
	m, err := stt.Open(opts)
	if err != nil {
		fail(err)
	}
	name = filepath.Base(filepath.Clean(path))
	sttOnVulkan(m, vulkan, streams)
	server.SetSTT(m)
	closeSTT = func() { m.Close() }
	carrying = "one at a time"
	if group := sttGroupFor(m, streams); group != nil {
		server.SetSTTGroup(group)
		closeSTT = func() { group.Close(); m.Close() }
		carrying = fmt.Sprintf("%d at a time, stepped together", streams)
	}
	fmt.Fprintf(os.Stderr, "%s: speech to text, trunk in %s\n", name, m.Quant())
	return name, carrying, closeSTT
}

func openVoxtral(server *Server, path string, vulkan bool, streams int) (name, carrying string, closeSTT func()) {
	if streams > 1 {
		fail(fmt.Errorf("-stt-parallel %d: Voxtral carries one transcription at a time", streams))
	}
	start := time.Now()
	m, err := voxtral.Open(voxtral.Options{Weights: path})
	if err != nil {
		fail(err)
	}
	where := "the processor"
	if vulkan {
		if err := m.UseVulkan(); err != nil {
			fail(fmt.Errorf("stt on vulkan: %w", err))
		}
		where = "vulkan"
	}
	server.SetVoxtral(m)
	name = strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	fmt.Fprintf(os.Stderr, "%s: speech to text on %s, opened in %s\n", name, where, time.Since(start).Round(time.Millisecond))
	return name, "one at a time", func() { m.Close() }
}
