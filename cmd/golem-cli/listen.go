package main

import (
	"context"
	"encoding/binary"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"

	"github.com/ThiraSoft/golem/audio/resample"
	"github.com/ThiraSoft/golem/stt"
	"github.com/ThiraSoft/golem/voxtral"
)

var recorders = []struct {
	name string
	args []string
}{
	{"pw-record", []string{"--rate", "24000", "--channels", "1", "--format", "s16", "-"}},
	{"arecord", []string{"-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1"}},
	{"ffmpeg", []string{"-hide_banner", "-loglevel", "error", "-f", "alsa", "-i", "default", "-ar", "24000", "-ac", "1", "-f", "s16le", "-"}},
}

func findRecorderIn(look func(string) (string, error)) (string, error) {
	for _, r := range recorders {
		if _, err := look(r.name); err == nil {
			return r.name, nil
		}
	}
	return "", fmt.Errorf("no recorder found: looked for pw-record, arecord and ffmpeg")
}

func findRecorder() (string, error) { return findRecorderIn(exec.LookPath) }

func recorderCmd(ctx context.Context) (*exec.Cmd, error) {
	name, err := findRecorder()
	if err != nil {
		return nil, err
	}
	for _, r := range recorders {
		if r.name == name {
			return exec.CommandContext(ctx, name, r.args...), nil
		}
	}
	return nil, fmt.Errorf("unknown recorder %s", name)
}

// A transcriber is what -stt opened: Kyutai's checkpoint or Voxtral.
type transcriber struct {
	file   func(ctx context.Context, data []byte) (string, error)
	stream func(ctx context.Context) (*microphone, error)
	close  func() error
}

// A microphone is a transcription fed with 24 kHz samples.
type microphone struct {
	write func(samples []float32)
	each  func(print func(string)) // until the text ends
	close func() error
}

func openTranscriber(path string, vulkan bool) (*transcriber, error) {
	if strings.EqualFold(filepath.Ext(path), ".gguf") {
		return openVoxtral(path, vulkan)
	}
	opts, err := stt.Locate(path)
	if err != nil {
		return nil, err
	}
	m, err := stt.Open(opts)
	if err != nil {
		return nil, err
	}
	if err := useCard(m, vulkan, 1); err != nil {
		m.Close()
		return nil, err
	}
	return &transcriber{
		file: func(_ context.Context, data []byte) (string, error) { return m.Transcribe(data) },
		stream: func(ctx context.Context) (*microphone, error) {
			s := m.Stream(ctx)
			return &microphone{write: s.Write, close: s.Close, each: func(print func(string)) {
				for seg := range s.Text() {
					print(seg.Text)
				}
			}}, nil
		},
		close: m.Close,
	}, nil
}

func openVoxtral(path string, vulkan bool) (*transcriber, error) {
	m, err := voxtral.Open(voxtral.Options{Weights: path})
	if err != nil {
		return nil, err
	}
	if vulkan {
		if err := m.UseVulkan(); err != nil {
			m.Close()
			return nil, fmt.Errorf("stt on vulkan: %w", err)
		}
		fmt.Fprintln(os.Stderr, "voxtral on vulkan")
	}
	return &transcriber{
		file: m.Transcribe,
		stream: func(ctx context.Context) (*microphone, error) {
			s, err := m.Stream(ctx)
			if err != nil {
				return nil, err
			}
			rate := resample.NewStream(stt.SampleRate, voxtral.SampleRate)
			return &microphone{
				write: func(samples []float32) { s.Write(rate.Push(samples)) },
				close: s.Close,
				each: func(print func(string)) {
					for seg := range s.Text() {
						print(seg.Text)
					}
				},
			}, nil
		},
		close: m.Close,
	}, nil
}

func runListen(sttPath string, vulkan bool) error {
	m, err := openTranscriber(sttPath, vulkan)
	if err != nil {
		return err
	}
	defer m.close()

	ctx, cancel := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer cancel()

	cmd, err := recorderCmd(ctx)
	if err != nil {
		return err
	}

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start recorder %s: %w", cmd.Path, err)
	}
	defer func() {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	}()

	stream, err := m.stream(ctx)
	if err != nil {
		return err
	}
	defer stream.close()

	done := make(chan struct{})
	go func() {
		defer close(done)
		stream.each(func(text string) {
			fmt.Print(text)
			_ = os.Stdout.Sync()
		})
		fmt.Println()
	}()

	buf := make([]byte, 4096)
	samples := make([]float32, len(buf)/2)
	for {
		n, err := io.ReadFull(stdout, buf)
		if n > 0 {
			numSamples := n / 2
			for i := 0; i < numSamples; i++ {
				s := int16(binary.LittleEndian.Uint16(buf[i*2 : (i+1)*2]))
				samples[i] = float32(s) / 32768.0
			}
			stream.write(samples[:numSamples])
		}
		if err != nil {
			break
		}
	}

	stream.close()
	<-done
	return nil
}

// useCard puts the trunk's four products on a Vulkan device when asked, and
// says on stderr what happened: a transcriber that silently stayed on the
// processor because a card refused it looks exactly like one that is simply
// slow.
func useCard(m *stt.Model, vulkan bool, width int) error {
	if !vulkan {
		return nil
	}
	if err := m.UseVulkan(width); err != nil {
		return fmt.Errorf("stt on vulkan: %w", err)
	}
	fmt.Fprintf(os.Stderr, "stt trunk on vulkan in %s, passes of %d\n", m.Quant(), width)
	return nil
}

func runTranscribe(sttPath, filePath string, vulkan bool) error {
	m, err := openTranscriber(sttPath, vulkan)
	if err != nil {
		return err
	}
	defer m.close()

	data, err := os.ReadFile(filePath)
	if err != nil {
		return err
	}
	text, err := m.file(context.Background(), data)
	if err != nil {
		return err
	}
	fmt.Println(text)
	return nil
}
