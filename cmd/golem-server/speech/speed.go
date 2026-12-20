package speech

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os/exec"
	"strconv"
	"strings"
	"sync"
)

// Speed bounds: past 3× speech stops being intelligible, under 0.5× it drags.
const (
	SpeedMin = 0.5
	SpeedMax = 3.0
	// The range of one atempo filter in ffmpeg.
	atempoMin = 0.5
	atempoMax = 2.0
)

// ErrNoFFmpeg is a speed other than 1 on a machine without ffmpeg.
var ErrNoFFmpeg = errors.New("speed needs ffmpeg on PATH")

// ValidSpeed says whether v is a speed this server accepts.
func ValidSpeed(v float64) bool { return v >= SpeedMin && v <= SpeedMax }

// atempoChain splits a tempo factor into atempo filters each within
// ffmpeg's [0.5, 2].
func atempoChain(f float64) []string {
	var out []string
	for f > atempoMax {
		out = append(out, "atempo="+factor(atempoMax))
		f /= atempoMax
	}
	for f < atempoMin {
		out = append(out, "atempo="+factor(atempoMin))
		f /= atempoMin
	}
	if f != 1 {
		out = append(out, "atempo="+factor(f))
	}
	return out
}

// factor writes f without useless zeros: 2 rather than 2.000000.
func factor(f float64) string {
	s := strings.TrimRight(strconv.FormatFloat(f, 'f', 4, 64), "0")
	return strings.TrimSuffix(s, ".")
}

type nopCloser struct{ io.Writer }

func (nopCloser) Close() error { return nil }

// tempo is ffmpeg changing the speed of s16le mono PCM on its way to out.
type tempo struct {
	cmd    *exec.Cmd
	stdin  io.WriteCloser
	copied chan error
	once   sync.Once
	err    error
}

// Tempo returns a writer that changes the speed of the 16-bit mono PCM
// written to it and passes the result to out as ffmpeg makes it. At speed 1
// it is out itself. Close flushes ffmpeg and waits for the last bytes; when
// ctx ends, ffmpeg is killed.
func Tempo(ctx context.Context, speed float64, rate int, out io.Writer) (io.WriteCloser, error) {
	if speed == 1 {
		return nopCloser{out}, nil
	}
	bin, err := exec.LookPath("ffmpeg")
	if err != nil {
		return nil, ErrNoFFmpeg
	}
	r := strconv.Itoa(rate)
	cmd := exec.CommandContext(ctx, bin, "-hide_banner", "-loglevel", "error",
		"-f", "s16le", "-ar", r, "-ac", "1", "-i", "pipe:0",
		"-af", strings.Join(atempoChain(speed), ","),
		"-f", "s16le", "-ar", r, "-ac", "1", "pipe:1")
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	var stderr strings.Builder
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	t := &tempo{cmd: cmd, stdin: stdin, copied: make(chan error, 1)}
	go func() {
		// Read in small pieces so that a stream reaches the client as
		// ffmpeg makes it, not in large blocks.
		buf := make([]byte, 4096)
		var werr error
		for {
			n, err := stdout.Read(buf)
			if n > 0 && werr == nil {
				_, werr = out.Write(buf[:n])
			}
			if err != nil {
				break
			}
		}
		err := cmd.Wait()
		if err != nil && ctx.Err() == nil {
			err = fmt.Errorf("ffmpeg: %v: %s", err, strings.TrimSpace(stderr.String()))
		} else if ctx.Err() != nil {
			err = ctx.Err()
		}
		if werr != nil {
			err = werr
		}
		t.copied <- err
	}()
	return t, nil
}

func (t *tempo) Write(p []byte) (int, error) { return t.stdin.Write(p) }

func (t *tempo) Close() error {
	t.once.Do(func() {
		t.stdin.Close()
		t.err = <-t.copied
	})
	return t.err
}
