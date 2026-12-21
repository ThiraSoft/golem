package face

import (
	"context"
	"errors"
	"image/color"
	"io/fs"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/internal/heavy"
	"github.com/ThiraSoft/golem/tha3"
)

// A session on the card: a line of speech comes back as frames on its clock,
// as fast as the speaking rate asks.
func TestTHA3SessionOnTheCard(t *testing.T) {
	heavy.Skip(t, "opens THA3 on the Vulkan device")
	p, err := OpenTHA3(tha3.Dir(), THA3Options{Vulkan: true, Scale: 2, Sharpen: 0.8, EyeTone: 1, EyeUpscale: 1,
		Background: color.RGBA{0x10, 0x12, 0x16, 0xff}})
	if errors.Is(err, fs.ErrNotExist) {
		t.Skipf("weights not found (%v): see ref/tha3/README.md", err)
	}
	if err != nil {
		t.Fatal(err)
	}
	s := NewSession(p, &Card{}, Options{FPS: 30, IdleFPS: 12, Quality: 90, Lead: time.Second, MouthLead: 40 * time.Millisecond})
	defer s.Close()
	if err := s.SetPicture(picture(512, false), picture(1024, false)); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	frames := s.Frames(ctx)
	s.Line(1, "joy", 24000)
	s.Audio(1, speech(2, 24000))
	s.EndLine(1)
	start := time.Now()
	n, size := 0, 0
	for f := range frames {
		if f.Rest {
			if n > 0 {
				break
			}
			continue
		}
		n++
		size += len(f.JPEG)
	}
	d := time.Since(start)
	t.Logf("%d frames of a 2 s line in %v, %.0f a second, %d kB each", n, d, float64(n)/d.Seconds(), size/n/1000)
	if n < 55 {
		t.Fatalf("%d frames for 2 s at 30 a second", n)
	}
}
