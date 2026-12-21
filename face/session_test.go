package face

import (
	"context"
	"errors"
	"image"
	"image/color"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/tha3"
)

// fakePoser poses nothing: it returns a small frame and counts the calls,
// failing when two run at once on the same card.
type fakePoser struct {
	busy    *atomic.Int32
	overlap *atomic.Bool
	set     atomic.Int32
	delay   time.Duration
}

func (f *fakePoser) SetPicture(img, high *image.NRGBA) error {
	f.set.Add(1)
	return nil
}

func (f *fakePoser) Pose(p [tha3.NumParams]float32, v View) (*image.RGBA, error) {
	if f.busy != nil {
		if f.busy.Add(1) > 1 {
			f.overlap.Store(true)
		}
		defer f.busy.Add(-1)
	}
	if f.delay > 0 {
		time.Sleep(f.delay)
	}
	img := image.NewRGBA(image.Rect(0, 0, 8, 8))
	img.Set(0, 0, color.RGBA{uint8(255 * p[tha3.MouthAaa]), 0, 0, 255})
	return img, nil
}

func (f *fakePoser) Close() error { return nil }

// picture is a 512x512 character on a transparent background.
func picture(n int, opaque bool) *image.NRGBA {
	img := image.NewNRGBA(image.Rect(0, 0, n, n))
	for y := range n {
		for x := range n {
			a := uint8(0)
			if opaque || (x > n/3 && x < 2*n/3 && y > n/8 && y < n/2) {
				a = 255
			}
			img.SetNRGBA(x, y, color.NRGBA{200, 150, 150, a})
		}
	}
	return img
}

// speech is seconds of PCM at rate: loud, with a silent gap in the middle
// third.
func speech(seconds float64, rate int) []int16 {
	n := int(seconds * float64(rate))
	out := make([]int16, n)
	for i := range out {
		if i > n/3 && i < 2*n/3 {
			continue
		}
		out[i] = int16(20000 * math.Sin(2*math.Pi*180*float64(i)/float64(rate)))
	}
	return out
}

func testOptions() Options {
	return Options{FPS: 30, IdleFPS: 40, Quality: 80, Lead: 5 * time.Second}
}

func newTestSession(t *testing.T, p Poser) (*Session, <-chan Frame) {
	t.Helper()
	s := NewSession(p, &Card{}, testOptions())
	t.Cleanup(s.Close)
	if err := s.SetPicture(picture(512, false), nil); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	return s, s.Frames(ctx)
}

// next is the next frame, failing after a second.
func next(t *testing.T, frames <-chan Frame) Frame {
	t.Helper()
	select {
	case f, ok := <-frames:
		if !ok {
			t.Fatal("frames closed")
		}
		return f
	case <-time.After(2 * time.Second):
		t.Fatal("no frame in two seconds")
	}
	panic("unreachable")
}

func TestFramesFollowTheLineClock(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	if err := s.Line(1, "", 24000); err != nil {
		t.Fatal(err)
	}
	pcm := speech(1.2, 24000)
	for i := 0; i < len(pcm); i += 4800 {
		if err := s.Audio(1, pcm[i:min(i+4800, len(pcm))]); err != nil {
			t.Fatal(err)
		}
	}
	s.EndLine(1)
	var line []Frame
	for {
		f := next(t, frames)
		if f.Rest {
			if len(line) > 0 {
				break
			}
			continue
		}
		if f.Line != 1 {
			t.Fatalf("frame of line %d", f.Line)
		}
		if len(f.JPEG) < 2 || f.JPEG[0] != 0xff || f.JPEG[1] != 0xd8 {
			t.Fatal("a frame that is no JPEG")
		}
		line = append(line, f)
	}
	step := time.Second / 30
	if line[0].At != 0 {
		t.Fatalf("first frame at %v, want 0", line[0].At)
	}
	for i := 1; i < len(line); i++ {
		if d := line[i].At - line[i-1].At; d != step {
			t.Fatalf("frames %d and %d %v apart, want %v", i-1, i, d, step)
		}
	}
	if last := line[len(line)-1].At; last < 1100*time.Millisecond || last > 1300*time.Millisecond {
		t.Fatalf("last frame of the line at %v, want about 1.2 s", last)
	}
	var loud, gap float32
	for _, f := range line {
		switch {
		case f.At > 100*time.Millisecond && f.At < 350*time.Millisecond:
			loud = max(loud, f.Pose[tha3.MouthAaa])
		case f.At > 550*time.Millisecond && f.At < 750*time.Millisecond:
			gap = max(gap, f.Pose[tha3.MouthAaa])
		}
	}
	if loud < 0.5 || gap > 0.1 {
		t.Fatalf("mouth %v in the sound and %v in the gap, want open then shut", loud, gap)
	}
}

func TestRestFramesBetweenLines(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	_ = s
	start := time.Now()
	for range 8 {
		if f := next(t, frames); !f.Rest || f.Line != 0 {
			t.Fatalf("frame %+v with no line, want a rest frame", f)
		}
	}
	if d := time.Since(start); d < 150*time.Millisecond {
		t.Fatalf("8 rest frames in %v, want them at the idle rate", d)
	}
}

func TestSilenceDropsTheLine(t *testing.T) {
	p := &fakePoser{delay: 5 * time.Millisecond}
	s, frames := newTestSession(t, p)
	s.Line(1, "", 24000)
	s.Audio(1, speech(3, 24000))
	s.Line(2, "", 24000)
	s.Audio(2, speech(1, 24000))
	for next(t, frames).Line != 1 {
	}
	s.Silence()
	// The frames already on their way may come; then a rest frame, and
	// nothing of line 1 or 2 after it.
	for !next(t, frames).Rest {
	}
	for range 10 {
		if f := next(t, frames); !f.Rest {
			t.Fatalf("a frame of line %d after Silence", f.Line)
		}
	}
	// Audio of a dropped line is not an error, and changes nothing.
	if err := s.Audio(1, speech(0.2, 24000)); err != nil {
		t.Fatal(err)
	}
}

func TestPictureRules(t *testing.T) {
	p := &fakePoser{}
	s := NewSession(p, &Card{}, testOptions())
	defer s.Close()
	if err := s.SetPicture(picture(512, false), nil); err != nil {
		t.Fatal(err)
	}
	for _, bad := range []*image.NRGBA{picture(256, false), picture(512, true)} {
		err := s.SetPicture(bad, nil)
		if err == nil || !strings.Contains(err.Error(), "512x512") || !strings.Contains(err.Error(), "transparent") {
			t.Fatalf("a bad picture gives %v", err)
		}
		if !errors.Is(err, ErrPicture) {
			t.Fatalf("%v is not ErrPicture", err)
		}
	}
	if err := s.SetPicture(picture(512, false), picture(1000, false)); err == nil || !errors.Is(err, ErrPicture) {
		t.Fatalf("a high picture of 1000 gives %v", err)
	}
	if n := p.set.Load(); n != 1 {
		t.Fatalf("the poser was given %d pictures, want only the good one", n)
	}
}

func TestTwoSessionsShareTheCardInTurn(t *testing.T) {
	var busy atomic.Int32
	var overlap atomic.Bool
	card := &Card{}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	var wg sync.WaitGroup
	for range 2 {
		s := NewSession(&fakePoser{busy: &busy, overlap: &overlap, delay: time.Millisecond}, card, testOptions())
		defer s.Close()
		s.SetPicture(picture(512, false), nil)
		s.Line(1, "", 24000)
		s.Audio(1, speech(0.5, 24000))
		s.EndLine(1)
		frames := s.Frames(ctx)
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range 20 {
				<-frames
			}
		}()
	}
	wg.Wait()
	if overlap.Load() {
		t.Fatal("two sessions posed at once on one card")
	}
}

func TestEmotionSetsTheMood(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	s.Line(1, "joy", 24000)
	s.Audio(1, make([]int16, 48000)) // two silent seconds: the face alone
	s.EndLine(1)
	joy := Face(Lookup("joy"), 0)
	var last Frame
	for f := next(t, frames); !f.Rest || last.Line == 0; f = next(t, frames) {
		if !f.Rest {
			last = f
		}
	}
	if last.Pose[tha3.MouthRaisedCornerLeft] < 0.5*joy[tha3.MouthRaisedCornerLeft] {
		t.Fatalf("smile %v at the end of a joyful line, want toward %v", last.Pose[tha3.MouthRaisedCornerLeft], joy[tha3.MouthRaisedCornerLeft])
	}
	if err := s.Line(2, "rapture", 24000); err == nil {
		t.Fatal("an unknown emotion is accepted")
	}
}

func TestThinkingWithoutLine(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	s.Thinking(true)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if f := next(t, frames); f.Rest && f.Pose[tha3.IrisRotationX] > 0.4 {
			return
		}
	}
	t.Fatal("thinking never showed on the rest frames")
}

func TestNoFramesWithoutPicture(t *testing.T) {
	s := NewSession(&fakePoser{}, &Card{}, testOptions())
	defer s.Close()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	select {
	case f := <-s.Frames(ctx):
		t.Fatalf("a frame %+v before any picture", f)
	case <-time.After(200 * time.Millisecond):
	}
}

// A line that ends with no audio (a sentence the voice had nothing to say
// for) is passed over, not waited on.
func TestEmptyLineDoesNotBlock(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	s.Line(1, "", 24000)
	s.EndLine(1)
	s.Line(2, "", 24000)
	s.Audio(2, speech(0.5, 24000))
	s.EndLine(2)
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if f := next(t, frames); f.Line == 2 {
			return
		}
	}
	t.Fatal("line 2 never rendered: an empty line blocks the queue")
}

// Silence ends thinking too: a turn cut short leaves no thinking face.
func TestSilenceEndsThinking(t *testing.T) {
	s, frames := newTestSession(t, &fakePoser{})
	s.Thinking(true)
	var up float32
	for end := time.Now().Add(1500 * time.Millisecond); time.Now().Before(end); {
		up = next(t, frames).Pose[tha3.IrisRotationX]
	}
	if up < 0.4 {
		t.Fatalf("thinking eyes at %v", up)
	}
	s.Silence()
	for end := time.Now().Add(2 * time.Second); time.Now().Before(end); {
		up = next(t, frames).Pose[tha3.IrisRotationX]
	}
	if up > 0.3 {
		t.Fatalf("eyes still up at %v two seconds after Silence", up)
	}
}

func TestFramesAfterCloseRefused(t *testing.T) {
	p := &fakePoser{}
	s := NewSession(p, &Card{}, testOptions())
	s.SetPicture(picture(512, false), nil)
	s.Close()
	if _, ok := <-s.Frames(context.Background()); ok {
		t.Fatal("frames from a closed session")
	}
}
