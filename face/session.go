package face

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"image"
	"image/jpeg"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/tha3"
)

// Poser makes the frames of one session: a picture, then poses of it.
type Poser interface {
	// SetPicture sets the character: img at 512x512, and high, when not
	// nil, the same picture larger, for frames larger than 512.
	SetPicture(img, high *image.NRGBA) error
	// Pose renders the picture in pose p, framed by v.
	Pose(p [tha3.NumParams]float32, v View) (*image.RGBA, error)
	Close() error
}

// Card is the device the posers of every session share: one pose at a
// time, the sessions taking it in turn.
type Card struct{ mu sync.Mutex }

// Options are how a session renders.
type Options struct {
	FPS     int // frames a second along a line
	IdleFPS int // frames a second between lines
	Quality int // JPEG quality
	// Lead is how far the frames of a line may run ahead of the wall time
	// since its first audio came: far enough that a slow moment on the
	// card is made up, not so far that a line cut short has rendered
	// frames for nothing.
	Lead time.Duration
	// MouthLead is how far ahead of the sound the mouth moves, for the
	// time a frame takes to reach the screen after its sound.
	MouthLead time.Duration
}

// Frame is one picture of the character. A frame of a line is meant to show
// when the line's audio plays at At; a rest frame, between lines, as soon as
// it comes and no line plays.
type Frame struct {
	Line int
	At   time.Duration
	Rest bool
	Seq  uint64
	Pose [tha3.NumParams]float32
	JPEG []byte
}

// ErrPicture is what every refused picture is.
var ErrPicture = errors.New("face: picture refused")

// PictureRule is what a picture must be, as THA3 was trained.
const PictureRule = "a picture must be 512x512 with a transparent background (alpha 0 around the character), " +
	"the character upright and facing forward, the head inside the 128x128 box centred in the top half"

type pictureError struct{ why string }

func (e pictureError) Error() string    { return e.why + ": " + PictureRule }
func (e pictureError) Is(err error) bool { return err == ErrPicture }

// line is one line of speech, queued or playing.
type line struct {
	id      int
	emotion int // index in Emotions, -1 for none
	stream  *Stream
	first   time.Time // when its first audio came, zero before
	started bool
	base    time.Time // the animator's time at the line's start
	k       int       // the next frame
}

// Session is one face: a picture, the lines it speaks, and the frames it
// makes of them. Its methods are safe for concurrent use.
type Session struct {
	poser Poser
	card  *Card
	opts  Options

	mu       sync.Mutex
	anim     *Animator
	cam      *Camera
	mood     State
	variant  int
	now      time.Time // the animator's clock, at the last frame
	picture  bool
	lines    []*line
	lastID   int
	seq      uint64
	wake     chan struct{}
	closed   chan struct{}
	done     chan struct{} // closed when the render loop has ended
	started  bool
	closeErr sync.Once
}

// NewSession starts a session that poses with p, taking card in turn with
// the other sessions on it. It owns p and closes it with the session.
func NewSession(p Poser, card *Card, opts Options) *Session {
	opts.FPS = max(opts.FPS, 1)
	opts.IdleFPS = max(opts.IdleFPS, 1)
	if opts.Quality <= 0 {
		opts.Quality = 90
	}
	now := time.Now()
	return &Session{
		poser: p, card: card, opts: opts,
		anim: NewAnimator(now, now.UnixNano()), cam: NewCamera(now), now: now,
		wake: make(chan struct{}, 1), closed: make(chan struct{}), done: make(chan struct{}),
	}
}

func (s *Session) poke() {
	select {
	case s.wake <- struct{}{}:
	default:
	}
}

// SetPicture sets the character, refusing a picture THA3 cannot animate
// with an error that is ErrPicture and keeping the one before.
func (s *Session) SetPicture(img, high *image.NRGBA) error {
	if err := checkPicture(img); err != nil {
		return err
	}
	if high != nil {
		b := high.Bounds()
		if b.Dx() != b.Dy() || b.Dx()%tha3.Size != 0 {
			return pictureError{fmt.Sprintf("the larger picture is %dx%d, not a square of a multiple of %d", b.Dx(), b.Dy(), tha3.Size)}
		}
	}
	s.card.mu.Lock()
	err := s.poser.SetPicture(img, high)
	s.card.mu.Unlock()
	if err != nil {
		return err
	}
	s.mu.Lock()
	s.picture = true
	s.mu.Unlock()
	s.poke()
	return nil
}

// checkPicture refuses what is not 512x512 or has no transparent
// background: at least a twentieth of it at alpha 0.
func checkPicture(img *image.NRGBA) error {
	b := img.Bounds()
	if b.Dx() != tha3.Size || b.Dy() != tha3.Size {
		return pictureError{fmt.Sprintf("the picture is %dx%d", b.Dx(), b.Dy())}
	}
	clear := 0
	for y := b.Min.Y; y < b.Max.Y; y++ {
		row := img.Pix[(y-b.Min.Y)*img.Stride:]
		for x := range b.Dx() {
			if row[4*x+3] == 0 {
				clear++
			}
		}
	}
	if clear < b.Dx()*b.Dy()/20 {
		return pictureError{"the picture has no transparent background"}
	}
	return nil
}

// Line queues line id, whose audio comes in at rate with Audio, spoken
// with emotion (a name in Emotions, or "" to keep the face's mood). Line
// ids rise.
func (s *Session) Line(id int, emotion string, rate int) error {
	e := -1
	if emotion != "" {
		if e = Lookup(emotion); e < 0 {
			return fmt.Errorf("face: no emotion %q", emotion)
		}
	}
	if rate < 8000 || rate > 192000 {
		return fmt.Errorf("face: a rate of %d Hz; from 8000 to 192000", rate)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if id <= s.lastID {
		return fmt.Errorf("face: line %d after line %d: the ids rise", id, s.lastID)
	}
	s.lastID = id
	s.lines = append(s.lines, &line{id: id, emotion: e, stream: NewStream(rate, 20*time.Millisecond)})
	return nil
}

// Audio adds 16-bit samples to line id, in the order they play. Audio for a
// line that is over or was dropped is no error and changes nothing.
func (s *Session) Audio(id int, pcm []int16) error {
	s.mu.Lock()
	l := s.find(id)
	if l == nil {
		last := s.lastID
		s.mu.Unlock()
		if id > last {
			return fmt.Errorf("face: audio for line %d, which was never begun", id)
		}
		return nil
	}
	if l.first.IsZero() {
		l.first = time.Now()
	}
	s.mu.Unlock()
	samples := make([]float32, len(pcm))
	for i, v := range pcm {
		samples[i] = float32(v) / 32768
	}
	l.stream.Append(samples)
	s.poke()
	return nil
}

// EndLine says line id has all its audio.
func (s *Session) EndLine(id int) {
	s.mu.Lock()
	l := s.find(id)
	s.mu.Unlock()
	if l != nil {
		l.stream.Close()
		s.poke()
	}
}

func (s *Session) find(id int) *line {
	for _, l := range s.lines {
		if l.id == id {
			return l
		}
	}
	return nil
}

// Thinking shows, or stops showing, that an answer is being worked out.
func (s *Session) Thinking(on bool) {
	s.mu.Lock()
	s.anim.SetThinking(on, s.now)
	s.mu.Unlock()
	s.poke()
}

// Silence drops every line now, the one playing included, and ends
// thinking: the next frame is a rest frame.
func (s *Session) Silence() {
	s.mu.Lock()
	s.lines = nil
	s.anim.Silence()
	s.anim.SetThinking(false, s.now)
	s.mu.Unlock()
	s.poke()
}

// Frames starts the session's rendering and returns its frames, until ctx
// ends or the session closes. It is called once.
func (s *Session) Frames(ctx context.Context) <-chan Frame {
	out := make(chan Frame, 1)
	s.mu.Lock()
	if s.started || s.isClosed() {
		// A closed session has given its poser back: nothing poses again.
		s.mu.Unlock()
		close(out)
		return out
	}
	s.started = true
	s.mu.Unlock()
	go func() {
		defer close(s.done)
		defer close(out)
		s.run(ctx, out)
	}()
	return out
}

// Close ends the session and closes its poser.
func (s *Session) Close() {
	s.closeErr.Do(func() {
		s.mu.Lock()
		close(s.closed) // under mu: Frames sees it or has started
		started := s.started
		s.mu.Unlock()
		if started {
			<-s.done
		}
		s.card.mu.Lock()
		s.poser.Close()
		s.card.mu.Unlock()
	})
}

// run renders until ctx ends or the session closes. Along a line it renders
// frame after frame as fast as the card goes, each on the line's clock, as
// far as the audio received and the lead allow; between lines it renders at
// the idle rate, on the wall clock.
func (s *Session) run(ctx context.Context, out chan<- Frame) {
	step := time.Second / time.Duration(s.opts.FPS)
	idle := time.Second / time.Duration(s.opts.IdleFPS)
	lastWall := time.Now()
	var nextRest time.Time
	for {
		var wait time.Duration = -1
		var f Frame
		s.mu.Lock()
		cur := s.current()
		switch {
		case !s.picture:
			wait = time.Hour
		case cur != nil:
			at := time.Duration(cur.k) * step
			have, done := cur.stream.Received(), cur.stream.Done()
			if done && at >= have {
				s.lines = s.lines[1:]
				s.mu.Unlock()
				continue
			}
			if !cur.started {
				cur.started, cur.base = true, s.now
				s.anim.SetThinking(false, s.now)
				s.anim.Speak(cur.stream, s.now)
				s.feel(cur.emotion)
			}
			ready := done || at+s.opts.MouthLead+step <= have
			ahead := at - (time.Since(cur.first) + s.opts.Lead)
			switch {
			case !ready:
				wait = time.Hour // until more audio pokes
			case ahead > 0:
				wait = ahead
			default:
				s.now = cur.base.Add(at)
				cur.k++
				lastWall = time.Now()
				f = Frame{Line: cur.id, At: at}
			}
		default:
			if w := time.Until(nextRest); w > 0 {
				wait = w
				break
			}
			wall := time.Now()
			s.now = s.now.Add(min(wall.Sub(lastWall), time.Second))
			lastWall, nextRest = wall, wall.Add(idle)
			f = Frame{Rest: true}
		}
		if wait >= 0 {
			s.mu.Unlock()
			timer := time.NewTimer(wait)
			select {
			case <-s.wake:
			case <-timer.C:
			case <-ctx.Done():
			case <-s.closed:
			}
			timer.Stop()
			if ctx.Err() != nil || s.isClosed() {
				return
			}
			continue
		}
		s.seq++
		f.Seq = s.seq
		f.Pose = s.anim.Pose(s.now)
		view := s.cam.At(s.now, !f.Rest)
		s.mu.Unlock()

		s.card.mu.Lock()
		img, err := s.poser.Pose(f.Pose, view)
		s.card.mu.Unlock()
		if err != nil {
			// A pose that fails once fails again: the session ends,
			// and the client sees the frames stop.
			return
		}
		var buf bytes.Buffer
		if err := jpeg.Encode(&buf, img, &jpeg.Options{Quality: s.opts.Quality}); err != nil {
			return
		}
		f.JPEG = buf.Bytes()
		select {
		case out <- f:
		case <-ctx.Done():
			return
		case <-s.closed:
			return
		}
	}
}

// current is the line to render: the first queued that has audio, or nil.
// A line that is begun but has no audio yet leaves the rest frames going; one
// that ended with none (a sentence the voice had nothing to say for) is
// passed over, or it would hold every line after it.
func (s *Session) current() *line {
	for len(s.lines) > 0 && s.lines[0].first.IsZero() && s.lines[0].stream.Done() {
		s.lines = s.lines[1:]
	}
	if len(s.lines) == 0 || s.lines[0].first.IsZero() {
		return nil
	}
	return s.lines[0]
}

func (s *Session) isClosed() bool {
	select {
	case <-s.closed:
		return true
	default:
		return false
	}
}

// feel turns the face to emotion e at the start of a line: it pulls the
// lasting mood, which chooses the face shown, the laugh and the camera's
// move. With no emotion the face keeps the mood it has.
func (s *Session) feel(e int) {
	if e < 0 {
		return
	}
	m := s.mood.Say(Tagged(e), s.now)
	i := s.mood.Choose(m)
	s.anim.SetMood(Face(i, s.variant), s.now)
	s.variant++
	s.anim.SetShake(Emotions[i].Shake)
	s.cam.React(Emotions[i].Camera, s.now)
}
