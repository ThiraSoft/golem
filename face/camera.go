// The camera frames the picture of the character as a film editor would:
// a slow drift while nothing happens, a small push toward the face while she
// speaks, and a move of its own for each change of emotion.
//
// It only says which part of the picture to show. A session crops its frames
// with it; another display can scale and translate by it instead.

package face

import (
	"math"
	"sync"
	"time"
)

// Cue is the move an emotion makes when it comes up: the camera goes Push
// closer (or further, if negative) as a spring of frequency Hz and damping
// Zeta, stays there for Hold and then drifts back. A damping under 1
// overshoots, which reads as a bounce; Shake jolts the picture that much, as
// a fraction of its width, fading in a quarter second.
//
// The zero Cue brings the camera back to camRest.
type Cue struct {
	Push  float64
	Hz    float64
	Zeta  float64
	Hold  time.Duration
	Shake float64
}

// View is the part of the picture to show: Scale times closer than the
// whole, centered on the point X, Y, both fractions of the picture's size.
type View struct {
	Scale, X, Y float64
}

// Rect is the rectangle of a w×h picture that f shows.
func (f View) Rect(w, h float64) (x0, y0, x1, y1 float64) {
	hw, hh := w/2/f.Scale, h/2/f.Scale
	return f.X*w - hw, f.Y*h - hh, f.X*w + hw, f.Y*h + hh
}

const (
	// camRest is how close the camera stays when nothing happens, which
	// leaves room to pull back without showing past the edge.
	camRest = 1.03
	// camFaceX, camFaceY is the point zooms close on: the middle of the head in
	// the THA3 template.
	camFaceX, camFaceY = 0.5, 0.43
	// camTalk is the push while she speaks, followed at this rate.
	camTalk          = 0.015
	camTalkPerSecond = 1.5
	// After its hold a cue goes back to rest on this slow spring.
	camBackHz = 0.2
	// camShakeFade is how fast a jolt dies out.
	camShakeFade = 250 * time.Millisecond
	// camSettled is how still the push must be for the camera to be at rest.
	camSettled = 1e-4
	// camStep is the longest integration step: the springs of the quickest
	// cues would diverge at the idle frame rate.
	camStep = 5 * time.Millisecond
)

// Camera holds the state a frame depends on. It is safe for concurrent use.
type Camera struct {
	mu     sync.Mutex
	origin time.Time
	last   time.Time
	cue    Cue
	cued   time.Time // when the cue came, for its jolt
	until  time.Time // when its hold ends
	push   float64   // toward cue.Push until the hold ends, then toward 0
	speed  float64
	talk   float64
}

// NewCamera starts a camera at rest at now.
func NewCamera(now time.Time) *Camera {
	return &Camera{origin: now, last: now}
}

// React makes the move of c. The same cue again while it holds only makes it
// hold longer: an emotion that lasts over several sentences does not jump
// on each one.
func (cam *Camera) React(c Cue, now time.Time) {
	cam.mu.Lock()
	defer cam.mu.Unlock()
	if c == cam.cue && now.Before(cam.until) {
		cam.until = now.Add(c.Hold)
		return
	}
	cam.cue, cam.cued, cam.until = c, now, now.Add(c.Hold)
}

// Moving reports whether a cue is playing out at now, as opposed to the slow
// drift: the frames then need the full frame rate.
func (cam *Camera) Moving(now time.Time) bool {
	cam.mu.Lock()
	defer cam.mu.Unlock()
	if cam.cue.Shake > 0 && now.Sub(cam.cued) < 4*camShakeFade {
		return true
	}
	return math.Abs(cam.target(now)-cam.push) > camSettled || math.Abs(cam.speed) > camSettled
}

// target is where the push is heading at now.
func (cam *Camera) target(now time.Time) float64 {
	if now.Before(cam.until) {
		return cam.cue.Push
	}
	return 0
}

// At is the frame to show at now.
func (cam *Camera) At(now time.Time, speaking bool) View {
	cam.mu.Lock()
	defer cam.mu.Unlock()
	for cam.last.Before(now) {
		h := min(now.Sub(cam.last), camStep)
		cam.last = cam.last.Add(h)
		cam.advance(h.Seconds(), speaking)
	}

	t := now.Sub(cam.origin).Seconds()
	scale := camRest + 0.008*math.Sin(2*math.Pi*t/23) + 0.005*math.Sin(2*math.Pi*t/13.7+1) +
		cam.push + cam.talk
	scale = max(scale, 1)
	fx := camFaceX + 0.008*math.Sin(2*math.Pi*t/29)
	fy := camFaceY + 0.006*math.Sin(2*math.Pi*t/19+2)
	if cam.cue.Shake > 0 {
		since := now.Sub(cam.cued)
		fade := cam.cue.Shake * math.Exp(-since.Seconds()/camShakeFade.Seconds())
		s := since.Seconds()
		fx += fade * (math.Sin(2*math.Pi*11*s) + 0.5*math.Sin(2*math.Pi*17*s+1))
		fy += fade * 0.7 * math.Sin(2*math.Pi*13*s+2)
	}
	// Zooming around the face keeps it where it is on screen; the view
	// stays inside the picture.
	half := 0.5 / scale
	x := min(max(fx+(0.5-fx)/scale, half), 1-half)
	y := min(max(fy+(0.5-fy)/scale, half), 1-half)
	return View{Scale: scale, X: x, Y: y}
}

func (cam *Camera) advance(h float64, speaking bool) {
	target, hz, zeta := cam.target(cam.last), camBackHz, 1.0
	if target != 0 && cam.cue.Hz > 0 {
		hz, zeta = cam.cue.Hz, cam.cue.Zeta
	}
	omega := 2 * math.Pi * hz
	cam.speed += (omega*omega*(target-cam.push) - 2*zeta*omega*cam.speed) * h
	cam.push += cam.speed * h

	want := 0.0
	if speaking {
		want = camTalk
	}
	cam.talk += (want - cam.talk) * min(1, camTalkPerSecond*h)
}
