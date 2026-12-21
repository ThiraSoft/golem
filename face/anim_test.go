package face

import (
	"testing"
	"time"

	"github.com/ThiraSoft/golem/tha3"
)

// walk asks for a pose every 10 ms from from to to and returns the last one.
func walk(a *Animator, from, to time.Time) [tha3.NumParams]float32 {
	var pose [tha3.NumParams]float32
	for t := from; !t.After(to); t = t.Add(10 * time.Millisecond) {
		pose = a.Pose(t)
	}
	return pose
}

func TestMouthFollowsTheSound(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	if p := walk(a, t0, t0.Add(time.Second)); p[tha3.MouthAaa] != 0 {
		t.Fatalf("mouth %v at rest, want 0", p[tha3.MouthAaa])
	}
	loud := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 50)}
	for i := range loud.Values {
		loud.Values[i] = 1
	}
	start := t0.Add(time.Second)
	a.Speak(loud, start)
	if p := walk(a, start, start.Add(500*time.Millisecond)); p[tha3.MouthAaa] < 0.9*mouthOpen {
		t.Fatalf("mouth %v in the middle of a loud sentence, want near %v", p[tha3.MouthAaa], mouthOpen)
	}
	if !a.Speaking(start.Add(500 * time.Millisecond)) {
		t.Fatal("not speaking in the middle of the sentence")
	}
	end := start.Add(loud.Duration() + time.Second)
	if p := walk(a, start.Add(500*time.Millisecond), end); p[tha3.MouthAaa] > 0.05 {
		t.Fatalf("mouth %v a second after the sentence, want closed", p[tha3.MouthAaa])
	}
	if a.Speaking(end) {
		t.Fatal("still speaking a second after the sentence")
	}
}

func TestSilenceClosesTheMouth(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	loud := Envelope{Step: 20 * time.Millisecond, Values: []float32{1, 1, 1, 1, 1, 1, 1, 1, 1, 1}}
	a.Speak(loud, t0)
	walk(a, t0, t0.Add(100*time.Millisecond))
	a.Silence()
	if a.Speaking(t0.Add(110 * time.Millisecond)) {
		t.Fatal("still speaking after Silence")
	}
	if p := walk(a, t0.Add(110*time.Millisecond), t0.Add(time.Second)); p[tha3.MouthAaa] > 0.05 {
		t.Fatalf("mouth %v after Silence, want closed", p[tha3.MouthAaa])
	}
}

func TestBlinks(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 7)
	closedAt, open := false, false
	for now := t0; now.Before(t0.Add(8 * time.Second)); now = now.Add(10 * time.Millisecond) {
		p := a.Pose(now)
		if p[tha3.EyeWinkLeft] > 0.9 && p[tha3.EyeWinkRight] > 0.9 {
			closedAt = true
		}
		if p[tha3.EyeWinkLeft] == 0 {
			open = true
		}
	}
	if !closedAt || !open {
		t.Fatalf("in eight seconds the eyes closed=%v and were open=%v, want both", closedAt, open)
	}
}

// Eyes a face shuts do not blink on top of it.
func TestNoBlinkWithEyesShut(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 7)
	var shut [tha3.NumParams]float32
	shut[tha3.EyeHappyWinkLeft], shut[tha3.EyeHappyWinkRight] = 1, 1
	a.SetMood(shut, t0)
	walk(a, t0, t0.Add(time.Second))
	for now := t0.Add(time.Second); now.Before(t0.Add(7 * time.Second)); now = now.Add(10 * time.Millisecond) {
		if p := a.Pose(now); p[tha3.EyeWinkLeft] > 0.01 {
			t.Fatalf("a blink of %v over shut eyes", p[tha3.EyeWinkLeft])
		}
	}
}

// With a lead, the mouth opens that much before the sound does.
func TestLead(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	a.SetLead(200 * time.Millisecond)
	// Silent for half a second, then loud.
	late := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 100)}
	for i := 25; i < 100; i++ {
		late.Values[i] = 1
	}
	a.Speak(late, t0)
	if p := walk(a, t0, t0.Add(450*time.Millisecond)); p[tha3.MouthAaa] < 0.5 {
		t.Fatalf("mouth %v 50 ms before a sound it leads by 200 ms, want open", p[tha3.MouthAaa])
	}
}

func TestMoodGlidesAndFades(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 3)
	var smile [tha3.NumParams]float32
	smile[tha3.MouthRaisedCornerLeft] = 0.8
	a.SetMood(smile, t0)
	if p := a.Pose(t0.Add(10 * time.Millisecond)); p[tha3.MouthRaisedCornerLeft] > 0.2 {
		t.Fatalf("the mood jumped to %v instead of gliding", p[tha3.MouthRaisedCornerLeft])
	}
	if p := walk(a, t0, t0.Add(2*time.Second)); p[tha3.MouthRaisedCornerLeft] < 0.75 {
		t.Fatalf("after 2 s the smile is %v, want near 0.8", p[tha3.MouthRaisedCornerLeft])
	}
	if p := walk(a, t0.Add(2*time.Second), t0.Add(7*time.Second)); p[tha3.MouthRaisedCornerLeft] < 0.75 {
		t.Fatalf("the mood faded before its hold: %v", p[tha3.MouthRaisedCornerLeft])
	}
	if p := walk(a, t0.Add(7*time.Second), t0.Add(12*time.Second)); p[tha3.MouthRaisedCornerLeft] > 0.05 {
		t.Fatalf("12 s after, silent, the smile is still %v", p[tha3.MouthRaisedCornerLeft])
	}
}

// At rest the eyes wander, and a mood's head pose adds to the sway instead
// of being replaced by it.
func TestGazeWandersAndMoodMovesTheHead(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 5)
	var far float32
	for now := t0; now.Before(t0.Add(10 * time.Second)); now = now.Add(10 * time.Millisecond) {
		p := a.Pose(now)
		far = max(far, abs(p[tha3.IrisRotationX]), abs(p[tha3.IrisRotationY]))
	}
	if far < 0.15 {
		t.Fatalf("in ten seconds at rest the eyes moved at most %v", far)
	}
	var down [tha3.NumParams]float32
	down[tha3.HeadX] = -0.5 // THA3 lowers the head for a negative HeadX
	start := t0.Add(10 * time.Second)
	a.SetMood(down, start)
	if p := walk(a, start, start.Add(2*time.Second)); p[tha3.HeadX] > -0.3 {
		t.Fatalf("head %v under a mood that lowers it by 0.5", p[tha3.HeadX])
	}
}

// Settled values land exactly on their targets, so that the eyebrows of two
// frames at rest compare equal and the poser skips them.
func TestSettlesExactly(t *testing.T) {
	t0 := time.Unix(0, 0)
	a := NewAnimator(t0, 1)
	var mood [tha3.NumParams]float32
	mood[tha3.EyebrowHappyLeft], mood[tha3.MouthRaisedCornerLeft] = 0.6, 0.4
	a.SetMood(mood, t0)
	walk(a, t0, t0.Add(3*time.Second))
	if a.mood != a.moodTarget || a.moodSpeed != [tha3.NumParams]float32{} {
		t.Fatalf("mood %v at speed %v three seconds on, want it on %v and still", a.mood, a.moodSpeed, a.moodTarget)
	}
	if a.gaze != a.gazeTarget {
		t.Fatalf("gaze %v, want it on %v", a.gaze, a.gazeTarget)
	}
	if a.mouth != 0 {
		t.Fatalf("mouth %v at rest, want 0", a.mouth)
	}
}

// A laugh bobs the head while she speaks, and stops with the voice.
func TestLaughShakesWhileSpeaking(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	a.SetShake(1)
	loud := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 100)}
	a.Speak(loud, t0)
	walk(a, t0, t0.Add(time.Second))
	if a.shake < 0.9 {
		t.Fatalf("shake %v in the middle of a laugh, want near 1", a.shake)
	}
	walk(a, t0.Add(time.Second), t0.Add(4*time.Second))
	if a.shake != 0 {
		t.Fatalf("shake %v two seconds after the voice, want 0", a.shake)
	}
}

// At 12 frames a second a syllable of 40 ms falls between two frames: the
// mouth must still open for it on the next frame, not skip it.
func TestShortSyllableOpensTheMouthAtTwelveFrames(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	env := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 50)}
	env.Values[10], env.Values[11] = 1, 1 // from 200 to 240 ms
	a.Speak(env, t0)
	frame := time.Second / 12
	var widest float32
	for t := t0; t.Before(t0.Add(500 * time.Millisecond)); t = t.Add(frame) {
		// Frames at 0, 83, 167, 250 ms...: none lands in the syllable.
		widest = max(widest, a.Pose(t)[tha3.MouthAaa])
	}
	if widest < 0.9*mouthOpen {
		t.Fatalf("mouth opened to %v at most for the syllable, want near %v", widest, mouthOpen)
	}
}

// A mood with a mouth of its own does not add itself to the mouth the voice
// asks for: the wider of the two shows, and a smile stays under a word.
func TestMoodDoesNotWidenTheSpokenMouth(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	var smile [tha3.NumParams]float32
	smile[tha3.MouthAaa], smile[tha3.MouthRaisedCornerLeft] = 0.35, 1
	a.SetMood(smile, t0)
	loud := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 100)}
	for i := range loud.Values {
		loud.Values[i] = 1
	}
	a.Speak(loud, t0)
	p := walk(a, t0, t0.Add(time.Second))
	if got := p[tha3.MouthAaa]; got > mouthOpen+1e-3 {
		t.Errorf("mouth %v while speaking under a smile, want no more than %v", got, mouthOpen)
	}
	if p[tha3.MouthRaisedCornerLeft] < 0.9 {
		t.Errorf("the smile's corners at %v, want the mood kept", p[tha3.MouthRaisedCornerLeft])
	}
}

// A syllable is over well before the next one starts, so the mouth has to be
// shut again in the silence between the two. Held open longer than that it
// never closes at all across a sentence, and the face reads as a hanging jaw
// rather than as speech. Ordinary speech runs about five syllables a second,
// so the next one lands 200 ms after this one started.
func TestMouthClosesBetweenSyllables(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	env := Envelope{Step: 20 * time.Millisecond, Values: make([]float32, 50)}
	for i := 0; i < 4; i++ {
		env.Values[i] = 1 // one syllable of 80 ms, then silence
	}
	a.Speak(env, t0)
	frame := time.Second / 30 // the rate while speaking
	var shut time.Duration
	for i := 0; i < 30; i++ {
		at := time.Duration(i) * frame
		if a.Pose(t0.Add(at))[tha3.MouthAaa] > 0.05 {
			shut = at + frame
		}
	}
	if want := 200 * time.Millisecond; shut > want {
		t.Fatalf("mouth still open %v after an 80 ms syllable, want shut before the next one at %v", shut, want)
	}
}

// Thinking moves a face at rest: the eyes go up and aside and hold there,
// the brows rise, the mouth stays shut; it all goes once thinking ends.
func TestThinkingMovesTheFaceAtRest(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	start := t0.Add(time.Second)
	walk(a, t0, start)
	a.SetThinking(true, start)
	end := start.Add(4 * time.Second)
	walk(a, start, start.Add(1500*time.Millisecond))
	for now := start.Add(1500 * time.Millisecond); now.Before(end); now = now.Add(10 * time.Millisecond) {
		p := a.Pose(now)
		if p[tha3.IrisRotationX] < 0.4 || p[tha3.EyebrowRaisedLeft] < 0.2 || p[tha3.MouthAaa] > 0.01 {
			t.Fatalf("thinking at %v: eyes %v, brows %v, mouth %v; want eyes up, brows raised, mouth shut",
				now.Sub(start), p[tha3.IrisRotationX], p[tha3.EyebrowRaisedLeft], p[tha3.MouthAaa])
		}
	}
	a.SetThinking(false, end)
	if r := walk(a, end, end.Add(3*time.Second)); abs(r[tha3.EyebrowRaisedLeft]) > 0.1 {
		t.Fatalf("brows still at %v three seconds after thinking", r[tha3.EyebrowRaisedLeft])
	}
}

// A mood set while thinking is the face shown once thinking ends.
func TestThinkingGivesWayToTheMood(t *testing.T) {
	t0 := time.Unix(1000, 0)
	a := NewAnimator(t0, 1)
	a.SetThinking(true, t0)
	walk(a, t0, t0.Add(time.Second))
	var smile [tha3.NumParams]float32
	smile[tha3.MouthRaisedCornerLeft] = 0.8
	a.SetMood(smile, t0.Add(time.Second))
	a.SetThinking(false, t0.Add(time.Second))
	if p := walk(a, t0.Add(time.Second), t0.Add(3*time.Second)); p[tha3.MouthRaisedCornerLeft] < 0.7 {
		t.Fatalf("smile %v after thinking, want the mood", p[tha3.MouthRaisedCornerLeft])
	}
}
