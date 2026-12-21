package face

import (
	"math"
	"math/rand"
	"sync"
	"time"

	"github.com/ThiraSoft/golem/tha3"
)

// The mouth follows the envelope quickly as it opens and a little slower as
// it closes, which reads as speech rather than as a flapping lid.
const (
	// The mouth opens to mouthGain times the loudest the sound gets
	// between two frames, and no further than mouthOpen. At 0.6 the
	// mouth barely opened on all but the loudest syllables, and at twice
	// that it gaped; half as much again, capped, it
	// opens on ordinary speech and only the loud syllables reach the top,
	// a little short of THA3's full open, which reads as a shout.
	mouthGain       = 0.9
	mouthOpen       = 0.85
	attackPerSecond = 30
	// Slower than the attack, but not by much: ordinary speech leaves
	// around a tenth of a second of silence between two syllables, and a
	// release under twenty a second has a tail longer than that, so the
	// mouth never gets back to shut and the face hangs open through a
	// whole sentence instead of speaking it.
	releasePerSecond = 25
	blinkLength      = 160 * time.Millisecond
	// The face moves toward a new mood as a spring that overshoots a
	// little, which reads as a reaction rather than a slide, settling in
	// under a second; it goes back to rest this long after the last word.
	moodOmega = 2 * math.Pi * 1.1
	moodZeta  = 0.55
	moodHold  = 8 * time.Second
	// The eyes jump to a new point of regard in a few frames, and the head
	// turns a little after them.
	gazePerSecond = 25
	headFollow    = 0.5
	// The head, the neck and the body drift between postures on a spring
	// with no overshoot and about a second and a half to settle, which
	// gives each move a slow start and a soft landing.
	postureOmega = 2 * math.Pi * 0.45
	// A sentence is over this long after its envelope ends, even if the page
	// never says the sound ended.
	speechTail = 250 * time.Millisecond
)

// Sound is what the mouth follows: a sentence's loudness over time, complete
// (Envelope) or still being made (Stream).
type Sound interface {
	At(t time.Duration) float32
	Over(t time.Duration) bool
}

// Animator holds the state a pose depends on. It is safe for concurrent use:
// the renderer asks for poses while the speech loop starts and stops lines.
type Animator struct {
	mu          sync.Mutex
	rng         *rand.Rand
	origin      time.Time
	last        time.Time
	mouth       float32
	sound       Sound
	speechStart time.Time
	lead        time.Duration
	speaking    bool
	blinkStart  time.Time
	nextBlink   time.Time
	mood        [tha3.NumParams]float32 // the face shown, moving toward moodTarget
	moodSpeed   [tha3.NumParams]float32
	moodTarget  [tha3.NumParams]float32
	gaze        [2]float32 // iris rotation X and Y, moving toward gazeTarget
	gazeTarget  [2]float32
	away        bool // the eyes are off the listener, and come back next
	nextGaze    time.Time
	voiceSlow   float32 // the loudness, slowly followed: the head nods with it
	voiceFast   float32 // and quickly followed: its jumps above voiceSlow are stresses
	moodSet     time.Time
	lastSpoke   time.Time
	// HeadX, HeadY, NeckZ, BodyY and BodyZ, moving toward postureTarget.
	posture       [5]float32
	postureSpeed  [5]float32
	postureTarget [5]float32
	nextPosture   time.Time
	shake         float32 // the laugh shown, following shakeTarget while speaking
	shakeTarget   float32
	thinking      bool // the face waits on an answer: thinkingFace over the mood
}

// thinkingFace is the face of someone working an answer out: the eyes up
// and aside, held there, the brows a little raised, the head tilted after
// the eyes. The mouth stays shut.
var thinkingFace = func() [tha3.NumParams]float32 {
	var f [tha3.NumParams]float32
	f[tha3.EyebrowRaisedLeft], f[tha3.EyebrowRaisedRight] = 0.4, 0.4
	f[tha3.IrisRotationX], f[tha3.IrisRotationY] = 0.6, 0.45
	f[tha3.HeadY], f[tha3.NeckZ] = 0.12, 0.15
	return f
}()

// postureParams are the pose parameters a posture holds, in its order.
var postureParams = [5]int{tha3.HeadX, tha3.HeadY, tha3.NeckZ, tha3.BodyY, tha3.BodyZ}

// NewAnimator starts an animator at now. The seed makes the blinks, the
// glances and the postures reproducible.
func NewAnimator(now time.Time, seed int64) *Animator {
	a := &Animator{rng: rand.New(rand.NewSource(seed)), origin: now, last: now}
	a.nextBlink = now.Add(a.blinkGap())
	a.nextGaze = now.Add(time.Second)
	a.nextPosture = now.Add(time.Second)
	return a
}

func (a *Animator) blinkGap() time.Duration {
	return 2*time.Second + time.Duration(a.rng.Int63n(int64(4*time.Second)))
}

// SetLead makes the mouth follow the sound that far ahead of its playback.
// A frame reaches the screen later than the sound reaches the ear (rendering,
// encoding, the network, the browser's decoding), so a mouth timed exactly on
// the sound shows late; leading it by that delay puts them back together.
func (a *Animator) SetLead(d time.Duration) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.lead = d
}

// Speak moves the mouth along s, from the moment its sound started playing.
func (a *Animator) Speak(s Sound, started time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.sound, a.speechStart, a.speaking = s, started, true
}

// SetMood is the face the character moves toward: pose parameters added to
// the rest of the pose, such as emotion.Mood.Face returns.
func (a *Animator) SetMood(face [tha3.NumParams]float32, now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if face != a.moodTarget {
		// People blink as their expression changes; it also hides the
		// start of the move.
		a.nextBlink = now.Add(60 * time.Millisecond)
	}
	a.moodTarget, a.moodSet = face, now
}

// SetThinking shows, or stops showing, that the character is working an
// answer out. While on, the thinking face takes the place of the mood, which
// it leaves as it was set; the eyes stop wandering. Either way the face moves
// there through the mood's spring.
func (a *Animator) SetThinking(on bool, now time.Time) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if on != a.thinking {
		a.nextBlink = now.Add(60 * time.Millisecond)
		// The mood's hold counts from here, so a mood set while thinking
		// shows its full hold once thinking ends.
		a.moodSet = now
	}
	a.thinking = on
}

// SetShake is how much the head bobs, as in a laugh, while the character
// speaks under the current mood: 0 for still, 1 for a full laugh.
func (a *Animator) SetShake(v float32) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.shakeTarget = v
}

// Silence stops the mouth following a sound.
func (a *Animator) Silence() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.speaking = false
}

// Speaking reports whether a sentence is being spoken at now.
func (a *Animator) Speaking(now time.Time) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.speakingAt(now)
}

func (a *Animator) speakingAt(now time.Time) bool {
	return a.speaking && !a.sound.Over(now.Sub(a.speechStart)-speechTail)
}

// Pose is the pose at now. Calls are expected in time order; a call earlier
// than the last is treated as no time having passed.
func (a *Animator) Pose(now time.Time) [tha3.NumParams]float32 {
	a.mu.Lock()
	defer a.mu.Unlock()
	dt := now.Sub(a.last).Seconds()
	dt = min(max(dt, 0), 0.1)
	a.last = now
	t := now.Sub(a.origin).Seconds()

	var target float32
	if a.speakingAt(now) {
		target = min(mouthGain*a.loudest(now.Add(-time.Duration(dt*float64(time.Second))), now), mouthOpen)
	}
	rate := float32(releasePerSecond)
	if target > a.mouth {
		rate = attackPerSecond
	}
	a.mouth = settle(a.mouth+(target-a.mouth)*min(1, rate*float32(dt)), target)

	var pose [tha3.NumParams]float32
	pose[tha3.MouthAaa] = a.mouth
	// A little of the rounded vowel on and off, so the open mouth is not
	// always the same shape.
	pose[tha3.MouthOoo] = a.mouth * 0.3 * float32(0.5+0.5*math.Sin(2*math.Pi*1.7*t))

	if !now.Before(a.nextBlink) {
		a.blinkStart = now
		a.nextBlink = now.Add(a.blinkGap())
	}
	if b := now.Sub(a.blinkStart); b >= 0 && b < blinkLength {
		// Eyes the face already shuts, as in a laugh or lowered lids,
		// have nothing to blink: the blink closes what is left open. A
		// wink over shut relaxed lids blurs their line.
		open := 1 - min(1, max(a.mood[tha3.EyeHappyWinkLeft], a.mood[tha3.EyeWinkLeft], a.mood[tha3.EyeRelaxedLeft]))
		closed := open * float32(math.Sin(math.Pi*float64(b)/float64(blinkLength)))
		pose[tha3.EyeWinkLeft], pose[tha3.EyeWinkRight] = closed, closed
	}

	speaking := a.speakingAt(now)
	if speaking {
		a.lastSpoke = now
	}
	if !speaking && !a.thinking && now.Sub(a.lastSpoke) > moodHold && now.Sub(a.moodSet) > moodHold {
		a.moodTarget = [tha3.NumParams]float32{}
		a.shakeTarget = 0
	}
	// The laugh shakes the head only while there is a voice to go with it,
	// and dies down in half a second after.
	var shake float32
	if speaking {
		shake = a.shakeTarget
	}
	a.shake = settle(a.shake+(shake-a.shake)*min(1, 4*float32(dt)), shake)
	// A damped spring per parameter, stepped in slices short enough to
	// stay stable at the lowest frame rate.
	goal := a.moodTarget
	if a.thinking {
		goal = thinkingFace
	}
	for left := float32(dt); left > 0; left -= 0.02 {
		h := min(left, 0.02)
		for p := range a.mood {
			accel := moodOmega*moodOmega*(goal[p]-a.mood[p]) - 2*moodZeta*moodOmega*a.moodSpeed[p]
			a.moodSpeed[p] += accel * h
			a.mood[p] += a.moodSpeed[p] * h
		}
	}
	for p := range a.mood {
		if a.mood[p] == goal[p] {
			continue
		}
		if abs(goal[p]-a.mood[p]) < settled && abs(a.moodSpeed[p]) < settled {
			a.mood[p], a.moodSpeed[p] = goal[p], 0
		}
	}

	// The voice moves the head: a nod that follows the loudness, and the
	// brows lift on a stress, when the voice jumps above its running level.
	a.voiceSlow += (a.mouth - a.voiceSlow) * min(1, 3*float32(dt))
	a.voiceFast += (a.mouth - a.voiceFast) * min(1, 12*float32(dt))
	stress := max(0, a.voiceFast-a.voiceSlow-0.1)

	a.look(now, speaking)
	k := min(1, gazePerSecond*float32(dt))
	for i := range a.gaze {
		a.gaze[i] = settle(a.gaze[i]+(a.gazeTarget[i]-a.gaze[i])*k, a.gazeTarget[i])
	}

	a.shift(now, speaking)
	head := a.postureTarget
	// The head turns after the eyes, through the same spring, so a glance
	// aside becomes a turn of the head that starts late and lands softly.
	head[0] += headFollow * a.gazeTarget[0]
	head[1] += headFollow * a.gazeTarget[1]
	for left := float32(dt); left > 0; left -= 0.02 {
		h := min(left, 0.02)
		for i := range a.posture {
			accel := postureOmega*postureOmega*(head[i]-a.posture[i]) - 2*postureOmega*a.postureSpeed[i]
			a.postureSpeed[i] += accel * h
			a.posture[i] += a.postureSpeed[i] * h
		}
	}

	for p := range a.mood {
		// A mood holds a mouth of its own, a smile or a laugh's open
		// jaw. Added to the mouth the voice asks for, the two together
		// went past a full open and she spoke with her jaw at a shout;
		// the wider of the two is the one that shows.
		if p >= tha3.MouthAaa && p <= tha3.MouthSmirk {
			pose[p] = max(pose[p], a.mood[p])
			continue
		}
		pose[p] += a.mood[p]
	}
	pose[tha3.EyebrowRaisedLeft] += 0.9 * stress
	pose[tha3.EyebrowRaisedRight] += 0.9 * stress
	pose[tha3.IrisRotationX] += a.gaze[0]
	pose[tha3.IrisRotationY] += a.gaze[1]
	breath := math.Sin(2 * math.Pi * t / 3.8)
	pose[tha3.Breathing] = float32(0.5 + 0.5*breath)
	for i, p := range postureParams {
		pose[p] += a.posture[i]
	}
	// Under the postures, a sway of slow waves that never quite repeat,
	// and the chest lifting the head a little on each breath.
	pose[tha3.HeadY] += float32(0.05*math.Sin(2*math.Pi*t/7.3) + 0.03*math.Sin(2*math.Pi*t/3.1+1))
	pose[tha3.HeadX] += float32(0.04*math.Sin(2*math.Pi*t/5.1)+0.06*breath) - 0.12*a.voiceSlow + 0.25*stress
	pose[tha3.NeckZ] += float32(0.05*math.Sin(2*math.Pi*t/9.7) + 0.025*math.Sin(2*math.Pi*t/4.3+2))
	pose[tha3.BodyY] += float32(0.04 * math.Sin(2*math.Pi*t/11.3))
	pose[tha3.BodyZ] += float32(0.03 * math.Sin(2*math.Pi*t/8.9+0.5))
	if a.shake > 0 {
		// Bursts of laughter: the head and the shoulders jump about four
		// times a second, the bursts swelling and fading every second and
		// a half.
		burst := float32(0.6 + 0.4*math.Sin(2*math.Pi*t/1.5))
		ha := float32(math.Abs(math.Sin(2 * math.Pi * 2 * t)))
		pose[tha3.HeadX] += a.shake * burst * (0.05 - 0.1*ha)
		pose[tha3.NeckZ] += a.shake * burst * 0.04 * float32(math.Sin(2*math.Pi*1.1*t))
		pose[tha3.Breathing] += a.shake * burst * 0.35 * ha
		pose[tha3.BodyY] += a.shake * burst * 0.03 * float32(math.Sin(2*math.Pi*2*t))
	}
	for p := range pose {
		lo := float32(0)
		if p >= tha3.IrisRotationX {
			lo = -1 // rotations are signed
		}
		pose[p] = min(max(pose[p], lo), 1)
	}
	return pose
}

// loudest is the loudest the sound gets between the last frame and this
// one, led by lead. Sampled at the frame alone, a syllable shorter than a
// frame fell between two of them at 12 frames a second, and the mouth
// stayed shut through it; this way every syllable opens it on some frame.
func (a *Animator) loudest(from, to time.Time) float32 {
	at := func(t time.Time) float32 { return a.sound.At(t.Sub(a.speechStart) + a.lead) }
	v := at(to)
	for t := from; t.Before(to); t = t.Add(loudnessStep) {
		v = max(v, at(t))
	}
	return v
}

// loudnessStep is how finely loudest looks between frames, half the step
// of an envelope.
const loudnessStep = 10 * time.Millisecond

// settled is how close to its target a value that approaches it by halves
// is taken to be there. Without it the mood, the eyes and the mouth would move
// by crumbs forever, and the poser, which skips the eyebrows and the face when
// their parameters have not changed, would never get to skip them.
const settled = 1e-3

// settle is v, or target when v is within settled of it.
func settle(v, target float32) float32 {
	if abs(target-v) < settled {
		return target
	}
	return v
}

func abs(v float32) float32 { return max(v, -v) }

// shift picks the next posture when it is time: at rest a tilt of the head,
// a turn, a lean of the body, held a few seconds; while speaking smaller ones,
// more often.
func (a *Animator) shift(now time.Time, speaking bool) {
	if now.Before(a.nextPosture) {
		return
	}
	r := func(n float32) float32 { return (2*a.rng.Float32() - 1) * n }
	scale := float32(1)
	gap := 2500*time.Millisecond + time.Duration(a.rng.Int63n(int64(3500*time.Millisecond)))
	if speaking {
		scale = 0.6
		gap = 1500*time.Millisecond + time.Duration(a.rng.Int63n(int64(2*time.Second)))
	}
	if a.rng.Float32() < 0.25 {
		scale *= 0.2 // back to nearly straight now and then
	}
	// The head and the body lean the same way, the body less.
	lean := r(0.25)
	a.postureTarget = [5]float32{
		scale * r(0.12),
		scale * r(0.35),
		scale * lean,
		scale * r(0.2),
		scale * 0.5 * lean,
	}
	a.nextPosture = now.Add(gap)
}

// look picks where the eyes go next when it is time: at rest they wander
// every few seconds and come back; while speaking they hold the listener's
// eyes and now and then glance away, as one does to think.
func (a *Animator) look(now time.Time, speaking bool) {
	if a.thinking {
		// The thinking face holds the eyes; they come back ahead when it
		// ends.
		a.gazeTarget, a.away, a.nextGaze = [2]float32{}, false, now
		return
	}
	if now.Before(a.nextGaze) {
		return
	}
	r := func(n float32) float32 { return (2*a.rng.Float32() - 1) * n }
	back := a.away
	a.away = !back
	switch {
	case back:
		a.gazeTarget = [2]float32{r(0.05), r(0.05)}
		a.nextGaze = now.Add(time.Duration(1+a.rng.Intn(3)) * time.Second)
	case speaking && a.rng.Float32() < 0.35:
		a.gazeTarget = [2]float32{0.15 + r(0.25), r(0.5)}
		a.nextGaze = now.Add(400*time.Millisecond + time.Duration(a.rng.Int63n(int64(600*time.Millisecond))))
	case !speaking && a.rng.Float32() < 0.6:
		a.gazeTarget = [2]float32{r(0.35), r(0.6)}
		a.nextGaze = now.Add(time.Second + time.Duration(a.rng.Int63n(int64(2*time.Second))))
	default:
		a.away = false
		a.gazeTarget = [2]float32{r(0.08), r(0.08)}
		a.nextGaze = now.Add(time.Second + time.Duration(a.rng.Int63n(int64(2*time.Second))))
	}
}
