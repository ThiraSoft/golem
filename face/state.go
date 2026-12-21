package face

import (
	"math"
	"time"
)

// How the lasting mood follows the sentences.
const (
	// halfLife is how long it takes, in silence, for the mood to lose half
	// of what sets it apart from neutral.
	halfLife = 4 * time.Second
	// spike is the weight past which one emotion of a sentence takes the
	// face at once, as a surprise or an outburst does, instead of blending.
	spike = 0.75
	// heard is how much less the other's words move her than her own.
	heard = 0.3
	// margin is how far another emotion has to pass the one shown to take
	// the face, so it does not flip between two about equal.
	margin = 0.1
	// flat is how much a plainly neutral sentence pulls: saying the train
	// leaves at three does not end a laugh, time does.
	flat = 0.3
)

// State is the mood that lasts from sentence to sentence: each sentence's
// mood pulls it by how clear it is, and it drifts back to neutral with time.
// The zero State is neutral.
type State struct {
	mood  Mood
	at    time.Time
	shown int // the emotion on the face, plus one: 0 for none yet
}

// Choose is the emotion to show for mood m, which the state returned: the
// dominant one, unless the one shown still holds within margin of it.
func (s *State) Choose(m Mood) int {
	top := m.Dominant()
	if cur := s.shown - 1; cur >= 0 && m[top]-m[cur] <= margin {
		return cur
	}
	s.shown = top + 1
	return top
}

// Say takes in the mood of a sentence she says, at now, and returns the
// mood to show.
func (s *State) Say(m Mood, now time.Time) Mood {
	if peak(m) >= spike {
		s.mood, s.at = append(Mood(nil), m...), now
		return s.Mood(now)
	}
	return s.pull(m, weight(m), now)
}

// Hear takes in the mood of what she is told: it counts less, and is never a
// spike, since it is not her own.
func (s *State) Hear(m Mood, now time.Time) Mood {
	return s.pull(m, heard*weight(m), now)
}

// Mood is the mood at now, drifted toward neutral since the last sentence.
func (s *State) Mood(now time.Time) Mood {
	n := neutral()
	if s.mood == nil {
		return n
	}
	k := float32(math.Exp2(-now.Sub(s.at).Seconds() / halfLife.Seconds()))
	out := make(Mood, len(s.mood))
	for i := range out {
		out[i] = n[i] + (s.mood[i]-n[i])*k
	}
	return out
}

func (s *State) pull(m Mood, a float32, now time.Time) Mood {
	cur := s.Mood(now)
	for i := range cur {
		cur[i] += (m[i] - cur[i]) * a
	}
	s.mood, s.at = cur, now
	return s.Mood(now)
}

// weight is how much a sentence's mood moves the lasting one: by how clear
// it is, and less when what is clear is only that it is neutral.
func weight(m Mood) float32 {
	var n float32
	for i, e := range Emotions {
		if e.Label == "" {
			n += m[i]
		}
	}
	return confidence(m) * (1 - (1-flat)*n)
}

// confidence is how clearly a mood is one thing: 1 for a single emotion, 0
// for weights spread evenly, from its entropy.
func confidence(m Mood) float32 {
	var h float64
	for _, w := range m {
		if w > 0 {
			h -= float64(w) * math.Log(float64(w))
		}
	}
	return float32(1 - h/math.Log(float64(len(m))))
}

// peak is the weight of the strongest emotion that shows, neutral aside.
func peak(m Mood) float32 {
	var p float32
	for i, w := range m {
		if Emotions[i].Label != "" {
			p = max(p, w)
		}
	}
	return p
}

func neutral() Mood {
	m := make(Mood, len(Emotions))
	for i, e := range Emotions {
		if e.Label == "" {
			m[i] = 1
		}
	}
	return m
}
