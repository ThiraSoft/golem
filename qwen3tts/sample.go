package qwen3tts

import (
	"math"
	"math/rand/v2"
	"sort"
)

// Settings is how codes are drawn. The defaults are generation_config.json's.
type Settings struct {
	// Greedy takes the most likely code everywhere: what the reference tests
	// compare against, and a voice that drones.
	Greedy bool

	Temperature, TopP float64
	TopK              int
	// The code predictor's draw, for the fifteen codes after the first.
	SubTemperature, SubTopP float64
	SubTopK                 int
	// RepetitionPenalty is Hugging Face's: a first code already drawn in this
	// utterance has its logit divided by it (multiplied when negative).
	RepetitionPenalty float64
	Seed              uint64

	// MaxFrames caps an utterance; zero lets Speak take the reference's own
	// cap, twelve frames a second for four seconds plus a fifth of a second a
	// character. The model sometimes never stops, and this is what ends it.
	MaxFrames int
	// Language is the reference's name for it: french, english…
	Language string
}

// DefaultSettings are generation_config.json's, for French.
func DefaultSettings() Settings {
	return Settings{
		Temperature: 0.9, TopK: 50, TopP: 1,
		SubTemperature: 0.9, SubTopK: 50, SubTopP: 1,
		RepetitionPenalty: 1.05, Language: "french",
	}
}

// FrameCap is the reference's cap for a text of that many characters.
func FrameCap(chars int) int { return int(12 * (4 + 0.2*float64(chars))) }

// draw picks an index of logits, which it may overwrite: Hugging Face's
// temperature, then top-k, then top-p, then a draw from the softmax.
func draw(logits []float32, temperature float64, topK int, topP float64, rng *rand.Rand, greedy bool) int32 {
	if greedy {
		return argmax(logits)
	}
	t := float32(max(temperature, 1e-5))
	idx := make([]int, 0, len(logits))
	for i, v := range logits {
		if !math.IsInf(float64(v), -1) {
			idx = append(idx, i)
			logits[i] = v / t
		}
	}
	sort.Slice(idx, func(a, b int) bool { return logits[idx[a]] > logits[idx[b]] })
	if topK > 0 && len(idx) > topK {
		// Hugging Face keeps every logit at least the k-th, ties included.
		kth := logits[idx[topK-1]]
		n := topK
		for n < len(idx) && logits[idx[n]] >= kth {
			n++
		}
		idx = idx[:n]
	}
	probs := make([]float64, len(idx))
	top := float64(logits[idx[0]])
	var sum float64
	for i, j := range idx {
		probs[i] = math.Exp(float64(logits[j]) - top)
		sum += probs[i]
	}
	if topP < 1 {
		var cum float64
		for i := range probs {
			cum += probs[i] / sum
			if cum-probs[i]/sum > topP {
				idx, probs = idx[:i], probs[:i]
				break
			}
		}
		sum = 0
		for _, p := range probs {
			sum += p
		}
	}
	r := rng.Float64() * sum
	for i, p := range probs {
		if r -= p; r < 0 {
			return int32(idx[i])
		}
	}
	return int32(idx[len(idx)-1])
}

func argmax(x []float32) int32 {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return int32(best)
}
