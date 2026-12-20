package speech

import (
	"bytes"
	"encoding/base64"
	"strings"

	"github.com/ThiraSoft/golem/audio/resample"
	"github.com/ThiraSoft/golem/audio/wav"
)

// IsClip says whether a request's voice is a clip rather than a name: a data
// URL, or longer than any name.
func IsClip(voice string) bool {
	return strings.HasPrefix(voice, "data:") || len(voice) > 256
}

// DecodeClip reads a base64 WAV, with or without a data URL's prefix, into
// mono samples at SampleRate.
func DecodeClip(b64 string) ([]float32, error) {
	if strings.HasPrefix(b64, "data:") {
		i := strings.Index(b64, ",")
		if i < 0 {
			return nil, refuse("voice: a data URL without a comma")
		}
		b64 = b64[i+1:]
	}
	raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(b64))
	if err != nil {
		return nil, refuse("voice: the clip is not base64: %v", err)
	}
	if len(raw) == 0 {
		return nil, refuse("voice: the clip is empty")
	}
	samples, rate, channels, err := readWAV(raw)
	if err != nil {
		return nil, refuse("voice: the clip is not a WAV this server reads: %v", err)
	}
	if channels > 1 {
		samples = resample.Mono(samples, channels)
	}
	if rate != SampleRate {
		samples = resample.To(samples, rate, SampleRate)
	}
	return samples, nil
}

// readWAV is wav.ReadChannels with a panic on a malformed file turned into an
// error: the bytes come from a client.
func readWAV(raw []byte) (samples []float32, rate, channels int, err error) {
	defer func() {
		if r := recover(); r != nil {
			err = refuse("malformed WAV: %v", r)
		}
	}()
	return wav.ReadChannels(bytes.NewReader(raw))
}

// checkClip refuses a clip outside the engine's bounds, in seconds.
func checkClip(samples []float32, bounds [2]int) error {
	secs := float64(len(samples)) / SampleRate
	if secs < float64(bounds[0]) || secs > float64(bounds[1]) {
		return refuse("voice: a clip of %.1f s; this engine clones from %d to %d s", secs, bounds[0], bounds[1])
	}
	return nil
}
