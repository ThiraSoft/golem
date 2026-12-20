package qwen3tts

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func decoder(t *testing.T) *Decoder {
	t.Helper()
	dir := os.Getenv("GOLEM_QWEN3TTS")
	if dir == "" {
		dir = Locate()
	}
	if dir == "" {
		t.Skip("no Qwen3-TTS checkpoint")
	}
	c, err := OpenCodec(filepath.Join(dir, "speech_tokenizer", "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { c.Close() })
	return c.Decoder
}

// All forty frames at once, every waypoint against the reference.
func TestDecoderWhole(t *testing.T) {
	loadFixtures(t)
	d := decoder(t)
	frames := framesOf(intsOf(t, "dec_codes"))
	s := d.NewStream()
	s.Trace = map[string][]float32{}
	start := time.Now()
	wav := push(t, s, frames)
	t.Logf("%d frames in %v", len(frames), time.Since(start))
	for _, name := range []string{"quantized", "preconv", "transformer", "upsample0", "upsample1",
		"block0", "block1", "block2", "block3", "block4", "block5"} {
		checkClose(t, name, s.Trace[name], floatsOf(t, "dec_"+name), 1e-4)
	}
	checkClose(t, "wav", wav, floatsOf(t, "dec_wav"), 1e-4)
}

// A frame at a time gives what the whole gives.
func TestDecoderStreams(t *testing.T) {
	loadFixtures(t)
	d := decoder(t)
	frames := framesOf(intsOf(t, "dec_codes"))
	s := d.NewStream()
	var wav []float32
	start := time.Now()
	for i := range frames {
		wav = append(wav, push(t, s, frames[i:i+1])...)
	}
	el := time.Since(start)
	t.Logf("%d frames one at a time in %v, %.1f ms a frame", len(frames), el, float64(el.Microseconds())/1000/float64(len(frames)))
	checkClose(t, "wav", wav, floatsOf(t, "dec_wav"), 1e-4)
	_ = fmt.Sprint
}

// The heavy end on the card, a frame at a time, against the reference.
func TestDecoderVulkan(t *testing.T) {
	if os.Getenv("GOLEM_VULKAN") == "" {
		t.Skip("GOLEM_VULKAN unset")
	}
	loadFixtures(t)
	d := decoder(t)
	if err := d.UseVulkan(); err != nil {
		t.Fatal(err)
	}
	frames := framesOf(intsOf(t, "dec_codes"))
	want := floatsOf(t, "dec_wav")
	for _, per := range []int{1, 3, 40} {
		s := d.NewStream()
		var wav []float32
		start := time.Now()
		for i := 0; i < len(frames); i += per {
			wav = append(wav, push(t, s, frames[i:min(i+per, len(frames))])...)
		}
		el := time.Since(start)
		t.Logf("%d frames %d at a time in %v, %.1f ms a frame", len(frames), per, el, float64(el.Microseconds())/1000/float64(len(frames)))
		checkClose(t, fmt.Sprintf("wav, %d a call", per), wav, want, 1e-2)
		var num, den float64
		for i := range want {
			e := float64(wav[i] - want[i])
			num += e * e
			den += float64(want[i]) * float64(want[i])
		}
		t.Logf("signal to error %.1f dB", 10*math.Log10(den/num))
	}
}

func TestEncoder(t *testing.T) {
	loadFixtures(t)
	dir := os.Getenv("GOLEM_QWEN3TTS")
	if dir == "" {
		dir = Locate()
	}
	if dir == "" {
		t.Skip("no Qwen3-TTS checkpoint")
	}
	c, err := OpenCodec(filepath.Join(dir, "speech_tokenizer", "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	defer c.Close()
	start := time.Now()
	got, err := c.Encoder.Encode(floatsOf(t, "ref_wav"))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("encoded in %v", time.Since(start))
	want := framesOf(intsOf(t, "ref_code"))
	if len(got) != len(want) {
		t.Fatalf("%d frames, want %d", len(got), len(want))
	}
	same, firstOff := 0, -1
	for i := range want {
		for g := 0; g < Groups; g++ {
			if got[i][g] == want[i][g] {
				same++
			} else if firstOff < 0 {
				firstOff = i*Groups + g
			}
		}
	}
	t.Logf("%d codes of %d as the reference's, first different at %d", same, len(want)*Groups, firstOff)
	if same < len(want)*Groups*99/100 {
		t.Errorf("only %d of %d codes", same, len(want)*Groups)
	}
}

func push(t *testing.T, s *Stream, frames [][Groups]int32) []float32 {
	t.Helper()
	wav, err := s.Push(frames)
	if err != nil {
		t.Fatal(err)
	}
	return wav
}
