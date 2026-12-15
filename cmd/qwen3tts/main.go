// Command qwen3tts says a text in a cloned voice with Qwen3-TTS 12 Hz 1.7B
// Base, and writes it as a 24 kHz WAV.
//
//	qwen3tts -ref nova.wav -ref-text "what nova.wav says" -out out.wav "Bonjour."
//	qwen3tts -voice nova.json -out out.wav "Bonjour."   # a prompt saved by -save
package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"time"

	"github.com/ThiraSoft/golem/audio/wav"
	"github.com/ThiraSoft/golem/qwen3tts"
)

func main() {
	dir := flag.String("model", "", "checkpoint directory (default: the Hugging Face cache)")
	ref := flag.String("ref", "", "reference recording, 24 kHz mono WAV")
	refText := flag.String("ref-text", "", "what the reference says")
	voice := flag.String("voice", "", "a clone prompt saved by -save, instead of -ref")
	save := flag.String("save", "", "write the clone prompt here")
	out := flag.String("out", "out.wav", "output WAV")
	seed := flag.Uint64("seed", 0, "seed of the draw")
	greedy := flag.Bool("greedy", false, "take the most likely code everywhere")
	cpu := flag.Bool("cpu", false, "run on the processor (slow)")
	flag.Parse()
	if flag.NArg() != 1 {
		fmt.Fprintln(os.Stderr, "usage: qwen3tts [flags] text")
		os.Exit(2)
	}
	if err := run(*dir, *ref, *refText, *voice, *save, *out, flag.Arg(0), *seed, *greedy, !*cpu); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

func run(dir, ref, refText, voicePath, save, out, text string, seed uint64, greedy, vulkan bool) error {
	start := time.Now()
	m, err := qwen3tts.Open(qwen3tts.Options{Dir: dir, Vulkan: vulkan})
	if err != nil {
		return err
	}
	defer m.Close()
	fmt.Printf("model open in %v\n", time.Since(start).Round(time.Millisecond))

	var v *qwen3tts.Voice
	if voicePath != "" {
		if v, err = qwen3tts.LoadVoice(voicePath); err != nil {
			return err
		}
	} else {
		f, err := os.Open(ref)
		if err != nil {
			return err
		}
		samples, rate, err := wav.Read(f)
		f.Close()
		if err != nil {
			return err
		}
		if rate != qwen3tts.SampleRate {
			return fmt.Errorf("%s is %d Hz, the model reads %d", ref, rate, qwen3tts.SampleRate)
		}
		start = time.Now()
		if v, err = m.NewVoice(samples, refText); err != nil {
			return err
		}
		fmt.Printf("voice cloned in %v\n", time.Since(start).Round(time.Millisecond))
	}
	if save != "" {
		if err := qwen3tts.SaveVoice(save, v); err != nil {
			return err
		}
	}

	s := qwen3tts.DefaultSettings()
	s.Seed, s.Greedy = seed, greedy
	var audio []float32
	start = time.Now()
	var first time.Duration
	frames, capped, err := m.Speak(context.Background(), text, v, s, func(samples []float32) error {
		if first == 0 {
			first = time.Since(start)
		}
		audio = append(audio, samples...)
		return nil
	})
	if err != nil {
		return err
	}
	el := time.Since(start)
	fmt.Printf("%d frames (%.2f s of audio) in %v, first sound after %v, %.2fx real time",
		frames, float64(len(audio))/qwen3tts.SampleRate, el.Round(time.Millisecond), first.Round(time.Millisecond),
		float64(len(audio))/qwen3tts.SampleRate/el.Seconds())
	if capped {
		fmt.Print(", stopped by the cap")
	}
	fmt.Println()
	f, err := os.Create(out)
	if err != nil {
		return err
	}
	if err := wav.Write(f, audio, qwen3tts.SampleRate); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}
