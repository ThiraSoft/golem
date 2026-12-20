package main

// /v1/audio/speech and /v1/audio/voices, OpenAI's shape, ported from
// gladyss's openai.go. The pitch, effects and autotune extensions stay in
// gladyss.

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strconv"
	"strings"

	"github.com/ThiraSoft/golem/cmd/golem-server/speech"
)

// maxSpeechBody bounds a request: a 30 s clip in base64 is about 2 MB, the
// rest is slack.
const maxSpeechBody = 64 << 20

// SetTTS lets this server speak.
func (s *Server) SetTTS(e speech.Engine) {
	s.tts = e
	s.ttsTurn = make(chan struct{}, 1)
}

// speechRequest is /v1/audio/speech's body. model, lang_code and the rest
// OpenAI clients send are read or ignored rather than refused.
type speechRequest struct {
	Input          string   `json:"input"`
	Voice          string   `json:"voice"`
	VoiceText      string   `json:"voice_text"`
	ResponseFormat string   `json:"response_format"`
	Speed          *float64 `json:"speed"`
	Stream         bool     `json:"stream"`
	LangCode       string   `json:"lang_code"`
}

// flushWriter pushes each write to the client instead of leaving it in the
// HTTP buffer: without it a stream arrives in one block at the end.
type flushWriter struct {
	w http.ResponseWriter
	f http.Flusher
}

func (fw flushWriter) Write(p []byte) (int, error) {
	n, err := fw.w.Write(p)
	if fw.f != nil {
		fw.f.Flush()
	}
	return n, err
}

func (s *Server) voices(w http.ResponseWriter, r *http.Request) {
	writeJSON(w, http.StatusOK, s.tts.Info())
}

func (s *Server) speak(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(http.MaxBytesReader(w, r.Body, maxSpeechBody))
	if err != nil {
		var tooBig *http.MaxBytesError
		if errors.As(err, &tooBig) {
			refuse(w, http.StatusRequestEntityTooLarge, "invalid_request_error", fmt.Sprintf("a request carries at most %d MB", maxSpeechBody>>20))
			return
		}
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	var p speechRequest
	if err := json.Unmarshal(body, &p); err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", "invalid JSON: "+err.Error())
		return
	}
	text := strings.TrimSpace(p.Input)
	if text == "" {
		refuse(w, http.StatusBadRequest, "invalid_request_error", `no text: expected {"input":"…"}`)
		return
	}
	format := strings.ToLower(strings.TrimSpace(p.ResponseFormat))
	if format == "" {
		format = "wav"
	}
	if format != "wav" && format != "pcm" {
		refuse(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("format %q not served: available formats are wav, pcm", p.ResponseFormat))
		return
	}
	speed := 1.0
	if p.Speed != nil {
		speed = *p.Speed
	}
	if !speech.ValidSpeed(speed) {
		refuse(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("speed %v: from %v to %v", speed, speech.SpeedMin, speech.SpeedMax))
		return
	}
	req := speech.Request{Text: text, Voice: strings.TrimSpace(p.Voice), ClipText: p.VoiceText, Language: p.LangCode}
	if speech.IsClip(p.Voice) {
		longest := s.tts.Info().ClipSeconds[1]
		if longest == 0 {
			longest = 30 // the engine says it cannot clone, which is the better refusal
		}
		clip, err := speech.DecodeClip(p.Voice, longest)
		if err != nil {
			refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
			return
		}
		req.Voice, req.Clip = "", clip
	}
	used := voiceUsed(s.tts.Info(), req)

	// One utterance at a time: both engines hold state.
	select {
	case s.ttsTurn <- struct{}{}:
	case <-r.Context().Done():
		return
	}
	defer func() { <-s.ttsTurn }()
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	defer s.act.begin("speaking", cancel)()

	rate := speech.SampleRate
	mime := "audio/wav"
	if format == "pcm" {
		mime = fmt.Sprintf("audio/pcm; rate=%d; channels=1; bits=16", rate)
	}

	if p.Stream {
		flusher, _ := w.(http.Flusher)
		var out io.Writer = flushWriter{w, flusher}
		started := false
		start := func() error {
			if started {
				return nil
			}
			started = true
			w.Header().Set("Content-Type", mime)
			w.Header().Set("X-Sample-Rate", strconv.Itoa(rate))
			w.WriteHeader(http.StatusOK)
			if format == "wav" {
				_, err := out.Write(speech.StreamingWAVHeader(rate))
				return err
			}
			return nil
		}
		// The headers wait for the first sound, so that a refusal found by
		// the engine (a clip out of bounds) is still a 400.
		w.Header().Set("X-Voice-Used", used)
		tempo, err := speech.Tempo(ctx, speed, rate, writerFunc(func(b []byte) (int, error) {
			if err := start(); err != nil {
				return 0, err
			}
			return out.Write(b)
		}))
		if err != nil {
			s.speechError(w, err)
			return
		}
		_, capped, err := s.tts.Speak(ctx, req, func(f []float32) error {
			_, err := tempo.Write(speech.PCM16(f))
			return err
		})
		cerr := tempo.Close()
		if !started {
			if err == nil {
				err = cerr
			}
			if err != nil {
				if r.Context().Err() == nil {
					s.speechError(w, err)
				}
				return
			}
			start()
		}
		if err != nil && r.Context().Err() == nil {
			log.Printf("speech: stream interrupted: %v", err)
		}
		if capped {
			log.Printf("speech: the frame cap ended the utterance")
		}
		return
	}

	var pcm bytes.Buffer
	tempo, err := speech.Tempo(ctx, speed, rate, &pcm)
	if err != nil {
		s.speechError(w, err)
		return
	}
	_, capped, err := s.tts.Speak(ctx, req, func(f []float32) error {
		_, err := tempo.Write(speech.PCM16(f))
		return err
	})
	if cerr := tempo.Close(); err == nil {
		err = cerr
	}
	if r.Context().Err() != nil {
		return // nobody left to read an answer
	}
	if err != nil {
		s.speechError(w, err)
		return
	}
	if pcm.Len() == 0 {
		refuse(w, http.StatusInternalServerError, "server_error", "no audio produced")
		return
	}
	audio := pcm.Bytes()
	if format == "wav" {
		audio = speech.WrapWAV(audio, rate)
	}
	w.Header().Set("Content-Type", mime)
	w.Header().Set("X-Sample-Rate", strconv.Itoa(rate))
	w.Header().Set("X-Voice-Used", used)
	if capped {
		w.Header().Set("X-Capped", "true")
	}
	w.Header().Set("Content-Length", strconv.Itoa(len(audio)))
	w.WriteHeader(http.StatusOK)
	w.Write(audio)
}

func (s *Server) speechError(w http.ResponseWriter, err error) {
	switch {
	case errors.Is(err, speech.ErrNoFFmpeg):
		refuse(w, http.StatusServiceUnavailable, "server_error", err.Error())
	case errors.Is(err, speech.ErrBadRequest):
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
	case errors.Is(err, context.Canceled):
		refuse(w, http.StatusServiceUnavailable, "server_error", "cancelled")
	default:
		refuse(w, http.StatusInternalServerError, "server_error", "synthesis failed: "+err.Error())
	}
}

// voiceUsed is the voice a request will be spoken in, known before the first
// sound so that X-Voice-Used can precede a stream: "clip", the name asked
// when the checkpoint has it, its default otherwise (an OpenAI client sends
// its usual provider's name, "alloy", which has no reason to exist here).
func voiceUsed(info speech.Info, r speech.Request) string {
	if r.Clip != nil {
		return "clip"
	}
	for _, v := range info.Voices {
		if v == r.Voice {
			return v
		}
	}
	return info.Default
}

type writerFunc func([]byte) (int, error)

func (f writerFunc) Write(b []byte) (int, error) { return f(b) }
