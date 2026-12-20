package main

import (
	"encoding/json"
	"image"
	"net/http/httptest"
	"os/exec"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/wan"
)

func TestVideoAnswerHasTimings(t *testing.T) {
	tm := wan.Timings{Sample: 4 * time.Second, Steps: make([]time.Duration, 4), Total: 6 * time.Second}
	a := videoAnswer([]byte("mp4"), nil, wan.Request{Width: 832, Height: 480, Seed: 5}, 81, 16, tm)
	got, ok := a["timings"].(map[string]int64)
	if !ok {
		t.Fatalf("no timings in %v", a)
	}
	if got["total_ms"] != 6000 || got["step_ms"] != 1000 || got["sample_ms"] != 4000 {
		t.Fatalf("timings %v", got)
	}
}

func TestVideoTimingsWithoutSteps(t *testing.T) {
	if got := videoTimingsJSON(wan.Timings{Total: time.Second}); got["step_ms"] != 0 {
		t.Fatalf("step_ms %d with no step", got["step_ms"])
	}
}

// talkTimeline is a fake Talk that samples two windows of three steps, each
// step taking about 10 ms.
func talkTimeline(r wan.TalkRequest, frame func(*image.NRGBA) error, progress func(string, int, int)) error {
	progress("audio", 0, 1)
	progress("load", 0, 1)
	for wi := 0; wi < 2; wi++ {
		progress("window", wi, 2)
		for s := 0; s < 3; s++ {
			progress("sample", wi*3+s, 6)
			time.Sleep(10 * time.Millisecond)
		}
		time.Sleep(30 * time.Millisecond) // decoding the window, not a step
	}
	progress("window", 2, 2)
	return frame(image.NewNRGBA(image.Rect(0, 0, 64, 64)))
}

func checkTalkTimings(t *testing.T, tm map[string]any) {
	t.Helper()
	step, sample, total := tm["step_ms"].(float64), tm["sample_ms"].(float64), tm["total_ms"].(float64)
	if step < 8 || step > 25 {
		t.Fatalf("step_ms %v, want about 10 (window decoding must not count)", step)
	}
	if sample != step*6 {
		t.Fatalf("sample_ms %v, want 6 steps of %v", sample, step)
	}
	if total < sample {
		t.Fatalf("total_ms %v below sample_ms %v", total, sample)
	}
}

func TestTalkAnswerHasTimings(t *testing.T) {
	skipWithoutFFmpeg(t)
	s := &Server{talker: &talkMaker{talk: talkTimeline}}
	rec := httptest.NewRecorder()
	s.talks(rec, httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(talkBody(t, testWAV(16000, 1, 1), `,"size":"64x64"`))))
	if rec.Code != 200 {
		t.Fatalf("%d: %s", rec.Code, rec.Body)
	}
	var ans struct {
		Timings map[string]any `json:"timings"`
	}
	if err := json.Unmarshal(rec.Body.Bytes(), &ans); err != nil || ans.Timings == nil {
		t.Fatalf("no timings (%v): %.200s", err, rec.Body)
	}
	checkTalkTimings(t, ans.Timings)
}

func TestTalkStreamCompletedHasTimings(t *testing.T) {
	skipWithoutFFmpeg(t)
	s := &Server{talker: &talkMaker{talk: talkTimeline}}
	rec := httptest.NewRecorder()
	s.talks(rec, httptest.NewRequest("POST", "/v1/videos/talk", strings.NewReader(talkBody(t, testWAV(16000, 1, 1), `,"size":"64x64","stream":true`))))
	var done map[string]any
	for _, block := range strings.Split(rec.Body.String(), "\n\n") {
		if strings.HasPrefix(block, "event: video_generation.completed") {
			data := block[strings.Index(block, "data: ")+6:]
			if err := json.Unmarshal([]byte(data), &done); err != nil {
				t.Fatal(err)
			}
		}
	}
	tm, ok := done["timings"].(map[string]any)
	if !ok {
		t.Fatalf("completed event without timings: %.300s", rec.Body)
	}
	checkTalkTimings(t, tm)
}

func skipWithoutFFmpeg(t *testing.T) {
	t.Helper()
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		t.Skip("no ffmpeg")
	}
}
