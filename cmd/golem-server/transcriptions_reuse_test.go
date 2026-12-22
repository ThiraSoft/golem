package main

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

// drain is a transcriber that reads everything and hears nothing.
type drain struct{}

func (drain) TranscribeStream(_ context.Context, pcm io.Reader, _ func(string)) (string, error) {
	_, err := io.Copy(io.Discard, pcm)
	time.Sleep(5 * time.Millisecond) // the server is waiting on the connection by now
	return "", err
}

// The request after a live transcription, on the same connection, is not
// born cancelled.
func TestLiveLeavesItsConnectionAlive(t *testing.T) {
	s := newTestServer(t, nil)
	s.live = drain{}
	mux := http.NewServeMux()
	live := s.Handler()
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		live.ServeHTTP(w, r)
		time.Sleep(5 * time.Millisecond) // a busy machine, between the route's end and the server's
	})
	mux.HandleFunc("/after", func(w http.ResponseWriter, r *http.Request) {
		select {
		case <-r.Context().Done():
			t.Error("the next request's context is already done")
		case <-time.After(20 * time.Millisecond):
		}
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()
	post := func(path string) {
		t.Helper()
		resp, err := srv.Client().Post(srv.URL+path, "application/octet-stream", io.MultiReader(strings.NewReader("xxxx")))
		if err != nil {
			t.Fatal(err)
		}
		io.Copy(io.Discard, resp.Body)
		resp.Body.Close()
	}
	for range 10 {
		post("/v1/audio/transcriptions/stream")
		post("/after")
	}
}
