package main

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/ThiraSoft/golem/sample"
	"github.com/ThiraSoft/golem/yue2"
)

type busyReply struct {
	Busy bool   `json:"busy"`
	Why  string `json:"why"`
}

func getBusy(t *testing.T, url string) busyReply {
	t.Helper()
	resp, err := http.Get(url + "/busy")
	if err != nil {
		t.Fatalf("GET /busy: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /busy: %d", resp.StatusCode)
	}
	var b busyReply
	if err := json.NewDecoder(resp.Body).Decode(&b); err != nil {
		t.Fatalf("decode /busy: %v", err)
	}
	return b
}

func waitBusy(t *testing.T, url string, want busyReply) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	var got busyReply
	for time.Now().Before(deadline) {
		if got = getBusy(t, url); got == want {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("/busy = %+v, want %+v", got, want)
}

func TestBusyWithoutSongsIsFree(t *testing.T) {
	s := NewServer(nil, nil, "x", nil, sample.Params{})
	ts := httptest.NewServer(s.Handler())
	defer ts.Close()
	if b := getBusy(t, ts.URL); b.Busy {
		t.Fatalf("a server without YuE2 is busy: %+v", b)
	}
}

func TestBusyWhileASongRunsAndUntilFetched(t *testing.T) {
	release := make(chan struct{})
	stub := &stubPipeline{}
	plain := (&stubPipeline{}).Generate
	stub.generate = func(r yue2.Request, cancel func() bool) (*yue2.Song, error) {
		<-release
		return plain(r, cancel)
	}
	srv, ts := newTestYuE2Server(stub)
	defer srv.Close()
	defer ts.Close()

	waitBusy(t, ts.URL, busyReply{false, ""})
	resp, err := http.Post(ts.URL+"/synth", "application/json", strings.NewReader(`{"style":"rock","lyrics":"hi","output_format":"wav16"}`))
	if err != nil {
		t.Fatal(err)
	}
	var sub struct{ ID string }
	json.NewDecoder(resp.Body).Decode(&sub)
	resp.Body.Close()

	waitBusy(t, ts.URL, busyReply{true, "1 song running"})
	close(release)
	waitBusy(t, ts.URL, busyReply{true, "1 result not fetched"})

	r, err := http.Get(ts.URL + "/job?id=" + sub.ID + "&result")
	if err != nil {
		t.Fatal(err)
	}
	io.Copy(io.Discard, r.Body)
	r.Body.Close()
	waitBusy(t, ts.URL, busyReply{false, ""})
}

func TestBusyForgetsAnOldUnfetchedResult(t *testing.T) {
	stub := &stubPipeline{}
	srv, ts := newTestYuE2Server(stub)
	defer srv.Close()
	defer ts.Close()
	srv.yue2.grace = 50 * time.Millisecond

	resp, err := http.Post(ts.URL+"/synth", "application/json", strings.NewReader(`{"style":"rock","lyrics":"hi","output_format":"wav16"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	waitBusy(t, ts.URL, busyReply{false, ""})
}

func TestBusyCancelDropsSongsAndResults(t *testing.T) {
	stub := &stubPipeline{}
	stub.generate = func(r yue2.Request, cancel func() bool) (*yue2.Song, error) {
		for !cancel() {
			time.Sleep(time.Millisecond)
		}
		return nil, yue2.ErrCancelled
	}
	srv, ts := newTestYuE2Server(stub)
	defer srv.Close()
	defer ts.Close()

	resp, err := http.Post(ts.URL+"/synth", "application/json", strings.NewReader(`{"style":"rock","lyrics":"hi","output_format":"wav16"}`))
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	waitBusy(t, ts.URL, busyReply{true, "1 song running"})

	c, err := http.Post(ts.URL+"/busy/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	c.Body.Close()
	if c.StatusCode != http.StatusOK {
		t.Fatalf("POST /busy/cancel: %d", c.StatusCode)
	}
	waitBusy(t, ts.URL, busyReply{false, ""})
}

// A dropped result is gone: fetching it afterwards is not a 200 with
// nothing in it.
func TestBusyCancelDropsUnfetchedResult(t *testing.T) {
	stub := &stubPipeline{}
	srv, ts := newTestYuE2Server(stub)
	defer srv.Close()
	defer ts.Close()
	resp, err := http.Post(ts.URL+"/synth", "application/json", strings.NewReader(`{"style":"rock","lyrics":"hi","output_format":"wav16"}`))
	if err != nil {
		t.Fatal(err)
	}
	var sub struct{ ID string }
	json.NewDecoder(resp.Body).Decode(&sub)
	resp.Body.Close()
	waitBusy(t, ts.URL, busyReply{true, "1 result not fetched"})
	c, err := http.Post(ts.URL+"/busy/cancel", "application/json", nil)
	if err != nil {
		t.Fatal(err)
	}
	c.Body.Close()
	waitBusy(t, ts.URL, busyReply{false, ""})
	r, err := http.Get(ts.URL + "/job?id=" + sub.ID + "&result")
	if err != nil {
		t.Fatal(err)
	}
	r.Body.Close()
	if r.StatusCode == http.StatusOK {
		t.Fatal("a dropped result is still served")
	}
}

// A cancel that lands while a finished song is encoded holds: the song
// does not come back as a result to fetch.
func TestCancelDuringEncodeHolds(t *testing.T) {
	stub := &stubPipeline{}
	srv, ts := newTestYuE2Server(stub)
	defer srv.Close()
	defer ts.Close()
	srv.yue2.afterEncode = func() { srv.yue2.cancelBusy() }
	resp, err := http.Post(ts.URL+"/synth", "application/json", strings.NewReader(`{"style":"rock","lyrics":"hi","output_format":"wav16"}`))
	if err != nil {
		t.Fatal(err)
	}
	var sub struct{ ID string }
	json.NewDecoder(resp.Body).Decode(&sub)
	resp.Body.Close()
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		r, err := http.Get(ts.URL + "/job?id=" + sub.ID)
		if err != nil {
			t.Fatal(err)
		}
		var st struct{ Status string }
		json.NewDecoder(r.Body).Decode(&st)
		r.Body.Close()
		if st.Status == "done" {
			t.Fatal("a song cancelled during its encoding came back done")
		}
		if st.Status == "cancelled" {
			time.Sleep(100 * time.Millisecond) // and stays so
			if b := getBusy(t, ts.URL); b.Busy {
				t.Fatalf("busy after the cancel: %+v", b)
			}
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("the job never ended")
}
