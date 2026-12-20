package main

import (
	"context"
	"testing"
)

func TestActivityReportsAndCancels(t *testing.T) {
	var a activity
	if a.why() != "" {
		t.Fatal("busy at rest")
	}
	ctx, cancel := context.WithCancel(context.Background())
	end := a.begin("transcribing", cancel)
	if a.why() != "transcribing" {
		t.Errorf("why = %q", a.why())
	}
	a.cancel()
	if ctx.Err() == nil {
		t.Error("cancel did not reach the work")
	}
	end()
	if a.why() != "" {
		t.Errorf("why = %q after the end", a.why())
	}
}
