package main

import (
	"bytes"
	"encoding/base64"
	"image"
	"image/png"
	"testing"
)

func pngBase64(t *testing.T) string {
	t.Helper()
	var b bytes.Buffer
	if err := png.Encode(&b, image.NewNRGBA(image.Rect(0, 0, 16, 16))); err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(b.Bytes())
}

func TestVideoRequestTakesAnEndFrame(t *testing.T) {
	pic := pngBase64(t)
	r, _, err := videoRequest{Prompt: "she sits back down", Image: pic, End: pic}.wanRequest()
	if err != nil {
		t.Fatal(err)
	}
	if r.End == nil {
		t.Fatal("the end frame was dropped")
	}
	if _, _, err := (videoRequest{Prompt: "p", Image: pic, End: "not base64!"}).wanRequest(); err == nil {
		t.Fatal("a bad end frame went through")
	}
}
