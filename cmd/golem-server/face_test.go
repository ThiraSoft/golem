package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/ThiraSoft/golem/face"
	"github.com/ThiraSoft/golem/sample"
	"github.com/ThiraSoft/golem/tha3"
)

type stillPoser struct{}

func (stillPoser) SetPicture(img, high *image.NRGBA) error { return nil }
func (stillPoser) Pose(p [tha3.NumParams]float32, v face.View) (*image.RGBA, error) {
	return image.NewRGBA(image.Rect(0, 0, 8, 8)), nil
}
func (stillPoser) Close() error { return nil }

func faceServer(t *testing.T, sessions int) *httptest.Server {
	t.Helper()
	s := NewServer(nil, nil, "", nil, sample.Params{})
	s.SetFace(&faceService{
		open:     func(r *http.Request) (face.Poser, error) { return stillPoser{}, nil },
		card:     &face.Card{},
		opts:     face.Options{FPS: 30, IdleFPS: 20, Quality: 80, Lead: 5 * time.Second},
		sessions: sessions,
	})
	srv := httptest.NewServer(s.Handler())
	t.Cleanup(srv.Close)
	return srv
}

func pngOf(n int, opaque bool) []byte {
	img := image.NewNRGBA(image.Rect(0, 0, n, n))
	for y := range n {
		for x := range n {
			a := uint8(0)
			if opaque || (x > n/3 && x < 2*n/3 && y < n/2) {
				a = 255
			}
			img.SetNRGBA(x, y, color.NRGBA{200, 150, 150, a})
		}
	}
	var b bytes.Buffer
	png.Encode(&b, img)
	return b.Bytes()
}

func dialFace(t *testing.T, srv *httptest.Server) *websocket.Conn {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, _, err := websocket.Dial(ctx, "ws"+strings.TrimPrefix(srv.URL, "http")+"/v1/face/live", nil)
	if err != nil {
		t.Fatal(err)
	}
	c.SetReadLimit(1 << 24)
	t.Cleanup(func() { c.CloseNow() })
	return c
}

func send(t *testing.T, c *websocket.Conn, v any) {
	t.Helper()
	b, _ := json.Marshal(v)
	if err := c.Write(context.Background(), websocket.MessageText, b); err != nil {
		t.Fatal(err)
	}
}

func sendBinary(t *testing.T, c *websocket.Conn, b []byte) {
	t.Helper()
	if err := c.Write(context.Background(), websocket.MessageBinary, b); err != nil {
		t.Fatal(err)
	}
}

type faceRead struct {
	text  map[string]any
	frame *frameHeader
}

type frameHeader struct {
	Line int     `json:"line"`
	AtMS float64 `json:"at_ms"`
	Rest bool    `json:"rest"`
	Seq  uint64  `json:"seq"`
}

func readFace(t *testing.T, c *websocket.Conn) faceRead {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	typ, b, err := c.Read(ctx)
	if err != nil {
		t.Fatal(err)
	}
	if typ == websocket.MessageText {
		var m map[string]any
		if err := json.Unmarshal(b, &m); err != nil {
			t.Fatal(err)
		}
		return faceRead{text: m}
	}
	n := binary.BigEndian.Uint32(b)
	var h frameHeader
	if err := json.Unmarshal(b[4:4+n], &h); err != nil {
		t.Fatal(err)
	}
	if jpg := b[4+n:]; len(jpg) < 2 || jpg[0] != 0xff || jpg[1] != 0xd8 {
		t.Fatal("a frame without its JPEG")
	}
	return faceRead{frame: &h}
}

// readText skips frames to the next text message.
func readText(t *testing.T, c *websocket.Conn) map[string]any {
	t.Helper()
	for {
		if m := readFace(t, c); m.text != nil {
			return m.text
		}
	}
}

func pcm(seconds float64) []byte {
	n := int(seconds * 24000)
	b := make([]byte, 2*n)
	for i := range n {
		binary.LittleEndian.PutUint16(b[2*i:], uint16(int16(8000*(i%50)/50)))
	}
	return b
}

func TestFaceEmotions(t *testing.T) {
	srv := faceServer(t, 2)
	resp, err := http.Get(srv.URL + "/v1/face/emotions")
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	var body struct {
		Emotions []struct {
			Name, Label string
			Anchors     []string
		}
		Instructions string
		Rule         string
	}
	if err := json.NewDecoder(resp.Body).Decode(&body); err != nil {
		t.Fatal(err)
	}
	if len(body.Emotions) != 18 || body.Emotions[0].Name != "joy" || len(body.Emotions[0].Anchors) == 0 {
		t.Fatalf("emotions %+v", body.Emotions)
	}
	if !strings.Contains(body.Instructions, "[joy]") || !strings.Contains(body.Rule, "512x512") {
		t.Fatalf("instructions %q, rule %q", body.Instructions, body.Rule)
	}
}

func TestFaceLine(t *testing.T) {
	srv := faceServer(t, 2)
	c := dialFace(t, srv)
	send(t, c, map[string]any{"type": "picture"})
	sendBinary(t, c, pngOf(512, false))
	if m := readText(t, c); m["type"] != "ready" {
		t.Fatalf("after a picture: %v", m)
	}
	send(t, c, map[string]any{"type": "line", "line": 1, "emotion": "joy", "rate": 24000})
	sendBinary(t, c, pcm(0.5))
	sendBinary(t, c, pcm(0.5))
	send(t, c, map[string]any{"type": "end", "line": 1})
	last := -1.0
	n := 0
	for {
		m := readFace(t, c)
		if m.frame == nil {
			t.Fatalf("a text message among the frames: %v", m.text)
		}
		if m.frame.Rest {
			if n > 0 {
				break
			}
			continue
		}
		if m.frame.Line != 1 || m.frame.AtMS <= last {
			t.Fatalf("frame %+v after one at %v ms", m.frame, last)
		}
		last = m.frame.AtMS
		n++
	}
	if n < 28 || last < 900 {
		t.Fatalf("%d frames up to %v ms for a second of speech", n, last)
	}
}

// A bad picture is refused with the rule, the connection and the picture
// before it kept.
func TestFacePictureRefused(t *testing.T) {
	srv := faceServer(t, 2)
	c := dialFace(t, srv)
	send(t, c, map[string]any{"type": "picture"})
	sendBinary(t, c, pngOf(512, false))
	readText(t, c)
	send(t, c, map[string]any{"type": "picture"})
	sendBinary(t, c, pngOf(512, true))
	m := readText(t, c)
	if m["type"] != "error" || !strings.Contains(m["message"].(string), "512x512") {
		t.Fatalf("an opaque picture gives %v", m)
	}
	send(t, c, map[string]any{"type": "picture"})
	sendBinary(t, c, []byte("not a png"))
	if m := readText(t, c); m["type"] != "error" {
		t.Fatalf("garbage gives %v", m)
	}
	// Still a face: rest frames keep coming.
	for range 3 {
		if f := readFace(t, c); f.frame == nil || !f.frame.Rest {
			t.Fatalf("after refusals: %+v", f)
		}
	}
}

func TestFaceSilence(t *testing.T) {
	srv := faceServer(t, 2)
	c := dialFace(t, srv)
	send(t, c, map[string]any{"type": "picture"})
	sendBinary(t, c, pngOf(512, false))
	readText(t, c)
	send(t, c, map[string]any{"type": "line", "line": 1, "emotion": "", "rate": 24000})
	sendBinary(t, c, pcm(30))
	for {
		if m := readFace(t, c); m.frame != nil && m.frame.Line == 1 {
			break
		}
	}
	send(t, c, map[string]any{"type": "silence"})
	for {
		if m := readFace(t, c); m.frame != nil && m.frame.Rest {
			break
		}
	}
	for range 5 {
		if m := readFace(t, c); m.frame == nil || !m.frame.Rest {
			t.Fatalf("after silence: %+v", m)
		}
	}
}

func TestFaceSessionCap(t *testing.T) {
	srv := faceServer(t, 1)
	dialFace(t, srv)
	resp, err := http.Get(srv.URL + "/v1/face/live")
	if err != nil {
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusTooManyRequests {
		t.Fatalf("a second face over a cap of one: %d", resp.StatusCode)
	}
}

func TestFaceBadMessages(t *testing.T) {
	srv := faceServer(t, 2)
	c := dialFace(t, srv)
	sendBinary(t, c, pcm(0.1))
	if m := readText(t, c); m["type"] != "error" {
		t.Fatalf("audio with no line: %v", m)
	}
	send(t, c, map[string]any{"type": "line", "line": 1, "emotion": "rapture", "rate": 24000})
	if m := readText(t, c); m["type"] != "error" || !strings.Contains(m["message"].(string), "rapture") {
		t.Fatalf("an unknown emotion: %v", m)
	}
	send(t, c, map[string]any{"type": "dance"})
	if m := readText(t, c); m["type"] != "error" {
		t.Fatalf("an unknown message: %v", m)
	}
}

func TestFaceFlagCombinations(t *testing.T) {
	for _, c := range []struct {
		set  map[string]bool
		fail bool
	}{
		{map[string]bool{"face": true, "model": true, "tts": true, "stt": true, "embed": true}, false},
		{map[string]bool{"face": true}, false},
		{map[string]bool{"face": true, "krea2": true}, true},
		{map[string]bool{"face": true, "wan": true}, true},
		{map[string]bool{"face": true, "yue2": true}, true},
	} {
		if err := faceConflict(c.set); (err != nil) != c.fail {
			t.Errorf("%v: %v", c.set, err)
		}
	}
}

// A picture is measured before it is decoded: a small file that says it is
// 20000 pixels a side is refused without its gigabytes being made.
func TestFacePictureSizeCheckedFirst(t *testing.T) {
	var b bytes.Buffer
	png.Encode(&b, image.NewNRGBA(image.Rect(0, 0, 1, 1)))
	big := b.Bytes()
	// The IHDR's width and height, and its CRC again.
	binary.BigEndian.PutUint32(big[16:], 20000)
	binary.BigEndian.PutUint32(big[20:], 20000)
	binary.BigEndian.PutUint32(big[29:], crc32.ChecksumIEEE(big[12:29]))
	if _, err := decodePicture(big, 512); err == nil || !strings.Contains(err.Error(), "20000x20000") {
		t.Fatalf("a 20000 px picture gives %v", err)
	}
	if _, err := decodePicture(pngOf(512, false), maxHighPicture); err != nil {
		t.Fatal(err)
	}
}
