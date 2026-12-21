package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"net/http"
	"os"
	"strconv"
	"sync"
	"time"

	"github.com/coder/websocket"

	"github.com/ThiraSoft/golem/face"
	"github.com/ThiraSoft/golem/tha3"
)

// faceSessions is how many faces a server animates at once. They take the
// card in turn, so each added one divides the frame rate of all.
const faceSessions = 2

// faceService answers /v1/face/: the emotions a face knows, and live faces
// over a WebSocket, one session a connection.
type faceService struct {
	// open makes the poser of a new session; the request may ask for a
	// background and a scale.
	open     func(r *http.Request) (face.Poser, error)
	card     *face.Card
	opts     face.Options
	sessions int

	mu    sync.Mutex
	count int // sessions live now
}

// SetFace serves the face routes with f.
func (s *Server) SetFace(f *faceService) { s.face = f }

// faceConflict refuses -face beside a family that takes the whole card.
func faceConflict(set map[string]bool) error {
	if !set["face"] {
		return nil
	}
	for _, f := range []string{"krea2", "flux3", "wan", "talk", "yue2"} {
		if set[f] {
			return fmt.Errorf("cannot combine -face with -%s on the card", f)
		}
	}
	return nil
}

// openFace is the face service on THA3's weights in dir.
func openFace(dir string, vulkan bool) *faceService {
	if _, err := os.Stat(dir); err != nil {
		fail(fmt.Errorf("face: %w", err))
	}
	fmt.Fprintf(os.Stderr, "face: THA3 from %s, %d sessions at most\n", dir, faceSessions)
	return &faceService{
		open: func(r *http.Request) (face.Poser, error) {
			o := face.THA3Options{Vulkan: vulkan, Scale: 2, Sharpen: 0.8, EyeTone: 1, EyeUpscale: 1,
				Background: color.RGBA{0x0b, 0x0d, 0x10, 0xff}}
			q := r.URL.Query()
			if v := q.Get("scale"); v != "" {
				n, err := strconv.Atoi(v)
				if err != nil || n < 1 || n > 4 {
					return nil, fmt.Errorf("face: a scale of %q; from 1 to 4", v)
				}
				o.Scale = n
			}
			if v := q.Get("background"); v != "" {
				c, err := parseColour(v)
				if err != nil {
					return nil, err
				}
				o.Background = c
			}
			return face.OpenTHA3(dir, o)
		},
		card:     &face.Card{},
		opts:     face.Options{FPS: 30, IdleFPS: 12, Quality: 90, Lead: time.Second, MouthLead: 40 * time.Millisecond},
		sessions: faceSessions,
	}
}

// parseColour reads rrggbb, with or without a #.
func parseColour(s string) (color.RGBA, error) {
	if len(s) == 7 && s[0] == '#' {
		s = s[1:]
	}
	v, err := strconv.ParseUint(s, 16, 32)
	if err != nil || len(s) != 6 {
		return color.RGBA{}, fmt.Errorf("face: a background of %q; want rrggbb", s)
	}
	return color.RGBA{uint8(v >> 16), uint8(v >> 8), uint8(v), 0xff}, nil
}

func (f *faceService) emotions(w http.ResponseWriter, r *http.Request) {
	type emotion struct {
		Name    string   `json:"name"`
		Label   string   `json:"label"`
		Anchors []string `json:"anchors"`
	}
	list := make([]emotion, len(face.Emotions))
	for i, e := range face.Emotions {
		list[i] = emotion{e.Name, e.Label, e.Anchors}
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"emotions": list, "instructions": face.Instructions(), "rule": face.PictureRule,
	})
}

// take counts a session in, or says there is no room.
func (f *faceService) take() bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.count >= f.sessions {
		return false
	}
	f.count++
	return true
}

func (f *faceService) give() {
	f.mu.Lock()
	f.count--
	f.mu.Unlock()
}

// faceMessage is what a client sends as text.
type faceMessage struct {
	Type    string `json:"type"`
	High    bool   `json:"high"`
	Line    int    `json:"line"`
	Emotion string `json:"emotion"`
	Rate    int    `json:"rate"`
	On      bool   `json:"on"`
}

// maxFaceMessage bounds one message: a larger picture of 2048 on a side is
// a few megabytes as PNG.
const maxFaceMessage = 32 << 20

// live is one face: the client sets a picture and speaks lines into it,
// and gets frames back. The protocol is in cmd/golem-server/README.md.
func (f *faceService) live(w http.ResponseWriter, r *http.Request) {
	if !f.take() {
		refuse(w, http.StatusTooManyRequests, "rate_limit_error",
			fmt.Sprintf("%d faces are live already, the most this server animates at once", f.sessions))
		return
	}
	defer f.give()
	p, err := f.open(r)
	if err != nil {
		refuse(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	s := face.NewSession(p, f.card, f.opts)
	defer s.Close()
	// Every route of this server answers any page that reaches it; the
	// studio in front of it decides who does.
	c, err := websocket.Accept(w, r, &websocket.AcceptOptions{InsecureSkipVerify: true})
	if err != nil {
		return
	}
	defer c.CloseNow()
	c.SetReadLimit(maxFaceMessage)
	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()

	go func() {
		defer cancel()
		for fr := range s.Frames(ctx) {
			if err := c.Write(ctx, websocket.MessageBinary, encodeFrame(fr)); err != nil {
				return
			}
		}
	}()
	tell := func(v map[string]any) { b, _ := json.Marshal(v); c.Write(ctx, websocket.MessageText, b) }
	refuseMsg := func(err error) { tell(map[string]any{"type": "error", "message": err.Error()}) }

	// What the next binary messages are: a picture, its larger version,
	// or the audio of a line.
	var expect string
	var line int
	var picture *image.NRGBA
	for {
		typ, b, err := c.Read(ctx)
		if err != nil {
			return
		}
		if typ == websocket.MessageBinary {
			switch expect {
			case "picture", "picture+high":
				img, err := decodePicture(b, 512)
				if err != nil {
					expect = ""
					refuseMsg(err)
					continue
				}
				if expect == "picture+high" {
					picture, expect = img, "high"
					continue
				}
				expect = ""
				if err := s.SetPicture(img, nil); err != nil {
					refuseMsg(err)
					continue
				}
				tell(map[string]any{"type": "ready"})
			case "high":
				expect = ""
				high, err := decodePicture(b, maxHighPicture)
				if err == nil {
					err = s.SetPicture(picture, high)
				}
				if err != nil {
					refuseMsg(err)
					continue
				}
				tell(map[string]any{"type": "ready"})
			case "audio":
				if len(b)%2 != 0 {
					refuseMsg(errors.New("face: audio is 16-bit samples, an even number of bytes"))
					continue
				}
				samples := make([]int16, len(b)/2)
				for i := range samples {
					samples[i] = int16(binary.LittleEndian.Uint16(b[2*i:]))
				}
				if err := s.Audio(line, samples); err != nil {
					refuseMsg(err)
				}
			default:
				refuseMsg(errors.New("face: a binary message with no picture or line announced before it"))
			}
			continue
		}
		var m faceMessage
		if err := json.Unmarshal(b, &m); err != nil {
			refuseMsg(fmt.Errorf("face: %w", err))
			continue
		}
		switch m.Type {
		case "picture":
			expect = "picture"
			if m.High {
				expect = "picture+high"
			}
		case "line":
			if err := s.Line(m.Line, m.Emotion, m.Rate); err != nil {
				expect = ""
				refuseMsg(err)
				continue
			}
			expect, line = "audio", m.Line
		case "end":
			s.EndLine(m.Line)
			if expect == "audio" && line == m.Line {
				expect = ""
			}
		case "thinking":
			s.Thinking(m.On)
		case "silence":
			s.Silence()
			expect = ""
		default:
			refuseMsg(fmt.Errorf("face: no message %q; picture, line, end, thinking or silence", m.Type))
		}
	}
}

// maxHighPicture is the largest side of a larger picture: four times THA3's,
// the most a frame is scaled.
const maxHighPicture = 4 * 512

// decodePicture reads a PNG as NRGBA, as THA3 takes it, refusing one larger
// than max a side before decoding it: a few kilobytes of PNG can say they
// are gigabytes of pixels.
func decodePicture(b []byte, max int) (*image.NRGBA, error) {
	cfg, err := png.DecodeConfig(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("face: the picture is no PNG (%v): %s", err, face.PictureRule)
	}
	if cfg.Width > max || cfg.Height > max {
		return nil, fmt.Errorf("face: the picture is %dx%d, larger than %d a side: %s", cfg.Width, cfg.Height, max, face.PictureRule)
	}
	img, err := png.Decode(bytes.NewReader(b))
	if err != nil {
		return nil, fmt.Errorf("face: the picture is no PNG (%v): %s", err, face.PictureRule)
	}
	if n, ok := img.(*image.NRGBA); ok {
		return n, nil
	}
	n := image.NewNRGBA(img.Bounds())
	draw.Draw(n, n.Bounds(), img, img.Bounds().Min, draw.Src)
	return n, nil
}

// encodeFrame is a frame as the client reads it: the length of a JSON
// header, the header, then the JPEG. Shut says the eyes are closed, so that
// a client that loses the server can keep a blink to show.
func encodeFrame(f face.Frame) []byte {
	h, _ := json.Marshal(struct {
		Line int     `json:"line"`
		AtMS float64 `json:"at_ms"`
		Rest bool    `json:"rest"`
		Seq  uint64  `json:"seq"`
		Shut bool    `json:"shut"`
	}{f.Line, float64(f.At) / float64(time.Millisecond), f.Rest, f.Seq,
		f.Pose[tha3.EyeWinkLeft] > 0.8 && f.Pose[tha3.EyeWinkRight] > 0.8})
	out := make([]byte, 4+len(h)+len(f.JPEG))
	binary.BigEndian.PutUint32(out, uint32(len(h)))
	copy(out[4:], h)
	copy(out[4+len(h):], f.JPEG)
	return out
}
