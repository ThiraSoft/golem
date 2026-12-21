package face

import (
	"context"
	"strings"
	"testing"

	"github.com/ThiraSoft/golem/tha3"
)

// axisEmbedder puts every anchor of emotion i on axis i, and a sentence on
// the axis of the emotion whose anchor it contains.
func axisEmbedder(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for t, text := range texts {
		v := make([]float32, len(Emotions))
		for i, e := range Emotions {
			for _, a := range e.Anchors {
				if strings.Contains(text, a) {
					v[i] = 1
				}
			}
		}
		out[t] = v
	}
	return out, nil
}

func TestReadAndFace(t *testing.T) {
	r, err := NewReader(context.Background(), axisEmbedder)
	if err != nil {
		t.Fatal(err)
	}
	m, err := r.Read(context.Background(), "Anyway. I'm furious.")
	if err != nil {
		t.Fatal(err)
	}
	var sum float32
	for _, w := range m {
		sum += w
	}
	if sum < 0.999 || sum > 1.001 {
		t.Fatalf("weights sum to %v", sum)
	}
	if m.Label() != "annoyed" {
		t.Fatalf("label %q, want annoyed (mood %v)", m.Label(), m)
	}
	face := m.Face(0)
	if face[tha3.EyebrowAngryLeft] < 0.8 || face[tha3.EyebrowHappyLeft] > 0.01 {
		t.Fatalf("angry face %v", face)
	}
	neutral, _ := r.Read(context.Background(), "There are three files in the folder.")
	if neutral.Label() != "" {
		t.Fatalf("a neutral sentence is labelled %q", neutral.Label())
	}
	for p, v := range neutral.Face(0) {
		if v > 0.01 {
			t.Fatalf("a neutral sentence moves parameter %d by %v", p, v)
		}
	}
}

// A sentence as close to two emotions keeps both in its mood, and the face
// shows one of them, whole.
func TestUnclearStaysMixed(t *testing.T) {
	r, _ := NewReader(context.Background(), axisEmbedder)
	m, _ := r.Read(context.Background(), "I'm sad. I'm furious.")
	sad, angry := m[index("sadness")], m[index("anger")]
	if l := m.Label(); (l != "sad" && l != "annoyed") || sad < 0.4 || angry < 0.4 {
		t.Fatalf("mood %v label %q, want sadness and anger about equal, one shown", m, l)
	}
	if m.Face(0) != Face(m.Dominant(), 0) {
		t.Fatal("the face blends the emotions")
	}
}

// The avatar's nineteen less desire, every one but neutral with anchors and
// a face, and names that are tags: lowercase, one word.
func TestEighteenEmotionsNoDesire(t *testing.T) {
	if len(Emotions) != 18 {
		t.Fatalf("%d emotions, want 18", len(Emotions))
	}
	for i, e := range Emotions {
		if e.Name == "desire" || e.Name == "désir" {
			t.Fatal("desire ships")
		}
		if e.Name != strings.ToLower(e.Name) || strings.ContainsAny(e.Name, " []") {
			t.Fatalf("name %q is no tag", e.Name)
		}
		if len(e.Anchors) == 0 {
			t.Fatalf("%s has no anchor", e.Name)
		}
		if e.Name != "neutral" && (len(e.Faces) == 0 || e.Label == "") {
			t.Fatalf("%s shows nothing", e.Name)
		}
		if Lookup(e.Name) != i {
			t.Fatalf("Lookup(%q) = %d, want %d", e.Name, Lookup(e.Name), i)
		}
	}
	if Emotions[len(Emotions)-1].Name != "neutral" || Lookup("nothing") != -1 {
		t.Fatal("neutral is not last, or Lookup finds what is not there")
	}
}

func index(name string) int {
	for i, e := range Emotions {
		if e.Name == name {
			return i
		}
	}
	panic(name)
}
