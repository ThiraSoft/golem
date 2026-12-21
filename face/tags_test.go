package face

import (
	"strings"
	"testing"
)

func TestTag(t *testing.T) {
	for _, c := range []struct {
		in, want string
		emotion  string
	}{
		{"[anger] Again?", "Again?", "anger"},
		{"[Sulky] Hmph.", "Hmph.", "sulk"},
		{"Right. [boredom] And so?", "Right. And so?", "boredom"},
		{"[unknown] Hi.", "Hi.", ""},
		{"No tag.", "No tag.", ""},
		{"[joy]", "", "joy"},
		{"A [bracket that never closes, not ever at all", "A [bracket that never closes, not ever at all", ""},
	} {
		i, got := Tag(c.in)
		name := ""
		if i >= 0 {
			name = Emotions[i].Name
		}
		if got != c.want || name != c.emotion {
			t.Errorf("Tag(%q) = %q, %q; want %q, %q", c.in, name, got, c.emotion, c.want)
		}
	}
}

func TestTagsAreEnglish(t *testing.T) {
	i, rest := Tag("[joy] Hello there.")
	if i < 0 || Emotions[i].Name != "joy" || rest != "Hello there." {
		t.Fatalf("%d %q", i, rest)
	}
	if !strings.Contains(Instructions(), "[joy]") {
		t.Fatal("instructions lack the tags")
	}
}

func TestTagged(t *testing.T) {
	m := Tagged(index("sulk"))
	if m.Label() != "sulky" || peak(m) < spike {
		t.Fatalf("a sulky tag gives %v, labelled %q", m, m.Label())
	}
	if Tagged(index("neutral")).Label() != "" {
		t.Fatal("a neutral tag shows something")
	}
}

// A tag cut across the pieces of a stream never reaches the page.
func TestStripper(t *testing.T) {
	var s Stripper
	var out strings.Builder
	for _, piece := range []string{"[amu", "sement] You really", " think so? [", "tenderness]", " Come here.", " [1 2 3 4 5 6 7 8 9 10 11 12"} {
		out.WriteString(s.Push(piece))
	}
	out.WriteString(s.Flush())
	if got, want := out.String(), "You really think so? Come here. [1 2 3 4 5 6 7 8 9 10 11 12"; got != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

func TestInstructionsNameEveryEmotion(t *testing.T) {
	in := Instructions()
	for _, e := range Emotions {
		if !strings.Contains(in, "["+e.Name+"]") {
			t.Fatalf("the instructions leave out %s", e.Name)
		}
	}
}

// The face keeps its emotion while another only about equals it.
func TestChooseHolds(t *testing.T) {
	mood := func(weights map[string]float32) Mood {
		m := make(Mood, len(Emotions))
		for n, w := range weights {
			m[index(n)] = w
		}
		return m
	}
	var s State
	if i := s.Choose(mood(map[string]float32{"joy": 0.6, "neutral": 0.4})); Emotions[i].Name != "joy" {
		t.Fatalf("first choice %s", Emotions[i].Name)
	}
	if i := s.Choose(mood(map[string]float32{"joy": 0.45, "tenderness": 0.5, "neutral": 0.05})); Emotions[i].Name != "joy" {
		t.Fatalf("switched to %s for a lead of 0.05", Emotions[i].Name)
	}
	if i := s.Choose(mood(map[string]float32{"joy": 0.3, "tenderness": 0.6, "neutral": 0.1})); Emotions[i].Name != "tenderness" {
		t.Fatalf("kept %s against a lead of 0.3", Emotions[i].Name)
	}
}
