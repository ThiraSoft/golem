package speech

import "testing"

func TestCleanFrenchDropsEmoji(t *testing.T) {
	for _, c := range []struct{ in, want string }{
		{"Bonjour 👋", "Bonjour"},
		{"C'est parti 🚀 on y va", "Cest parti on y va"},
		{"Rien à retirer ici", "Rien à retirer ici"},
	} {
		if got := CleanFrench(c.in); got != c.want {
			t.Errorf("CleanFrench(%q) = %q, want %q", c.in, got, c.want)
		}
	}
}

func TestCleanFrench(t *testing.T) {
	for in, want := range map[string]string{
		"L'entrée « libre » 🙂":   "Lentrée libre",
		"C'est *vraiment* bien…": "Cest vraiment bien...",
		"Il fait 20 °C.":         "Il fait 20 degrés Celsius.",
	} {
		if got := CleanFrench(in); got != want {
			t.Errorf("CleanFrench(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestCleanBasicKeepsApostrophesAndAccents(t *testing.T) {
	in := "It’s  “fine” — ñandú 🙂"
	if got, want := CleanBasic(in), `It's "fine" - ñandú`; got != want {
		t.Errorf("CleanBasic(%q) = %q, want %q", in, got, want)
	}
}

func TestCleanBasicFoldsOddSpaces(t *testing.T) {
	in := "a\u00a0b\u202fc\u200bd  «e»"
	if got, want := CleanBasic(in), `a b cd "e"`; got != want {
		t.Errorf("CleanBasic(%q) = %q, want %q", in, got, want)
	}
}
