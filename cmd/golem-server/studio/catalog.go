// Package studio is golem-server's -studio mode: a page from which every
// model golem runs can be downloaded, loaded in a child golem-server and
// tried. The parent never opens a model or a device; it owns the models
// directory, the downloads and at most one child.
package studio

import (
	_ "embed"
	"encoding/json"
	"fmt"
	"path"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
)

// Licence is what the user accepts by downloading an entry. Gated files
// need the licence accepted on Hugging Face and HF_TOKEN set.
type Licence struct {
	Name  string `json:"name"`
	URL   string `json:"url"`
	Gated bool   `json:"gated"`
}

// File is one file of an entry, pinned to a commit so that its size and
// hash stay true.
type File struct {
	URL    string `json:"url"`
	Dest   string `json:"dest"` // relative to the models root
	Size   int64  `json:"size"`
	SHA256 string `json:"sha256"`
}

// Entry is a model the studio offers.
type Entry struct {
	ID      string  `json:"id"`
	Family  string  `json:"family"`
	Name    string  `json:"name"`
	Notes   string  `json:"notes,omitempty"`
	Licence Licence `json:"licence"`
	CardGB  float64 `json:"card_gb"`
	// Args are the child's flags: "{root}" becomes the models root and
	// "{dest:<path>}" the root joined with path.
	Args []string `json:"args"`
	// Options are the parent's flags passed through: "context", "parallel".
	Options []string `json:"options,omitempty"`
	Files   []File   `json:"files"`
	// PageCache says the model reads its file all through a conversation,
	// from the page cache when it is there: the supervisor makes room for it
	// by dropping the pages of the models it put away.
	PageCache bool `json:"page_cache,omitempty"`

	// What the speech tab draws its controls from, without loading the
	// model: the voices the checkpoint ships, whether it clones and from
	// clips of how long, whether it needs the clip's words, its languages.
	Voices         []string `json:"voices,omitempty"`
	DefaultVoice   string   `json:"default_voice,omitempty"`
	Clone          bool     `json:"clone,omitempty"`
	ClipSeconds    [2]int   `json:"clip_seconds,omitempty"`
	NeedsVoiceText bool     `json:"needs_voice_text,omitempty"`
	Languages      []string `json:"languages,omitempty"`

	// Members are the entries of a group, loaded together in one child;
	// nil for an entry of the catalogue or a GGUF found on disk.
	Members []Entry `json:"-"`
}

// Serves says whether e answers a route of family: its own family, or one
// of its members'. A chat model also decides (/v1/systemone).
func (e Entry) Serves(family string) bool {
	if e.Family == family || family == "decide" && e.Family == "chat" {
		return true
	}
	for _, m := range e.Members {
		if m.Serves(family) {
			return true
		}
	}
	return false
}

// Catalog is the list of entries.
type Catalog struct {
	Entries []Entry `json:"entries"`
}

// Overrides are the parent's flags a child may inherit. Zero means not given.
type Overrides struct {
	NoVulkan          bool
	Context, Parallel int
}

// Families are the tabs of the page.
var Families = []string{"chat", "image", "video", "talk", "music", "speech", "listen", "embed", "decide", "face"}

// pinnedURL is a file that cannot change under its URL: a commit's, or an
// asset of one of golem's own releases, which only golem's author can
// replace; the hash is checked after every download either way.
var (
	pinnedURL = regexp.MustCompile(`^https://(huggingface\.co/[^/]+/[^/]+/resolve/[0-9a-f]{40}/|raw\.githubusercontent\.com/[^/]+/[^/]+/[0-9a-f]{40}/|github\.com/ThiraSoft/golem/releases/download/[^/]+/)[^?#]+$`)
	sha256Hex = regexp.MustCompile(`^[0-9a-f]{64}$`)
)

//go:embed catalog.json
var catalogJSON []byte

// Embedded is the catalogue built into the binary. An invalid one is a bug
// the tests catch, so it panics.
func Embedded() *Catalog {
	c, err := Load(catalogJSON)
	if err != nil {
		panic(err)
	}
	return c
}

// Load parses and validates a catalogue.
func Load(data []byte) (*Catalog, error) {
	var c Catalog
	if err := json.Unmarshal(data, &c); err != nil {
		return nil, fmt.Errorf("studio catalogue: %w", err)
	}
	seen := map[string]bool{}
	for _, e := range c.Entries {
		if err := e.check(); err != nil {
			return nil, fmt.Errorf("studio catalogue, entry %q: %w", e.ID, err)
		}
		if seen[e.ID] {
			return nil, fmt.Errorf("studio catalogue, entry %q: listed twice", e.ID)
		}
		seen[e.ID] = true
	}
	return &c, nil
}

func (e Entry) check() error {
	if e.ID == "" || e.Name == "" {
		return fmt.Errorf("id and name are required")
	}
	if strings.Contains(e.ID, "+") {
		return fmt.Errorf("the id has a +, which joins the models of a group")
	}
	known := false
	for _, f := range Families {
		known = known || f == e.Family
	}
	if !known {
		return fmt.Errorf("family %q: one of %s", e.Family, strings.Join(Families, ", "))
	}
	if len(e.Args) == 0 {
		return fmt.Errorf("no arguments for the child")
	}
	if e.Family != "speech" && (len(e.Voices) > 0 || e.DefaultVoice != "" || e.Clone || e.ClipSeconds != [2]int{} || e.NeedsVoiceText || len(e.Languages) > 0) {
		return fmt.Errorf("voices, clone, clip_seconds, needs_voice_text and languages belong to speech entries")
	}
	for _, o := range e.Options {
		if o != "context" && o != "parallel" {
			return fmt.Errorf("option %q: context or parallel", o)
		}
	}
	if len(e.Files) == 0 {
		return fmt.Errorf("no files")
	}
	for _, f := range e.Files {
		if !SafeDest(f.Dest) {
			return fmt.Errorf("dest %q: relative, inside the models root", f.Dest)
		}
		if !pinnedURL.MatchString(f.URL) {
			return fmt.Errorf("%s: URL %q is not pinned to a commit", f.Dest, f.URL)
		}
		if f.Size <= 0 {
			return fmt.Errorf("%s: size %d", f.Dest, f.Size)
		}
		if !sha256Hex.MatchString(f.SHA256) {
			return fmt.Errorf("%s: sha256 %q is not 64 hex digits", f.Dest, f.SHA256)
		}
	}
	return nil
}

// SafeDest says dest stays inside a root it is joined to.
func SafeDest(dest string) bool {
	if dest == "" || strings.Contains(dest, `\`) || path.IsAbs(dest) || filepath.IsAbs(dest) {
		return false
	}
	clean := path.Clean(dest)
	return clean == dest && clean != "." && clean != ".." && !strings.HasPrefix(clean, "../")
}

// Find returns the entry with id.
func (c *Catalog) Find(id string) (Entry, bool) {
	for _, e := range c.Entries {
		if e.ID == id {
			return e, true
		}
	}
	return Entry{}, false
}

// Command is the child's arguments, without -addr.
func (e Entry) Command(root string, o Overrides) []string {
	var out []string
	for _, a := range e.Args {
		switch {
		case a == "-vulkan" && o.NoVulkan:
			continue
		case a == "{root}":
			a = root
		case strings.HasPrefix(a, "{dest:") && strings.HasSuffix(a, "}"):
			a = filepath.Join(root, filepath.FromSlash(a[len("{dest:"):len(a)-1]))
		}
		out = append(out, a)
	}
	for _, opt := range e.Options {
		switch {
		case opt == "context" && o.Context > 0:
			out = append(out, "-context", strconv.Itoa(o.Context))
		case opt == "parallel" && o.Parallel > 0:
			out = append(out, "-parallel", strconv.Itoa(o.Parallel))
		}
	}
	return out
}
