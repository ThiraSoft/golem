package studio

import (
	"io/fs"
	"net/http"
	"net/http/httptest"
	"regexp"
	"strings"
	"testing"
)

var routeLiteral = regexp.MustCompile("['\"`](/(?:studio/api|v1)/[a-z/]*)")

// Every route the page's scripts name exists on the server: a misspelled one
// would only show as a broken button.
func TestPageCallsOnlyExistingRoutes(t *testing.T) {
	a := newAPIFixture(t, true)
	scripts, _ := fs.Glob(webFiles, "web/*.js")
	if len(scripts) == 0 {
		t.Fatal("no scripts")
	}
	seen := 0
	for _, name := range scripts {
		b, _ := fs.ReadFile(webFiles, name)
		for _, m := range routeLiteral.FindAllStringSubmatch(string(b), -1) {
			path := m[1]
			if strings.HasSuffix(path, "/") {
				path += "x"
			}
			seen++
			found := false
			for _, method := range []string{"GET", "POST", "DELETE"} {
				rec := httptest.NewRecorder()
				req := httptest.NewRequest(method, path, strings.NewReader("{}"))
				req.Header.Set("Content-Type", "application/json")
				if method == "GET" && strings.HasSuffix(path, "/events") {
					continue // a stream that does not end
				}
				a.h.ServeHTTP(rec, req)
				if rec.Body.String() != "404 page not found\n" {
					found = true
					break
				}
			}
			if !found && !strings.HasSuffix(path, "/events") {
				t.Errorf("%s calls %s, which no route serves", name, m[1])
			}
		}
	}
	if seen == 0 {
		t.Fatal("no route found in the scripts: the pattern is wrong")
	}
}

func TestPageHasNoExternalURL(t *testing.T) {
	files, _ := fs.Glob(webFiles, "web/*")
	for _, name := range files {
		b, _ := fs.ReadFile(webFiles, name)
		text := strings.ReplaceAll(string(b), `xmlns="http://www.w3.org/2000/svg"`, "")
		if strings.Contains(text, "http://") || strings.Contains(text, "https://") {
			t.Errorf("%s names an external address", name)
		}
	}
}

func TestStaticFilesServed(t *testing.T) {
	a := newAPIFixture(t, true)
	for _, p := range []string{"/static/studio.js", "/static/studio.css"} {
		rec := httptest.NewRecorder()
		a.h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, p, nil))
		if rec.Code != http.StatusOK {
			t.Errorf("%s: %d", p, rec.Code)
		}
	}
}
