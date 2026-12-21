package studio

import (
	"context"
	"embed"
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"mime"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strings"
	"syscall"
	"time"
)

//go:embed web
var webFiles embed.FS

// Config is the on-demand server's setting.
type Config struct {
	Addr, Root    string
	Downloads     bool
	Overrides     Overrides
	Token         string
	SwitchTimeout time.Duration
	// Idle frees the card after this long without a request while no work
	// runs; 0 keeps the model until another is wanted.
	Idle time.Duration
	// HFCache is the Hugging Face hub cache whose files are linked rather
	// than fetched; Run finds it when empty.
	HFCache string
}

// DownloadsAllowed says whether the server may write models to disk for a
// request: only when it listens on the loopback, unless forced.
func DownloadsAllowed(addr string, forced bool) bool {
	if forced {
		return true
	}
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		return false
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(host)
	return ip != nil && ip.IsLoopback()
}

type catalogItem struct {
	Entry
	Status Status `json:"status"`
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(v)
}

func readID(r *http.Request) string {
	var v struct {
		ID string `json:"id"`
	}
	json.NewDecoder(http.MaxBytesReader(nil, r.Body, 4096)).Decode(&v)
	return v.ID
}

// Handler is every route of the on-demand server.
func Handler(cfg Config, c *Catalog, d *Downloads, s *Supervisor, r *Router, h *Hub) http.Handler {
	mux := http.NewServeMux()
	web, _ := fs.Sub(webFiles, "web")
	// The page at the root, its files under /static/: a catch-all "GET /"
	// would clash with the model routes, which take every method.
	mux.HandleFunc("GET /{$}", func(w http.ResponseWriter, req *http.Request) {
		http.ServeFileFS(w, req, web, "index.html")
	})
	mux.Handle("GET /static/", http.StripPrefix("/static/", http.FileServerFS(web)))

	find := func(id string) (Entry, bool) {
		if e, ok := c.Find(id); ok {
			return e, true
		}
		for _, e := range r.Present() {
			if e.ID == id {
				return e, true
			}
		}
		return Entry{}, false
	}

	mux.HandleFunc("GET /studio/api/loras", func(w http.ResponseWriter, req *http.Request) {
		l, err := ListLoRAs(cfg.Root)
		if err != nil {
			refuse(w, http.StatusInternalServerError, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"loras": l})
	})

	mux.HandleFunc("GET /studio/api/catalog", func(w http.ResponseWriter, req *http.Request) {
		r.Rescan()
		items := []catalogItem{}
		for _, e := range append(append([]Entry(nil), c.Entries...), FoundGGUF(cfg.Root, c)...) {
			s := Scan(cfg.Root, e)
			CacheStatus(cfg.HFCache, cfg.Root, e, &s)
			items = append(items, catalogItem{Entry: e, Status: s})
		}
		writeJSON(w, http.StatusOK, map[string]any{"entries": items, "downloads_allowed": cfg.Downloads, "root": cfg.Root})
	})
	mux.HandleFunc("POST /studio/api/load", func(w http.ResponseWriter, req *http.Request) {
		id := readID(req)
		e, ok := find(id)
		present := r.Present()
		ids := splitModels([]string{id}, present)
		if loaded, isLoaded := r.loadedGroup(present); isLoaded && len(ids) > 0 && containsAll(loaded, ids) {
			// Already in the card, alone or in the group loaded: nothing
			// is put away.
			e, ok = loaded, true
		} else if !ok && strings.Contains(id, "+") {
			// A group, as a request names one: its models load together.
			g, err := r.group(ids, present)
			if badRequest(err) {
				refuse(w, http.StatusBadRequest, err.Error())
				return
			}
			if err != nil {
				refuse(w, http.StatusNotFound, err.Error())
				return
			}
			e, ok = g, g.ID != ""
		}
		if !ok {
			refuse(w, http.StatusNotFound, "no such model")
			return
		}
		if !Scan(cfg.Root, e).Present {
			refuse(w, http.StatusFailedDependency, (&ErrNotPresent{ID: e.ID}).Error())
			return
		}
		if status, err := r.Warm(req.Context(), e); err != nil {
			if status != 0 {
				refuse(w, status, err.Error())
			}
			return
		}
		writeJSON(w, http.StatusOK, s.State())
	})
	mux.HandleFunc("POST /studio/api/stop", func(w http.ResponseWriter, req *http.Request) {
		r.Stop()
		writeJSON(w, http.StatusOK, s.State())
	})
	mux.HandleFunc("POST /studio/api/busy/cancel", func(w http.ResponseWriter, req *http.Request) {
		if err := r.CancelBusy(); err != nil {
			refuse(w, http.StatusBadGateway, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, r.Busy())
	})
	mux.HandleFunc("GET /studio/api/log", func(w http.ResponseWriter, req *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{"lines": s.Log()})
	})
	mux.HandleFunc("POST /studio/api/download", func(w http.ResponseWriter, req *http.Request) {
		if !cfg.Downloads {
			refuse(w, http.StatusForbidden, "downloads are off: this server is not on the loopback; start it with -downloads to allow them")
			return
		}
		err := d.Start(readID(req))
		switch {
		case errors.Is(err, ErrUnknown):
			refuse(w, http.StatusNotFound, err.Error())
		case errors.Is(err, ErrNoSpace):
			refuse(w, http.StatusInsufficientStorage, err.Error())
		case err != nil:
			refuse(w, http.StatusInternalServerError, err.Error())
		default:
			w.WriteHeader(http.StatusAccepted)
		}
	})
	mux.HandleFunc("DELETE /studio/api/download/{id}", func(w http.ResponseWriter, req *http.Request) {
		d.Cancel(req.PathValue("id"))
		w.WriteHeader(http.StatusNoContent)
	})
	mux.HandleFunc("POST /studio/api/verify/{id}", func(w http.ResponseWriter, req *http.Request) {
		e, ok := find(req.PathValue("id"))
		if !ok {
			refuse(w, http.StatusNotFound, "no such model")
			return
		}
		n, err := Verify(cfg.Root, e)
		if err != nil {
			writeJSON(w, http.StatusOK, map[string]any{"ok": false, "error": err.Error(), "checked": n})
			return
		}
		writeJSON(w, http.StatusOK, map[string]any{"ok": true, "checked": n})
	})
	mux.Handle("GET /studio/api/events", h)
	mux.HandleFunc("GET /studio/face/{name}", faceAssetHandler(cfg.Root))
	NewListen(r).Mount(mux)
	mux.HandleFunc("GET /v1/models", r.Models)
	for _, p := range []string{"/v1/", "/api/embed", "/api/embeddings", "/synth", "/job", "/health", "/props"} {
		mux.Handle(p, r)
	}
	return sameSite(mux)
}

// sameSite keeps other sites' pages from acting on the studio: a change
// (POST, DELETE) to /studio/api/ must come from this server's own page,
// as JSON, which a cross-site form or a text/plain fetch cannot send
// without a preflight this server never grants.
func sameSite(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasPrefix(r.URL.Path, "/studio/api/") && r.Method != http.MethodGet && r.Method != http.MethodHead {
			if o := r.Header.Get("Origin"); o != "" {
				u, err := url.Parse(o)
				if err != nil || u.Host != r.Host {
					refuse(w, http.StatusForbidden, "the studio's actions are taken from its own page")
					return
				}
			}
			if r.Method == http.MethodPost {
				mt, _, _ := mime.ParseMediaType(r.Header.Get("Content-Type"))
				// A piece of microphone is not JSON; octet-stream needs a
				// preflight too, which this server never grants.
				audio := strings.HasPrefix(r.URL.Path, "/studio/api/listen/") && strings.HasSuffix(r.URL.Path, "/audio") && mt == "application/octet-stream"
				if mt != "application/json" && !audio {
					refuse(w, http.StatusUnsupportedMediaType, "the studio's actions take JSON")
					return
				}
			}
		}
		next.ServeHTTP(w, r)
	})
}

// snapshot is what a page learns first: the child, the change waiting for
// it if any, the downloads.
func snapshot(sup *Supervisor, d *Downloads, r *Router) []Event {
	events := []Event{{Kind: "child", Data: sup.State()}, {Kind: "busy", Data: r.Busy()}}
	if d != nil {
		for _, st := range d.States() {
			events = append(events, Event{Kind: "download", Data: st})
		}
	}
	return events
}

// Run serves models on demand from cfg.Root until SIGINT or SIGTERM, and
// puts the child away before returning.
func Run(cfg Config) error {
	if err := os.MkdirAll(cfg.Root, 0o755); err != nil {
		return err
	}
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	if cfg.SwitchTimeout <= 0 {
		cfg.SwitchTimeout = 10 * time.Minute
	}
	c := Embedded()
	hub := NewHub()
	sup := NewSupervisor(exe, cfg.Root, cfg.Overrides, hub)
	router := NewRouter(cfg.Root, c, sup, hub, cfg.SwitchTimeout)
	if cfg.HFCache == "" {
		home, _ := os.UserHomeDir()
		cfg.HFCache = HFCacheDir(os.Getenv, home)
	}
	d := NewDownloads(cfg.Root, c, hub, &http.Client{}, cfg.Token)
	d.UseCache(cfg.HFCache)
	d.OnDone = func(string) { router.Rescan() }
	defer d.Close()
	hub.SetSnapshot(func() []Event { return snapshot(sup, d, router) })

	ln, err := net.Listen("tcp", cfg.Addr)
	if err != nil {
		return err
	}
	fmt.Fprintf(os.Stderr, "listening on http://%s/v1 - models on demand from %s, the studio on http://%s/\n", ln.Addr(), cfg.Root, ln.Addr())
	if !cfg.Downloads {
		fmt.Fprintln(os.Stderr, "downloads are off: not on the loopback (-downloads allows them)")
	}
	srv := &http.Server{Handler: Handler(cfg, c, d, sup, router, hub)}
	srv.RegisterOnShutdown(hub.Close)
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	errs := make(chan error, 1)
	go func() { errs <- srv.Serve(ln) }()
	if cfg.Idle > 0 {
		fmt.Fprintf(os.Stderr, "the card is freed after %s without a request\n", cfg.Idle)
	}
	go router.idleLoop(ctx, cfg.Idle)
	select {
	case err = <-errs:
	case <-ctx.Done():
		shutdown, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		srv.Shutdown(shutdown)
		cancel()
	}
	sup.Close()
	if errors.Is(err, http.ErrServerClosed) {
		err = nil
	}
	return err
}
