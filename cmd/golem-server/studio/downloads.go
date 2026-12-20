package studio

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"sync"
	"syscall"
	"time"
)

// DownloadState is where the download of an entry is.
type DownloadState struct {
	ID         string  `json:"id"`
	State      string  `json:"state"` // queued, running, done, failed, cancelled
	File       string  `json:"file,omitempty"`
	Done       int64   `json:"done"`
	Total      int64   `json:"total"`
	Rate       float64 `json:"rate"` // bytes a second
	Error      string  `json:"error,omitempty"`
	LicenceURL string  `json:"licence_url,omitempty"`

	cached int64 // of Total, what the Hugging Face cache holds: linked, no space
}

var (
	ErrUnknown = errors.New("no such model in the catalogue")
	ErrNoSpace = errors.New("not enough free space")
)

// spaceMargin is left free on the disk after a download.
const spaceMargin = 1 << 30

// Downloads fetches entries one after the other.
type Downloads struct {
	root   string
	cat    *Catalog
	hub    *Hub
	client *http.Client
	token  string
	cache  string // the Hugging Face cache, read for files to link

	freeSpace func(string) (uint64, error)
	// OnDone is told of each entry whose files all arrived.
	OnDone func(id string)

	mu      sync.Mutex
	states  map[string]*DownloadState
	queue   []string
	cancel  map[string]context.CancelFunc
	wake    chan struct{}
	ctx     context.Context
	stop    context.CancelFunc
	stopped sync.WaitGroup
}

func NewDownloads(root string, c *Catalog, hub *Hub, client *http.Client, token string) *Downloads {
	ctx, stop := context.WithCancel(context.Background())
	d := &Downloads{
		root: root, cat: c, hub: hub, client: client, token: token,
		freeSpace: diskFree,
		states:    map[string]*DownloadState{},
		cancel:    map[string]context.CancelFunc{},
		wake:      make(chan struct{}, 1),
		ctx:       ctx, stop: stop,
	}
	d.stopped.Add(1)
	go d.work()
	return d
}

func diskFree(path string) (uint64, error) {
	var st syscall.Statfs_t
	for {
		if err := syscall.Statfs(path, &st); err == nil {
			return uint64(st.Bavail) * uint64(st.Bsize), nil
		} else if parent := filepath.Dir(path); parent != path {
			path = parent // the root may not exist yet
		} else {
			return 0, err
		}
	}
}

// UseCache makes the downloads link the files dir, a Hugging Face hub
// cache, holds instead of fetching them.
func (d *Downloads) UseCache(dir string) { d.cache = dir }

// Start queues the files of id that are missing. An entry already present,
// queued or running is left as it is.
func (d *Downloads) Start(id string) error {
	e, ok := d.cat.Find(id)
	if !ok {
		return fmt.Errorf("%s: %w", id, ErrUnknown)
	}
	s := Scan(d.root, e)
	if s.Present {
		return nil
	}
	// What this entry still needs (its parts are already on disk), and what
	// the downloads before it will take of the same free space.
	CacheStatus(d.cache, d.root, e, &s)
	need := s.MissingBytes - s.CachedBytes // linked bytes take no space
	missing := map[string]bool{}
	for _, m := range s.Missing {
		missing[m] = true
	}
	for _, f := range e.Files {
		if !missing[f.Dest] {
			continue // there already: a part beside it is no credit
		}
		if _, held := CachedFile(d.cache, f); held {
			continue // linked: its bytes are already off the need
		}
		if st, err := os.Stat(filepath.Join(d.root, filepath.FromSlash(f.Dest)) + ".part"); err == nil && st.Size() <= f.Size {
			need -= st.Size()
		}
	}
	d.mu.Lock()
	if st := d.states[id]; st != nil && (st.State == "queued" || st.State == "running") {
		d.mu.Unlock()
		return nil
	}
	var ahead int64
	for _, st := range d.states {
		if st.State == "queued" || st.State == "running" {
			ahead += max(0, st.Total-st.Done-st.cached)
		}
	}
	d.mu.Unlock()
	need = max(0, need)
	free, err := d.freeSpace(d.root)
	if err == nil && free < uint64(need+ahead)+spaceMargin {
		return fmt.Errorf("%w: %s needs %.1f GB, the downloads before it %.1f GB, and %.1f GB are free in %s",
			ErrNoSpace, e.Name, float64(need)/1e9, float64(ahead)/1e9, float64(free)/1e9, d.root)
	}
	d.mu.Lock()
	if st := d.states[id]; st != nil && (st.State == "queued" || st.State == "running") {
		d.mu.Unlock()
		return nil
	}
	st := &DownloadState{ID: id, State: "queued", Total: s.MissingBytes, cached: s.CachedBytes}
	d.states[id] = st
	d.queue = append(d.queue, id)
	d.publish(st)
	d.mu.Unlock()
	select {
	case d.wake <- struct{}{}:
	default:
	}
	return nil
}

// Cancel stops or unqueues id. A part on disk stays for a later resume.
func (d *Downloads) Cancel(id string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	if c := d.cancel[id]; c != nil {
		c()
		return
	}
	for i, q := range d.queue {
		if q == id {
			d.queue = append(d.queue[:i], d.queue[i+1:]...)
			st := d.states[id]
			st.State = "cancelled"
			d.publish(st)
			return
		}
	}
}

// States are the downloads of this run, in no order.
func (d *Downloads) States() []DownloadState {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]DownloadState, 0, len(d.states))
	for _, s := range d.states {
		out = append(out, *s)
	}
	return out
}

// Close cancels everything and waits for the worker.
func (d *Downloads) Close() {
	d.stop()
	d.stopped.Wait()
}

// publish is called with d.mu held.
func (d *Downloads) publish(s *DownloadState) {
	if d.hub != nil {
		d.hub.Publish(Event{Kind: "download", Data: *s})
	}
}

func (d *Downloads) work() {
	defer d.stopped.Done()
	for {
		d.mu.Lock()
		if len(d.queue) == 0 {
			d.mu.Unlock()
			select {
			case <-d.ctx.Done():
				return
			case <-d.wake:
				continue
			}
		}
		id := d.queue[0]
		d.queue = d.queue[1:]
		ctx, cancel := context.WithCancel(d.ctx)
		d.cancel[id] = cancel
		st := d.states[id]
		st.State = "running"
		d.publish(st)
		d.mu.Unlock()

		err := d.fetchEntry(ctx, id, st)

		d.mu.Lock()
		delete(d.cancel, id)
		var gated *GatedError
		switch {
		case err == nil:
			st.State, st.Rate = "done", 0
		case ctx.Err() != nil:
			st.State = "cancelled"
		default:
			st.State, st.Error = "failed", err.Error()
			if errors.As(err, &gated) {
				e, _ := d.cat.Find(id)
				st.LicenceURL = e.Licence.URL
			}
		}
		cancel()
		d.publish(st)
		if err == nil && d.OnDone != nil {
			d.OnDone(id)
		}
		if err == nil && d.hub != nil {
			d.hub.Publish(Event{Kind: "catalog", Data: id})
		}
		d.mu.Unlock()
		if d.ctx.Err() != nil {
			return
		}
	}
}

func (d *Downloads) fetchEntry(ctx context.Context, id string, st *DownloadState) error {
	e, _ := d.cat.Find(id)
	var before int64 // bytes of the entry's earlier files
	start, startDone := time.Now(), int64(-1)
	for _, f := range e.Files {
		target := filepath.Join(d.root, filepath.FromSlash(f.Dest))
		if fi, err := os.Stat(target); err == nil && fi.Size() == f.Size {
			continue // there, or brought by another entry
		}
		d.mu.Lock()
		st.File = f.Dest
		d.mu.Unlock()
		if held, ok := CachedFile(d.cache, f); ok {
			if err := Link(d.root, f, held); err != nil {
				return err
			}
			// A part of it from a cancelled download is no use now.
			os.Remove(target + ".part")
			os.Remove(target + ".part.sha256")
			before += f.Size
			d.mu.Lock()
			st.Done = before
			d.publish(st)
			d.mu.Unlock()
			continue
		}
		err := Fetch(ctx, d.client, d.root, f, d.token, func(done, total int64) {
			d.mu.Lock()
			defer d.mu.Unlock()
			if startDone < 0 {
				startDone, start = before+done, time.Now()
			}
			st.Done = before + done
			if dt := time.Since(start).Seconds(); dt > 0 {
				st.Rate = float64(st.Done-startDone) / dt
			}
			d.publish(st)
		})
		if err != nil {
			return err
		}
		before += f.Size
	}
	return nil
}
