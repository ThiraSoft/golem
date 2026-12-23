package qwen35

// The projector and what a model has to know to use one, apart from the model:
// Qwen4 reads its pictures with the same tower, so its engine embeds the same
// Eyes.

import (
	"bytes"
	"fmt"
	"sync"

	"github.com/ThiraSoft/golem/imageio"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

// Eyes is a model's projector: the tower, the identifiers a picture is written
// with, and the grids of the pictures it has encoded.
type Eyes struct {
	// vision is nil until a projector is opened. The tower runs once per
	// image and shares nothing with the text path.
	vision *VisionTower

	// imagePadID is the vocabulary's placeholder for one row of a picture,
	// which the engine is told rather than looks up: the vocabulary is opened
	// beside the model and not inside it.
	visionStartID int32
	imagePadID    int32
	visionEndID   int32

	// grids is the shape each encoded picture came from, keyed by its first
	// row. A row count does not say which way round a grid was.
	gridMu sync.Mutex
	grids  map[*float32][2]int
}

// CloseEyes lets the tower go. It comes before the device it was put on is
// destroyed.
func (m *Eyes) CloseEyes() {
	if m.vision != nil {
		m.vision.Close()
		m.vision = nil
	}
}

// EyesOnVulkan puts the tower, when there is one, on device d.
func (m *Eyes) EyesOnVulkan(d *vk.Device) error {
	if m.vision == nil {
		return nil
	}
	return m.vision.UseVulkan(d)
}

// OpenProjector maps a projector file and binds its tower to this model.
//
// It is an error when the file declares no vision encoder, when its projector
// is not the one this engine implements, or when its projection does not land
// on the model's own width — each said at open rather than left to a wrong
// answer twenty-seven blocks later.
func (m *Model) OpenProjector(path string) error { return m.OpenEyes(path, m.Cfg.Dim) }

// OpenEyes is OpenProjector for a model dim wide.
func (m *Eyes) OpenEyes(path string, dim int) error {
	g, err := tensors.OpenGGUF(path)
	if err != nil {
		return err
	}
	cfg, err := LoadVisionConfig(g)
	if err != nil {
		g.Close()
		return err
	}
	if cfg.ProjDim != dim {
		g.Close()
		return fmt.Errorf("qwen35: the projector lands on %d, and this model is %d wide", cfg.ProjDim, dim)
	}
	w, err := LoadVisionWeights(g, cfg)
	if err != nil {
		g.Close()
		return err
	}
	m.vision = &VisionTower{Cfg: cfg, W: w, file: g}
	return nil
}

// HasVision reports whether a projector has been opened.
func (m *Eyes) HasVision() bool { return m.vision != nil }

// Vision is the tower, for a caller that wants its geometry.
func (m *Eyes) Vision() *VisionTower { return m.vision }

// EncodeImage decodes one encoded image and runs the tower over it. What comes
// back is one row per output token, each as wide as the model's embedding.
//
// The grid each picture came from is kept beside the rows, because a row count
// does not say what shape it was: two hundred and sixty rows is twenty by
// thirteen or thirteen by twenty, and the positions differ. GridFor reads it
// back from the rows themselves.
//
// It used to be a list in encoding order, cleared by every prompt. A server
// keeps the rows of a picture it has already seen and does not encode it
// again, so the second request with the same picture found no grid at all,
// and one mixing a cached picture with a new one would have read the wrong
// one's.
func (m *Eyes) EncodeImage(data []byte) ([][]float32, error) {
	if m.vision == nil {
		return nil, fmt.Errorf("qwen35: this model was opened without a projector")
	}
	im, err := imageio.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	cfg := m.vision.Cfg
	width, height := cfg.TargetSize(im.W, im.H)
	rows := m.vision.Encode(im)
	if len(rows) == 0 {
		return rows, nil
	}
	m.gridMu.Lock()
	defer m.gridMu.Unlock()
	if m.grids == nil || len(m.grids) >= maxGrids {
		m.grids = map[*float32][2]int{}
	}
	m.grids[&rows[0][0]] = [2]int{width / cfg.Patch / cfg.Merge, height / cfg.Patch / cfg.Merge}
	return rows, nil
}

// maxGrids bounds what the grids remember. Each entry keeps its picture's first
// row alive, twenty kilobytes on the 27B, and a server that has been sent more
// pictures than this has long since dropped the rows of the first ones.
const maxGrids = 1024

// GridFor is the merged grid the picture these rows were encoded from had, and
// false for rows this model did not encode.
func (m *Eyes) GridFor(rows [][]float32) ([2]int, bool) {
	if len(rows) == 0 || len(rows[0]) == 0 {
		return [2]int{}, false
	}
	m.gridMu.Lock()
	defer m.gridMu.Unlock()
	g, ok := m.grids[&rows[0][0]]
	return g, ok
}
