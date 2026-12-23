package qwen35

import (
	"fmt"

	"github.com/ThiraSoft/golem/imageio"
	"github.com/ThiraSoft/golem/nn"
	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

// VisionTower is a projector bound and ready to run.
type VisionTower struct {
	Cfg *VisionConfig
	W   *VisionWeights

	file *tensors.GGUF

	// gpu is the tower on a device, or nil for the processor's path.
	gpu *vk.VisionPipeline

	// trace keeps the intermediates a reference test stands on, under the
	// names models/qwen3vl.cpp gives its nodes. It is nil unless Trace was
	// called, because keeping them costs a copy of the grid per block.
	trace map[string][]float32
}

// Trace makes the next Encode keep its waypoints, under llama.cpp's own names
// for them. It is for the reference tests and costs a copy a block.
func (v *VisionTower) Trace() { v.trace = map[string][]float32{} }

// Waypoint is what the last traced Encode left under that name, or nil.
func (v *VisionTower) Waypoint(name string) []float32 { return v.trace[name] }

func (v *VisionTower) keep(name string, xs []float32) {
	if v.trace != nil {
		v.trace[name] = append([]float32(nil), xs...)
	}
}

// NewVisionTower binds a configuration to its weights.
func NewVisionTower(cfg *VisionConfig, w *VisionWeights) *VisionTower {
	return &VisionTower{Cfg: cfg, W: w}
}

// Close releases the projector's file and whatever it put on a device.
func (v *VisionTower) Close() error {
	if v.gpu != nil {
		v.gpu.Close()
		v.gpu = nil
	}
	if v.file == nil {
		return nil
	}
	return v.file.Close()
}

// Encode runs the whole tower over one image and returns one row per output
// token, each as wide as the language model's embedding.
//
// The image is resized first, to a grid that holds its aspect ratio and stays
// inside the token budget; a caller that wants to know how many rows it will
// get can ask TargetSize and Tokens without running anything.
func (v *VisionTower) Encode(im *imageio.Image) [][]float32 {
	cfg, w := v.Cfg, v.W

	width, height := cfg.TargetSize(im.W, im.H)
	im = cfg.Fit(im, width, height)
	cols, rows := width/cfg.Patch, height/cfg.Patch

	at := cfg.PatchPositions(cols, rows)
	xs := cfg.PatchesTraced(w, im, v)

	// The card, when the tower is on one. The patch grid and the positions
	// above are the same either way — what the device path replaces is
	// everything from the first block on.
	if v.gpu != nil {
		if v.trace != nil {
			v.gpu.Trace()
		}
		rows, err := v.encodeVulkan(xs, at)
		if err != nil {
			panic(fmt.Sprintf("qwen35: the tower failed on the card: %v", err))
		}
		if v.trace != nil {
			for i := 0; i < cfg.Blocks; i++ {
				for _, name := range vk.VisionWaypoints() {
					key := fmt.Sprintf("%s-%d", name, i)
					if grid := v.gpu.Waypoint(key); grid != nil {
						v.trace[key] = grid
					}
				}
			}
		}
		return rows
	}

	s := newVisionScratch(cfg, len(at))
	for i := 0; i < cfg.Blocks; i++ {
		cfg.VisionBlockForward(w, i, xs, at, s)
		v.keep(fmt.Sprintf("layer_out-%d", i), xs)
	}

	// The tower's own last norm, then the merger.
	for p := 0; p < len(at); p++ {
		nn.LayerNormGGML(xs[p*cfg.Dim:(p+1)*cfg.Dim], w.PostLN.Gain, w.PostLN.Bias, cfg.Eps)
	}
	return v.merge(xs, len(at), s)
}

// Fit stretches an image to the size the tower reads: bicubic and without a
// border, as Qwen's own processor does and llama.cpp since. It used to be
// bilinear with the ratio held and black around it, which is what llama.cpp did
// before.
func (cfg *VisionConfig) Fit(im *imageio.Image, width, height int) *imageio.Image {
	if im.W == width && im.H == height {
		return im
	}
	return im.ResizeBicubic(width, height)
}

// merge folds each square of Merge by Merge patches into one row of the
// language model's width.
//
// Four consecutive rows are that square — which is what the patch order was
// arranged for — so the merger is a concatenation and two projections with a
// GELU between them, and no gathering at all.
func (v *VisionTower) merge(xs []float32, patches int, s *visionScratch) [][]float32 {
	cfg, w := v.Cfg, v.W
	group := cfg.Merge * cfg.Merge
	wide := cfg.Dim * group

	out := make([][]float32, patches/group)
	mid := make([]float32, wide)
	for t := range out {
		copy(s.merged, xs[t*wide:(t+1)*wide])
		w.MM0.Apply(s.merged, mid)
		nn.GELUTable(mid)
		row := make([]float32, cfg.ProjDim)
		w.MM2.Apply(mid, row)
		out[t] = row
	}
	return out
}
