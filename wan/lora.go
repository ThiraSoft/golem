package wan

// A LoRA on an expert: lightx2v's four-step LoRAs, rank 64 on every product
// of every block. As in krea2/lora.go, the fp8 weights are left as they are
// and the product adds B·(A·x) to its sums, which is what ComfyUI's bypass
// loader computes and what its folding into the weights stands for. A·x is a
// product of its own before the ones that read it (a stack of A's when
// several products read the same input); every B is in one buffer, scaled by
// alpha / rank and by one over its product's weight scale, since the kernel
// scales the change with the weights (Y = scale·(W·X + B·t) + bias).

import (
	"encoding/binary"
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

// loraMaxGroup bounds a stack's rows: three products of rank 64.
const loraMaxGroup = 3 * 64

type loraDelta struct {
	out, in, rank int
	a, b          []float32
	alpha         float32 // alpha / rank
}

// LoRA is a LoRA of an expert read into memory.
type LoRA struct {
	Name   string
	deltas map[string]*loraDelta // by product name, "blocks.0.self_attn.q"
}

// OpenLoRA reads kohya's lora_down / lora_up / alpha, named after the
// expert's products with or without "diffusion_model." in front. Anything
// else is refused by name.
func OpenLoRA(path string) (*LoRA, error) {
	m, err := tensors.Open(path)
	if err != nil {
		return nil, fmt.Errorf("wan: LoRA %s: %w", path, err)
	}
	defer m.Close()
	l := &LoRA{Name: strings.TrimSuffix(filepath.Base(path), ".safetensors"), deltas: map[string]*loraDelta{}}
	type parts struct{ a, b, alpha *tensors.Tensor }
	found := map[string]*parts{}
	for _, name := range m.Names() {
		t, err := m.Get(name)
		if err != nil {
			return nil, err
		}
		key := strings.TrimPrefix(name, "diffusion_model.")
		var target string
		var slot **tensors.Tensor
		for _, s := range []struct {
			suffix string
			which  int
		}{{".lora_down.weight", 0}, {".lora_A.weight", 0}, {".lora_up.weight", 1}, {".lora_B.weight", 1}, {".alpha", 2}} {
			if strings.HasSuffix(key, s.suffix) {
				target = strings.TrimSuffix(key, s.suffix)
				if found[target] == nil {
					found[target] = &parts{}
				}
				slot = [3]**tensors.Tensor{&found[target].a, &found[target].b, &found[target].alpha}[s.which]
				break
			}
		}
		if slot == nil {
			return nil, fmt.Errorf("wan: LoRA %s: %s is not a part of a LoRA this reads", path, name)
		}
		tt := t
		*slot = &tt
	}
	// On this machine's NTFS volume the mmap reads at a hundred megabytes
	// a second (direct.go): the matrices come through direct reads.
	dr, err := newDirectReader(m)
	if err != nil {
		return nil, err
	}
	defer dr.close()
	direct := func(t *tensors.Tensor) ([]float32, error) {
		raw, err := dr.read(*t)
		if err != nil {
			return nil, err
		}
		tt := *t
		tt.Raw = raw
		return floats(tt)
	}
	for target, p := range found {
		if p.a == nil || p.b == nil {
			return nil, fmt.Errorf("wan: LoRA %s: %s has one of its two matrices", path, target)
		}
		if len(p.a.Shape) != 2 || len(p.b.Shape) != 2 || p.a.Shape[0] != p.b.Shape[1] {
			return nil, fmt.Errorf("wan: LoRA %s: %s is %v by %v", path, target, p.b.Shape, p.a.Shape)
		}
		r := p.a.Shape[0]
		if r%32 != 0 || r > 64 {
			return nil, fmt.Errorf("wan: LoRA %s: rank %d, this reads multiples of 32 up to 64", path, r)
		}
		d := &loraDelta{out: p.b.Shape[0], in: p.a.Shape[1], rank: r, alpha: 1}
		if d.a, err = direct(p.a); err != nil {
			return nil, err
		}
		if d.b, err = direct(p.b); err != nil {
			return nil, err
		}
		if p.alpha != nil {
			var v float64
			switch p.alpha.DType {
			case "I64":
				v = float64(int64(binary.LittleEndian.Uint64(p.alpha.Raw)))
			default:
				f, err := floats(*p.alpha)
				if err != nil || len(f) != 1 {
					return nil, fmt.Errorf("wan: LoRA %s: %s.alpha is not one number", path, target)
				}
				v = float64(f[0])
			}
			d.alpha = float32(v / float64(r))
		}
		l.deltas[target] = d
	}
	if len(l.deltas) == 0 {
		return nil, fmt.Errorf("wan: LoRA %s changes nothing", path)
	}
	return l, nil
}

type loraOn struct {
	a       int    // the stack of A's
	bAt     uint32 // B's first byte in the B's buffer
	in      uint32
	rows    uint32 // the stack's rows, t's stride
	at      uint32 // this product's first row of t
	rank    uint32
	stacked bool
}

type loraState struct {
	of       *LoRA
	strength float32
	on       map[*product]*loraOn
	bufs     []int
	epoch    int
}

func (m *DiT) loraEpoch() int {
	if m.lora == nil {
		return 0
	}
	return m.lora.epoch
}

// SetLoRA puts a LoRA on the expert at a strength, or takes it off with l
// nil or a strength of 0.
func (m *DiT) SetLoRA(l *LoRA, strength float32) error {
	if strength == 0 {
		l = nil
	}
	if m.lora != nil && m.lora.of == l && m.lora.strength == strength {
		return nil
	}
	epoch := m.loraEpoch() + 1
	m.forget()
	m.dropLoRA()
	if l == nil {
		m.lora = &loraState{epoch: epoch}
		return nil
	}
	for name, d := range l.deltas {
		p, ok := m.products[name]
		if !ok {
			return fmt.Errorf("wan: LoRA %s changes %s, which is not one of the expert's products", l.Name, name)
		}
		if d.out != p.rows || d.in != p.cols {
			return fmt.Errorf("wan: LoRA %s changes %s by %d × %d, and it is %d × %d", l.Name, name, d.out, d.in, p.rows, p.cols)
		}
	}
	st := &loraState{of: l, strength: strength, on: map[*product]*loraOn{}, epoch: epoch}
	var bs []byte
	half := func(v float32) []byte {
		if math.Abs(float64(v)) > 65504 {
			v = float32(math.Copysign(65504, float64(v)))
		}
		var b [2]byte
		binary.LittleEndian.PutUint16(b[:], floatToHalf(v))
		return b[:]
	}
	stack := func(ps []*product) error {
		var a []byte
		var ons []*loraOn
		rows := 0
		for _, p := range ps {
			d := l.deltas[p.name]
			if d == nil {
				continue
			}
			lo := &loraOn{bAt: uint32(len(bs)), in: uint32(d.in), at: uint32(rows), rank: uint32(d.rank), stacked: len(ps) > 1}
			for _, v := range d.a {
				a = append(a, half(v)...)
			}
			f := d.alpha / p.scale
			for _, v := range d.b {
				bs = append(bs, half(v*f)...)
			}
			for len(bs)%16 != 0 {
				bs = append(bs, 0)
			}
			rows += d.rank
			ons = append(ons, lo)
			st.on[p] = lo
		}
		if len(ons) == 0 {
			return nil
		}
		h, err := m.k.AddWeights(a)
		if err != nil {
			return err
		}
		st.bufs = append(st.bufs, h)
		for _, lo := range ons {
			lo.a, lo.rows = h, uint32(rows)
		}
		return nil
	}
	for i := range m.blocks {
		b := &m.blocks[i]
		for _, g := range [][]*product{{&b.sq, &b.sk, &b.sv}, {&b.ck, &b.cv}, {&b.so}, {&b.cq}, {&b.co}, {&b.f0}, {&b.f2}} {
			if err := stack(g); err != nil {
				return err
			}
		}
	}
	h, err := m.k.AddWeights(bs)
	if err != nil {
		return err
	}
	st.bufs = append(st.bufs, h)
	m.k.SetLoRA(h)
	m.lora = st
	return nil
}

func (m *DiT) dropLoRA() {
	if m.lora == nil {
		return
	}
	m.k.SetLoRA(-1)
	m.k.FreeWeights(m.lora.bufs...)
	m.lora = nil
}

// loraStack makes t for a stack of products that read the same x.
func (m *DiT) loraStack(r *vk.Recorder, cols, x, xHalves uint32, ps ...*product) {
	if m.lora == nil || m.lora.on == nil {
		return
	}
	for _, p := range ps {
		if lo := m.lora.on[p]; lo != nil {
			m.k.MM(r, lo.a, false, vk.K2MM{Outputs: lo.rows, Inputs: lo.in, Cols: cols, X: x, XStride: lo.in,
				Y: m.loraT, YStride: lo.rows, Bias: vk.K2None, Scale: m.lora.strength, Mode: vk.K2Store, XHalves: xHalves})
			return
		}
	}
}

// withLoRA fills in a product's change, making its t first when no stack did.
func (m *DiT) withLoRA(r *vk.Recorder, p *product, mm vk.K2MM) vk.K2MM {
	if m.lora == nil || m.lora.on == nil {
		return mm
	}
	lo := m.lora.on[p]
	if lo == nil {
		return mm
	}
	if !lo.stacked {
		m.k.MM(r, lo.a, false, vk.K2MM{Outputs: lo.rows, Inputs: lo.in, Cols: mm.Cols, X: mm.X, XStride: mm.XStride,
			Y: m.loraT, YStride: lo.rows, Bias: vk.K2None, Scale: m.lora.strength, Mode: vk.K2Store, XHalves: mm.XHalves})
	}
	mm.LoRAAt, mm.LoRARank, mm.LoRAT, mm.LoRATStride = lo.bAt, lo.rank, m.loraT+lo.at, lo.rows
	return mm
}
