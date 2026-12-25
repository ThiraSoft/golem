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
	"runtime"
	"strings"
	"sync"

	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

type loraDelta struct {
	out, in, rank int
	a, b          []float32
	alpha         float32 // alpha / rank
}

// LoRA is a LoRA of an expert read into memory.
type LoRA struct {
	Name   string
	deltas map[string]*loraDelta // by product name, "blocks.0.self_attn.q"
	// diffs are changes to the small tensors, added as they are: a bias
	// (diff_b) or a norm's weight (diff), by the tensor's name.
	diffs map[string][]float32
}

// OpenLoRA reads kohya's lora_down / lora_up / alpha, or PEFT's lora_A /
// lora_B (with ".default" before ".weight" as PEFT saves an adapter named
// default, SVI's LoRAs among them: no alpha, a scale of 1), named after the
// expert's products with or without "diffusion_model." in front. Anything
// else is refused by name.
func OpenLoRA(path string) (*LoRA, error) {
	m, err := tensors.Open(path)
	if err != nil {
		return nil, fmt.Errorf("wan: LoRA %s: %w", path, err)
	}
	defer m.Close()
	l := &LoRA{Name: strings.TrimSuffix(filepath.Base(path), ".safetensors"), deltas: map[string]*loraDelta{}, diffs: map[string][]float32{}}
	type parts struct{ a, b, alpha *tensors.Tensor }
	found := map[string]*parts{}
	for _, name := range m.Names() {
		t, err := m.Get(name)
		if err != nil {
			return nil, err
		}
		key := strings.TrimPrefix(name, "diffusion_model.")
		key = strings.Replace(key, ".default.weight", ".weight", 1)
		if strings.HasSuffix(key, ".diff_b") || strings.HasSuffix(key, ".diff") {
			if len(t.Shape) != 1 {
				return nil, fmt.Errorf("wan: LoRA %s: %s changes a whole matrix, which this does not read", path, name)
			}
			v, err := floats(t)
			if err != nil {
				return nil, err
			}
			if base, ok := strings.CutSuffix(key, ".diff_b"); ok {
				l.diffs[base+".bias"] = v
			} else {
				l.diffs[strings.TrimSuffix(key, ".diff")+".weight"] = v
			}
			continue
		}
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
		if r > 256 {
			return nil, fmt.Errorf("wan: LoRA %s: rank %d, this reads up to 256", path, r)
		}
		// The products step through a rank 32 at a time: a rank of 30 is
		// padded with zeros, rows of A and columns of B.
		pad := (r + 31) / 32 * 32
		d := &loraDelta{out: p.b.Shape[0], in: p.a.Shape[1], rank: pad, alpha: 1}
		a, err := direct(p.a)
		if err != nil {
			return nil, err
		}
		b, err := direct(p.b)
		if err != nil {
			return nil, err
		}
		d.a = make([]float32, pad*d.in)
		copy(d.a, a)
		d.b = make([]float32, d.out*pad)
		for o := 0; o < d.out; o++ {
			copy(d.b[o*pad:o*pad+r], b[o*r:(o+1)*r])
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
	if len(l.deltas) == 0 && len(l.diffs) == 0 {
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
	if err := m.setDiffs(nil, 0); err != nil {
		return err
	}
	if l == nil {
		m.lora = &loraState{epoch: epoch}
		return nil
	}
	if err := m.setDiffs(l, strength); err != nil {
		return err
	}
	for name, d := range l.deltas {
		if m.ignored(name) {
			continue
		}
		p, ok := m.products[name]
		if !ok {
			return fmt.Errorf("wan: LoRA %s changes %s, which is not one of the expert's products", l.Name, name)
		}
		if d.out != p.rows || d.in != p.cols {
			return fmt.Errorf("wan: LoRA %s changes %s by %d × %d, and it is %d × %d", l.Name, name, d.out, d.in, p.rows, p.cols)
		}
	}
	st := &loraState{of: l, strength: strength, on: map[*product]*loraOn{}, epoch: epoch}
	// Lay the stacks and the B's out first, then fill them in parallel: a
	// LoRA of this size is 300 million values to round to fp16.
	type fill struct {
		dst  []byte
		src  []float32
		mult float32
	}
	var fills []fill
	type stackA struct {
		a   []byte
		ons []*loraOn
	}
	var stacks []stackA
	bsLen := 0
	type bfill struct {
		at   int
		src  []float32
		mult float32
	}
	var bfills []bfill
	groups := [][]*product{{&m.text0}, {&m.text2}, {&m.time0}, {&m.time2}, {&m.tproj}, {&m.head}}
	for i := range m.blocks {
		b := &m.blocks[i]
		groups = append(groups, [][]*product{{&b.sq, &b.sk, &b.sv}, {&b.ck, &b.cv}, {&b.so}, {&b.cq}, {&b.co}, {&b.f0}, {&b.f2}}...)
		if b.aq.rows > 0 {
			groups = append(groups, [][]*product{{&b.aq}, {&b.akv}, {&b.ao}}...)
		}
	}
	{
		for _, g := range groups {
			var sa stackA
			rows, size := 0, 0
			for _, p := range g {
				if d := l.deltas[p.name]; d != nil {
					size += len(d.a) * 2
				}
			}
			if size == 0 {
				continue
			}
			sa.a = make([]byte, size)
			at := 0
			for _, p := range g {
				d := l.deltas[p.name]
				if d == nil {
					continue
				}
				lo := &loraOn{bAt: uint32(bsLen), in: uint32(d.in), at: uint32(rows), rank: uint32(d.rank), stacked: len(g) > 1}
				fills = append(fills, fill{dst: sa.a[at : at+2*len(d.a)], src: d.a, mult: 1})
				at += 2 * len(d.a)
				bfills = append(bfills, bfill{at: bsLen, src: d.b, mult: d.alpha / p.scale})
				bsLen += (2*len(d.b) + 15) &^ 15
				rows += d.rank
				sa.ons = append(sa.ons, lo)
				st.on[p] = lo
			}
			if rows > 3*m.loraRank {
				return fmt.Errorf("wan: LoRA %s stacks %d rows on %s, past the %d this expert was opened for", l.Name, rows, g[0].name, 3*m.loraRank)
			}
			for _, lo := range sa.ons {
				lo.rows = uint32(rows)
			}
			stacks = append(stacks, sa)
		}
	}
	bs := make([]byte, bsLen)
	for _, f := range bfills {
		fills = append(fills, fill{dst: bs[f.at : f.at+2*len(f.src)], src: f.src, mult: f.mult})
	}
	var wg sync.WaitGroup
	work := make(chan fill)
	for w := 0; w < runtime.GOMAXPROCS(0); w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for f := range work {
				for i, v := range f.src {
					v *= f.mult
					if math.Abs(float64(v)) > 65504 {
						v = float32(math.Copysign(65504, float64(v)))
					}
					binary.LittleEndian.PutUint16(f.dst[2*i:], floatToHalf(v))
				}
			}
		}()
	}
	for _, f := range fills {
		work <- f
	}
	close(work)
	wg.Wait()
	for _, sa := range stacks {
		h, err := m.k.AddWeights(sa.a)
		if err != nil {
			return err
		}
		st.bufs = append(st.bufs, h)
		for _, lo := range sa.ons {
			lo.a = h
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

// Rank is the largest rank the LoRA puts on a product.
func (l *LoRA) Rank() int {
	r := 0
	for _, d := range l.deltas {
		r = max(r, d.rank)
	}
	return r
}

// Combine is several LoRAs at their strengths as one, to be put on at 1:
// for every product any of them changes, their A's stacked and their B's
// side by side, each B times its strength and its alpha. The ranks add up.
func Combine(ls []*LoRA, strengths []float32) (*LoRA, error) {
	return combine(ls, strengths, false)
}

// combine is Combine; with take, each LoRA gives its matrices up as they are
// copied, so that the parts and the whole are never both in memory: two
// LoRAs of rank 128 are 5 GB as floats.
func combine(ls []*LoRA, strengths []float32, take bool) (*LoRA, error) {
	if len(ls) != len(strengths) || len(ls) == 0 {
		return nil, fmt.Errorf("wan: %d LoRAs and %d strengths", len(ls), len(strengths))
	}
	names := make([]string, len(ls))
	for i, l := range ls {
		names[i] = l.Name
	}
	c := &LoRA{Name: strings.Join(names, "+"), deltas: map[string]*loraDelta{}, diffs: map[string][]float32{}}
	for i, l := range ls {
		for name, d := range l.diffs {
			cd := c.diffs[name]
			if cd == nil {
				cd = make([]float32, len(d))
				c.diffs[name] = cd
			}
			if len(cd) != len(d) {
				return nil, fmt.Errorf("wan: LoRAs change %s by %d and %d values", name, len(cd), len(d))
			}
			for j, v := range d {
				cd[j] += strengths[i] * v
			}
		}
		for target, d := range l.deltas {
			cd := c.deltas[target]
			if cd == nil {
				cd = &loraDelta{out: d.out, in: d.in, alpha: 1}
				c.deltas[target] = cd
			}
			if cd.out != d.out || cd.in != d.in {
				return nil, fmt.Errorf("wan: LoRAs %s and %s change %s by %d × %d and %d × %d", c.Name, l.Name, target, cd.out, cd.in, d.out, d.in)
			}
			rank := cd.rank + d.rank
			a := append(cd.a, d.a...)
			b := make([]float32, d.out*rank)
			f := strengths[i] * d.alpha
			for o := 0; o < d.out; o++ {
				copy(b[o*rank:], cd.b[o*cd.rank:(o+1)*cd.rank])
				for j := 0; j < d.rank; j++ {
					b[o*rank+cd.rank+j] = f * d.b[o*d.rank+j]
				}
			}
			cd.a, cd.b, cd.rank = a, b, rank
			if take {
				delete(l.deltas, target)
			}
		}
	}
	return c, nil
}

// setDiffs puts the parameters back as the checkpoint has them, then adds a
// LoRA's changes to its biases and norms at a strength.
func (m *DiT) setDiffs(l *LoRA, strength float32) error {
	par := append([]float32(nil), m.base...)
	if l != nil {
		for name, d := range l.diffs {
			if m.ignored(name) {
				continue
			}
			pv, ok := m.paramAt[name]
			if !ok {
				return fmt.Errorf("wan: LoRA %s changes %s, which is not one of the expert's tensors", l.Name, name)
			}
			if len(d) != pv.n {
				return fmt.Errorf("wan: LoRA %s changes %s by %d values, and it has %d", l.Name, name, len(d), pv.n)
			}
			for i, v := range d {
				par[pv.at+i] += strength * v
			}
		}
	}
	return m.k.SetParams(0, par)
}

// ignored says whether a LoRA's change to name is to a part of the
// checkpoint nothing here runs.
func (m *DiT) ignored(name string) bool {
	name += "."
	for _, s := range m.ignore {
		if strings.HasPrefix(name, s) || strings.Contains(name, "."+s) {
			return true
		}
	}
	return false
}
