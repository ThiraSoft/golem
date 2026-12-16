package wan

// The DiT: one of Wan 2.2's two 14B experts (comfy/ldm/wan/model.py,
// WanModel with i2v's 36 input channels and t2v's cross attention, which is
// what the 2.2 checkpoints are), from ComfyUI's fp8 file with a scale a
// tensor. Wan 2.1 I2V is the same network with a CLIP image branch beside
// the prompt's cross attention, which nothing here feeds: it is left out
// (OpenTalkDiT, for InfiniteTalk, which runs it without CLIP).
//
// A call: the video's latent, the mask and the first frame's latent side by
// side (36 channels), cut in patches of 1 × 2 × 2 and embedded; forty blocks
// of self attention over every patch of every frame with a rotary position
// in time, height and width, cross attention to the prompt's 512 tokens, and
// a feed forward, each modulated by the timestep; then a last modulated norm
// and a product back to 16 channels a pixel.
//
// Every product reads its operand as fp16 (shaders/krea2_mm.comp), and the
// stream between them is float32. The blocks that fit on the card go there;
// the rest stay in system memory, read across the bus: at the token counts a
// video has, a block's products read their weights a few times for minutes
// of arithmetic, so the bus is not what a step waits on. A step is a
// submission a block, each well under the driver's ten seconds.

import (
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/ThiraSoft/golem/tensors"
	"github.com/ThiraSoft/golem/vk"
)

// The DiT's shape (the 14B checkpoints').
const (
	ditWidth   = 5120
	ditHeads   = 40
	ditHeadDim = 128
	ditFFN     = 13824
	ditBlocks  = 40
	ditTDim    = 256
	ditIn      = 36 // the noisy latent, the mask's four, the first frame's latent
	ditOut     = 16
	ditPatchIn = ditIn * 4
	ditPatchK  = 160 // ditPatchIn padded to the products' step of 32
	ditHeadOut = ditOut * 4
	ditTextIn  = 4096
	ditEps     = 1e-6
	ditTheta   = 10000
	// ffnChunk is how many tokens the feed forward takes at a time: its
	// intermediate is 13824 wide.
	ffnChunk = 4096
)

// ropeAxes is how a head's 64 pairs are shared between time, height and
// width (WanModel's EmbedND: d - 4·(d/6), 2·(d/6), 2·(d/6) entries).
var ropeAxes = [3]int{ditHeadDim - 4*(ditHeadDim/6), 2 * (ditHeadDim / 6), 2 * (ditHeadDim / 6)}

// cardBlocks, when not negative, caps the blocks on the card: the tests
// stream the rest at sizes where everything would fit.
var cardBlocks = -1

// product is one linear layer on the machine.
type product struct {
	name string
	// ck is the file the weights are in, when not the DiT's: InfiniteTalk's
	// products come from their own.
	ck *checkpoint
	w  int
	// src, for a block that does not fit on the card, is its weights in
	// system memory, copied into the slot w before the block runs.
	src        int
	streamed   bool
	fp8        bool
	scale      float32
	bias       uint32
	rows, cols int
}

type ditBlock struct {
	sq, sk, sv, so product // self attention
	cq, ck, cv, co product // cross attention
	f0, f2         product // feed forward
	sNormQ, sNormK uint32
	cNormQ, cNormK uint32
	n3w, n3b       uint32 // norm3, the cross attention's affine LayerNorm
	mod            uint32 // six vectors of the width
	// InfiniteTalk's audio cross attention, when the DiT has it (rows of
	// aq not 0): norm_x, an affine LayerNorm, then from each latent frame's
	// tokens to that frame's audio tokens.
	nxw, nxb    uint32
	aq, akv, ao product
}

// DiT is one expert on the card.
type DiT struct {
	k         *vk.K2
	ck        *checkpoint
	talkCk    *checkpoint
	maxTokens int
	loraRank  int // the room t has, in rows of a product

	blocks               [ditBlocks]ditBlock
	patch, text0, text2  product
	time0, time2, tproj  product
	head                 product
	headMod              uint32
	products             map[string]*product
	onCard, inHost       int // blocks
	cardBytes, hostBytes int

	// The arena.
	x, nh, q, kb, vb, att, ffY, ffH, table uint32
	ctx, ctxE, ctxT, tsin, temb, tA, e0    uint32
	patches, out, loraT                    uint32
	// aud and akv, in a talking DiT: the audio tokens, and their keys and
	// values side by side (kv_linear's rows).
	aud, akv uint32

	// Audio, in a talking DiT (OpenTalkDiT), is InfiniteTalk's audio tokens
	// for the next calls: talkTokens rows of talkDim for each latent frame,
	// what AudioProj.Tokens makes. Empty, the call is Wan's.
	Audio []float32
	talk  bool
	// callFrames and callAudio are the call being recorded: its latent
	// frames, and whether its blocks attend to Audio.
	callFrames int
	callAudio  bool
	// ignore names the checkpoint's tensors nothing here runs (Wan 2.1's
	// CLIP branch), whose changes a LoRA may carry: they are passed over.
	ignore []string

	lora *loraState
	// Attn8 runs the self attention in eight bits (vk.K2.WanAttn8): 22%
	// quicker, 1 to 3% off a call.
	Attn8 bool
	// paramAt is where each small tensor sits in the parameters, and base
	// the parameters as the checkpoint has them, which a LoRA's changes to
	// biases and norms are added to.
	paramAt  map[string]paramVec
	base     []float32
	programs map[progKey]*vk.Program
	// timeline, in the profile tests, gets a stamp after each step of a
	// block, named for what it was.
	timeline *vk.Timeline
	// partTimes, when not nil, gets each part's wall time of a call.
	partTimes []time.Duration
	// In Talk profiles, split streamed block time by GPU timestamp ratios.
	copyTimeline *vk.Timeline
	times        map[string]time.Duration
	ropeKey      [3]int
}

type paramVec struct{ at, n int }

type progKey struct {
	part      int // -1 the head, 0..39 a block, 40 the tail, 41 the text
	t, h, w   int
	loraEpoch int
	attn8     bool
	audio     bool
}

// OpenDiT reads an expert for videos of up to maxTokens patches (a latent
// of T × H × W is T·H·W/4 of them). Blocks go on the card while the card has
// room for them and the arena with reserve bytes to spare, and in system
// memory after that.
func OpenDiT(d *vk.Device, path string, maxTokens int, reserve uint64) (*DiT, error) {
	return OpenDiTLoRA(d, path, maxTokens, reserve, LightRank)
}

// LightRank is lightx2v's LoRAs' rank, what an expert keeps room for by
// default.
const LightRank = 64

// OpenDiTLoRA is OpenDiT with room for LoRAs of up to loraRank, all of them
// together (Combine adds the ranks up).
func OpenDiTLoRA(d *vk.Device, path string, maxTokens int, reserve uint64, loraRank int) (*DiT, error) {
	return openDiT(d, path, "", nil, maxTokens, reserve, loraRank, nil)
}

// talkMaxFrames is the most latent frames a talking DiT takes audio for:
// InfiniteTalk's windows are 81 frames, 21 latent ones.
const talkMaxFrames = 32

// OpenTalkDiT reads Wan 2.1 I2V 14B (base, the CLIP branch left out) with
// InfiniteTalk's audio cross attention in every block (talk, the
// checkpoint whose audio_proj OpenAudioProj reads), for videos of up to
// maxTokens patches, with room for LoRAs of up to loraRank as
// OpenDiTLoRA keeps it: they go on with SetLoRA. The calls attend to
// Audio when it is set.
func OpenTalkDiT(d *vk.Device, base, talk string, maxTokens int, reserve uint64, loraRank int) (*DiT, error) {
	return openDiT(d, base, talk, nil, maxTokens, reserve, loraRank, nil)
}

// openDiT is OpenDiTLoRA reading its weights from img, the file read ahead,
// when it is not nil, and InfiniteTalk's from talk when it is not "".
func openDiT(d *vk.Device, path, talk string, img *fileImage, maxTokens int, reserve uint64, loraRank int, nearEnd func()) (*DiT, error) {
	if maxTokens < 1 {
		return nil, fmt.Errorf("wan: a DiT for %d tokens", maxTokens)
	}
	ck, err := openCheckpoint(path)
	if err != nil {
		return nil, err
	}
	m := &DiT{ck: ck, maxTokens: maxTokens, loraRank: max(loraRank, 0), products: map[string]*product{}, programs: map[progKey]*vk.Program{}}
	fail := func(err error) (*DiT, error) {
		m.Close()
		return nil, err
	}
	var tk *checkpoint
	if talk != "" {
		if tk, err = openCheckpoint(talk); err != nil {
			return fail(err)
		}
		m.talkCk, m.talk = tk, true
	}
	if _, e := ck.m.Get("img_emb.proj.1.weight"); e == nil {
		m.ignore = []string{"img_emb.", "cross_attn.k_img.", "cross_attn.v_img.", "cross_attn.norm_k_img."}
	}
	var par params
	m.paramAt = map[string]paramVec{}
	from := ck
	vec := func(name string, n int) uint32 {
		if err != nil {
			return 0
		}
		var v []float32
		if v, err = from.floats(name, n); err != nil {
			return 0
		}
		at := par.add(v)
		m.paramAt[name] = paramVec{int(at), n}
		return at
	}
	// A product's weights are fp8 with a scale, or fp8 alone (Wan 2.1's
	// files: a scale of 1). Wan 2.1's time embeddings and head are float32:
	// the time embeddings go on as fp16 and the head is rounded to fp8, as
	// Kijai's wrapper keeps the one and rounds the other.
	prod := func(name string, rows, cols int) product {
		p := product{name: name, rows: rows, cols: cols, fp8: true, scale: 1}
		if from != ck {
			p.ck = from
		}
		if err != nil {
			return p
		}
		p.bias = vec(name+".bias", rows)
		if err != nil {
			return p
		}
		var t tensors.Tensor
		if t, err = from.get(name+".weight", "", rows, cols); err != nil {
			return p
		}
		if t.DType != "F8_E4M3" && strings.HasPrefix(name, "time_") {
			p.fp8 = false
		}
		if _, e := from.m.Get(name + ".scale_weight"); e == nil {
			p.scale, err = from.scalar(name + ".scale_weight")
		}
		return p
	}
	for i := range m.blocks {
		b := &m.blocks[i]
		pre := fmt.Sprintf("blocks.%d.", i)
		b.sq = prod(pre+"self_attn.q", ditWidth, ditWidth)
		b.sk = prod(pre+"self_attn.k", ditWidth, ditWidth)
		b.sv = prod(pre+"self_attn.v", ditWidth, ditWidth)
		b.so = prod(pre+"self_attn.o", ditWidth, ditWidth)
		b.cq = prod(pre+"cross_attn.q", ditWidth, ditWidth)
		b.ck = prod(pre+"cross_attn.k", ditWidth, ditWidth)
		b.cv = prod(pre+"cross_attn.v", ditWidth, ditWidth)
		b.co = prod(pre+"cross_attn.o", ditWidth, ditWidth)
		b.f0 = prod(pre+"ffn.0", ditFFN, ditWidth)
		b.f2 = prod(pre+"ffn.2", ditWidth, ditFFN)
		b.sNormQ = vec(pre+"self_attn.norm_q.weight", ditWidth)
		b.sNormK = vec(pre+"self_attn.norm_k.weight", ditWidth)
		b.cNormQ = vec(pre+"cross_attn.norm_q.weight", ditWidth)
		b.cNormK = vec(pre+"cross_attn.norm_k.weight", ditWidth)
		b.n3w = vec(pre+"norm3.weight", ditWidth)
		b.n3b = vec(pre+"norm3.bias", ditWidth)
		b.mod = vec(pre+"modulation", 6*ditWidth)
		if tk != nil {
			from = tk
			b.nxw = vec(pre+"norm_x.weight", ditWidth)
			b.nxb = vec(pre+"norm_x.bias", ditWidth)
			b.aq = prod(pre+"audio_cross_attn.q_linear", ditWidth, ditWidth)
			b.akv = prod(pre+"audio_cross_attn.kv_linear", 2*ditWidth, talkDim)
			b.ao = prod(pre+"audio_cross_attn.proj", ditWidth, ditWidth)
			from = ck
		}
	}
	m.text0 = prod("text_embedding.0", ditWidth, ditTextIn)
	m.text2 = prod("text_embedding.2", ditWidth, ditWidth)
	m.time0 = prod("time_embedding.0", ditWidth, ditTDim)
	m.time2 = prod("time_embedding.2", ditWidth, ditWidth)
	m.tproj = prod("time_projection.1", 6*ditWidth, ditWidth)
	m.head = prod("head.head", ditHeadOut, ditWidth)
	m.headMod = vec("head.modulation", 2*ditWidth)
	m.patch = product{name: "patch_embedding", rows: ditWidth, cols: ditPatchK, scale: 1}
	m.patch.bias = vec("patch_embedding.bias", ditWidth)
	if err != nil {
		return fail(err)
	}

	var a arena
	N := maxTokens
	m.layout(&a, N)
	if a.n == 0 {
		return fail(fmt.Errorf("wan: no arena"))
	}
	if uint64(a.n)*4 >= 1<<32 {
		return fail(fmt.Errorf("wan: a DiT arena for %d tokens is %d bytes, past the 4 GiB one storage buffer holds", N, uint64(a.n)*4))
	}
	if m.k, err = vk.NewK2(d, a.n, par.data); err != nil {
		return fail(err)
	}
	m.base = par.data
	m.k.ReserveAttention(max(N, TextLen), ditHeads)
	working := uint64(a.n)*4 + uint64(m.k.KVBytes())

	// The small products and the patch embedding first, on the card. A
	// block that does not fit stays in system memory and is copied into
	// the slots before it runs.
	slots := make([]int, len(m.blocks[0].all()))
	dr, err := newDirectReaderFrom(ck.m, img)
	if err != nil {
		return fail(err)
	}
	defer dr.close()
	readers := map[*checkpoint]*directReader{ck: dr}
	if tk != nil {
		tdr, err := newDirectReader(tk.m)
		if err != nil {
			return fail(err)
		}
		defer tdr.close()
		readers[tk] = tdr
	}
	upload := func(p *product, host bool, slot int) error {
		pc := ck
		if p.ck != nil {
			pc = p.ck
		}
		t, err := pc.get(p.name+".weight", "", p.rows, p.cols)
		if err != nil {
			return err
		}
		raw, err := readers[pc].read(t)
		if err != nil {
			return err
		}
		if t.DType != "F8_E4M3" {
			if raw, err = narrow(t, raw, p.fp8); err != nil {
				return fmt.Errorf("wan: %s: %s: %w", pc.path, p.name, err)
			}
		}
		m.products[p.name] = p
		if host {
			m.hostBytes += len(raw)
			p.src, err = m.k.AddStreamedWeights(raw)
			p.w, p.streamed = slot, true
			return err
		}
		m.cardBytes += len(raw)
		p.w, err = m.k.AddWeights(raw)
		return err
	}
	for _, p := range []*product{&m.text0, &m.text2, &m.time0, &m.time2, &m.tproj, &m.head} {
		if err := upload(p, false, 0); err != nil {
			return fail(err)
		}
	}
	pw, err := ck.get("patch_embedding.weight", "", ditWidth, ditIn, 1, 2, 2)
	if err != nil {
		return fail(err)
	}
	praw := pw.Raw
	if pw.DType != "F16" {
		if praw, err = narrow(pw, pw.Raw, false); err != nil {
			return fail(fmt.Errorf("wan: %s: patch_embedding: %w", ck.path, err))
		}
	}
	padded := make([]byte, ditWidth*ditPatchK*2)
	for r := 0; r < ditWidth; r++ {
		copy(padded[r*ditPatchK*2:], praw[r*ditPatchIn*2:(r+1)*ditPatchIn*2])
	}
	if m.patch.w, err = m.k.AddWeights(padded); err != nil {
		return fail(err)
	}
	m.cardBytes += len(padded)
	blockBytes := 0
	for _, p := range m.blocks[0].all() {
		blockBytes += p.rows * p.cols
	}
	free := d.DeviceLocalFree()
	// The LoRAs go on after the blocks (SetLoRA): their room is kept now,
	// or at rank 192 (lightx2v's and SVI's) their 1.8 GB of A's and B's
	// landed in system memory when the card was full, and a step took 29 s
	// where it takes 19.
	need := working + reserve + uint64(m.cardBytes) + loraBytes(m.loraRank)
	room := 0
	if free > need {
		room = int(free - need)
	}
	if free == 0 { // no budget extension: trust the card is ours
		room = 1 << 62
	}
	if cardBlocks >= 0 {
		room = min(room, cardBlocks*blockBytes+blockBytes)
	}
	// Room for the slots, when not every block fits.
	if room < ditBlocks*blockBytes {
		room -= blockBytes
		for j, p := range m.blocks[0].all() {
			if slots[j], err = m.k.AddSlot(p.rows * p.cols); err != nil {
				return fail(err)
			}
		}
		m.cardBytes += blockBytes
	}
	// Placement and execution follow model order. Only the uploads follow
	// file offsets, so a pending read does not stall unrelated earlier blocks.
	type transfer struct {
		p      *product
		host   bool
		slot   int
		offset int64
	}
	var transfers []transfer
	for i := range m.blocks {
		host := room < blockBytes
		if !host {
			room -= blockBytes
			m.onCard++
		} else {
			m.inHost++
		}
		for j, p := range m.blocks[i].all() {
			pc := ck
			if p.ck != nil {
				pc = p.ck
			}
			t, err := pc.get(p.name+".weight", "F8_E4M3", p.rows, p.cols)
			if err != nil {
				return fail(err)
			}
			// The talk file's tensors after the base's, as it is read
			// after.
			off := pc.m.Offset(t)
			if pc != ck {
				off += 1 << 62
			}
			transfers = append(transfers, transfer{p, host, slots[j], off})
		}
	}
	if img != nil {
		sort.Slice(transfers, func(i, j int) bool { return transfers[i].offset < transfers[j].offset })
	}
	for i, tr := range transfers {
		if nearEnd != nil && i == len(transfers)*9/10 {
			nearEnd()
		}
		if err := upload(tr.p, tr.host, tr.slot); err != nil {
			return fail(err)
		}
	}
	return m, nil
}

// layout places the arena's buffers for N tokens.
func (m *DiT) layout(a *arena, N int) {
	m.nh = a.take(N * ditWidth / 2)
	m.ffH = a.take(ffnChunk * ditFFN / 2)
	m.x = a.take(N * ditWidth)
	m.q = a.take(N * ditWidth)
	m.kb = a.take(max(N, TextLen) * ditWidth)
	m.vb = a.take(max(N, TextLen) * ditWidth)
	m.att = a.take(N * ditWidth)
	m.ffY = a.take(ffnChunk * ditFFN)
	m.table = a.take(N * ditHeadDim)
	m.ctx = a.take(TextLen * ditTextIn)
	m.ctxE = a.take(TextLen * ditWidth)
	m.ctxT = a.take(TextLen * ditWidth)
	m.tsin = a.take(ditTDim)
	m.temb = a.take(ditWidth)
	m.tA = a.take(ditWidth)
	m.e0 = a.take(6 * ditWidth)
	m.patches = a.take(N * ditPatchK)
	m.out = a.take(N * ditHeadOut)
	// t holds a column for each of the prompt's tokens too (the cross
	// attention's k and v): below TextLen tokens, the prompt's columns ran
	// past it.
	m.loraT = a.take(max(N, TextLen) * 3 * max(m.loraRank, 32))
	if m.talk {
		m.aud = a.take(talkMaxFrames * talkTokens * talkDim)
		m.akv = a.take(talkMaxFrames * talkTokens * 2 * ditWidth)
	}
}

// loraBytes is what LoRAs of rank r on every product of every block take
// on the card: A and B in fp16, the stacks padded as SetLoRA pads them.
func loraBytes(r int) uint64 {
	perRank := 8*(ditWidth+ditWidth) + (ditFFN + ditWidth) + (ditWidth + ditFFN)
	return uint64(ditBlocks*perRank*r) * 2
}

// ArenaBytes is what an expert's arena takes for a video of tokens patches
// (T·H·W/4 of a T × H × W latent): it has to stay under the 4 GiB one
// storage buffer holds.
func ArenaBytes(tokens, loraRank int) uint64 { return arenaBytes(tokens, loraRank, false) }

// arenaBytes is ArenaBytes for a talking DiT too, whose arena holds the
// audio tokens and their keys and values besides.
func arenaBytes(tokens, loraRank int, talk bool) uint64 {
	var a arena
	(&DiT{loraRank: loraRank, talk: talk}).layout(&a, tokens)
	return uint64(a.n) * 4
}

// MaxTokens is the most patches an expert's arena holds with LoRAs of
// loraRank in all.
func MaxTokens(loraRank int) int { return maxTokens(loraRank, false) }

// TalkMaxTokens is MaxTokens for a talking DiT (OpenTalkDiT).
func TalkMaxTokens(loraRank int) int { return maxTokens(loraRank, true) }

func maxTokens(loraRank int, talk bool) int {
	lo, hi := 1, 1<<20
	for lo < hi {
		mid := (lo + hi + 1) / 2
		if arenaBytes(mid, loraRank, talk) < 1<<32 {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return lo
}

func (b *ditBlock) all() []*product {
	ps := []*product{&b.sq, &b.sk, &b.sv, &b.so, &b.cq, &b.ck, &b.cv, &b.co, &b.f0, &b.f2}
	if b.aq.rows > 0 {
		ps = append(ps, &b.aq, &b.akv, &b.ao)
	}
	return ps
}

// Placement says how many blocks are on the card and in system memory, and
// their bytes.
func (m *DiT) Placement() (card, host, cardBytes, hostBytes int) {
	return m.onCard, m.inHost, m.cardBytes, m.hostBytes
}

func (m *DiT) mm(r *vk.Recorder, p *product, cols, x, xStride, xHalves, y, yStride, mode, gateA, gateB uint32) {
	mm := vk.K2MM{Outputs: uint32(p.rows), Inputs: uint32(p.cols), Cols: cols, X: x, XStride: xStride,
		Y: y, YStride: yStride, Bias: p.bias, Scale: p.scale, Mode: mode, GateA: gateA, GateB: gateB, XHalves: xHalves}
	m.k.MM(r, p.w, p.fp8, m.withLoRA(r, p, mm))
	m.timeline.Stamp(r, "mm "+p.name[strings.LastIndex(p.name[:max(0, strings.LastIndex(p.name, "."))], ".")+1:])
}

// recordHead records the timestep's vectors and the patches' embedding into x.
func (m *DiT) recordHead(r *vk.Recorder, N uint32) {
	W := uint32(ditWidth)
	m.mm(r, &m.time0, 1, m.tsin, ditTDim, 0, m.tA, W, vk.K2Store, 0, 0)
	m.k.Act(r, vk.K2Act{X: m.tA, XStride: W, N: W, Rows: 1, Op: vk.K2SiLU})
	m.mm(r, &m.time2, 1, m.tA, W, 0, m.temb, W, vk.K2Store, 0, 0)
	m.k.Act(r, vk.K2Act{X: m.tA, XStride: W, Y: m.temb, YStride: W, N: W, Rows: 1, Op: vk.K2Copy})
	m.k.Act(r, vk.K2Act{X: m.tA, XStride: W, N: W, Rows: 1, Op: vk.K2SiLU})
	m.mm(r, &m.tproj, 1, m.tA, W, 0, m.e0, 6*W, vk.K2Store, 0, 0)
	m.mm(r, &m.patch, N, m.patches, ditPatchK, 0, m.x, W, vk.K2Store, 0, 0)
}

// recordText records the prompt's embedding, ctx to ctxE.
func (m *DiT) recordText(r *vk.Recorder) {
	W := uint32(ditWidth)
	m.mm(r, &m.text0, TextLen, m.ctx, ditTextIn, 0, m.ctxT, W, vk.K2Store, 0, 0)
	m.k.Act(r, vk.K2Act{X: m.ctxT, XStride: W, N: W, Rows: TextLen, Op: vk.K2Gelu})
	m.mm(r, &m.text2, TextLen, m.ctxT, W, 0, m.ctxE, W, vk.K2Store, 0, 0)
}

// recordBlock records block i over N tokens.
func (m *DiT) recordBlock(r *vk.Recorder, i int, N uint32) {
	b := &m.blocks[i]
	W := uint32(ditWidth)
	nhH := 2 * m.nh
	modulated := func(scale, shift uint32) {
		m.k.WanNorm(r, vk.K2WanNorm{Src: m.x, SrcStride: W, Dst: nhH, DstStride: W, N: W, Rows: N,
			Weight: vk.K2None, Bias: vk.K2None,
			ScaleA: m.e0 + scale*W, ScaleB: b.mod + scale*W, ShiftA: m.e0 + shift*W, ShiftB: b.mod + shift*W,
			Eps: ditEps, Halves: 1})
		m.timeline.Stamp(r, "norm")
	}
	rms := func(at, rows, w uint32) {
		m.k.WanNorm(r, vk.K2WanNorm{Src: at, SrcStride: W, Dst: at, DstStride: W, N: W, Rows: rows,
			Weight: w, Bias: vk.K2None, ScaleA: vk.K2None, Eps: ditEps, RMS: 1})
		m.timeline.Stamp(r, "rms")
	}
	attn := func(keys uint32) {
		a := vk.K2Attn{Q: m.q, QStride: W, K: m.kb, KStride: W, V: m.vb, VStride: W, O: m.att, OStride: W,
			Queries: N, Keys: keys, Group: 1, Scale: float32(1 / math.Sqrt(ditHeadDim)),
			Heads: ditHeads, Seqs: 1, HeadDim: ditHeadDim}
		// The self attention, the most of a step, in eight bits when asked
		// and the card has them (vk.K2.WanAttn8).
		if m.Attn8 && keys == N && m.k.WanAttn8(r, a) {
			m.timeline.Stamp(r, fmt.Sprintf("attn8 %d keys", keys))
			return
		}
		m.k.Attn(r, vk.K2Attn{Q: m.q, QStride: W, K: m.kb, KStride: W, V: m.vb, VStride: W, O: m.att, OStride: W,
			Queries: N, Keys: keys, Group: 1, Scale: float32(1 / math.Sqrt(ditHeadDim)),
			Heads: ditHeads, Seqs: 1, HeadDim: ditHeadDim})
		m.timeline.Stamp(r, fmt.Sprintf("attn %d keys", keys))
	}

	if b.sq.streamed {
		if m.copyTimeline != nil {
			m.copyTimeline.Reset(r)
			m.copyTimeline.Stamp(r, "start")
		}
		for _, p := range b.all() {
			m.k.CopyWeights(r, p.w, p.src)
		}
		m.copyTimeline.Stamp(r, "copy weights")
		m.timeline.Stamp(r, "copy weights")
	}

	// Self attention.
	modulated(1, 0)
	m.loraStack(r, N, nhH, 1, &b.sq, &b.sk, &b.sv)
	m.mm(r, &b.sq, N, nhH, W, 1, m.q, W, vk.K2Store, 0, 0)
	m.mm(r, &b.sk, N, nhH, W, 1, m.kb, W, vk.K2Store, 0, 0)
	m.mm(r, &b.sv, N, nhH, W, 1, m.vb, W, vk.K2Store, 0, 0)
	rms(m.q, N, b.sNormQ)
	rms(m.kb, N, b.sNormK)
	m.k.Rope(r, vk.K2Rope{X: m.q, Stride: W, Heads: ditHeads, Dim: ditHeadDim, Tokens: N, Table: m.table})
	m.k.Rope(r, vk.K2Rope{X: m.kb, Stride: W, Heads: ditHeads, Dim: ditHeadDim, Tokens: N, Table: m.table})
	m.timeline.Stamp(r, "rope")
	attn(N)
	m.mm(r, &b.so, N, m.att, W, 0, m.x, W, vk.K2GatedAdd, m.e0+2*W, b.mod+2*W)

	// Cross attention, from norm3(x) to the prompt.
	m.k.WanNorm(r, vk.K2WanNorm{Src: m.x, SrcStride: W, Dst: nhH, DstStride: W, N: W, Rows: N,
		Weight: b.n3w, Bias: b.n3b, ScaleA: vk.K2None, Eps: ditEps, Halves: 1})
	m.timeline.Stamp(r, "norm")
	m.mm(r, &b.cq, N, nhH, W, 1, m.q, W, vk.K2Store, 0, 0)
	m.loraStack(r, TextLen, m.ctxE, 0, &b.ck, &b.cv)
	m.mm(r, &b.ck, TextLen, m.ctxE, W, 0, m.kb, W, vk.K2Store, 0, 0)
	m.mm(r, &b.cv, TextLen, m.ctxE, W, 0, m.vb, W, vk.K2Store, 0, 0)
	rms(m.q, N, b.cNormQ)
	rms(m.kb, TextLen, b.cNormK)
	attn(TextLen)
	m.mm(r, &b.co, N, m.att, W, 0, m.x, W, vk.K2Add, 0, 0)

	// InfiniteTalk's audio cross attention (Kijai's wrapper, model.py's
	// block and multitalk.py's SingleStreamAttention, one speaker): from
	// norm_x(x) to the audio tokens, each latent frame's tokens to its own
	// talkTokens, no norm on q or k and no rotation, added at audio_scale 1.
	if m.callAudio {
		frames := uint32(m.callFrames)
		S := N / frames
		A := frames * talkTokens
		m.k.WanNorm(r, vk.K2WanNorm{Src: m.x, SrcStride: W, Dst: nhH, DstStride: W, N: W, Rows: N,
			Weight: b.nxw, Bias: b.nxb, ScaleA: vk.K2None, Eps: ditEps, Halves: 1})
		m.timeline.Stamp(r, "norm")
		m.mm(r, &b.aq, N, nhH, W, 1, m.q, W, vk.K2Store, 0, 0)
		m.mm(r, &b.akv, A, m.aud, talkDim, 0, m.akv, 2*W, vk.K2Store, 0, 0)
		m.k.Attn(r, vk.K2Attn{Q: m.q, QStride: W, QSeq: S * W,
			K: m.akv, KStride: 2 * W, KSeq: talkTokens * 2 * W,
			V: m.akv + W, VStride: 2 * W, VSeq: talkTokens * 2 * W,
			O: m.att, OStride: W, OSeq: S * W,
			Queries: S, Keys: talkTokens, Group: 1, Scale: float32(1 / math.Sqrt(ditHeadDim)),
			Heads: ditHeads, Seqs: int(frames), HeadDim: ditHeadDim})
		m.timeline.Stamp(r, "attn audio")
		m.mm(r, &b.ao, N, m.att, W, 0, m.x, W, vk.K2Add, 0, 0)
	}

	// Feed forward, ffnChunk tokens at a time.
	modulated(4, 3)
	for c0 := uint32(0); c0 < N; c0 += ffnChunk {
		cols := min(ffnChunk, N-c0)
		m.mm(r, &b.f0, cols, nhH+c0*W, W, 1, m.ffY, ditFFN, vk.K2Store, 0, 0)
		m.k.Act(r, vk.K2Act{X: m.ffY, XStride: ditFFN, N: ditFFN, Rows: cols, Op: vk.K2Gelu,
			Dst: 2 * m.ffH, DstStride: ditFFN, Halves: 1})
		m.timeline.Stamp(r, "gelu")
		m.mm(r, &b.f2, cols, 2*m.ffH, ditFFN, 1, m.x+c0*W, W, vk.K2GatedAdd, m.e0+5*W, b.mod+5*W)
	}
}

// recordTail records the last modulated norm and the head, x to out.
func (m *DiT) recordTail(r *vk.Recorder, N uint32) {
	W := uint32(ditWidth)
	m.k.WanNorm(r, vk.K2WanNorm{Src: m.x, SrcStride: W, Dst: 2 * m.nh, DstStride: W, N: W, Rows: N,
		Weight: vk.K2None, Bias: vk.K2None,
		ScaleA: m.temb, ScaleB: m.headMod + W, ShiftA: m.temb, ShiftB: m.headMod,
		Eps: ditEps, Halves: 1})
	m.mm(r, &m.head, N, 2*m.nh, W, 1, m.out, ditHeadOut, vk.K2Store, 0, 0)
}

func (m *DiT) program(key progKey, record func(r *vk.Recorder)) (*vk.Program, error) {
	if p, ok := m.programs[key]; ok {
		return p, nil
	}
	start := time.Now()
	p, err := m.k.Compile(record)
	if err != nil {
		return nil, err
	}
	if m.times != nil {
		m.times["dit compile"] += time.Since(start)
	}
	m.programs[key] = p
	return p, nil
}

// SetText puts the prompt's conditioning, TextLen rows of 4096, on the card
// and embeds it.
func (m *DiT) SetText(cond []float32) error {
	if len(cond) != TextLen*ditTextIn {
		return fmt.Errorf("wan: conditioning of %d values, want %d", len(cond), TextLen*ditTextIn)
	}
	if err := m.k.Write(int(m.ctx), cond); err != nil {
		return err
	}
	p, err := m.program(progKey{part: 41, loraEpoch: m.loraEpoch()}, m.recordText)
	if err != nil {
		return err
	}
	return p.Run()
}

// Call is one call of the expert: x is the 36 channels of a T × H × W
// latent, channel-major, at timestep t (sigma · 1000); the answer is the 16
// channels of the velocity, the same layout. SetText first.
func (m *DiT) Call(x []float32, T, H, W int, t float32) ([]float32, error) {
	if err := m.run(x, T, H, W, t, ditBlocks); err != nil {
		return nil, err
	}
	out, err := m.k.Read(int(m.out), T*H*W/4*ditHeadOut)
	if err != nil {
		return nil, err
	}
	return unpatchify(out, T, H, W), nil
}

// run runs the head and the parts up to last: a block's index, or ditBlocks
// for the whole call.
func (m *DiT) run(x []float32, T, H, W int, t float32, last int) error {
	if H%2 != 0 || W%2 != 0 {
		return fmt.Errorf("wan: a latent of %d × %d, not a whole number of patches", H, W)
	}
	if len(x) != ditIn*T*H*W {
		return fmt.Errorf("wan: %d values for a latent of %d × %d × %d × %d", len(x), ditIn, T, H, W)
	}
	ph, pw := H/2, W/2
	N := T * ph * pw
	if N > m.maxTokens {
		return fmt.Errorf("wan: %d tokens, past the %d this DiT was opened for", N, m.maxTokens)
	}
	if m.ropeKey != [3]int{T, ph, pw} {
		if err := m.k.Write(int(m.table), ropeTable(T, ph, pw)); err != nil {
			return err
		}
		m.ropeKey = [3]int{T, ph, pw}
	}
	if err := m.k.Write(int(m.patches), patchify(x, T, H, W)); err != nil {
		return err
	}
	if err := m.k.Write(int(m.tsin), sinusoid(t)); err != nil {
		return err
	}
	audio := len(m.Audio) > 0
	if audio {
		if !m.talk {
			return fmt.Errorf("wan: audio for a DiT without InfiniteTalk's attention (OpenTalkDiT)")
		}
		if T > talkMaxFrames {
			return fmt.Errorf("wan: audio for %d latent frames, past the %d a talking DiT takes", T, talkMaxFrames)
		}
		if len(m.Audio) != T*talkTokens*talkDim {
			return fmt.Errorf("wan: %d values of audio for %d latent frames, want %d", len(m.Audio), T, T*talkTokens*talkDim)
		}
		if err := m.k.Write(int(m.aud), m.Audio); err != nil {
			return err
		}
	}
	m.callFrames, m.callAudio = T, audio
	n := uint32(N)
	epoch := m.loraEpoch()
	for part := -1; part <= last; part++ {
		key := progKey{part: part, t: T, h: ph, w: pw, loraEpoch: epoch, attn8: m.Attn8, audio: audio}
		p, err := m.program(key, func(r *vk.Recorder) {
			switch {
			case part < 0:
				m.recordHead(r, n)
			case part == ditBlocks:
				m.recordTail(r, n)
			default:
				m.recordBlock(r, part, n)
				if m.blocks[part].sq.streamed {
					m.copyTimeline.Stamp(r, "compute")
				}
			}
		})
		if err != nil {
			return err
		}
		ts := time.Now()
		if err := p.Run(); err != nil {
			return err
		}
		if m.times != nil {
			elapsed := time.Since(ts)
			if part >= 0 && part < ditBlocks && m.blocks[part].sq.streamed {
				spans, err := m.copyTimeline.Spans()
				if err != nil {
					return err
				}
				if len(spans) != 2 || spans[0].Ticks+spans[1].Ticks == 0 {
					return fmt.Errorf("invalid DiT copy timestamps: %v", spans)
				}
				copied := time.Duration(float64(elapsed) * float64(spans[0].Ticks) / float64(spans[0].Ticks+spans[1].Ticks))
				m.times["dit copy"] += copied
				elapsed -= copied
			}
			m.times["dit compute"] += elapsed
		}
		if m.partTimes != nil {
			m.partTimes = append(m.partTimes, time.Since(ts))
		}
	}
	return nil
}

// patchify cuts a C × T × H × W latent into tokens (time, then rows, then
// columns) of C·2·2 values in Conv3d's weight order, padded to ditPatchK.
func patchify(x []float32, T, H, W int) []float32 {
	ph, pw := H/2, W/2
	out := make([]float32, T*ph*pw*ditPatchK)
	plane := T * H * W
	for t := 0; t < T; t++ {
		for i := 0; i < ph; i++ {
			for j := 0; j < pw; j++ {
				tok := (t*ph+i)*pw + j
				row := out[tok*ditPatchK:]
				for c := 0; c < ditIn; c++ {
					base := c*plane + t*H*W
					row[c*4+0] = x[base+(2*i)*W+2*j]
					row[c*4+1] = x[base+(2*i)*W+2*j+1]
					row[c*4+2] = x[base+(2*i+1)*W+2*j]
					row[c*4+3] = x[base+(2*i+1)*W+2*j+1]
				}
			}
		}
	}
	return out
}

// unpatchify puts the head's answer, a token's 2·2·16 values (row in the
// patch, column, then channel), back into a 16 × T × H × W latent.
func unpatchify(p []float32, T, H, W int) []float32 {
	ph, pw := H/2, W/2
	out := make([]float32, ditOut*T*H*W)
	plane := T * H * W
	for t := 0; t < T; t++ {
		for i := 0; i < ph; i++ {
			for j := 0; j < pw; j++ {
				row := p[((t*ph+i)*pw+j)*ditHeadOut:]
				for q := 0; q < 2; q++ {
					for s := 0; s < 2; s++ {
						for c := 0; c < ditOut; c++ {
							out[c*plane+t*H*W+(2*i+q)*W+2*j+s] = row[(q*2+s)*ditOut+c]
						}
					}
				}
			}
		}
	}
	return out
}

// sinusoid is sinusoidal_embedding_1d(256, t) as torch computes it in
// float32: the frequencies 10000^(-i/128), cosines then sines.
func sinusoid(t float32) []float32 {
	half := ditTDim / 2
	out := make([]float32, ditTDim)
	for i := 0; i < half; i++ {
		f := float32(math.Pow(10000, -float64(float32(i)/float32(half))))
		a := float64(t * f)
		out[i] = float32(math.Cos(a))
		out[half+i] = float32(math.Sin(a))
	}
	return out
}

// ropeTable is a token's 64 cosines then 64 sines, for every token in
// patch order, the pairs shared between time, height and width as EmbedND
// shares them: in float64, as comfy's rope computes them, then rounded.
func ropeTable(T, ph, pw int) []float32 {
	out := make([]float32, T*ph*pw*ditHeadDim)
	half := ditHeadDim / 2
	var omega []float64
	for _, d := range ropeAxes {
		for i := 0; i < d/2; i++ {
			s := float64(i) * (float64(d-2) / float64(d)) / float64(d/2-1)
			omega = append(omega, 1/math.Pow(ditTheta, s))
		}
	}
	for t := 0; t < T; t++ {
		for i := 0; i < ph; i++ {
			for j := 0; j < pw; j++ {
				row := out[((t*ph+i)*pw+j)*ditHeadDim:]
				pos := [3]float64{float64(t), float64(i), float64(j)}
				k := 0
				for ax, d := range ropeAxes {
					for n := 0; n < d/2; n++ {
						a := pos[ax] * omega[k]
						row[k] = float32(math.Cos(a))
						row[half+k] = float32(math.Sin(a))
						k++
					}
				}
			}
		}
	}
	return out
}

// forget closes every recorded program.
func (m *DiT) forget() {
	for _, p := range m.programs {
		p.Close()
	}
	m.programs = map[progKey]*vk.Program{}
}

// Trim gives the arena back to the card.
func (m *DiT) Trim() {
	m.forget()
	m.ropeKey = [3]int{}
	if m.k != nil {
		m.k.FreeArena()
	}
}

// Close frees the card and the checkpoint.
func (m *DiT) Close() {
	m.forget()
	m.copyTimeline.Close()
	if m.k != nil {
		m.k.Close()
		m.k = nil
	}
	if m.ck != nil {
		m.ck.close()
		m.ck = nil
	}
	if m.talkCk != nil {
		m.talkCk.close()
		m.talkCk = nil
	}
}

var _ = binary.LittleEndian
var _ tensors.Tensor
