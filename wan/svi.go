package wan

// Stable Video Infinity 2.0 Pro (github.com/vita-epfl/Stable-Video-Infinity,
// branch svi_wan22): a pair of LoRAs trained to go on from a clip instead of
// starting from one frame. Its conditioning, as wan_video_svi_pro.py and
// KJNodes' WanImageToVideoSVIPro build it:
//
//   - latent frame 0 is the anchor, the first frame of the whole video
//     through the VAE, the only frame the mask marks known (1);
//   - going on from a clip, the next latent frames are that clip's last
//     ones as the sampler left them, before decoding: no decode and encode
//     between clips, marked to make (0);
//   - zeros after, in the model's normalised latent space (KJNodes takes
//     process_out of zeros, which the model's process_in turns back to 0;
//     DiffSynth's latents are normalised already), not grey frames encoded.
//
// The new clip's first 1 + 4·motion frames are the anchor and the old clip's
// last frames remade: Generate does not emit them.

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
)

// Latent is what a clip hands on to the next: the anchor's latent frame and
// the last latent frames of the clip, normalised (process_latent_in), each a
// 16-channel plane of H × W.
type Latent struct {
	T, H, W int
	// Anchor is 16 × H × W: the latent of the video's first frame. Nil when
	// the clip was made from frames to go on from (Context).
	Anchor []float32
	// Frames is 16 × T × H × W, channel by channel as the sampler holds it.
	Frames []float32
}

// KeepLatents is how many of a clip's last latent frames Latent keeps.
const KeepLatents = 4

// DefaultMotionLatents is how many of them the next clip is given, SVI's
// default (num_motion_latent).
const DefaultMotionLatents = 1

// SVI's lightx2v strengths, high-noise expert then low-noise: the SVI
// repository's advice (docs/svi/comfyui.md, 10 Dec 2025) is 0.5 on the
// high-noise expert, which makes the large motions, and 1 on the low.
var SVILight = [2]float32{0.5, 1}

// keepLatent is the last k latent frames of x (16 × T × h × w) and anchor.
func keepLatent(x, anchor []float32, T, h, w, k int) *Latent {
	k = min(k, T)
	l := &Latent{T: k, H: h, W: w, Frames: make([]float32, 16*k*h*w)}
	if anchor != nil {
		l.Anchor = append([]float32(nil), anchor[:16*h*w]...)
	}
	hw := h * w
	for c := 0; c < 16; c++ {
		copy(l.Frames[c*k*hw:(c+1)*k*hw], x[(c*T+T-k)*hw:(c+1)*T*hw])
	}
	return l
}

// motion is the last m latent frames, 16 × m × H × W.
func (l *Latent) motion(m int) []float32 {
	hw := l.H * l.W
	out := make([]float32, 16*m*hw)
	for c := 0; c < 16; c++ {
		copy(out[c*m*hw:(c+1)*m*hw], l.Frames[(c*l.T+l.T-m)*hw:(c+1)*l.T*hw])
	}
	return out
}

// sviCond fills the conditioning's mask (channels 16 to 19) and its latent
// (20 to 35) the way SVI does: the anchor at 0, known; motion, m latent
// frames, at 1 to m; zeros after. cond is 36 × T × h × w.
func sviCond(cond, anchor, motion []float32, m, T, h, w int) {
	hw := h * w
	plane := T * hw
	for c := 16; c < 36; c++ {
		clear(cond[c*plane : (c+1)*plane])
	}
	for c := 0; c < 4; c++ {
		for i := 0; i < hw; i++ {
			cond[(16+c)*plane+i] = 1
		}
	}
	for c := 0; c < 16; c++ {
		dst := cond[(20+c)*plane:]
		copy(dst[:hw], anchor[c*hw:(c+1)*hw])
		if m > 0 {
			copy(dst[hw:(1+m)*hw], motion[c*m*hw:(c+1)*m*hw])
		}
	}
}

var latentMagic = []byte("WANLAT1\n")

// MarshalBinary is the latent as a file: a magic, T, H, W and whether there
// is an anchor as four little-endian uint32, then the anchor and the frames
// as little-endian float32.
func (l *Latent) MarshalBinary() ([]byte, error) {
	var b bytes.Buffer
	b.Write(latentMagic)
	has := uint32(0)
	if l.Anchor != nil {
		has = 1
	}
	for _, v := range []uint32{uint32(l.T), uint32(l.H), uint32(l.W), has} {
		binary.Write(&b, binary.LittleEndian, v)
	}
	put := func(xs []float32) {
		buf := make([]byte, 4*len(xs))
		for i, v := range xs {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		b.Write(buf)
	}
	if l.Anchor != nil {
		put(l.Anchor)
	}
	put(l.Frames)
	return b.Bytes(), nil
}

// UnmarshalBinary reads what MarshalBinary writes.
func (l *Latent) UnmarshalBinary(data []byte) error {
	r := bytes.NewReader(data)
	magic := make([]byte, len(latentMagic))
	if _, err := io.ReadFull(r, magic); err != nil || !bytes.Equal(magic, latentMagic) {
		return fmt.Errorf("wan: not a latent golem wrote")
	}
	var head [4]uint32
	if err := binary.Read(r, binary.LittleEndian, &head); err != nil {
		return fmt.Errorf("wan: latent: %w", err)
	}
	T, H, W := int(head[0]), int(head[1]), int(head[2])
	if T < 1 || T > 64 || H < 1 || W < 1 || H*W > 1280*720/64 || head[3] > 1 {
		return fmt.Errorf("wan: a latent of %d × %d × %d", T, H, W)
	}
	n := 16 * T * H * W
	if head[3] == 1 {
		n += 16 * H * W
	}
	if r.Len() != 4*n {
		return fmt.Errorf("wan: a latent of %d × %d × %d is %d bytes, not %d", T, H, W, 4*n, r.Len())
	}
	rest := data[len(data)-4*n:]
	xs := make([]float32, n)
	for i := range xs {
		xs[i] = math.Float32frombits(binary.LittleEndian.Uint32(rest[4*i:]))
	}
	*l = Latent{T: T, H: H, W: W}
	if head[3] == 1 {
		l.Anchor, xs = xs[:16*H*W], xs[16*H*W:]
	}
	l.Frames = xs
	return nil
}
