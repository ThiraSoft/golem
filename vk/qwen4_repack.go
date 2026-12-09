package vk

// The expert cache's misses are laid out on the card: the host reads the
// file's bytes into the staging and shaders/moe_repack.comp writes the card's
// layout into the slot. On a wide pass the host-side layout was half the
// prefill's host time.

import (
	"bytes"
	_ "embed"
	"fmt"
	"sort"
	"sync"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O -DQ4K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_repack.comp -o shaders/moe_repack_q4k.spv
//go:generate glslc -O -DQ5K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_repack.comp -o shaders/moe_repack_q5k.spv
//go:generate glslc -O -DQ6K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_repack.comp -o shaders/moe_repack_q6k.spv
//go:generate glslc -O -DIQ4XS --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_repack.comp -o shaders/moe_repack_iq4xs.spv

//go:embed shaders/moe_repack_q4k.spv
var moeRepackQ4KSPIRV []byte

//go:embed shaders/moe_repack_q5k.spv
var moeRepackQ5KSPIRV []byte

//go:embed shaders/moe_repack_q6k.spv
var moeRepackQ6KSPIRV []byte

//go:embed shaders/moe_repack_iq4xs.spv
var moeRepackIQ4XSSPIRV []byte

// repackPush is shaders/moe_repack.comp's.
type repackPush struct {
	SrcWords, DstWords uint32
	NSB, Rows          uint32
	Groups             uint32
}

// repackers holds one pipeline a format, built the first time it is wanted.
type repackers struct {
	d     *Device
	pipes map[nn.Quant]*Pipeline
}

func newRepackers(d *Device) *repackers { return &repackers{d: d, pipes: map[nn.Quant]*Pipeline{}} }

// get is the format's repacker, or nil when the card does not lay that format
// out and the host must.
func (r *repackers) get(q nn.Quant, rows, cols int) (*Pipeline, error) {
	var code []byte
	switch q {
	case nn.Q4_K:
		code = moeRepackQ4KSPIRV
	case nn.Q5_K:
		code = moeRepackQ5KSPIRV
	case nn.Q6_K:
		// The kernel writes two rows' magnitudes as one word, so a row needs
		// an even count of superblocks.
		if (cols/nn.SuperBlock)%2 != 0 {
			return nil, nil
		}
		code = moeRepackQ6KSPIRV
	case nn.IQ4_XS:
		code = moeRepackIQ4XSSPIRV
	default:
		return nil, nil
	}
	if cols%nn.SuperBlock != 0 {
		return nil, nil
	}
	if pipe := r.pipes[q]; pipe != nil {
		return pipe, nil
	}
	pipe, err := r.d.NewPipeline(code, 3, uint32(unsafe.Sizeof(repackPush{})))
	if err != nil {
		return nil, fmt.Errorf("vk: the %s repacker: %w", q, err)
	}
	r.pipes[q] = pipe
	return pipe, nil
}

func (r *repackers) Close() {
	for _, pipe := range r.pipes {
		pipe.Close()
	}
}

// push is the repack of one of src's experts.
func (e expertSource) push() (repackPush, uint32) {
	nsb := e.cols / nn.SuperBlock
	groups := (e.rows*nsb + 63) / 64
	return repackPush{
		SrcWords: uint32(e.fileBytes / 4), DstWords: uint32(e.cardBytes / 4),
		NSB: uint32(nsb), Rows: uint32(e.rows), Groups: uint32(groups),
	}, uint32(groups)
}

// readChunk is how much one read takes: large enough that a wide pass, which
// wants most of a block, reads it in long runs, small enough that eight
// readers share it.
const readChunk = 4 << 20

// readRaw reads the file's bytes of the given experts, sorted, into the
// staging, expert n of the list at n*fileBytes. Consecutive experts are one
// read, cut into chunks that run side by side.
func readRaw(srcs []expertSource, stagings [][]byte, misses []int) error {
	type job struct {
		k        int
		from, to int // bytes in the staging
		at       int64
	}
	var jobs []job
	for k, src := range srcs {
		for n := 0; n < len(misses); {
			m := n + 1
			for m < len(misses) && misses[m] == misses[m-1]+1 {
				m++
			}
			from, to := n*src.fileBytes, m*src.fileBytes
			at := int64(misses[n] * src.fileBytes)
			for c := from; c < to; c += readChunk {
				end := min(to, c+readChunk)
				jobs = append(jobs, job{k, c, end, at + int64(c-from)})
			}
			n = m
		}
	}
	work := make(chan job)
	var wg sync.WaitGroup
	var once sync.Once
	var first error
	for range min(8, len(jobs)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range work {
				src := srcs[j.k]
				dst := stagings[j.k][j.from:j.to]
				var err error
				if src.file.File != nil {
					_, err = src.file.File.ReadAt(dst, src.file.Offset+j.at)
				} else {
					copy(dst, src.data[j.at:])
				}
				if err != nil {
					once.Do(func() { first = err })
				}
			}
		}()
	}
	for _, j := range jobs {
		work <- j
	}
	close(work)
	wg.Wait()
	return first
}

// sortMisses puts the misses in expert order with their destinations, so
// that the reads run long; the fills list follows.
func sortMisses(misses []int, dests []int32) {
	idx := make([]int, len(misses))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return misses[idx[a]] < misses[idx[b]] })
	m2 := make([]int, len(misses))
	d2 := make([]int32, len(dests))
	for i, j := range idx {
		m2[i], d2[i] = misses[j], dests[j]
	}
	copy(misses, m2)
	copy(dests, d2)
}

// CheckQwen4Slots reads back the first `blocks` cached blocks' slots and
// holds each to the expert the host believes is there, laid out by the host.
// It is for tests: the cache is filled by three paths (a narrow miss, a wide
// pass's arena, a fresh slot), and a slot holding the wrong expert would only
// show as a slightly worse answer.
func (p *QwenPipeline) CheckQwen4Slots(blocks int) (checked int, err error) {
	q := p.q4
	for _, i := range p.cuts() {
		if blocks == 0 {
			break
		}
		blocks--
		b := q.ffn[i]
		for k := range b.src {
			back, err := p.d.Readback(b.pools[k].Size(), bufferUsageStorage|bufferUsageTransferDst)
			if err != nil {
				return checked, err
			}
			prog, err := p.d.Compile(func(r *Recorder) { r.Copy(back, 0, b.pools[k], b.pools[k].Size()) })
			if err != nil {
				back.Close()
				return checked, err
			}
			err = prog.Run()
			prog.Close()
			if err != nil {
				back.Close()
				return checked, err
			}
			got := back.Bytes()
			for sl, e := range b.holds {
				if e < 0 {
					continue
				}
				want, err := b.src[k].layout(e)
				if err != nil {
					back.Close()
					return checked, err
				}
				n := b.src[k].cardBytes
				if !bytes.Equal(got[sl*n:(sl+1)*n], want) {
					back.Close()
					return checked, fmt.Errorf("vk: block %d stack %d slot %d does not hold expert %d", i, k, sl, e)
				}
				checked++
			}
			back.Close()
		}
	}
	return checked, nil
}
