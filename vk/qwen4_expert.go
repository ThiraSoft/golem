package vk

import (
	"container/list"
	_ "embed"
	"fmt"
	"github.com/ThiraSoft/golem/nn"
	"unsafe"
)

//go:generate glslc -O --target-env=vulkan1.1 shaders/qwen4_expert.comp -o shaders/qwen4_expert.spv
//go:embed shaders/qwen4_expert.spv
var qwen4ExpertShader []byte

type expertSlot struct {
	id      int
	weights *Buffer
	set     *Set
}
type expertDispatch struct{ Gate, Up, Down, UpOffset, DownOffset, Phase uint32 }

// Qwen4Experts retains recently routed experts in device-local memory.
type Qwen4Experts struct {
	d                  *Device
	pipeline           *Pipeline
	input, act, output *Buffer
	slots              map[int]*list.Element
	lru                list.List
	capacity           int
}

const expertSlotBytes = 3 * 2048 * 512 / 256 * 210

func NewQwen4Experts(d *Device) (*Qwen4Experts, error) {
	// A driver without VK_EXT_memory_budget cannot report free bytes.
	// One reusable slot still provides streaming on those devices.
	capacity := 1
	if d.budget {
		free := d.DeviceLocalFree()
		reserve := min(free/4, uint64(1<<30))
		capacity = min(1024, int((free-reserve)/expertSlotBytes))
		if capacity == 0 {
			return nil, fmt.Errorf("vk: a Qwen4 expert needs %d bytes, device reports %d free", expertSlotBytes, free)
		}
	}
	e := &Qwen4Experts{d: d, slots: make(map[int]*list.Element), capacity: capacity}
	var err error
	if e.pipeline, err = d.NewPipeline(qwen4ExpertShader, 4, 24); err == nil {
		e.input, err = d.Host(2048*4, bufferUsageStorage)
	}
	if err == nil {
		e.act, err = d.Local(512*4, bufferUsageStorage)
	}
	if err == nil {
		e.output, err = d.Readback(2048*4, bufferUsageStorage)
	}
	if err != nil {
		e.Close()
		return nil, err
	}
	return e, nil
}
func (e *Qwen4Experts) Close() {
	for el := e.lru.Front(); el != nil; el = el.Next() {
		s := el.Value.(*expertSlot)
		s.set.Close()
		s.weights.Close()
	}
	for _, b := range []*Buffer{e.input, e.act, e.output} {
		if b != nil {
			b.Close()
		}
	}
	if e.pipeline != nil {
		e.pipeline.Close()
	}
}
func (e *Qwen4Experts) slot(id int, matrices [3]nn.Matrix) (*expertSlot, error) {
	if el := e.slots[id]; el != nil {
		e.lru.MoveToFront(el)
		return el.Value.(*expertSlot), nil
	}
	var s *expertSlot
	if e.lru.Len() >= e.capacity {
		el := e.lru.Back()
		s = el.Value.(*expertSlot)
		delete(e.slots, s.id)
		e.lru.Remove(el)
	} else {
		w, err := e.d.Local(expertSlotBytes, bufferUsageStorage|bufferUsageTransferDst)
		if err != nil {
			return nil, err
		}
		set, err := e.pipeline.NewSet([]*Buffer{w, e.input, e.act, e.output})
		if err != nil {
			w.Close()
			return nil, err
		}
		s = &expertSlot{weights: w, set: set}
	}
	off := 0
	for _, m := range matrices {
		if err := e.d.CopyInto(s.weights, off, m.Data); err != nil {
			s.set.Close()
			s.weights.Close()
			return nil, err
		}
		off += len(m.Data)
	}
	s.id = id
	e.slots[id] = e.lru.PushFront(s)
	return s, nil
}
func expertType(q nn.Quant) uint32 {
	switch q {
	case nn.IQ4_XS:
		return 23
	case nn.Q4_K:
		return 12
	case nn.Q5_K:
		return 13
	case nn.Q6_K:
		return 14
	}
	return 0
}
func (e *Qwen4Experts) Forward(id int, gate, up, down nn.Matrix, x, out []float32) error {
	p := expertDispatch{Gate: expertType(gate.Quant), Up: expertType(up.Quant), Down: expertType(down.Quant), UpOffset: uint32(len(gate.Data)), DownOffset: uint32(len(gate.Data) + len(up.Data))}
	if p.Gate*p.Up*p.Down == 0 {
		return fmt.Errorf("vk: unsupported Qwen4 expert formats %s/%s/%s", gate.Quant, up.Quant, down.Quant)
	}
	s, err := e.slot(id, [3]nn.Matrix{gate, up, down})
	if err != nil {
		return err
	}
	copy(e.input.Floats(), x)
	err = e.d.Submit(func(r *Recorder) {
		r.Dispatch(s.set, 512, unsafe.Pointer(&p))
		r.Barrier()
		p.Phase = 1
		r.Dispatch(s.set, 2048, unsafe.Pointer(&p))
	})
	if err == nil {
		copy(out, e.output.Floats())
	}
	return err
}
