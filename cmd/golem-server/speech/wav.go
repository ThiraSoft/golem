package speech

import (
	"encoding/binary"
	"math"
)

// wavHeaderSize is the canonical RIFF/WAVE header for PCM.
const wavHeaderSize = 44

// PCM16 turns samples in [-1, 1] into signed 16-bit little-endian PCM,
// clipping what lies outside.
func PCM16(samples []float32) []byte {
	out := make([]byte, 2*len(samples))
	for i, s := range samples {
		v := math.Round(float64(s) * 32768)
		v = max(-32768, min(32767, v))
		binary.LittleEndian.PutUint16(out[2*i:], uint16(int16(v)))
	}
	return out
}

// WrapWAV puts a complete WAV header, real sizes filled in, in front of
// 16-bit mono PCM. Written by hand rather than asked of ffmpeg: on a pipe
// ffmpeg cannot go back to write the sizes, and strict decoders, the
// browsers' decodeAudioData among them, refuse the placeholder.
func WrapWAV(pcm []byte, rate int) []byte {
	const channels, bits = 1, 16
	const align = channels * bits / 8
	out := make([]byte, wavHeaderSize, wavHeaderSize+len(pcm))
	copy(out[0:], "RIFF")
	binary.LittleEndian.PutUint32(out[4:], uint32(36+len(pcm)))
	copy(out[8:], "WAVE")
	copy(out[12:], "fmt ")
	binary.LittleEndian.PutUint32(out[16:], 16)
	binary.LittleEndian.PutUint16(out[20:], 1) // integer PCM
	binary.LittleEndian.PutUint16(out[22:], channels)
	binary.LittleEndian.PutUint32(out[24:], uint32(rate))
	binary.LittleEndian.PutUint32(out[28:], uint32(rate*align))
	binary.LittleEndian.PutUint16(out[32:], align)
	binary.LittleEndian.PutUint16(out[34:], bits)
	copy(out[36:], "data")
	binary.LittleEndian.PutUint32(out[40:], uint32(len(pcm)))
	return append(out, pcm...)
}

// StreamingWAVHeader is the header of a WAV whose length is not known yet,
// for audio sent as it is made. Tolerant decoders read to the end of the
// stream, strict ones refuse; a client that wants a clean stream asks for
// pcm and reads the rate from X-Sample-Rate.
func StreamingWAVHeader(rate int) []byte {
	h := WrapWAV(nil, rate)
	binary.LittleEndian.PutUint32(h[4:], 0xFFFFFFFF)
	binary.LittleEndian.PutUint32(h[40:], 0xFFFFFFFF)
	return h
}
