package wav

import (
	"bytes"
	"math"
	"runtime"
	"testing"
)

// What Write produces, Read must give back. It is the only round trip the
// package owes anyone.
func TestRoundTrip(t *testing.T) {
	want := make([]float32, 480)
	for i := range want {
		want[i] = float32(math.Sin(float64(i) * 0.05))
	}

	var buf bytes.Buffer
	if err := Write(&buf, want, 24000); err != nil {
		t.Fatal(err)
	}
	got, rate, err := Read(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if rate != 24000 {
		t.Errorf("rate = %d, want 24000", rate)
	}
	if len(got) != len(want) {
		t.Fatalf("%d samples, want %d", len(got), len(want))
	}
	// Sixteen-bit quantization is the whole of the loss, and it is worth two
	// steps rather than one: Write scales by 32767 and truncates toward zero,
	// Read divides by 32768, which is the range an int16 actually spans. Half a
	// step for the truncation, and up to one more for the two scales not being
	// the same number.
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > 2.0/32768 {
			t.Fatalf("sample %d: %v, want %v (gap %v)", i, got[i], want[i], d)
		}
	}
}

func TestReadRejectsWhatIsNotAWav(t *testing.T) {
	if _, _, err := Read(bytes.NewReader([]byte("this is not a wav file at all"))); err == nil {
		t.Fatal("expected an error")
	}
}

// A chunk the file did not need — the "LIST" some editors write — must be
// stepped over, not read as samples.
func TestReadSkipsUnknownChunks(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, []float32{0.5, -0.5}, 24000); err != nil {
		t.Fatal(err)
	}
	raw := buf.Bytes()
	// Splice a LIST chunk between the format and the data chunks. The header
	// Write produces is fixed: 12 bytes of RIFF, then 24 of "fmt ".
	const cut = 36
	extra := append([]byte("LIST"), 4, 0, 0, 0, 'I', 'N', 'F', 'O')
	spliced := append(append(append([]byte{}, raw[:cut]...), extra...), raw[cut:]...)

	got, _, err := Read(bytes.NewReader(spliced))
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 2 {
		t.Fatalf("%d samples, want 2", len(got))
	}
}

// header writes a 16-bit mono WAV header whose data chunk claims size bytes.
func header(rate int, size uint32) []byte {
	var buf bytes.Buffer
	Write(&buf, nil, rate)
	h := buf.Bytes()[:44]
	h[40], h[41], h[42], h[43] = byte(size), byte(size>>8), byte(size>>16), byte(size>>24)
	return h
}

func allocated(f func()) uint64 {
	var a, b runtime.MemStats
	runtime.GC()
	runtime.ReadMemStats(&a)
	f()
	runtime.ReadMemStats(&b)
	return b.TotalAlloc - a.TotalAlloc
}

// A header is a claim, not a size to allocate: a file of a few bytes that
// says it carries two gigabytes is refused without reserving them.
func TestReadDoesNotTrustTheDataSize(t *testing.T) {
	file := append(header(24000, 0x7FFFFFF0), make([]byte, 100)...)
	var err error
	if n := allocated(func() { _, _, err = Read(bytes.NewReader(file)) }); n > 1<<20 {
		t.Errorf("%d bytes allocated for a 144-byte file", n)
	}
	if err == nil {
		t.Error("a file shorter than its data chunk was accepted")
	}
}

// A WAV written as a stream does not know its length and says 0xFFFFFFFF:
// what follows the header is the data.
func TestReadTakesAStreamedWAV(t *testing.T) {
	file := append(header(24000, 0xFFFFFFFF), make([]byte, 100)...)
	var got []float32
	var err error
	if n := allocated(func() { got, _, err = Read(bytes.NewReader(file)) }); n > 1<<20 {
		t.Errorf("%d bytes allocated", n)
	}
	if err != nil || len(got) != 50 {
		t.Errorf("%d samples, %v", len(got), err)
	}
}
