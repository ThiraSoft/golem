package wan

// Writing frames out as an H.264 MP4, through ffmpeg: golem has no video
// encoder of its own, and the frames are the whole of what it hands over.

import (
	"fmt"
	"image"
	"io"
	"os/exec"
)

// MP4 is an ffmpeg encoding frames into a file as they come.
type MP4 struct {
	cmd *exec.Cmd
	in  io.WriteCloser
	buf []byte
}

// NewMP4 starts ffmpeg writing width × height frames at fps to path.
func NewMP4(path string, width, height, fps int) (*MP4, error) {
	cmd := exec.Command("ffmpeg", "-loglevel", "error", "-y",
		"-f", "rawvideo", "-pix_fmt", "rgb24", "-s", fmt.Sprintf("%dx%d", width, height), "-r", fmt.Sprint(fps), "-i", "-",
		"-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium", "-movflags", "+faststart", path)
	in, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("wan: ffmpeg: %w", err)
	}
	return &MP4{cmd: cmd, in: in, buf: make([]byte, 3*width*height)}, nil
}

// Write adds a frame.
func (m *MP4) Write(f *image.NRGBA) error {
	n := f.Rect.Dx() * f.Rect.Dy()
	if 3*n != len(m.buf) {
		return fmt.Errorf("wan: a frame of %d pixels for a video of %d", n, len(m.buf)/3)
	}
	for i := 0; i < n; i++ {
		m.buf[3*i], m.buf[3*i+1], m.buf[3*i+2] = f.Pix[4*i], f.Pix[4*i+1], f.Pix[4*i+2]
	}
	_, err := m.in.Write(m.buf)
	return err
}

// Close finishes the file.
func (m *MP4) Close() error {
	m.in.Close()
	if err := m.cmd.Wait(); err != nil {
		return fmt.Errorf("wan: ffmpeg: %w", err)
	}
	return nil
}
