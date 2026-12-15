package qwen3tts

import "context"

// decoderWarmup is how many of the reference's last frames the decoder reads
// before the first drawn one, its samples thrown away: the reference decodes
// its last two seconds ahead of the text for the same reason, so that the
// first syllable starts from the voice rather than from silence.
const decoderWarmup = 24

// Speak draws text in v's voice and hands the samples to out, 1920 a frame,
// as soon as each frame is drawn and decoded; an error from out stops it. It
// returns the frames drawn and whether the cap, not the model, ended them.
//
// The decoder runs beside the talker rather than after it: frame i is
// decoded while frame i+1 is drawn. A frame the decoder has not taken yet
// waits in a queue; the queue is the only thing the two share.
func (m *Model) Speak(ctx context.Context, text string, v *Voice, s Settings, out func([]float32) error) (int, bool, error) {
	stream := m.codec.Decoder.NewStream()
	if _, err := stream.Push(v.Codes[max(0, len(v.Codes)-decoderWarmup):]); err != nil {
		return 0, false, err
	}

	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	queue := make(chan [Groups]int32, 256)
	done := make(chan error, 1)
	go func() {
		var err error
		for codes := range queue {
			// After an error or a cancellation the rest is drained, not
			// decoded: the talker must never block on a full queue, and
			// nobody is listening any more.
			if err != nil || ctx.Err() != nil {
				continue
			}
			batch := [][Groups]int32{codes}
			// Whatever else is already waiting goes in the same call.
			for more := true; more; {
				select {
				case c, ok := <-queue:
					if !ok {
						more = false
						break
					}
					batch = append(batch, c)
				default:
					more = false
				}
			}
			var pcm []float32
			if pcm, err = stream.Push(batch); err == nil {
				err = out(pcm)
			}
			if err != nil {
				cancel()
			}
		}
		done <- err
	}()
	frames, capped, err := m.Generate(ctx, text, v, s, func(codes [Groups]int32) error {
		queue <- codes
		return nil
	})
	close(queue)
	if decErr := <-done; decErr != nil {
		return frames, capped, decErr
	}
	return frames, capped, err
}
