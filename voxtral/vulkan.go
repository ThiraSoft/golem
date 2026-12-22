package voxtral

import "github.com/ThiraSoft/golem/vk"

// UseVulkan puts both transformers and the logit head on a Vulkan device. The
// spectrogram, the convolutions and the projector stay on the processor,
// where they are a millisecond a step. It fails rather than leaving half the
// model behind, and comes before the first Stream.
func (m *Model) UseVulkan() error {
	if m.dev != nil {
		return nil
	}
	d, err := vk.Open()
	if err != nil {
		return err
	}
	m.dev = d // Close gives it back whatever happens below
	m.encoder.UseDevice(d)
	m.decoder.UseDevice(d)
	if err := m.encoder.UseVulkanStack(); err != nil {
		return err
	}
	if err := m.decoder.UseVulkanStack(); err != nil {
		return err
	}
	// Four frames a pass over a window of 750, and one step or a few over the
	// whole conversation: short passes that look far back.
	if err := m.encoder.UseSplitDecode(); err != nil {
		return err
	}
	if err := m.decoder.UseSplitDecode(); err != nil {
		return err
	}
	return m.decoder.UseVulkanHead()
}

// Vulkan says whether the model is on a device.
func (m *Model) Vulkan() bool { return m.dev != nil }
