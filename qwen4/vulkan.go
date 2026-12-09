package qwen4

import "github.com/ThiraSoft/golem/vk"

func (m *Model) UseVulkanHead() error {
	if m.gpuHead != nil {
		return nil
	}
	d, err := vk.Open()
	if err != nil {
		return err
	}
	h, err := vk.NewQuantHead(d, m.head.Quant, m.head.Data, m.head.Rows, m.head.Cols)
	if err != nil {
		d.Close()
		return err
	}
	m.device = d
	m.gpuHead = h
	return nil
}
func (m *Model) UseVulkanStack() error {
	if m.gpuExperts != nil {
		return nil
	}
	if err := m.UseVulkanHead(); err != nil {
		return err
	}
	var err error
	m.gpuExperts, err = vk.NewQwen4Experts(m.device)
	return err
}
func (m *Model) VulkanHead() bool  { return m.gpuHead != nil }
func (m *Model) VulkanStack() bool { return m.gpuExperts != nil }
func (m *Model) Close() error {
	if m.gpuExperts != nil {
		m.gpuExperts.Close()
		m.gpuExperts = nil
	}
	if m.gpuHead != nil {
		m.gpuHead.Close()
		m.gpuHead = nil
	}
	if m.device != nil {
		m.device.Close()
		m.device = nil
	}
	return m.file.Close()
}
