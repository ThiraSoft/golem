package wan

// The sampler's schedule and the latent's statistics.

// Shift is the template's ModelSamplingSD3 shift for both experts.
const Shift = 5.0

// Sigmas is ComfyUI's "simple" scheduler over ModelSamplingDiscreteFlow at
// a shift: steps sigmas read back from the end of its table of a thousand at
// even strides, then zero, the table computed in float32 as torch does.
func Sigmas(steps int, shift float32) []float32 {
	const timesteps = 1000
	sigma := func(i int) float32 {
		t := float32(i+1) / timesteps
		if shift == 1 {
			return t
		}
		return shift * t / (1 + (shift-1)*t)
	}
	out := make([]float32, 0, steps+1)
	stride := float64(timesteps) / float64(steps)
	for x := 0; x < steps; x++ {
		out = append(out, sigma(timesteps-1-int(float64(x)*stride)))
	}
	return append(out, 0)
}

// The Wan 2.1 VAE's latent statistics (comfy/latent_formats.py, Wan21): the
// sampler works on (latent - mean) / std.
var (
	latentMean = [16]float32{-0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508,
		0.4134, -0.0715, 0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921}
	latentStd = [16]float32{2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743,
		3.2687, 2.1526, 2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160}
)

// latentIn is process_latent_in on a 16-channel latent, in place.
func latentIn(x []float32) {
	plane := len(x) / 16
	for c := 0; c < 16; c++ {
		for i := c * plane; i < (c+1)*plane; i++ {
			x[i] = (x[i] - latentMean[c]) / latentStd[c]
		}
	}
}

// latentOut is process_latent_out, in place.
func latentOut(x []float32) {
	plane := len(x) / 16
	for c := 0; c < 16; c++ {
		for i := c * plane; i < (c+1)*plane; i++ {
			x[i] = x[i]*latentStd[c] + latentMean[c]
		}
	}
}
