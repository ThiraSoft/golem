package qwen35

import (
	"math"

	"github.com/ThiraSoft/golem/nn"
)

// ForwardSSMToken computes one step of Qwen3.8-27B Linear Attention (Gated Delta Net).
//
// Channels breakdown in QKV [10240]:
// - Q : [0 : 2048]     -> 16 groups x 128 head_dim
// - K : [2048 : 4096]  -> 16 groups x 128 head_dim
// - V : [4096 : 10240] -> 48 groups x 128 head_dim
//
// State: 48 heads x 128 x 128 floats per SSM layer.
func ForwardSSMToken(
	cfg *Config, bc BlockConfig, bw *BlockWeights,
	cache *BlockCache, x []float32, out []float32, scratch *Scratch,
) {
	// 1. Projections:
	// qkv = bw.QKV * x -> [10240]
	// gate = bw.AttnGate * x -> [6144] (Gate Z)
	// alpha = bw.SSMAlpha * x -> [48]
	// beta = bw.SSMBeta * x -> [48]
	keyWidth := bc.SSMGroupCount * bc.SSMStateSize
	convDim := 2*keyWidth + bc.SSMInnerSize
	qkv := scratch.qkv[:convDim]
	gateZ := scratch.gate[:bc.SSMInnerSize]
	nn.MatVecs([]nn.Matrix{bw.QKV, bw.AttnGate}, scratch.batchX, [][]float32{qkv, gateZ})

	alpha := scratch.alpha[:bc.SSMTimeStepRank]
	beta := scratch.beta[:bc.SSMTimeStepRank]
	bw.SSMAlpha.MatVec(scratch.batchX, alpha)
	bw.SSMBeta.MatVec(scratch.batchX, beta)

	// 2. Activations for Alpha and Beta:
	// beta = sigmoid(beta)
	// decay = exp(softplus(alpha + dt_bias) * ssm_a)
	decay := scratch.decay[:bc.SSMTimeStepRank]
	for h := 0; h < bc.SSMTimeStepRank; h++ {
		beta[h] = float32(1.0 / (1.0 + math.Exp(float64(-beta[h]))))

		val := alpha[h] + bw.SSMDtBias[h]
		var softplusVal float32
		if val > 20.0 {
			softplusVal = val
		} else {
			softplusVal = float32(math.Log1p(math.Exp(float64(val))))
		}
		g := softplusVal * bw.SSMA[h] // ssm_a is negative
		decay[h] = float32(math.Exp(float64(g)))
	}

	// 3. Causal 1D Convolution over qkv [10240] with kernel 4:
	convOut := scratch.convOut[:convDim]
	kernel := bc.SSMConvKernel

	// The GGUF kernel is [conv_kernel, channels] with the kernel contiguous:
	// ggml reads c[tap + channel*n_taps] (ggml_compute_forward_ssm_conv_f32).
	// Indexing it the other way round mixes every channel's taps together.
	for c := 0; c < convDim; c++ {
		w := bw.Conv1D[c*kernel : (c+1)*kernel]
		convOut[c] = w[0]*cache.ConvState[0*convDim+c] +
			w[1]*cache.ConvState[1*convDim+c] +
			w[2]*cache.ConvState[2*convDim+c] +
			w[3]*qkv[c]
	}
	nn.SiLUGGMLRange(convOut, 0, convDim)

	// Shift circular buffer
	copy(cache.ConvState[0*convDim:1*convDim], cache.ConvState[1*convDim:2*convDim])
	copy(cache.ConvState[1*convDim:2*convDim], cache.ConvState[2*convDim:3*convDim])
	copy(cache.ConvState[2*convDim:3*convDim], qkv)

	// 4. Split channels:
	// Q: [0 : 2048] (16 heads x 128)
	// K: [2048 : 4096] (16 heads x 128)
	// V: [4096 : 10240] (48 heads x 128)
	qChannels := convOut[:keyWidth]
	kChannels := convOut[keyWidth : 2*keyWidth]
	vChannels := convOut[2*keyWidth:]

	// 5. L2 Normalization on Q and K heads:
	numKHeads := bc.SSMGroupCount // 16
	stateSize := bc.SSMStateSize  // 128
	for i := 0; i < numKHeads; i++ {
		qHead := qChannels[i*stateSize : (i+1)*stateSize]
		var qSq float32
		for _, val := range qHead {
			qSq += val * val
		}
		invQ := float32(1.0 / math.Sqrt(float64(qSq+cfg.Eps)))
		for d := 0; d < stateSize; d++ {
			qHead[d] *= invQ
		}

		kHead := kChannels[i*stateSize : (i+1)*stateSize]
		var kSq float32
		for _, val := range kHead {
			kSq += val * val
		}
		invK := float32(1.0 / math.Sqrt(float64(kSq+cfg.Eps)))
		for d := 0; d < stateSize; d++ {
			kHead[d] *= invK
		}
	}

	// 6. Gated Delta Net recurrence for each of the 48 heads.
	//
	// A row's delta reads that row alone, so the decay, the delta, the update
	// and the output are one pass over it rather than two over the head: the
	// state is three megabytes a layer and it is read once. The heads are
	// independent and go to the cores; on the processor this loop was the
	// largest thing a token did on one of them.
	numVHeads := bc.SSMTimeStepRank // 48
	ySSM := scratch.ySSM[:bc.SSMInnerSize]
	scale := float32(1.0 / math.Sqrt(float64(stateSize))) // 1 / sqrt(128)

	nn.InParallel(numVHeads, numVHeads*stateSize*stateSize, func(first, last int) {
		for h := first; h < last; h++ {
			// Map head h to Q and K head (h % 16)
			kHeadIdx := h % numKHeads
			qHead := qChannels[kHeadIdx*stateSize : (kHeadIdx+1)*stateSize]
			kHead := kChannels[kHeadIdx*stateSize : (kHeadIdx+1)*stateSize]
			vHead := vChannels[h*stateSize : (h+1)*stateSize]
			yHead := ySSM[h*stateSize : (h+1)*stateSize]

			sBase := h * stateSize * stateSize
			dVal := decay[h]
			bVal := beta[h]

			for j := 0; j < stateSize; j++ {
				row := cache.SSMState[sBase+j*stateSize : sBase+(j+1)*stateSize]
				yHead[j] = gdnRow(row, kHead, qHead, dVal, bVal, vHead[j]) * scale
			}
		}
	})

	// 7. Gated RMSNorm per 128 elements chunk + SiLU(Z):
	for h := 0; h < numVHeads; h++ {
		yHead := ySSM[h*stateSize : (h+1)*stateSize]
		nn.RMSNormPlain(yHead, bw.SSMNorm, cfg.Eps)
	}

	// Gate with SiLU(gateZ)
	if bc.SigmoidGate {
		for i, v := range gateZ {
			gateZ[i] = float32(1 / (1 + math.Exp(-float64(v))))
		}
	} else {
		nn.SiLUGGMLRange(gateZ, 0, bc.SSMInnerSize)
	}
	for i := 0; i < bc.SSMInnerSize; i++ {
		ySSM[i] *= gateZ[i]
	}

	// 8. Output Projection: out = bw.SSMOut * ySSM -> [Dim = 5120]
	if bw.SSMOutGather != nil {
		for i, src := range bw.SSMOutGather {
			scratch.yGathered[i] = ySSM[src]
		}
		ySSM = scratch.yGathered
	}
	scratch.load(scratch.batchYSSM, ySSM)
	calib(bc.Index, "o", ySSM)
	bw.SSMOut.MatVec(scratch.batchYSSM, out)
}

// gdnRow is one row of the delta net's state for one token: decayed, corrected
// toward v along k by beta, and read against q, which is what it returns.
func gdnRow(row, k, q []float32, decay, beta, v float32) float32 {
	k = k[:len(row)]
	q = q[:len(row)]
	var sumK float32
	for i := range row {
		h := row[i] * decay
		row[i] = h
		sumK += h * k[i]
	}
	d := (v - sumK) * beta
	var sumQ float32
	for i := range row {
		h := row[i] + d*k[i]
		row[i] = h
		sumQ += h * q[i]
	}
	return sumQ
}
