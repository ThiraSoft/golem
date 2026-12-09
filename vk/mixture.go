package vk

// The feed-forward half of a mixture block, on the card.
//
// This is where the bytes are. A token of the 26B A4B reads about 2.3
// gigabytes; the logit head is 0.6 of them, the experts 0.8, and the shared
// branch beside them 0.3. The experts are read eight matrices at a time out of
// a hundred and twenty-eight, thirty times over, and on the CPU it is all
// bandwidth — the same 37 gigabytes a second the head was stuck at.
//
// Both branches are here because they are one submission. They leave the same
// residual under two different norms and their outputs are added, so nothing
// in either waits on the other: the card can run them together, and a
// submission costs sixty-three microseconds whatever is in it. Two of them a
// block would be four milliseconds a token spent asking rather than computing.
//
// The stack is resident by default — 11.96 gibibytes of experts on this
// checkpoint and 0.3 more of shared branches, which is why a card with sixteen
// is the smallest one that can do this. It does not have to be: see
// expertsInHost, which leaves the two expert stacks in system memory and lets
// the kernels read them across the bus, at 7.4 tokens a second against 108 and
// with the same answers.
//
// **The routing is on the card**, and has been since the router became two
// shaders. It used to be on the processor — the sentence that stood here said
// so, and said why, long after it stopped being true — which is a thing to know
// before designing anything around what the host knows and when. shaders/
// router_logits.comp and shaders/router_pick.comp choose the experts, and the
// identifiers land in m.ids, which is device memory nothing on this side reads.

import (
	_ "embed"
	"encoding/binary"
	"fmt"
	"os"
	"strconv"
	"unsafe"

	"github.com/ThiraSoft/golem/nn"
)

//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_act.comp -o shaders/moe_act.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_down.comp -o shaders/moe_down.spv
//go:generate glslc -O -DLANES=16 -DOUTS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec.spv

// The prompt path of the expert branch, which reads the stack by expert
// rather than by column. shaders/moe_scatter.comp says why.
//
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_scatter.comp -o shaders/moe_scatter.spv
//go:generate glslc -O --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_id_combine.comp -o shaders/moe_id_combine.spv

// The down projection of that path, which is the tiled product itself read by
// expert. shaders/matmul.comp's BYID section says what it replaced.
//
//go:generate glslc -O -DCOLUMNS=16 -DBYID -DKSTEP=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/matmul.comp -o shaders/matmul_id16.spv

//go:embed shaders/matmul_id16.spv
var matmulByIDSPIRV []byte

//go:embed shaders/matmul_coop_id.spv
var matmulCoopByIDSPIRV []byte

//go:embed shaders/moe_scatter.spv
var moeScatterSPIRV []byte

//go:embed shaders/moe_id_combine.spv
var moeIDCombineSPIRV []byte

//go:embed shaders/moe_gateup.spv
var moeGateUpSPIRV []byte

// The activation and the quantization on their own, for the pass that takes
// its gate and up products from the tiled kernel instead. See
// shaders/moe_act.comp.
//
//go:generate glslc -O -DBYID --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_act.comp -o shaders/moe_act_id.spv
//go:embed shaders/moe_act.spv
var moeActSPIRV []byte

//go:embed shaders/moe_act_id.spv
var moeActByIDSPIRV []byte

//go:embed shaders/moe_down.spv
var moeDownSPIRV []byte

// matvecSPIRV is the plain Q4_0 product, which the shared branch's down
// projection and the attention's four projections both want.
//
//go:embed shaders/matvec.spv
var matvecSPIRV []byte

// The same two kernels built for a batch of columns. shaders/matvec.comp says
// why the count is compiled in rather than pushed.
//
//go:generate glslc -O -DLANES=16 -DOUTS=8 -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/matvec.comp -o shaders/matvec8.spv
//go:generate glslc -O -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup8.spv
//go:generate glslc -O -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup16.spv
//go:generate glslc -O -DCOLUMNS=32 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup32.spv

//go:embed shaders/matvec8.spv
var matvecWideSPIRV []byte

//go:embed shaders/moe_gateup8.spv
var moeGateUpWideSPIRV []byte

//go:embed shaders/moe_gateup16.spv
var moeGateUpMidSPIRV []byte

// The same kernel at two and four columns, in every format it reads. They are
// widths of their own because speculation lives there — a token and one or two
// guesses — and the eight-column binary made a pass of two cost 1.54 of a pass
// of one, where the weights are read once either way.
//
//go:generate glslc -O -DCOLUMNS=2 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup2.spv
//go:generate glslc -O -DQ4K -DCOLUMNS=2 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k2.spv
//go:generate glslc -O -DQ3K -DCOLUMNS=2 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k2.spv
//go:generate glslc -O -DQ2K -DCOLUMNS=2 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k2.spv
//go:generate glslc -O -DQ80 -DCOLUMNS=2 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q802.spv
//go:generate glslc -O -DCOLUMNS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup4.spv
//go:generate glslc -O -DQ4K -DCOLUMNS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k4.spv
//go:generate glslc -O -DQ3K -DCOLUMNS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k4.spv
//go:generate glslc -O -DQ2K -DCOLUMNS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k4.spv
//go:generate glslc -O -DQ80 -DCOLUMNS=4 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q804.spv

//go:embed shaders/moe_gateup4.spv
var moeGateUpFourSPIRV []byte

//go:embed shaders/moe_gateup_q4k4.spv
var moeGateUpQ4KFourSPIRV []byte

//go:embed shaders/moe_gateup_q3k4.spv
var moeGateUpQ3KFourSPIRV []byte

//go:embed shaders/moe_gateup_q2k4.spv
var moeGateUpQ2KFourSPIRV []byte

//go:embed shaders/moe_gateup_q804.spv
var moeGateUpQ80FourSPIRV []byte

//go:embed shaders/moe_gateup2.spv
var moeGateUpTwoSPIRV []byte

//go:embed shaders/moe_gateup_q4k2.spv
var moeGateUpQ4KTwoSPIRV []byte

//go:embed shaders/moe_gateup_q3k2.spv
var moeGateUpQ3KTwoSPIRV []byte

//go:embed shaders/moe_gateup_q2k2.spv
var moeGateUpQ2KTwoSPIRV []byte

//go:embed shaders/moe_gateup_q802.spv
var moeGateUpQ80TwoSPIRV []byte

// The same fused kernel over Q4_K weights, which is what every K-quant mix
// stores its gate and up in. shaders/moe_gateup.comp under -DQ4K.
//
//go:generate glslc -O -DQ4K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k.spv
//go:generate glslc -O -DQ4K -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k8.spv
//go:generate glslc -O -DQ4K -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k16.spv
//go:generate glslc -O -DQ4K -DCOLUMNS=32 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q4k32.spv

//go:embed shaders/moe_gateup_q4k.spv
var moeGateUpQ4KSPIRV []byte

//go:embed shaders/moe_gateup_q4k8.spv
var moeGateUpQ4KWideSPIRV []byte

//go:embed shaders/moe_gateup_q4k16.spv
var moeGateUpQ4KMidSPIRV []byte

//go:embed shaders/moe_gateup_q4k32.spv
var moeGateUpQ4KWidestSPIRV []byte

// And over Q3_K weights, which is what a Q3_K_S or a Q3_K_M stores its gate and
// up in. It is the same kernel again; vk/split_q3k.go is the layout, and
// shaders/moe_gateup.comp under -DQ3K is the twenty lines that differ.
//
//go:generate glslc -O -DQ3K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k.spv
//go:generate glslc -O -DQ3K -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k8.spv
//go:generate glslc -O -DQ3K -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k16.spv
//go:generate glslc -O -DQ3K -DCOLUMNS=32 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q3k32.spv

//go:embed shaders/moe_gateup_q3k.spv
var moeGateUpQ3KSPIRV []byte

//go:embed shaders/moe_gateup_q3k8.spv
var moeGateUpQ3KWideSPIRV []byte

//go:embed shaders/moe_gateup_q3k16.spv
var moeGateUpQ3KMidSPIRV []byte

//go:embed shaders/moe_gateup_q3k32.spv
var moeGateUpQ3KWidestSPIRV []byte

// And over Q2_K, which is where llama.cpp's two-bit mix puts the gate and the
// up — so a Q2_K checkpoint is this kernel for its whole feed-forward.
//
//go:generate glslc -O -DQ2K --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k.spv
//go:generate glslc -O -DQ2K -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k8.spv
//go:generate glslc -O -DQ2K -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k16.spv
//go:generate glslc -O -DQ2K -DCOLUMNS=32 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q2k32.spv

//go:embed shaders/moe_gateup_q2k.spv
var moeGateUpQ2KSPIRV []byte

//go:embed shaders/moe_gateup_q2k8.spv
var moeGateUpQ2KWideSPIRV []byte

//go:embed shaders/moe_gateup_q2k16.spv
var moeGateUpQ2KMidSPIRV []byte

//go:embed shaders/moe_gateup_q2k32.spv
var moeGateUpQ2KWidestSPIRV []byte

// The expert kernels against Q8_0 weights. A mixture in that form is four
// bytes a weight where Q4_0 is two and a quarter, so it is the smallest form
// this engine reads whose expert pool does not fit in the memory a card can
// address — which is the only reason to have it.
//
//go:generate glslc -O -DQ80 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q80.spv
//go:generate glslc -O -DQ80 -DCOLUMNS=8 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q808.spv
//go:generate glslc -O -DQ80 -DCOLUMNS=16 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q8016.spv
//go:generate glslc -O -DQ80 -DCOLUMNS=32 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_gateup.comp -o shaders/moe_gateup_q8032.spv
//go:generate glslc -O -DQ80 --target-env=vulkan1.1 -fshader-stage=compute shaders/moe_down.comp -o shaders/moe_down_q80.spv
//go:embed shaders/moe_gateup_q80.spv
var moeGateUpQ80SPIRV []byte

//go:embed shaders/moe_gateup_q808.spv
var moeGateUpQ80WideSPIRV []byte

//go:embed shaders/moe_gateup_q8016.spv
var moeGateUpQ80MidSPIRV []byte

//go:embed shaders/moe_gateup_q8032.spv
var moeGateUpQ80WidestSPIRV []byte

//go:embed shaders/moe_down_q80.spv
var moeDownQ80SPIRV []byte

//go:embed shaders/moe_gateup32.spv
var moeGateUpWidestSPIRV []byte

// gateColumns is how many columns one dispatch of the gate kernel answers.
//
// It is not the width of the pass, and the difference is measured. The kernel
// keeps one accumulator a column in registers across its whole walk of the
// shared dimension, so its width is bounded by what a wave can hold rather
// than by shared memory: at eight columns a pass of thirty-two runs it four
// times and reads the gate and up matrices four times, and that is still
// faster than reading them once at thirty-two. See shaders/moe_gateup.comp.
const gateColumns = 8

// The tiled product, which is the shape a prompt wants where the mat-vec is
// the shape a token wants. shaders/matmul.comp says why.
//
//go:embed shaders/matmul32.spv
var matmulWide32SPIRV []byte

//go:embed shaders/matmul64.spv
var matmulWide64SPIRV []byte

//go:embed shaders/matmul128.spv
var matmulWidest128SPIRV []byte

//go:embed shaders/matmul256.spv
var matmulWidest256SPIRV []byte

//go:embed shaders/matmul512.spv
var matmulWidest512SPIRV []byte

//go:embed shaders/matmul_reduce.spv
var matmulReduceSPIRV []byte

//go:embed shaders/matmul8.spv
var matmulSmallSPIRV []byte

// The same product on the matrix cores, where the device has them.
//
//go:embed shaders/matmul_coop32.spv
var matmulCoop32SPIRV []byte

//go:embed shaders/matmul_coop64.spv
var matmulCoop64SPIRV []byte

//go:embed shaders/matmul_coop128.spv
var matmulCoop128SPIRV []byte

//go:embed shaders/matmul_coop256.spv
var matmulCoop256SPIRV []byte

//go:embed shaders/matmul_coop512.spv
var matmulCoop512SPIRV []byte

// coopTile is the cooperative matrix's own size, and the granularity a
// workgroup of shaders/matmul_coop.comp can be trusted with: a matrix whose
// row count is not a multiple of it cannot use the kernel at all.
const coopTile = 16

// expertsUsed is what the mixture's down kernel is written for: its workgroup
// is eight outputs by eight experts. A checkpoint that chose a different
// number would need the shape changed, not a constant.
const expertsUsed = 8

// downOuts is how many outputs shaders/moe_down.comp writes per workgroup.
const downOuts = 8

// matvecOuts is shaders/matvec.comp's, which serves the shared branch's down
// projection and every projection of an attention. It has to be that shader's
// OUTS: a workgroup writes that many rows starting at its own index, so a
// count computed from a different number leaves rows unwritten or written
// twice, and neither fails.
//
// Eight rows to a workgroup and sixteen threads to a row, where it was sixteen
// rows and eight threads. The pair is the kernel's shape rather than a law and
// it had been inherited from the mixture kernel this one was cut out of;
// vk/matvecshape_test.go sweeps it. Out of cache the shapes are within seven
// per cent of each other and the best of them reads at 619 GB/s on a card whose
// bus is 640, which is the finding that matters more than the shape: this
// kernel is not what a token is waiting for. End to end it is worth 9.66 ms a
// token against 9.41 on Qwen3-4B-Q4_K_M — two and a half per cent, measured,
// and the reason it is taken is that it costs two constants.
const matvecOuts = 8

// A Mixture is every feed-forward matrix of a model, resident, plus the
// kernels that read them and the small buffers a token passes through.
type Mixture struct {
	tl *Timeline // set by Profile, nil everywhere else
	d  *Device

	dim, ffn, dense, experts int
	act                      Activation
	coop                     bool
	// byExpertFrom is the width at which Record stops answering a column at a
	// time. Read once here rather than in Record, so that a test setting the
	// environment before it opens a model gets the path it asked for and the
	// recordings are not built against two answers.
	byExpertFrom int

	gateUp, down, denseDown *Pipeline

	// The same two products over a K-quant. A mixture holds at most a couple of
	// formats and each pipeline is several binaries, so they are built when a
	// block asks and not before — vk/quantproduct.go says the rest.
	products                        *quantProducts
	gateUpQ4K, gateUpQ3K, gateUpQ2K *Pipeline
	// The expert kernels against Q8_0 weights, built on the first block that
	// brings them. expertQuant is the form the experts arrived in, which every
	// block of a model shares.
	gateUpQ80, downQ80 *Pipeline
	expertQuant        nn.Quant
	// The prompt path of the expert branch, which reads the stack by expert
	// rather than by column: idProduct serves both gate/up and down projections,
	// idActivate runs the activation over the first half's output, scatter
	// builds the lists they walk, and idCombine adds a column's eight slots
	// back together. shaders/moe_scatter.comp says why a prompt wants this.
	// idProduct is shaders/matmul.comp (or matmul_coop.comp) built with BYID.
	idProduct          *Pipeline
	scatter, idCombine *Pipeline
	// admit and fill are the cache's two kernels, built only when there is a
	// cache. slots is how many experts of one block the card keeps.
	admit, fill *Pipeline
	slots       int
	// slotsAsked is the number the environment named, or nought to let
	// planResidency choose. blockCount is how many blocks the caller will add,
	// which the residency has to know before the first arrives; resident is how
	// many keep their pool on the card and taken is how many of those have.
	slotsAsked      int
	blockCount      int
	resident, taken int
	planned         bool
	scatterSet      *Set
	combineSet      *Set
	counts, pairs   *Buffer
	// plan is the grid the by-expert product is dispatched against: one entry
	// per expert and stretch of idProductBN that has work, written by the
	// scatter beside the counts because only the card knows how many there
	// are. See shaders/moe_scatter.comp.
	plan  *Buffer
	dpart *Buffer
	// reduce folds the slices of a split shared-branch down projection, and
	// splitDown is how many there are. matmulSplit says which matrices want
	// it: this one has the stack's fewest rows and the most weight behind
	// them.
	reduce    *Pipeline
	splitDown int
	reduceSet *Set
	gelu      *Buffer // ggml's GELU table, uploaded once
	zero      *Buffer // one identifier, always zero, for the shared branch

	// The shared branch's gate and up as a tiled product rather than a fused
	// mat-vec: gateOut is where both halves land, activate is the kernel that
	// reads them back, and actSet is its one set for the whole mixture — the
	// weights are the only thing in that stage that belongs to a block.
	// Record says at what width this path takes over.
	activate   *Pipeline
	idActivate *Pipeline
	gateOut    *Buffer
	actSet     *Set
	idActSet   *Set

	// The expert branch's traffic, reused by every block.
	xq, xs, ids, cw, out *Buffer
	aq, as               *Buffer // the intermediate, which never leaves the card

	// The shared branch's, which is the same shape with one expert.
	dxq, dxs, dout *Buffer
	// dxf is the shared branch's input as floats, which only a Golem branch
	// reads, and which is nil until one is added.
	dxf *Buffer
	// golemScratch is the two intermediates every Golem block shares.
	golemScratch *GolemFFNScratch
	doutParts    *Buffer // the slices of a split down projection
	daq, das     *Buffer

	// perLayer is Gemma 4's per-layer branch, nil for a model that has none.
	// vk/perlayer.go is all of it.
	perLayer *perLayer

	blocks []*mixtureBlock
}

// A mixtureBlock is one block's matrices and the bindings that read them.
type mixtureBlock struct {
	// golem is the shared branch when it is in that format, and nil when it is
	// Q4_0. vk/mixture_golem.go is all of it.
	golem *GolemFFN
	// dense is this block's shared branch width, which is the mixture's own
	// unless MixtureFormats.Dense said otherwise.
	dense int

	gateUp, down           *Buffer
	denseGateUp, denseDown *Buffer
	setGateUp, setDown     *Set
	setDenseUp, setDenseDn *Set
	setDenseProd           *Set // the gate and up through the tiled product, for a wide pass
	setDenseDnParts        *Set // the same, writing the slices of a split product
	setIDProd, setIDDown   *Set // the expert branch read by expert, for a prompt

	// The cache, when the experts live in host memory and a slice of the card
	// is kept for the ones a token keeps asking for. cacheGateUp and cacheDown
	// hold `slots` experts each; table is where they are and when each was last
	// wanted; fills is what the admission decided has to be fetched. All nil
	// when the experts are resident, which is every model that fits.
	// beside says this block's pool lives in host memory rather than on the
	// card, which is what gives it a cache.
	beside                 bool
	cacheGateUp, cacheDown *Buffer
	table, fills           *Buffer
	setAdmit               *Set
	setFillUp, setFillDown *Set
}

// fillGroups is how many workgroups share one expert in a fetch. One expert of
// the 26B A4B is 3.3 MB — eight hundred thousand words — and a workgroup of two
// hundred and fifty-six lanes would walk it in three thousand steps on its own.
const fillGroups = 32

// moePush is what all three kernels take. matvec.comp reads the first three
// fields and ignores the activation, which is spent before it runs.
type moePush struct {
	dim  uint32
	ffn  uint32
	used uint32
	act  uint32
	// col is the first column of the pass a dispatch answers, which only the
	// gate kernel reads: it is the one kernel that cannot be built at the full
	// width of a pass, so a wide pass runs it more than once at an offset.
	// Every other kernel declares four uints and ignores this one.
	col uint32
	// split is how many slices of the shared dimension a tiled product is cut
	// into, and only shaders/matmul.comp reads it. One means the whole of it in
	// one workgroup and the answer written where the caller wants it; more
	// means each slice writes its own copy and shaders/matmul_reduce.comp adds
	// them. Every other kernel declares fewer uints and ignores this one.
	split uint32
	// cap is the room in one expert's list of columns, which the two kernels
	// that read those lists index by. Every other kernel declares fewer uints
	// and ignores it.
	cap uint32
	// bycol is 1 when the input activation is indexed by column (the gate/up
	// projection) and 0 when indexed by pair (the down projection).
	bycol uint32
}

// idProductBN is the BN shaders/matmul.comp is built at for the by-expert
// down projection, and the stretch of one expert's list a workgroup answers.
// It is not the pass's width: a hundred and twenty-eight experts share eight
// choices from each column, so an expert's list holds columns*used/experts
// entries — sixteen at a pass of two hundred and fifty-six.
const (
	idProductBN     = 16
	idProductCoopBN = 64
	idProductCoopBM = 128
)

// idPlanMax is how many entries that plan can hold for a pass of that width,
// which is what the dispatch has to be sized for: one entry per bn pairs, plus
// one an expert for the stretch that does not fill.
//
// bn is the caller's, not a constant, because the two products have different
// ones: shaders/matmul.comp's BYID build answers idProductBN entries and
// shaders/matmul_coop.comp's answers idProductCoopBN. Sized with the smaller
// where the larger is dispatched, the grid is twice what the plan can hold and
// half the workgroups read one uint and return — which is safe, and was
// measurably there. Sized the other way round it would drop the tail of every
// expert's list, which is not.
func idPlanMax(experts, columns, bn int) int {
	return experts + columns*expertsUsed/bn
}

// byExpertFrom is the width at which a mixture stops answering a column at a
// time and starts reading the whole expert stack once for the pass.
//
// The two costs are eight matrices a column against every expert the model
// has, so they cross where the pass is about a sixteenth of the stack wide.
// Measured on a 26B A4B and an RX 9070 XT, positions a second by width, each
// path forced:
//
//	width        2    4    8   12   16   24    32    64
//	by column  184  328  557  778  990 1240  1370  1516
//	by expert  106  207  441  720  943 1228  1734  2765
//
// They cross between twenty-four and thirty-two. Below it the by-expert path
// reads a hundred and twenty-eight experts to answer a handful of pairs, which
// is what a server drawing a token for each of two conversations was paying.
//
// GOLEM_MOE_BY_EXPERT_FROM moves it, which is how the tests reach the other
// path on a six-token fixture: neither is the fallback and both have to be
// right, so both are run against the same recording.
const byExpertFrom = 32

// expertsInHost says the expert stacks are to be held in system memory the card
// reads across the bus, instead of copied into device memory.
//
// This is the streamed mixture's first step and its floor. On the 26B A4B the
// stacks are 12.85 GB against a sixteen-gibibyte card, so they fit and this
// changes nothing but the speed — which is exactly what makes it the right first
// measurement: the same model, the same answers, and a number to put against the
// nought-per-cent row of gemma/expert_cache_test.go's table rather than the
// arithmetic that row is made of.
//
// A cache of hot experts in device memory is what climbs back up that table, and
// it is not here yet.
func expertsInHost() bool { return os.Getenv("GOLEM_MOE_EXPERTS_HOST") != "" || cacheSlots() > 0 }

// cacheSlots is how many of a block's experts the card keeps a copy of, from
// GOLEM_MOE_CACHE_SLOTS, or -1 when nothing was said and planResidency is to
// size the cache itself.
//
// A number above nought implies the pool is in host memory, because a cache of
// a stack that is already resident is a copy of it. On the 26B A4B one expert
// is 3.35 MB and a block has a hundred and twenty-eight, so forty slots a block
// is 5.1 GB over thirty blocks — the share gemma/expert_cache_test.go measures
// at 91.9 %.
//
// **An explicit nought is a nought, and it is not the same as saying nothing.**
// Left to itself the planner spends whatever device memory is going on cache,
// so GOLEM_MOE_EXPERTS_HOST=1 alone fills the card back up — on the 26B A4B it
// plans a hundred and twenty-eight slots a block, which is a copy of the whole
// pool. A nought here is how a caller asks for the floor instead: the pool in
// host memory and none of it on the card. It is the README's "no cache" row,
// and gemma/residency_test.go is what measures it.
func cacheSlots() int {
	v, ok := os.LookupEnv("GOLEM_MOE_CACHE_SLOTS")
	if !ok {
		return -1
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 0 {
		return -1
	}
	return n
}

// byExpertWidth is that, with the environment's override if there is one.
func byExpertWidth() int {
	v := os.Getenv("GOLEM_MOE_BY_EXPERT_FROM")
	if v == "" {
		return byExpertFrom
	}
	n, err := strconv.Atoi(v)
	if err != nil || n < 1 {
		return byExpertFrom
	}
	return n
}

// idBN is the entries of a list one workgroup of the by-expert product
// answers, which is the kernel's own BN and has to reach the scatter, the plan
// and the dispatch as one number.
func idBN(coop bool) int {
	if coop {
		return idProductCoopBN
	}
	return idProductBN
}

// scatterPush is shaders/moe_scatter.comp's, which counts rather than
// multiplies and takes none of the shapes the others do.
// It is padded to moePush's size because that is what every pipeline here
// declares its push range as, and a recorder copies the range and not the
// struct.
type scatterPush struct {
	columns uint32
	used    uint32
	experts uint32
	cap     uint32
	bn      uint32
	_       [3]uint32
}

// combinePairsPush is shaders/moe_id_combine.comp's.
type combinePairsPush struct {
	dim     uint32
	used    uint32
	columns uint32
	_       [5]uint32
}

// The padding above is not decoration, and these say so at compile time: a
// pipeline here declares moePush's size as its push range and a recorder
// copies the range, not the struct, so a shorter struct is read past its end.
// Either subtraction goes negative — and an untyped constant may not — the
// moment the three sizes stop agreeing.
const (
	_ = unsafe.Sizeof(moePush{}) - unsafe.Sizeof(scatterPush{})
	_ = unsafe.Sizeof(scatterPush{}) - unsafe.Sizeof(moePush{})
	_ = unsafe.Sizeof(moePush{}) - unsafe.Sizeof(combinePairsPush{})
	_ = unsafe.Sizeof(combinePairsPush{}) - unsafe.Sizeof(moePush{})
)

// An Activation is what a gated feed forward puts on its gate. Gemma 4 looks
// ggml's GELU up in a table; Qwen3 evaluates a SiLU. There is no third.
type Activation uint32

const (
	GELU Activation = iota
	SiLU
)

// NewMixture builds the kernels and the shared buffers. AddBlock then uploads
// one block at a time, so that a caller can report progress over twelve
// gibibytes rather than disappear into them.
//
// ffn is one expert's width and dense the shared branch's, which are not the
// same number: 704 against 2112 on this checkpoint.
func NewMixture(d *Device, dim, ffn, dense, experts, used int, act Activation) (*Mixture, error) {
	if experts > 0 && used != expertsUsed {
		return nil, fmt.Errorf("vk: the expert kernels are written for %d experts a token, this model uses %d", expertsUsed, used)
	}
	shapes := []int{dim, dense}
	if experts > 0 {
		shapes = append(shapes, ffn)
	}
	for _, n := range shapes {
		if n%nn.QuantBlock != 0 {
			return nil, fmt.Errorf("vk: feed-forward shapes must be multiples of %d, given %d", nn.QuantBlock, n)
		}
	}
	if dim%downOuts != 0 {
		return nil, fmt.Errorf("vk: the down kernel writes %d outputs at a time, and %d is not a multiple of it", downOuts, dim)
	}
	coop := d.Coopmat()
	m := &Mixture{d: d, dim: dim, ffn: ffn, dense: dense, experts: experts, act: act, coop: coop,
		byExpertFrom: byExpertWidth(), slots: max(cacheSlots(), 0), slotsAsked: cacheSlots()}
	if m.slots > experts {
		// A cache larger than the pool is the pool, and the eviction has
		// nothing to choose between.
		m.slots = experts
	}
	push := uint32(unsafe.Sizeof(moePush{}))
	var err error
	pipes := []struct {
		into     **Pipeline
		spirv    []byte
		bindings int
	}{
		{&m.gateUp, moeGateUpSPIRV, 7},
		{&m.denseDown, matvecSPIRV, 4},
		{&m.activate, moeActSPIRV, 4},
		{&m.reduce, matmulReduceSPIRV, 2},
	}
	if experts > 0 {
		idProductSPIRV, idProductWave := matmulByIDSPIRV, uint32(0)
		if coop {
			idProductSPIRV, idProductWave = matmulCoopByIDSPIRV, coopmatWave
		}
		for _, spec := range []struct {
			into     **Pipeline
			spirv    []byte
			bindings int
			wave     uint32
		}{
			{&m.down, moeDownSPIRV, 6, 0},
			{&m.idProduct, idProductSPIRV, 7, idProductWave},
			{&m.scatter, moeScatterSPIRV, 4, 0},
			{&m.idCombine, moeIDCombineSPIRV, 3, 0},
		} {
			if *spec.into, err = d.newPipeline(spec.spirv, spec.bindings, push, spec.wave, nil); err != nil {
				m.Close()
				return nil, err
			}
		}
	}
	for _, spec := range pipes {
		if *spec.into, err = d.NewPipeline(spec.spirv, spec.bindings, push); err != nil {
			m.Close()
			return nil, err
		}
	}

	// The shared branch reads its weights once for a whole batch of positions
	// when there is one.
	for _, spec := range []struct {
		pipe    **Pipeline
		columns int
		spirv   []byte
	}{
		{&m.gateUp, 2, moeGateUpTwoSPIRV},
		{&m.gateUp, 4, moeGateUpFourSPIRV},
		{&m.gateUp, smallColumns, moeGateUpWideSPIRV},
		{&m.gateUp, 16, moeGateUpMidSPIRV},
		{&m.gateUp, 32, moeGateUpWidestSPIRV},
	} {
		if err := (*spec.pipe).Wide(spec.columns, spec.spirv); err != nil {
			m.Close()
			return nil, err
		}
	}
	// Two and four columns before either ladder: the mat-vec at those widths
	// is the pass a speculative step makes, whichever product the wider
	// passes take.
	for _, spec := range []struct {
		columns int
		spirv   []byte
	}{{2, matvec2SPIRV}, {4, matvec4SPIRV}} {
		if err := m.denseDown.Wide(spec.columns, spec.spirv); err != nil {
			m.Close()
			return nil, err
		}
	}
	if coop {
		if err := m.denseDown.Wide(smallColumns, matvecWideSPIRV); err != nil {
			m.Close()
			return nil, err
		}
		for _, spec := range []struct {
			columns int
			spirv   []byte
		}{
			{tiledColumns, matmulCoop32SPIRV},
			{64, matmulCoop64SPIRV},
			{128, matmulCoop128SPIRV},
			{256, matmulCoop256SPIRV},
			{wideColumns, matmulCoop512SPIRV},
		} {
			if err := m.denseDown.WideWave(spec.columns, spec.spirv, coopmatWave); err != nil {
				m.Close()
				return nil, err
			}
		}
	} else {
		for _, spec := range []struct {
			columns int
			spirv   []byte
		}{
			{smallColumns, matvecWideSPIRV},
			{tiledColumns, matmulWide32SPIRV},
			{64, matmulWide64SPIRV},
			{128, matmulWidest128SPIRV},
			{256, matmulWidest256SPIRV},
			{wideColumns, matmulWide()},
		} {
			if err := m.denseDown.Wide(spec.columns, spec.spirv); err != nil {
				m.Close()
				return nil, err
			}
		}
	}

	m.products = newQuantProducts(d, coop)

	// One split for every width the down projection is dispatched at, taken
	// at the widest for the reason vk/attention.go gives.
	m.splitDown = coopSplit(dim, wideColumns, coop)
	if m.gelu, err = d.Upload(asBytes(nn.GELUTableData())); err != nil {
		m.Close()
		return nil, err
	}
	if m.zero, err = d.Upload(make([]byte, 4)); err != nil {
		m.Close()
		return nil, err
	}

	in := dim / nn.QuantBlock
	dmid := dense / nn.QuantBlock
	type bufSpec struct {
		into  **Buffer
		size  int
		local bool
	}
	gateOutSize := 2 * dense * 4 * maxColumns
	if experts > 0 && 2*ffn*4*maxColumns*used > gateOutSize {
		gateOutSize = 2 * ffn * 4 * maxColumns * used
	}
	bufs := []bufSpec{
		{&m.dxq, dim * maxColumns, true},        // the shared branch's input
		{&m.dxs, 2 * in * 4 * maxColumns, true}, //
		{&m.dout, dim * 4 * maxColumns, true},   // its output
		{&m.doutParts, dim * 4 * maxColumns * matmulSplit(dim), true},
		{&m.daq, dense * maxColumns, true},        // its intermediate
		{&m.das, 2 * dmid * 4 * maxColumns, true}, //
		// Both halves of the shared branch's or expert branch's first projection,
		// in float, taking the larger of the two sizes.
		{&m.gateOut, gateOutSize, true},
	}
	if experts > 0 {
		// Every column of a pass routes for itself, and the buffers between
		// the two halves are one row per pair of a column and one of its
		// eight slots. A hundred and twenty-eight columns is a thousand and
		// twenty-four rows: 720 kilobytes of intermediate and ten megabytes
		// of down projection, against the twelve gigabytes the pass saves
		// reading the stack once instead of once a column.
		mid := ffn / nn.QuantBlock
		pairs := maxColumns * expertsUsed
		bufs = append(bufs,
			bufSpec{&m.xq, dim * maxColumns, true},        // the expert branch's input
			bufSpec{&m.xs, 2 * in * 4 * maxColumns, true}, // its scales, then its corrections
			// The router picks these and the two expert kernels read them,
			// so they are device memory like everything else between two
			// kernels: they were host-visible from the days the CPU did the
			// routing, and a shader reading system memory reaches across the
			// bus. See vk/device.go's Host, and s.xs in vk/stack.go.
			bufSpec{&m.ids, pairs * 4, true},                  // the chosen experts, a column at a time
			bufSpec{&m.cw, pairs * 4, true},                   // routing weight times expert scale
			bufSpec{&m.out, dim * 4 * maxColumns, true},       // that branch's output
			bufSpec{&m.aq, pairs * ffn, true},                 // its intermediate, a row per pair
			bufSpec{&m.as, 2 * pairs * mid * 4, true},         // and that intermediate's scales
			bufSpec{&m.counts, experts * 4, true},             // columns that chose each expert
			bufSpec{&m.pairs, experts * maxColumns * 4, true}, // and which
			bufSpec{&m.plan, (1 + 2*idPlanMax(experts, maxColumns, idProductBN)) * 4, true},
			bufSpec{&m.dpart, pairs * dim * 4, true}, // the down projection, a row per pair
		)
	}
	for _, spec := range bufs {
		var b *Buffer
		if spec.local {
			b, err = d.Local(spec.size, bufferUsageStorage)
		} else {
			b, err = d.Host(spec.size, bufferUsageStorage)
		}
		if err != nil {
			m.Close()
			return nil, err
		}
		*spec.into = b
	}
	if m.splitDown > 1 {
		if m.reduceSet, err = m.reduce.NewSet([]*Buffer{m.doutParts, m.dout}); err != nil {
			m.Close()
			return nil, err
		}
	}
	// The activation reads no weight, so one set serves every block.
	if m.actSet, err = m.activate.NewSet([]*Buffer{m.gateOut, m.gelu, m.daq, m.das}); err != nil {
		m.Close()
		return nil, err
	}
	if experts > 0 {
		if m.idActivate, err = d.NewPipeline(moeActByIDSPIRV, 4, push); err != nil {
			m.Close()
			return nil, err
		}
		if m.idActSet, err = m.idActivate.NewSet([]*Buffer{m.gateOut, m.gelu, m.aq, m.as}); err != nil {
			m.Close()
			return nil, err
		}
		// Neither of these reads a weight, so one set serves every block.
		if m.scatterSet, err = m.scatter.NewSet([]*Buffer{m.ids, m.counts, m.pairs, m.plan}); err != nil {
			m.Close()
			return nil, err
		}
		if m.combineSet, err = m.idCombine.NewSet([]*Buffer{m.dpart, m.cw, m.out}); err != nil {
			m.Close()
			return nil, err
		}
	}
	return m, nil
}

// Blocks is how many have been added.
func (m *Mixture) Blocks() int { return len(m.blocks) }

// AddBlock uploads one block's matrices, in the file's own layout, and binds
// the kernels to them. gate and up are the shared branch's two halves, which
// are concatenated here into the one matrix of twice the width the kernel
// reads. The blocks are read back in the order they were added.
// A dense checkpoint has no expert stacks: gateUpExps and downExps are nil,
// and the block is the shared branch alone.
// MixtureFormats is what a block's feed-forward matrices are stored in.
//
// The shared gate and up share a field because they are uploaded joined and
// read by one kernel, and because no quantizer has ever given them different
// formats: llama.cpp's mixes promote ffn_down and leave the pair alone. A
// checkpoint that did would be refused by name rather than half-read.
type MixtureFormats struct {
	GateUp     nn.Quant
	Down       nn.Quant
	GateUpExps nn.Quant
	DownExps   nn.Quant
	// Dense is the block's feed-forward width when it is narrower than the
	// one the mixture was made for, and zero when it is that one. Gemma 4's
	// E2B is 6144 wide in its first fifteen blocks and 12288 in the rest; the
	// buffers between the products are sized for the widest, and each block
	// reads as much of them as it is wide.
	Dense int
}

func (m *Mixture) AddBlock(f MixtureFormats, gateUpExps, downExps, gate, up, down []byte) error {
	dense := m.dense
	if f.Dense != 0 {
		dense = f.Dense
	}
	if dense > m.dense || dense%nn.QuantBlock != 0 {
		return fmt.Errorf("vk: a shared branch %d wide in a mixture made for %d", dense, m.dense)
	}
	switch f.GateUp {
	case nn.Q4_0, nn.Q2_K, nn.Q3_K, nn.Q4_K, nn.Q8_0:
	default:
		return fmt.Errorf("vk: the shared gate and up are %s, and the fused kernel reads Q4_0, Q2_K, Q3_K, Q4_K and Q8_0", f.GateUp)
	}
	shapes := []struct {
		what       string
		data       []byte
		rows, cols int
		quant      nn.Quant
	}{
		{"the shared gate", gate, dense, m.dim, f.GateUp},
		{"the shared up", up, dense, m.dim, f.GateUp},
		{"the shared down", down, m.dim, dense, f.Down},
	}
	if m.experts > 0 {
		if f.GateUpExps != f.DownExps {
			return fmt.Errorf("vk: the two expert stacks are %s and %s, and one kernel reads both", f.GateUpExps, f.DownExps)
		}
		switch f.GateUpExps {
		case nn.Q4_0, nn.Q8_0:
		default:
			// A K-quant expert stack has no kernel here: nothing has written
			// the routed forms of those three, and no mixture this reads is
			// quantized that way — llama.cpp's MoE mixes are what they are. It
			// is refused by name rather than half-supported.
			return fmt.Errorf("vk: the experts are %s, and the routed kernels read Q4_0 and Q8_0", f.GateUpExps)
		}
		if m.expertQuant != 0 && m.expertQuant != f.GateUpExps {
			return fmt.Errorf("vk: this model's experts arrived as %s and now as %s", m.expertQuant, f.GateUpExps)
		}
		m.expertQuant = f.GateUpExps
		if f.GateUpExps == nn.Q8_0 && m.gateUpQ80 == nil {
			if err := m.buildQ80Experts(); err != nil {
				return err
			}
		}
		shapes = append(shapes,
			struct {
				what       string
				data       []byte
				rows, cols int
				quant      nn.Quant
			}{"the gate-and-up stack", gateUpExps, m.experts * 2 * m.ffn, m.dim, f.GateUpExps},
			struct {
				what       string
				data       []byte
				rows, cols int
				quant      nn.Quant
			}{"the down stack", downExps, m.experts * m.dim, m.ffn, f.DownExps},
		)
	} else if gateUpExps != nil || downExps != nil {
		return fmt.Errorf("vk: this mixture was opened without experts, and the block brings %d bytes of them", len(gateUpExps)+len(downExps))
	}

	b := &mixtureBlock{dense: dense}
	fail := func(err error) error {
		b.close()
		return err
	}
	var err error
	if m.experts > 0 {
		// The two stacks are the only tensors here that go anywhere else: they
		// are what a token reads eight of a hundred and twenty-eight of, which
		// is what makes them worth not keeping.
		// Where this block's pool lives, decided block by block against what
		// the card has left.
		//
		// **Neither side is large enough alone.** A Q8_0 mixture of this size
		// has 24 GB of experts; device memory holds fifteen and a half and the
		// addressable host heap fifteen and a half, and a submission that
		// reaches past either is refused — vk/residency_test.go walks that wall
		// up a gibibyte at a time. Together they are thirty-one, which is
		// enough, so the blocks that fit on the card go on the card and the
		// rest go beside it. A block on the card needs no cache and no fetches;
		// a block beside it gets both.
		//
		// The card is filled first because a resident block is eighty times
		// faster than a fetched one, and blocks are alike: which of them go
		// there does not matter, only how many.
		hold := m.d.Upload
		if !m.roomOnCard(len(gateUpExps) + len(downExps)) {
			hold = m.d.HostResident
			b.beside = true
		}
		split := splitQ4_0
		if m.expertQuant == nn.Q8_0 {
			split = splitQ8_0
		}
		if b.gateUp, err = hold(split(gateUpExps, m.experts*2*m.ffn, m.dim)); err != nil {
			return fail(err)
		}
		if b.down, err = hold(split(downExps, m.experts*m.dim, m.ffn)); err != nil {
			return fail(err)
		}
		if m.slots > 0 && b.beside {
			if err := m.cacheKernels(); err != nil {
				return fail(err)
			}
			// The slice of the card this block keeps. One expert's size is the
			// pool's divided by the experts in it — the split layout is by
			// expert and contiguous, which is what lets a fetch be one range.
			for _, spec := range []struct {
				into **Buffer
				pool *Buffer
			}{{&b.cacheGateUp, b.gateUp}, {&b.cacheDown, b.down}} {
				if *spec.into, err = m.d.Local(spec.pool.Size()/m.experts*m.slots, bufferUsageStorage); err != nil {
					return fail(err)
				}
			}
			// Where every expert is (nowhere, to start), what every slot holds
			// (nothing), when each was last wanted, and the clock. See
			// shaders/moe_admit.comp for the layout.
			table := make([]int32, m.experts+2*m.slots+1)
			for i := 0; i < m.experts+m.slots; i++ {
				table[i] = -1
			}
			if b.table, err = m.d.Upload(asBytesInt32(table)); err != nil {
				return fail(err)
			}
			if b.fills, err = m.d.Upload(make([]byte, (1+2*expertsUsed*maxColumns)*4)); err != nil {
				return fail(err)
			}
		}
	}
	// The shared branch's gate and up, one after the other, which is the
	// layout the mixture's own stack already has. They are joined before the
	// packing and not after: every packing here is row by row, so a joined
	// matrix of twice the rows packs to the same bytes as the two apart.
	joined := make([]byte, 0, len(gate)+len(up))
	joined = append(append(joined, gate...), up...)
	gateUpLayout, err := quantLayout(f.GateUp, joined, 2*dense, m.dim)
	if err != nil {
		return fail(fmt.Errorf("vk: the shared gate and up: %w", err))
	}
	if b.denseGateUp, err = m.d.Upload(gateUpLayout); err != nil {
		return fail(err)
	}
	downLayout, derr := quantLayout(f.Down, down, m.dim, dense)
	if derr != nil {
		return fail(fmt.Errorf("vk: the shared down: %w", derr))
	}
	if b.denseDown, err = m.d.Upload(downLayout); err != nil {
		return fail(err)
	}
	gateUpPipe, gerr := m.fusedFor(f.GateUp)
	if gerr != nil {
		return fail(gerr)
	}
	gateUpProd, gperr := m.products.get(f.GateUp)
	if gperr != nil {
		return fail(fmt.Errorf("vk: the shared gate and up: %w", gperr))
	}
	downProd, dperr := m.products.get(f.Down)
	if dperr != nil {
		return fail(fmt.Errorf("vk: the shared down: %w", dperr))
	}

	type setSpec struct {
		into *(*Set)
		pipe *Pipeline
		bufs []*Buffer
	}
	sets := []setSpec{
		{&b.setDenseUp, gateUpPipe, []*Buffer{b.denseGateUp, m.dxq, m.dxs, m.zero, m.gelu, m.daq, m.das}},
		// The same weights through the tiled product, which is the wide
		// pass's path: same layout on the card, so the matrix is uploaded
		// once and the two kernels read it the same way.
		{&b.setDenseProd, gateUpProd, []*Buffer{b.denseGateUp, m.dxq, m.dxs, m.gateOut}},
		{&b.setDenseDn, downProd, []*Buffer{b.denseDown, m.daq, m.das, m.dout}},
	}
	if m.splitDown > 1 {
		sets = append(sets, setSpec{&b.setDenseDnParts, downProd,
			[]*Buffer{b.denseDown, m.daq, m.das, m.doutParts}})
	}
	if m.experts > 0 {
		// The by-column path reads the cache when there is one and the pool
		// when there is not; the by-expert path always reads the pool, because
		// a prompt wants every expert of a block and a cache of a few dozen has
		// nothing to offer it. The two paths already had their own sets, so
		// this is a binding and not a branch.
		up, down := b.gateUp, b.down
		if b.cacheGateUp != nil {
			up, down = b.cacheGateUp, b.cacheDown
		}
		expUp, expDown := m.gateUp, m.down
		if m.gateUpQ80 != nil {
			expUp, expDown = m.gateUpQ80, m.downQ80
		}
		sets = append(sets,
			setSpec{&b.setGateUp, expUp, []*Buffer{up, m.xq, m.xs, m.ids, m.gelu, m.aq, m.as}},
			setSpec{&b.setDown, expDown, []*Buffer{down, m.aq, m.as, m.ids, m.cw, m.out}},
			setSpec{&b.setIDProd, m.idProduct,
				[]*Buffer{b.gateUp, m.xq, m.xs, m.gateOut, m.counts, m.pairs, m.plan}},
			setSpec{&b.setIDDown, m.idProduct,
				[]*Buffer{b.down, m.aq, m.as, m.dpart, m.counts, m.pairs, m.plan}},
		)
		if b.cacheGateUp != nil {
			sets = append(sets,
				setSpec{&b.setAdmit, m.admit, []*Buffer{m.ids, b.table, b.fills}},
				setSpec{&b.setFillUp, m.fill, []*Buffer{b.gateUp, b.cacheGateUp, b.fills}},
				setSpec{&b.setFillDown, m.fill, []*Buffer{b.down, b.cacheDown, b.fills}},
			)
		}
	}
	for i, spec := range sets {
		if spec.pipe == nil {
			return fail(fmt.Errorf("vk: descriptor %d of this block names a kernel that was never built", i))
		}
		if *spec.into, err = spec.pipe.NewSet(spec.bufs); err != nil {
			return fail(err)
		}
	}
	m.blocks = append(m.blocks, b)
	return nil
}

// Profile is Stack.Profile, forwarded: one stamp between the two halves.
func (m *Mixture) Profile(t *Timeline) { m.tl = t }

// mark names a span inside the block, and is nothing at all when no timeline
// is set. A stamp only reads the clock, but a span is only honest if what it
// measures has finished, so the barrier that pins it down goes in here — and
// stays out of the recording the rest of the time, where the two branches are
// meant to run over each other.
func (m *Mixture) mark(r *Recorder, label string) {
	if m.tl == nil {
		return
	}
	r.Barrier()
	m.tl.Stamp(r, label)
}

// RecordSharedUp and RecordSharedDown issue the shared branch's two products
// on their own, ahead of the rest of the block, and say whether they did.
//
// The shared branch of a mixture block reads what the residual kernel wrote
// and nothing the routing writes — stack.go binds its quantized input to the
// same dispatch that writes the residual. The routing beside it is three
// dispatches of almost nothing: a norm, a hundred and twenty-eight logits, and
// a sort of a hundred and twenty-eight numbers. Serialized behind their own
// barriers those cost six and a half microseconds each, which is what a
// dispatch of one workgroup costs to traverse the pipeline whatever is in it —
// measured, by serializing ten copies of the attention norm and reading the
// slope.
//
// So they are issued as passengers instead. The gate-and-up product carries
// the router's norm, the down product carries the router's logits, and the
// card runs each pair together because nothing in either reads the other. The
// arithmetic is untouched: the same kernels read the same bytes and write the
// same answers, and only what they ride beside changes.
//
// One column only. A prompt's shared branch is a tiled product with a barrier
// inside it, and the prompt is not the side that needs this.
func (m *Mixture) RecordSharedUp(r *Recorder, block, columns int) bool {
	if m.blocks[block].golem != nil || passWidth(columns) != 1 {
		// A Golem branch is one recording, not two halves with the experts
		// between them: there are no experts to put there.
		return false
	}
	dense := m.blocks[block].dense
	shared := moePush{dim: uint32(m.dim), ffn: uint32(dense), used: 1, act: uint32(m.act), split: 1}
	r.Dispatch(m.blocks[block].setDenseUp, uint32(dense/nn.QuantBlock), unsafe.Pointer(&shared))
	return true
}

func (m *Mixture) RecordSharedDown(r *Recorder, block, columns int) bool {
	if m.blocks[block].golem != nil || passWidth(columns) != 1 {
		return false
	}
	shared := moePush{dim: uint32(m.dim), ffn: uint32(m.blocks[block].dense), used: 1, act: uint32(m.act), split: 1}
	r.Dispatch(m.blocks[block].setDenseDn, m.productGroups(1, m.dim), unsafe.Pointer(&shared))
	return true
}

// Record puts one block's two branches into a recording without submitting it,
// which is what running a whole token in one submission needs. The inputs and
// the routing must already be in the buffers the accessors below name, and
// columns is the width of the pass: more than one is a stretch of a prompt,
// and only the shared branch can take it — see the note beside the wide
// pipelines above.
//
// sharedUp and sharedDown say those two products have already been issued by
// the two calls above, and this recording must not issue them twice.
func (m *Mixture) Record(r *Recorder, block, columns int, sharedUp, sharedDown bool) {
	if b := m.blocks[block]; b.golem != nil {
		if err := m.recordGolem(r, block, columns); err != nil {
			panic(fmt.Sprintf("vk: the Golem feed forward refused a pass of %d: %v", columns, err))
		}
		return
	}
	experts := moePush{dim: uint32(m.dim), ffn: uint32(m.ffn), used: expertsUsed, act: uint32(m.act),
		cap: uint32(maxColumns), split: 1}
	b := m.blocks[block]
	shared := moePush{dim: uint32(m.dim), ffn: uint32(b.dense), used: 1, act: uint32(m.act), split: 1}
	width := passWidth(columns)
	up, down := uint32(b.dense/nn.QuantBlock), m.productGroups(width, m.dim)
	// Nothing in either branch waits on the other, so they go in without a
	// barrier between them and the card runs them together.
	// A token reads the expert stack a column at a time — eight matrices for
	// one position, and nothing between two positions to share. A prompt reads
	// it by expert instead: shaders/moe_scatter.comp turns the routing inside
	// out, and the two halves below walk one expert's list of columns rather
	// than one column's list of experts. Same answer, and the stack read once
	// for a pass instead of once for each of its columns.
	//
	// Which is cheaper depends on the width, and byExpertFrom says where they
	// cross. This used to read `columns > 1`, which made a pass of two columns
	// the worst of both: a hundred and twenty-eight experts read to answer
	// sixteen pairs. A server drawing a token for each of two conversations
	// lives at exactly that width.
	byExpert := m.experts > 0 && columns >= m.byExpertFrom
	bn := uint32(idBN(m.coop))
	if byExpert {
		scat := scatterPush{columns: uint32(columns), used: expertsUsed,
			experts: uint32(m.experts), cap: uint32(maxColumns), bn: bn}
		r.Dispatch(m.scatterSet, 1, unsafe.Pointer(&scat))
		r.Barrier()
		m.tl.Stamp(r, "moe scatter")

		// The gate and up halves as one product of 2*ffn rows, then the
		// activation over what it wrote. Two kernels where there was one, and
		// shaders/moe_act.comp's header says what that trade buys: the fused
		// kernel kept an accumulator a column in registers, so it carried eight
		// columns and read the expert stack once per eight rather than once.
		prod := moePush{dim: uint32(2 * m.ffn), ffn: uint32(m.dim), used: expertsUsed,
			act: uint32(m.act), bycol: 1, cap: uint32(maxColumns), split: 1}
		prodRows := uint32((2*m.ffn + matmulRows - 1) / matmulRows)
		if m.coop {
			prodRows = uint32((2*m.ffn + idProductCoopBM - 1) / idProductCoopBM)
		}
		r.Dispatch(b.setIDProd, prodRows*uint32(idPlanMax(m.experts, columns, idBN(m.coop))), unsafe.Pointer(&prod))
		r.Barrier()
		m.tl.Stamp(r, "moe expert gate/up")

		act := moePush{dim: uint32(2 * m.ffn), ffn: uint32(m.ffn), used: expertsUsed,
			act: uint32(m.act), cap: uint32(maxColumns)}
		r.DispatchColumns(m.idActSet, uint32((m.ffn+255)/256), uint32(columns*expertsUsed), unsafe.Pointer(&act))
		m.mark(r, "moe expert act")
	} else if m.experts > 0 {
		// The cache, when there is one: the identifiers the pick wrote become
		// slots, and whatever is missing is fetched from the pool before either
		// product reads it. Both kernels are inside the same recording as
		// everything else — the routing is on the card and nothing here asks
		// the host anything.
		if b.setAdmit != nil {
			ad := admitPush{Experts: uint32(m.experts), Slots: uint32(m.slots),
				Used: expertsUsed, Columns: uint32(columns)}
			r.Dispatch(b.setAdmit, 1, unsafe.Pointer(&ad))
			r.Barrier()
			for _, spec := range []struct {
				set   *Set
				words uint32
			}{
				{b.setFillUp, uint32(b.cacheGateUp.Size()/m.slots) / 4},
				{b.setFillDown, uint32(b.cacheDown.Size()/m.slots) / 4},
			} {
				fp := fillPush{Words: spec.words, Groups: fillGroups}
				r.Dispatch(spec.set, uint32(expertsUsed*columns)*fillGroups, unsafe.Pointer(&fp))
			}
			r.Barrier()
			m.tl.Stamp(r, "moe fetch")
		}
		// A dispatch a column, each reading that column's own eight matrices.
		// The columns write disjoint rows of the intermediate, so nothing
		// between them has to wait.
		for c := 0; c < columns; c++ {
			at := experts
			at.col = uint32(c)
			r.Dispatch(b.setGateUp, uint32(expertsUsed*m.ffn/nn.QuantBlock), unsafe.Pointer(&at))
		}
	}
	switch {
	case width >= tiledColumns:
		// The tiled product and then the activation, which is two kernels
		// where the fused one was a kernel. shaders/moe_act.comp says why:
		// the fused kernel carries eight columns because that is what a wave
		// holds, so a pass of two hundred and fifty-six ran it thirty-two
		// times and read the gate and up matrices thirty-two times with it.
		product := moePush{dim: uint32(2 * b.dense), ffn: uint32(m.dim), used: 1, split: 1}
		r.DispatchWide(b.setDenseProd, width, m.productGroups(width, 2*b.dense), unsafe.Pointer(&product))
		r.Barrier()
		gelu := moePush{dim: uint32(2 * b.dense), ffn: uint32(b.dense), used: 1, act: uint32(m.act)}
		r.DispatchColumns(m.actSet, uint32((b.dense+255)/256), uint32(width), unsafe.Pointer(&gelu))
	case width > 1:
		gate := gateColumns
		if width < gate {
			gate = width
		}
		for c := 0; c < width; c += gate {
			at := shared
			at.col = uint32(c)
			r.DispatchWide(b.setDenseUp, gate, up, unsafe.Pointer(&at))
		}
	default:
		if !sharedUp {
			r.Dispatch(b.setDenseUp, up, unsafe.Pointer(&shared))
		}
	}
	r.Barrier()
	m.tl.Stamp(r, "moe shared gate/up")
	if byExpert {
		downPush := moePush{dim: uint32(m.dim), ffn: uint32(m.ffn), used: expertsUsed,
			act: uint32(m.act), bycol: 0, cap: uint32(maxColumns), split: 1}
		rows := uint32((m.dim + matmulRows - 1) / matmulRows)
		if m.coop {
			rows = uint32((m.dim + idProductCoopBM - 1) / idProductCoopBM)
		}
		r.Dispatch(b.setIDDown, rows*uint32(idPlanMax(m.experts, columns, idBN(m.coop))), unsafe.Pointer(&downPush))
		m.mark(r, "moe expert down")
	} else if m.experts > 0 {
		for c := 0; c < columns; c++ {
			at := experts
			at.col = uint32(c)
			r.Dispatch(b.setDown, uint32(m.dim/downOuts), unsafe.Pointer(&at))
		}
	}
	if b.setDenseDnParts != nil && width >= tiledColumns {
		split := shared
		split.split = uint32(m.splitDown)
		r.DispatchWide(b.setDenseDnParts, width, down*uint32(m.splitDown), unsafe.Pointer(&split))
		r.Barrier()
		fold := moePush{dim: uint32(m.dim), ffn: uint32(width), used: uint32(m.splitDown)}
		r.Dispatch(m.reduceSet, uint32((m.dim*width+255)/256), unsafe.Pointer(&fold))
	} else if width > 1 {
		r.DispatchWide(b.setDenseDn, width, down, unsafe.Pointer(&shared))
	} else if !sharedDown {
		r.Dispatch(b.setDenseDn, down, unsafe.Pointer(&shared))
	}
	r.Barrier()
	m.tl.Stamp(r, "moe shared down")
	if byExpert {
		// The eight rows a column's experts wrote, weighted and added. It
		// waits on the down projection above and on nothing else, so it goes
		// in after the shared branch rather than between the two.
		fold := combinePairsPush{dim: uint32(m.dim), used: expertsUsed, columns: uint32(columns)}
		r.Dispatch(m.combineSet, uint32((m.dim*columns+255)/256), unsafe.Pointer(&fold))
		m.mark(r, "moe combine pairs")
	}
}

// The buffers a kernel upstream writes and one downstream reads, so that a
// whole token can be recorded without anything crossing the bus.

// ExpertInput is where the expert branch reads its normed input, Q8_0.
func (m *Mixture) ExpertInput() (*Buffer, *Buffer) { return m.xq, m.xs }

// SharedInput is the same for the branch beside it, which reads the residual
// under a different norm.
func (m *Mixture) SharedInput() (*Buffer, *Buffer) { return m.dxq, m.dxs }

// Routing is the chosen experts and their weights, which the router writes.
func (m *Mixture) Routing() (*Buffer, *Buffer) { return m.ids, m.cw }

// Outputs are the two branches' answers, unnormed and unadded.
func (m *Mixture) Outputs() (shared, experts *Buffer) { return m.dout, m.out }

func (m *Mixture) Close() {
	if m.products != nil {
		m.products.Close()
		m.products = nil
	}
	if m.gateUpQ4K != nil {
		m.gateUpQ4K.Close()
		m.gateUpQ4K = nil
	}
	if m.gateUpQ3K != nil {
		m.gateUpQ3K.Close()
		m.gateUpQ3K = nil
	}
	if m.gateUpQ2K != nil {
		m.gateUpQ2K.Close()
		m.gateUpQ2K = nil
	}
	if m.dxf != nil {
		m.dxf.Close()
		m.dxf = nil
	}
	for _, b := range m.blocks {
		if b.golem != nil {
			b.golem.Close()
			b.golem = nil
		}
	}
	if m.golemScratch != nil {
		m.golemScratch.Close()
		m.golemScratch = nil
	}
	for _, b := range m.blocks {
		b.close()
	}
	m.blocks = nil
	m.perLayer.close()
	m.perLayer = nil
	for _, b := range []**Buffer{
		&m.gateOut, &m.das, &m.daq, &m.doutParts, &m.dout, &m.dxs, &m.dxq,
		&m.as, &m.aq, &m.out, &m.cw, &m.ids, &m.xs, &m.xq,
		&m.dpart, &m.plan, &m.pairs, &m.counts,
		&m.zero, &m.gelu,
	} {
		if *b != nil {
			(*b).Close()
			*b = nil
		}
	}
	for _, s := range []**Set{&m.reduceSet, &m.actSet, &m.idActSet, &m.scatterSet, &m.combineSet} {
		if *s != nil {
			(*s).Close()
			*s = nil
		}
	}
	for _, p := range []**Pipeline{
		&m.denseDown, &m.down, &m.gateUp, &m.activate, &m.idActivate, &m.reduce,
		&m.idProduct, &m.scatter, &m.idCombine, &m.admit, &m.fill,
		&m.gateUpQ80, &m.downQ80,
	} {
		if *p != nil {
			(*p).Close()
			*p = nil
		}
	}
}

func (b *mixtureBlock) close() {
	for _, s := range []**Set{
		&b.setDenseDn, &b.setDenseDnParts, &b.setDenseUp, &b.setDenseProd,
		&b.setDown, &b.setGateUp, &b.setIDProd, &b.setIDDown,
		&b.setAdmit, &b.setFillUp, &b.setFillDown,
	} {
		if *s != nil {
			(*s).Close()
			*s = nil
		}
	}
	for _, x := range []**Buffer{&b.cacheGateUp, &b.cacheDown, &b.table, &b.fills,
		&b.denseDown, &b.denseGateUp, &b.down, &b.gateUp} {
		if *x != nil {
			(*x).Close()
			*x = nil
		}
	}
}

// rowBytesQ4_0 is what one row of that many inputs occupies.
func rowBytesQ4_0(cols int) int { return cols / nn.QuantBlock * 18 }

// splitQ4_0 rewrites rows so that a shader can reach them.
//
// A Q4_0 block is an fp16 scale followed by sixteen bytes of nibbles, and
// eighteen is not a multiple of four: every other block of a row would begin
// off alignment, and a shader indexing a uint array would pay for it on every
// load. So a row is split in two — all of its scales, then all of its nibbles
// — which is the same bytes in the same number, with both halves aligned. The
// block count is even on every shape this reads, so the nibbles start aligned
// too.
func splitQ4_0(src []byte, rows, cols int) []byte {
	nb := cols / nn.QuantBlock
	stride := nb * 18
	dst := make([]byte, len(src))
	splitRows(src, dst, rows, stride, stride, func(in, out []byte) {
		nibbles := out[2*nb:]
		for b := 0; b < nb; b++ {
			block := in[b*18 : (b+1)*18]
			binary.LittleEndian.PutUint16(out[2*b:], binary.LittleEndian.Uint16(block))
			copy(nibbles[b*16:], block[2:])
		}
	})
	return dst
}

// splitQ8_0 rewrites rows so that a shader can reach them, for the same reason
// splitQ4_0 does and with the same shape: a Q8_0 block is an fp16 scale and
// thirty-two signed bytes, and thirty-four is no more a multiple of four than
// eighteen is. Scales first, then the bytes.
//
// The weights come out signed and centred, so a reader has no correction term
// against a Q8_0 activation — see the note beside splitQ6_K. Q4_0's nibble is
// nought to fifteen and its weight that less eight, which is what makes the
// second term in shaders/moe_gateup.comp's Q4_0 branch necessary and this one's
// absence right.
func splitQ8_0(src []byte, rows, cols int) []byte {
	nb := cols / nn.QuantBlock
	stride := nb * 34
	dst := make([]byte, len(src))
	splitRows(src, dst, rows, stride, stride, func(in, out []byte) {
		data := out[2*nb:]
		for b := 0; b < nb; b++ {
			block := in[b*34 : (b+1)*34]
			binary.LittleEndian.PutUint16(out[2*b:], binary.LittleEndian.Uint16(block))
			copy(data[b*32:], block[2:])
		}
	})
	return dst
}

// splitRows is the shape every relayout below has: a matrix is rewritten one
// row at a time, and the rows do not look at each other.
//
// It runs them over the cores, which is not a detail. These functions are what
// a checkpoint load spends its time in — 55 seconds of one core for a 12B
// Q4_K_M, 45 for the 27B — because a relayout reads and writes every byte of
// the model and does it in Go. Nothing about it was ever sequential; it simply
// had never been asked.
//
// nn.InParallel decides whether the work justifies a split, so a small matrix
// still runs on the caller's goroutine and pays nothing for the question.
func splitRows(src, dst []byte, rows, inStride, outStride int, row func(in, out []byte)) {
	// A matrix of a few megabytes is laid out on the calling goroutine. The
	// workers are one pool behind one lock, and Qwen4's expert cache lays out
	// a dozen experts a token from as many goroutines at once: through the
	// pool they took turns, and each turn left eight cores spinning after it.
	if rows*outStride < splitSerialBytes {
		for r := 0; r < rows; r++ {
			row(src[r*inStride:(r+1)*inStride], dst[r*outStride:(r+1)*outStride])
		}
		return
	}
	nn.InParallel(rows, rows*outStride, func(start, end int) {
		for r := start; r < end; r++ {
			row(src[r*inStride:(r+1)*inStride], dst[r*outStride:(r+1)*outStride])
		}
	})
}

// packNibbles writes sixteen bytes of Q4_0 order from thirty-two bytes of
// K-quant nibbles at shift: byte j is weight j's nibble low and weight
// j+16's high. Eight bytes a step.
func packNibbles(dst, q []byte, shift uint) {
	const low = 0x0F0F0F0F0F0F0F0F
	for j := 0; j < 16; j += 8 {
		a := binary.LittleEndian.Uint64(q[j:])
		b := binary.LittleEndian.Uint64(q[j+16:])
		binary.LittleEndian.PutUint64(dst[j:], (a>>shift)&low|((b>>shift)&low)<<4)
	}
}

// splitSerialBytes is the size under which splitRows does not ask the pool.
const splitSerialBytes = 4 << 20

// rowBytesQ4_K is what one row of that many inputs occupies once splitQ4_K has
// had it: eighteen bytes to a block of thirty-two, which is the format's own.
// The split moves bytes and adds none.
func rowBytesQ4_K(cols int) int { return cols / nn.QuantBlock * 18 }

// splitQ4_K rewrites a Q4_K matrix so that a shader can reach a block of
// thirty-two, without spending a byte more than the file does.
//
// Q5_K got a block that stands wholly alone — splitQ5_K folds d*sc and dmin*m
// into an fp16 pair a block — and that costs two bytes a block, twenty-two to
// twenty-four. The same treatment here would take Q4_K's eighteen to twenty,
// which is Q4_1's rate: eleven percent, or 1.26 GiB on the 27B's Q4_K tensors,
// on a card that the same model's Q4_0 build already overflows. Q4_K is most of
// a K-quant mix, so the rate is the format and there is nothing to trade.
//
// So the superblock's header stays a header and only moves. A row becomes
//
//	[0,    16nsb)  the superblocks' own sixteen-byte headers, verbatim:
//	               d and dmin as an fp16 pair, then the twelve bytes of
//	               six-bit scales and minima
//	[2nb,    18nb)  the nibbles, sixteen bytes a block, in Q4_0's own order —
//	               low nibble of byte j is weight j, high nibble is weight j+16
//
// and 16nsb is 2nb, so the nibbles begin exactly where splitQ4_0 puts its own:
// a Q4_K block is read with Q4_0's offset arithmetic and one indexed load into
// a header region of sixteen bytes per two hundred and fifty-six weights, which
// is a quarter of a kilobyte for a row of four thousand and stays in cache for
// as long as a tile is on those rows.
//
// What the reader pays for that is the six-bit unpacking, which the file does
// not spare anybody: llama.cpp's Vulkan backend uploads a Q4_K tensor
// untouched and unpacks the same twelve bytes in every one of its kernels.
// What it saves is the nibble order: the sub-blocks of a superblock interleave
// two at a time over the same thirty-two bytes, so a reader of the file's order
// cannot take sixteen contiguous bytes and call them a block. Here it can, and
// the staging is splitQ4_0's with the minimum subtracted instead of eight.
func splitQ4_K(src []byte, rows, cols int) []byte {
	const superBytes = 144
	nb := cols / nn.QuantBlock // blocks of thirty-two
	nsb := cols / nn.SuperBlock
	stride := nsb * superBytes
	dst := make([]byte, rows*stride)
	splitRows(src, dst, rows, stride, stride, func(in, out []byte) {
		nibbles := out[2*nb:]
		for sb := 0; sb < nsb; sb++ {
			block := in[sb*superBytes : (sb+1)*superBytes]
			copy(out[16*sb:], block[:16])
			qs := block[16:]
			for i := 0; i < 8; i++ {
				b := sb*8 + i
				packNibbles(nibbles[b*16:b*16+16], qs[(i/2)*32:], uint(4*(i&1)))
			}
		}
	})
	return dst
}

// rowBytesQ6_K is what one row of that many inputs occupies once splitQ6_K has
// had it: the format's own two hundred and ten bytes to a superblock, rounded
// up to a whole number of words.
//
// The rounding is at most two bytes a row and it is not optional. Two hundred
// and ten is not a multiple of four, so on a matrix with an odd number of
// superblocks to a row — 3840 columns is fifteen of them, which is Gemma 4's
// attention width — every other row would begin off alignment and a shader
// indexing a uint array would read across the boundary on every load.
func rowBytesQ6_K(cols int) int { return (cols/nn.SuperBlock*210 + 3) &^ 3 }

// q6kBlockBase is where a row's blocks begin: past its scales and magnitudes,
// on a word. The same two bytes rowBytesQ6_K rounds a row up by are spent here
// when a row has an odd number of superblocks, and none when it does not.
func q6kBlockBase(nsb int) int { return (18*nsb + 3) &^ 3 }

// splitQ6_K rewrites a Q6_K matrix into blocks of thirty-two a thread can take.
//
// Q6_K's own order is the awkward one of the three. A superblock is traversed
// in halves of a hundred and twenty-eight, and inside a half the four groups of
// thirty-two draw their low nibbles from two bytes sixty-four apart and their
// two high bits from two bit positions of a third — so four weights that are
// consecutive in the matrix are not consecutive anywhere in the file.
// nn/dequant_q6_k.go is that walk written out, and it is done once here.
//
// A row becomes
//
//	[0,      16nsb)  the signed group scales, sixteen a superblock, verbatim
//	[16nsb,  18nsb)  the fp16 magnitudes, one a superblock
//	[q6kBlockBase, ..)  twenty-four bytes a block of thirty-two: two words of
//	                  high bit pairs, two bits a weight at bit 2l, then
//	                  sixteen bytes of low nibbles in Q4_0's order
//
// which is 18nsb + 192nsb = 210nsb, the format's own count. The scales come
// first because sixteen bytes a superblock is aligned whatever nsb is, where
// two is not; rowBytesQ6_K says what pays for the rest of the alignment.
//
// The scales stay a header rather than being folded into the block, for
// splitQ4_K's reason: a group scale covers sixteen weights, so folding would
// put two fp16 in every block and take twenty-four bytes to twenty-eight.
//
// What the packing buys a reader is the recentring. A Q6_K magnitude is nought
// to sixty-three and its weight is that less thirty-two — minus thirty-two to
// thirty-one, which is a signed byte. A reader that subtracts as it unpacks has
// therefore no correction term at all against a Q8_0 activation, where Q4_0's
// eight and the other K-quants' minimum both need one.
func splitQ6_K(src []byte, rows, cols int) []byte {
	const superBytes = 210
	nsb := cols / nn.SuperBlock
	inStride := nsb * superBytes
	outStride := rowBytesQ6_K(cols)
	dst := make([]byte, rows*outStride)
	splitRows(src, dst, rows, inStride, outStride, func(in, out []byte) {
		// The walk's scratch, one to a row and so one to a worker: a superblock
		// is undone into it in the file's order and read out of it in the
		// card's.
		var q [nn.SuperBlock]uint8
		blocks := out[q6kBlockBase(nsb):]
		for sb := 0; sb < nsb; sb++ {
			block := in[sb*superBytes : (sb+1)*superBytes]
			low, high, scales := block[0:128], block[128:192], block[192:208]
			copy(out[16*sb:], scales)
			copy(out[16*nsb+2*sb:], block[208:210])

			for half := 0; half < 2; half++ {
				l := low[half*64 : half*64+64]
				h := high[half*32 : half*32+32]
				d := q[half*128 : half*128+128]
				for i := 0; i < 32; i++ {
					d[i] = l[i]&0x0F | (h[i]>>0&3)<<4
					d[i+32] = l[i+32]&0x0F | (h[i]>>2&3)<<4
					d[i+64] = l[i]>>4 | (h[i]>>4&3)<<4
					d[i+96] = l[i+32]>>4 | (h[i]>>6&3)<<4
				}
			}

			for i := 0; i < 8; i++ {
				pack := blocks[(sb*8+i)*24 : (sb*8+i)*24+24]
				vals := q[i*32 : i*32+32]
				var hi [2]uint32
				for j := 0; j < 16; j++ {
					lo, up := vals[j], vals[j+16]
					pack[8+j] = lo&0x0F | (up&0x0F)<<4
					hi[0] |= uint32(lo>>4) << uint(2*j)
					hi[1] |= uint32(up>>4) << uint(2*j)
				}
				binary.LittleEndian.PutUint32(pack[0:], hi[0])
				binary.LittleEndian.PutUint32(pack[4:], hi[1])
			}
		}
	})
	return dst
}

// splitQ4_1 is splitQ4_0 for the format with a minimum beside the scale: the
// twenty bytes of a block are a scale, a minimum, and sixteen nibble pairs, and
// the kernels want all the scale-and-minimum pairs of a row before any of its
// nibbles.
func splitQ4_1(src []byte, rows, cols int) []byte {
	nb := cols / nn.QuantBlock
	stride := nb * 20
	dst := make([]byte, len(src))
	splitRows(src, dst, rows, stride, stride, func(in, out []byte) {
		nibbles := out[4*nb:]
		for b := 0; b < nb; b++ {
			block := in[b*20 : (b+1)*20]
			copy(out[4*b:], block[:4])
			copy(nibbles[b*16:], block[4:])
		}
	})
	return dst
}

// asBytes views a float slice as the bytes behind it, for an upload.
// asBytesInt32 is a slice of signed words as the bytes behind them.
func asBytesInt32(v []int32) []byte {
	if len(v) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(v)*4)
}

func asBytes(f []float32) []byte {
	return unsafe.Slice((*byte)(unsafe.Pointer(&f[0])), len(f)*4)
}

func (m *Mixture) productGroups(width, outputs int) uint32 {
	return coopProductGroups(m.coop, width, outputs)
}

// rowBytesQ5_K is what one row of that many inputs occupies once splitQ5_K has
// had it: twenty-four bytes to a block of thirty-two, against the format's own
// twenty-two.
func rowBytesQ5_K(cols int) int { return cols / nn.QuantBlock * 24 }

// splitQ5_K rewrites a Q5_K matrix into blocks of thirty-two that stand alone.
//
// This is the one format here whose blocks do not: a Q5_K superblock is two
// fp16 magnitudes, twelve bytes of six-bit scales and minima for its eight
// sub-blocks, thirty-two bytes of fifth bits, and a hundred and twenty-eight
// of nibbles — and the fifth bits are *bit-sliced*, so sub-block i is bit i of
// all thirty-two of those bytes. A kernel that wants one sub-block has to read
// all thirty-two, and the header on top of that. Staged a sub-block to a
// thread, which is the shape every other product here has, that is eighty
// bytes read where twenty-two are wanted.
//
// That is why the delta net's output projection was the last matrix in the
// model still on a hand-rolled tile at a quarter of the cooperative kernel's
// throughput: the cooperative kernel stages a block to a thread and there was
// no way to give it one. So the block is made to stand alone here instead, on
// the way to the card, once:
//
//	[0,      4nb)  d1 and m1, one fp16 pair a block, already multiplied out
//	[4nb,    8nb)  the fifth bits, one uint a block, bit l for weight l
//	[8nb,   24nb)  the nibbles, sixteen bytes a block, in Q4_0's own order —
//	               low nibble of byte j is weight j, high nibble is weight j+16
//
// Six bits a weight where the format spends five and a half, and in exchange
// the staging is Q4_0's with three more instructions: spread four bits over
// four bytes, or them into the nibbles, and subtract a minimum instead of
// eight. shaders/matmul_coop.comp reads this under -DQ5K.
//
// The scale and minimum are folded here rather than staged, which the format
// does not lose anything by: d*sc[i] and dmin*m[i] are what every reader
// computed anyway, and an fp16 pair a block is what Q4_1 already carries.
func splitQ5_K(src []byte, rows, cols int) []byte {
	const superBytes = 176
	nb := cols / nn.QuantBlock // blocks of thirty-two
	nsb := cols / 256          // superblocks
	inStride := nsb * superBytes
	outStride := nb * 24
	dst := make([]byte, rows*outStride)
	splitRows(src, dst, rows, inStride, outStride, func(in, out []byte) {
		highs := out[4*nb:]
		nibbles := out[8*nb:]
		for sb := 0; sb < nsb; sb++ {
			block := in[sb*superBytes : (sb+1)*superBytes]
			d := nn.Widen(binary.LittleEndian.Uint16(block[0:]))
			dmin := nn.Widen(binary.LittleEndian.Uint16(block[2:]))
			raw := block[4:16]
			qh := block[16:48]
			qs := block[48:176]

			var sc, m [8]uint8
			for i := 0; i < 4; i++ {
				sc[i] = raw[i] & 63
				m[i] = raw[i+4] & 63
				sc[i+4] = (raw[i+8] & 0xF) | ((raw[i] >> 6) << 4)
				m[i+4] = (raw[i+8] >> 4) | ((raw[i+4] >> 6) << 4)
			}

			for i := 0; i < 8; i++ {
				b := sb*8 + i
				d1 := d * float32(sc[i])
				m1 := dmin * float32(m[i])
				binary.LittleEndian.PutUint16(out[4*b:], nn.Narrow(d1))
				binary.LittleEndian.PutUint16(out[4*b+2:], nn.Narrow(m1))

				// Q4_0's order: byte j carries weight j low and weight j+16
				// high, so that the staging can mask 0x0F0F0F0F and shift by
				// four exactly as it does for a Q4_0 block.
				packNibbles(nibbles[b*16:b*16+16], qs[(i/2)*32:], uint(4*(i&1)))
				// Bit i of each of the thirty-two qh bytes, eight at a time:
				// the multiply moves byte k's bit to bit k of the top byte.
				var hi uint32
				for k := 0; k < 4; k++ {
					x := binary.LittleEndian.Uint64(qh[8*k:])
					hi |= uint32(((x>>uint(i))&0x0101010101010101)*0x0102040810204080>>56) << uint(8*k)
				}
				binary.LittleEndian.PutUint32(highs[4*b:], hi)
			}
		}
	})
	return dst
}

// Expect says how many blocks will be added, which the residency has to know
// before the first of them arrives: how much of the card a pool may take
// depends on how many pools there are.
func (m *Mixture) Expect(blocks int) { m.blockCount = blocks }

// plan decides how many blocks keep their experts on the card and how large a
// cache the rest get, from one block's pool in bytes.
//
// **The card is not filled with whole blocks first, which is the arrangement
// this had and it was backwards.** A gibibyte spent on a resident block spares
// that block's misses and nothing else; the same gibibyte spent on cache raises
// the hit rate of *every* block that is not resident. With the rates
// gemma/expert_cache_test.go measures — a hundred and sixty per cent of a pool's
// first eighth answered, and still four fifths of the fifth — the cache wins by
// four to twelve times over the whole useful range.
//
// So the card keeps the fewest blocks that make the rest fit in the aperture,
// and everything left over becomes cache. The aperture is the hard constraint:
// a submission that reaches past it is refused outright, where a cache that is
// too small is merely slow.
func (m *Mixture) planResidency(pool int) {
	m.planned = true
	if m.blockCount < 1 || pool <= 0 {
		m.resident = m.blockCount
		return
	}
	free := m.d.DeviceLocalFree()
	if free == 0 {
		free = m.d.DeviceLocalBytes()
	}
	// What the model needs on the card besides its experts: the attention, the
	// shared branches, the head and the stream between them. Measured on the
	// 26B A4B at 1348 MiB — the difference between what the card holds with the
	// experts resident and with them beside it — and a quarter of that again
	// for the driver's own.
	//
	// It is a constant measured on one checkpoint, and it covers the head only
	// for a head that is already on the card when this runs. The plan happens
	// when the first pool arrives, so a caller that uploads its head afterwards
	// gets an allowance that was sized for a different tensor: on the Q8_0
	// build of the same model the head is 784 MiB against the Q4_0 build's, and
	// what does not fit goes to host memory without a word and is re-read over
	// the bus once per token. engine/engine.go's UseVulkan puts the head first
	// for that reason. Making this a number the caller computes rather than one
	// measured here is the open half of it.
	const fixed = 1700 << 20
	// The easy case, and the one every model that fits takes: the whole pool
	// goes on the card and none of this happens. A cache of a stack that is
	// already resident is a copy of it.
	if !expertsInHost() && uint64(m.blockCount)*uint64(pool)+fixed <= free {
		m.resident, m.slots = m.blockCount, 0
		return
	}

	// What must stay off the card: enough blocks that the rest fit in the
	// aperture, with a tenth of it left for whatever else asks.
	aperture := uint64(float64(m.d.HostAddressableBytes()) * 0.9)
	beside := int(aperture / uint64(pool))
	m.resident = max(m.blockCount-beside, 0)

	// The card, once those are on it and the fixed half of the model with them.
	left := int64(free) - int64(fixed) - int64(m.resident)*int64(pool)
	rest := m.blockCount - m.resident
	if rest < 1 || left <= 0 {
		m.slots = 0
		return
	}
	if m.slotsAsked >= 0 {
		// An explicit ask is honoured, because a sweep has to be able to name
		// the number it is sweeping — and a nought is an ask like any other,
		// the floor with nothing of the pool on the card.
		m.slots = min(m.slotsAsked, m.experts)
		m.narrowFor(m.slots)
		return
	}
	each := left / int64(rest)
	per := int64(pool) / int64(max(m.experts, 1))
	m.slots = min(int(each/max(per, 1)), m.experts)
	if m.slots < expertsUsed {
		m.slots = 0
	}
	m.narrowFor(m.slots)
}

// narrowFor keeps a pass below the width the cache can serve.
//
// **A pass may not want more experts than the cache holds.** The admission runs
// once for the whole pass and the products then run a column at a time, so a
// later column that evicted an earlier column's slot would leave that column
// reading somebody else's weights — a wrong answer, not a slow one.
//
// Two is the floor and it is not a detail: Record reads `columns >= byExpertFrom`,
// so a one at this width sends *generation* down the prompt's path, which reads
// every expert of a block out of the pool and never touches the cache. That cost
// a third of the tokens a second on the first measurement of this and looked
// like the cache not working.
func (m *Mixture) narrowFor(slots int) {
	if slots < 1 {
		return
	}
	if w := slots / expertsUsed; w < m.byExpertFrom {
		m.byExpertFrom = max(w, 2)
	}
}

// roomOnCard says whether a pool of that many bytes still fits in device
// memory beside everything already there, keeping a margin the driver wants for
// its own allocations and for the cache of the blocks that will not fit.
//
// It asks the driver each time rather than counting, because what is free moves
// with the desktop and with what the previous allocation has not settled — see
// Device.DeviceLocalFree, which is what makes this answerable at all.
func (m *Mixture) roomOnCard(bytes int) bool {
	if !m.planned {
		m.planResidency(bytes)
	}
	if m.taken < m.resident {
		m.taken++
		return true
	}
	return false
}

// cacheKernels builds the admission and the fetch, on the first block that
// needs them. They cannot be built with the rest: how many slots there are —
// and whether there are any — is decided by planResidency, which runs when the
// first block's pool arrives and not before.
func (m *Mixture) cacheKernels() error {
	if m.admit != nil {
		return nil
	}
	var err error
	if m.admit, err = m.d.NewPipeline(moeAdmitSPIRV, 3, uint32(unsafe.Sizeof(admitPush{}))); err != nil {
		return err
	}
	if m.fill, err = m.d.NewPipeline(moeFillSPIRV, 3, uint32(unsafe.Sizeof(fillPush{}))); err != nil {
		return err
	}
	return nil
}

// buildQ80Experts makes the two routed kernels for a Q8_0 expert stack, at the
// widths the Q4_0 pair is built at. It runs once, on the first block that
// brings that form.
func (m *Mixture) buildQ80Experts() error {
	push := uint32(unsafe.Sizeof(moePush{}))
	up, err := m.d.NewPipeline(moeGateUpQ80SPIRV, 7, push)
	if err != nil {
		return err
	}
	for _, w := range []struct {
		columns int
		spirv   []byte
	}{
		{2, moeGateUpQ80TwoSPIRV},
		{4, moeGateUpQ80FourSPIRV},
		{smallColumns, moeGateUpQ80WideSPIRV},
		{16, moeGateUpQ80MidSPIRV},
		{32, moeGateUpQ80WidestSPIRV},
	} {
		if err := up.Wide(w.columns, w.spirv); err != nil {
			up.Close()
			return err
		}
	}
	down, err := m.d.NewPipeline(moeDownQ80SPIRV, 6, push)
	if err != nil {
		up.Close()
		return err
	}
	m.gateUpQ80, m.downQ80 = up, down
	return nil
}

// fusedFor is the gate-and-up kernel for one weight format, built on first ask.
//
// It is not vk/quantproduct.go's pipeline: that one is the plain product with
// four buffers, and this reads seven — the input, the routing identifiers, the
// activation table, and both halves of what it writes — because the gate, the
// up and the activation between them are one kernel here.
func (m *Mixture) fusedFor(q nn.Quant) (*Pipeline, error) {
	if q == nn.Q4_0 {
		return m.gateUp, nil
	}
	if q == nn.Q8_0 {
		// The routed kernel with one expert is the shared branch's, which is
		// what it has always been for Q4_0: the same three matrices under the
		// same norm, read by the same code with used at one.
		if m.gateUpQ80 == nil {
			if err := m.buildQ80Experts(); err != nil {
				return nil, err
			}
		}
		return m.gateUpQ80, nil
	}
	if q == nn.Q2_K {
		if m.gateUpQ2K != nil {
			return m.gateUpQ2K, nil
		}
		p, err := m.fusedPipeline(moeGateUpQ2KSPIRV, moeGateUpQ2KTwoSPIRV, moeGateUpQ2KFourSPIRV,
			moeGateUpQ2KWideSPIRV, moeGateUpQ2KMidSPIRV, moeGateUpQ2KWidestSPIRV)
		if err != nil {
			return nil, err
		}
		m.gateUpQ2K = p
		return p, nil
	}
	if q == nn.Q3_K {
		if m.gateUpQ3K != nil {
			return m.gateUpQ3K, nil
		}
		p, err := m.fusedPipeline(moeGateUpQ3KSPIRV, moeGateUpQ3KTwoSPIRV, moeGateUpQ3KFourSPIRV,
			moeGateUpQ3KWideSPIRV, moeGateUpQ3KMidSPIRV, moeGateUpQ3KWidestSPIRV)
		if err != nil {
			return nil, err
		}
		m.gateUpQ3K = p
		return p, nil
	}
	if q != nn.Q4_K {
		return nil, fmt.Errorf("vk: the fused gate and up reads Q4_0, Q2_K, Q3_K, Q4_K and Q8_0, not %s", q)
	}
	if m.gateUpQ4K != nil {
		return m.gateUpQ4K, nil
	}
	p, err := m.fusedPipeline(moeGateUpQ4KSPIRV, moeGateUpQ4KTwoSPIRV, moeGateUpQ4KFourSPIRV,
		moeGateUpQ4KWideSPIRV, moeGateUpQ4KMidSPIRV, moeGateUpQ4KWidestSPIRV)
	if err != nil {
		return nil, err
	}
	m.gateUpQ4K = p
	return p, nil
}

// fusedPipeline builds one format's fused gate-and-up: the one-column binary,
// then the five wide ones a pass takes.
//
// The six are a format's whole set and they are passed together, because the
// failure they are guarding against is silent. A wide entry built at one column
// answers the right shape and fills only the first of its columns, and every
// binary here is a file on disk with a name that says nothing about what is in
// it — vk/mixture_test.go's TestFusedWidthsAreTheirOwnBinaries is what actually
// holds them apart.
func (m *Mixture) fusedPipeline(base, two, four, wide, mid, widest []byte) (*Pipeline, error) {
	p, err := m.d.NewPipeline(base, 7, uint32(unsafe.Sizeof(moePush{})))
	if err != nil {
		return nil, err
	}
	for _, w := range []struct {
		columns int
		spirv   []byte
	}{
		{2, two},
		{4, four},
		{smallColumns, wide},
		{16, mid},
		{32, widest},
	} {
		if err := p.Wide(w.columns, w.spirv); err != nil {
			p.Close()
			return nil, err
		}
	}
	return p, nil
}
