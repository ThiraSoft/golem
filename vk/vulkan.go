package vk

// The part of Vulkan a compute dispatch needs, and nothing else.
//
// There is no cgo here. purego opens libvulkan.so.1 and binds the core entry
// points, which the loader exports by name, so golem keeps building with
// CGO_ENABLED=0 and keeps cross-compiling. What that costs is this file: every
// structure Vulkan reads has to be laid out by hand with the padding a C
// compiler would have inserted, because Go's rules are not C's. Each one below
// is written with its C offsets in the comment, and a wrong offset is not a
// compile error — it is a driver reading a pointer out of the middle of two
// integers. That is the price of the boundary, paid once.

import (
	"fmt"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Handles. The dispatchable ones are pointers; the rest are 64-bit values even
// on a 32-bit host, which is why they are uint64 and not uintptr.
type (
	instance       uintptr
	physicalDevice uintptr
	device         uintptr
	queue          uintptr
	commandBuffer  uintptr
)

const (
	success = 0

	structInstanceCreateInfo        = 1
	structDeviceQueueCreateInfo     = 2
	structDeviceCreateInfo          = 3
	structSubmitInfo                = 4
	structMemoryAllocateInfo        = 5
	structFenceCreateInfo           = 8
	structBufferCreateInfo          = 12
	structShaderModuleCreateInfo    = 16
	structPipelineShaderStageInfo   = 18
	structComputePipelineCreateInfo = 29
	structPipelineLayoutCreateInfo  = 30
	structDescriptorSetLayoutInfo   = 32
	structDescriptorPoolCreateInfo  = 33
	structDescriptorSetAllocateInfo = 34
	structWriteDescriptorSet        = 35
	structCommandPoolCreateInfo     = 39
	structCommandBufferAllocateInfo = 40
	structCommandBufferBeginInfo    = 42
	structMemoryBarrier             = 46
	structApplicationInfo           = 0
	structDotProductFeatures        = 1000280000
	structFloat16Int8Features       = 1000082000
	struct16BitStorageFeatures      = 1000083000
	struct8BitStorageFeatures       = 1000177000
	structMemoryModelFeatures       = 1000211000
	structCooperativeMatrixFeatures = 1000506000
	structSubgroupSizeFeatures      = 1000225002
	structFloat8Features            = 1000567000
	structRequiredSubgroupSize      = 1000225001
	structProperties2               = 1000059001
	structExternalMemoryBuffer      = 1000072001
	structImportMemoryHostPointer   = 1000178000
	structHostPointerProperties     = 1000178001
	structExternalMemoryHostProps   = 1000178002
	structMemoryProperties2         = 1000059006
	structMemoryBudget              = 1000237000

	// handleTypeHostAllocation names memory this side allocated, which is what
	// VK_EXT_external_memory_host imports: a pointer the process already owns
	// becomes a VkDeviceMemory the card reads across the bus.
	handleTypeHostAllocation = 0x80

	// VK_MAKE_API_VERSION(0, 1, 1, 0). The minor is the second term and it was
	// missing: 1<<22 alone is 1.0, and this constant has been asking for 1.0
	// under the name of 1.1 for the life of the backend.
	//
	// It was silent because a 1.0 instance still gets everything the kernels
	// need — the extensions are asked for by name. What it does not get is the
	// pNext chain of a promoted query: the loader emulates
	// vkGetPhysicalDevice*Properties2 for a 1.0 instance by calling the 1.0
	// entry point, which fills the base structure and drops everything chained
	// behind it. Two queries were written against that and read zeros —
	// VK_EXT_memory_budget's heaps, and the alignment
	// VK_EXT_external_memory_host wants — while the same call in C answered
	// both.
	apiVersion11              = 1<<22 | 1<<12 // VK_API_VERSION_1_1
	structQueryPoolCreateInfo = 11

	queryTypeTimestamp = 2

	queueGraphics = 0x1
	queueCompute  = 0x2

	sharingConcurrent = 1

	bufferUsageTransferSrc = 0x1
	bufferUsageTransferDst = 0x2
	bufferUsageStorage     = 0x20

	memoryDeviceLocal  = 0x1
	memoryHostVisible  = 0x2
	memoryHostCoherent = 0x4
	memoryHostCached   = 0x8

	descriptorStorageBuffer = 7
	shaderStageCompute      = 0x20

	commandBufferOneTime = 0x1
	pipelineBindCompute  = 1

	stageBottomOfPipe   = 0x2000
	stageComputeShader  = 0x800
	stageTransfer       = 0x1000
	accessShaderRead    = 0x20
	accessShaderWrite   = 0x40
	accessTransferRead  = 0x800
	accessTransferWrite = 0x1000
)

// Buffer usages for Host, Readback and Local, for callers outside vk.
const (
	UsageStorage     = bufferUsageStorage
	UsageTransferSrc = bufferUsageTransferSrc
	UsageTransferDst = bufferUsageTransferDst
)

// vkApplicationInfo is skipped everywhere: it is optional and an instance
// without it is a 1.0 instance, which is all a compute dispatch asks for.

// applicationInfo is here for one field: a 1.0 instance cannot be handed a
// shader that declares an extension's capability, and the product kernels
// declare the integer dot product's.
type applicationInfo struct {
	sType              uint32
	_                  uint32
	pNext              uintptr
	pApplicationName   uintptr
	applicationVersion uint32
	_                  uint32
	pEngineName        uintptr
	engineVersion      uint32
	apiVersion         uint32
}

// shaderIntegerDotProductFeatures is what asks the driver for the capability.
type shaderIntegerDotProductFeatures struct {
	sType                   uint32
	_                       uint32
	pNext                   uintptr
	shaderIntegerDotProduct uint32
	_                       uint32
}

// The four the cooperative-matrix product needs, in the shape the driver reads
// them: a chain of structures hung off the device's pNext, each one a header
// and its flags. A capability the SPIR-V declares and the device was not asked
// for is undefined behaviour, and on this driver it is a crash inside
// vkCreateShaderModule rather than an error, so the ask has to be exact.
// spirv-dis on shaders/matmul_coop.comp is where the list comes from.

// shaderFloat16Int8Features asks for the Float16 capability.
type shaderFloat16Int8Features struct {
	sType         uint32
	_             uint32
	pNext         uintptr
	shaderFloat16 uint32
	shaderInt8    uint32
}

// storage8BitFeatures asks for 8-bit types in a storage buffer. Nothing golem
// compiles needs it; llama.cpp's own product does, and vk/llamamm_test.go
// runs that shader on this device to say whether the gap between the two is
// in the shader or around it.
type storage8BitFeatures struct {
	sType                             uint32
	_                                 uint32
	pNext                             uintptr
	storageBuffer8BitAccess           uint32
	uniformAndStorageBuffer8BitAccess uint32
	storagePushConstant8              uint32
}

// storage16BitFeatures asks for 16-bit types in a storage buffer, which is how
// the dequantised tiles reach the product.
type storage16BitFeatures struct {
	sType                              uint32
	_                                  uint32
	pNext                              uintptr
	storageBuffer16BitAccess           uint32
	uniformAndStorageBuffer16BitAccess uint32
	storagePushConstant16              uint32
	storageInputOutput16               uint32
}

// memoryModelFeatures asks for the Vulkan memory model, which the cooperative
// matrix's loads and stores are defined in terms of.
type memoryModelFeatures struct {
	sType                                         uint32
	_                                             uint32
	pNext                                         uintptr
	vulkanMemoryModel                             uint32
	vulkanMemoryModelDeviceScope                  uint32
	vulkanMemoryModelAvailabilityVisibilityChains uint32
}

// subgroupSizeFeatures asks to be allowed to name the width of a wave, which
// the cooperative product needs: how many waves a workgroup has decides which
// rows each of them owns, and that has to be a compile-time constant or the
// accumulators fall out of registers into memory.
type float8Features struct {
	sType                         uint32
	_                             uint32
	pNext                         uintptr
	shaderFloat8                  uint32
	shaderFloat8CooperativeMatrix uint32
}

type subgroupSizeFeatures struct {
	sType                uint32
	_                    uint32
	pNext                uintptr
	subgroupSizeControl  uint32
	computeFullSubgroups uint32
}

// requiredSubgroupSize is hung off a stage at pipeline creation to name it.
type requiredSubgroupSizeCreateInfo struct {
	sType                uint32
	_                    uint32
	pNext                uintptr
	requiredSubgroupSize uint32
	_                    uint32
}

// cooperativeMatrixFeatures asks for the matrix cores themselves.
type cooperativeMatrixFeatures struct {
	sType                               uint32
	_                                   uint32
	pNext                               uintptr
	cooperativeMatrix                   uint32
	cooperativeMatrixRobustBufferAccess uint32
}

type extensionProperties struct {
	name        [256]byte
	specVersion uint32
}

// instanceCreateInfo: sType 0, pNext 8, flags 16, pApplicationInfo 24,
// enabledLayerCount 32, ppEnabledLayerNames 40, enabledExtensionCount 48,
// ppEnabledExtensionNames 56.
type instanceCreateInfo struct {
	sType                   uint32
	_                       uint32
	pNext                   uintptr
	flags                   uint32
	_                       uint32
	pApplicationInfo        uintptr
	enabledLayerCount       uint32
	_                       uint32
	ppEnabledLayerNames     uintptr
	enabledExtensionCount   uint32
	_                       uint32
	ppEnabledExtensionNames uintptr
}

// deviceQueueCreateInfo: sType 0, pNext 8, flags 16, queueFamilyIndex 20,
// queueCount 24, pQueuePriorities 32.
type deviceQueueCreateInfo struct {
	sType            uint32
	_                uint32
	pNext            uintptr
	flags            uint32
	queueFamilyIndex uint32
	queueCount       uint32
	_                uint32
	pQueuePriorities uintptr
}

// deviceCreateInfo: sType 0, pNext 8, flags 16, queueCreateInfoCount 20,
// pQueueCreateInfos 24, enabledLayerCount 32, ppEnabledLayerNames 40,
// enabledExtensionCount 48, ppEnabledExtensionNames 56, pEnabledFeatures 64.
type deviceCreateInfo struct {
	sType                   uint32
	_                       uint32
	pNext                   uintptr
	flags                   uint32
	queueCreateInfoCount    uint32
	pQueueCreateInfos       uintptr
	enabledLayerCount       uint32
	_                       uint32
	ppEnabledLayerNames     uintptr
	enabledExtensionCount   uint32
	_                       uint32
	ppEnabledExtensionNames uintptr
	pEnabledFeatures        uintptr
}

// queueFamilyProperties: queueFlags 0, queueCount 4, timestampValidBits 8,
// minImageTransferGranularity 12 (three uint32).
type queueFamilyProperties struct {
	queueFlags         uint32
	queueCount         uint32
	timestampValidBits uint32
	granularity        [3]uint32
}

// memoryType is 8 bytes, memoryHeap is 16 (a uint64 first).
type memoryType struct {
	propertyFlags uint32
	heapIndex     uint32
}

type memoryHeap struct {
	size  uint64
	flags uint32
	_     uint32
}

// physicalDeviceMemoryProperties: typeCount 0, types 4..260, heapCount 260,
// heaps 264. No padding before the heaps: 264 is already a multiple of eight,
// so the uint64 the heap starts with is aligned where it lies.
//
// There was a filler here, on the reasoning that the alignment had to be
// forced. It pushed the array to 272 and every heap was read eight bytes past
// itself: sizes of zero and flags of 0xfb000000. Nothing noticed, because the
// only reader of this structure was memoryTypeFor, and the types sit before the
// heaps. It surfaced the first time anything asked the card how large it is —
// which answered zero, and sized a working set to one block.
type physicalDeviceMemoryProperties struct {
	memoryTypeCount uint32
	memoryTypes     [32]memoryType
	memoryHeapCount uint32
	memoryHeaps     [16]memoryHeap
}

// bufferCreateInfo: sType 0, pNext 8, flags 16, size 24, usage 32,
// sharingMode 36, queueFamilyIndexCount 40, pQueueFamilyIndices 48.
type bufferCreateInfo struct {
	sType                 uint32
	_                     uint32
	pNext                 uintptr
	flags                 uint32
	_                     uint32
	size                  uint64
	usage                 uint32
	sharingMode           uint32
	queueFamilyIndexCount uint32
	_                     uint32
	pQueueFamilyIndices   uintptr
}

// memoryRequirements: size 0, alignment 8, memoryTypeBits 16.
type memoryRequirements struct {
	size           uint64
	alignment      uint64
	memoryTypeBits uint32
	_              uint32
}

// memoryAllocateInfo: sType 0, pNext 8, allocationSize 16, memoryTypeIndex 24.
type memoryAllocateInfo struct {
	sType           uint32
	_               uint32
	pNext           uintptr
	allocationSize  uint64
	memoryTypeIndex uint32
	_               uint32
}

// descriptorSetLayoutBinding: binding 0, descriptorType 4, descriptorCount 8,
// stageFlags 12, pImmutableSamplers 16.
type descriptorSetLayoutBinding struct {
	binding            uint32
	descriptorType     uint32
	descriptorCount    uint32
	stageFlags         uint32
	pImmutableSamplers uintptr
}

// descriptorSetLayoutCreateInfo: sType 0, pNext 8, flags 16, bindingCount 20,
// pBindings 24.
type descriptorSetLayoutCreateInfo struct {
	sType        uint32
	_            uint32
	pNext        uintptr
	flags        uint32
	bindingCount uint32
	pBindings    uintptr
}

type pushConstantRange struct {
	stageFlags uint32
	offset     uint32
	size       uint32
}

// pipelineLayoutCreateInfo: sType 0, pNext 8, flags 16, setLayoutCount 20,
// pSetLayouts 24, pushConstantRangeCount 32, pPushConstantRanges 40.
type pipelineLayoutCreateInfo struct {
	sType                  uint32
	_                      uint32
	pNext                  uintptr
	flags                  uint32
	setLayoutCount         uint32
	pSetLayouts            uintptr
	pushConstantRangeCount uint32
	_                      uint32
	pPushConstantRanges    uintptr
}

// shaderModuleCreateInfo: sType 0, pNext 8, flags 16, codeSize 24, pCode 32.
type shaderModuleCreateInfo struct {
	sType    uint32
	_        uint32
	pNext    uintptr
	flags    uint32
	_        uint32
	codeSize uint64
	pCode    uintptr
}

// pipelineShaderStageCreateInfo: sType 0, pNext 8, flags 16, stage 20,
// module 24, pName 32, pSpecializationInfo 40. Forty-eight bytes.
type pipelineShaderStageCreateInfo struct {
	sType               uint32
	_                   uint32
	pNext               uintptr
	flags               uint32
	stage               uint32
	module              uint64
	pName               uintptr
	pSpecializationInfo uintptr
}

// specializationMapEntry: constantID 0, offset 4, size 8. Sixteen bytes.
type specializationMapEntry struct {
	constantID uint32
	offset     uint32
	size       uint64
}

// specializationInfo: mapEntryCount 0, pMapEntries 8, dataSize 16, pData 24.
// Thirty-two bytes.
type specializationInfo struct {
	mapEntryCount uint32
	_             uint32
	pMapEntries   uintptr
	dataSize      uint64
	pData         uintptr
}

// computePipelineCreateInfo: sType 0, pNext 8, flags 16, stage 24 (48 bytes),
// layout 72, basePipelineHandle 80, basePipelineIndex 88.
type computePipelineCreateInfo struct {
	sType              uint32
	_                  uint32
	pNext              uintptr
	flags              uint32
	_                  uint32
	stage              pipelineShaderStageCreateInfo
	layout             uint64
	basePipelineHandle uint64
	basePipelineIndex  int32
	_                  int32
}

type descriptorPoolSize struct {
	kind  uint32
	count uint32
}

// descriptorPoolCreateInfo: sType 0, pNext 8, flags 16, maxSets 20,
// poolSizeCount 24, pPoolSizes 32.
type descriptorPoolCreateInfo struct {
	sType         uint32
	_             uint32
	pNext         uintptr
	flags         uint32
	maxSets       uint32
	poolSizeCount uint32
	_             uint32
	pPoolSizes    uintptr
}

// descriptorSetAllocateInfo: sType 0, pNext 8, descriptorPool 16,
// descriptorSetCount 24, pSetLayouts 32.
type descriptorSetAllocateInfo struct {
	sType              uint32
	_                  uint32
	pNext              uintptr
	descriptorPool     uint64
	descriptorSetCount uint32
	_                  uint32
	pSetLayouts        uintptr
}

type descriptorBufferInfo struct {
	buffer uint64
	offset uint64
	rng    uint64
}

// writeDescriptorSet: sType 0, pNext 8, dstSet 16, dstBinding 24,
// dstArrayElement 28, descriptorCount 32, descriptorType 36, pImageInfo 40,
// pBufferInfo 48, pTexelBufferView 56.
type writeDescriptorSet struct {
	sType            uint32
	_                uint32
	pNext            uintptr
	dstSet           uint64
	dstBinding       uint32
	dstArrayElement  uint32
	descriptorCount  uint32
	descriptorType   uint32
	pImageInfo       uintptr
	pBufferInfo      uintptr
	pTexelBufferView uintptr
}

// commandPoolCreateInfo: sType 0, pNext 8, flags 16, queueFamilyIndex 20.
type commandPoolCreateInfo struct {
	sType            uint32
	_                uint32
	pNext            uintptr
	flags            uint32
	queueFamilyIndex uint32
}

// commandBufferAllocateInfo: sType 0, pNext 8, commandPool 16, level 24,
// commandBufferCount 28.
type commandBufferAllocateInfo struct {
	sType              uint32
	_                  uint32
	pNext              uintptr
	commandPool        uint64
	level              uint32
	commandBufferCount uint32
}

// commandBufferBeginInfo: sType 0, pNext 8, flags 16, pInheritanceInfo 24.
type commandBufferBeginInfo struct {
	sType            uint32
	_                uint32
	pNext            uintptr
	flags            uint32
	_                uint32
	pInheritanceInfo uintptr
}

// submitInfo: sType 0, pNext 8, waitSemaphoreCount 16, pWaitSemaphores 24,
// pWaitDstStageMask 32, commandBufferCount 40, pCommandBuffers 48,
// signalSemaphoreCount 56, pSignalSemaphores 64.
type submitInfo struct {
	sType                uint32
	_                    uint32
	pNext                uintptr
	waitSemaphoreCount   uint32
	_                    uint32
	pWaitSemaphores      uintptr
	pWaitDstStageMask    uintptr
	commandBufferCount   uint32
	_                    uint32
	pCommandBuffers      uintptr
	signalSemaphoreCount uint32
	_                    uint32
	pSignalSemaphores    uintptr
}

// fenceCreateInfo: sType 0, pNext 8, flags 16.
type fenceCreateInfo struct {
	sType uint32
	_     uint32
	pNext uintptr
	flags uint32
	_     uint32
}

// memoryBarrier: sType 0, pNext 8, srcAccessMask 16, dstAccessMask 20.
type memoryBarrier struct {
	sType         uint32
	_             uint32
	pNext         uintptr
	srcAccessMask uint32
	dstAccessMask uint32
}

type queryPoolCreateInfo struct {
	sType              uint32
	_                  uint32
	pNext              uintptr
	flags              uint32
	queryType          uint32
	queryCount         uint32
	pipelineStatistics uint32
}

type bufferCopy struct {
	srcOffset uint64
	dstOffset uint64
	size      uint64
}

// importMemoryHostPointerInfo hands vkAllocateMemory a pointer this side owns
// instead of asking it for pages of its own.
type importMemoryHostPointerInfo struct {
	sType        uint32
	_            uint32
	pNext        uintptr
	handleType   uint32
	_            uint32
	pHostPointer unsafe.Pointer
}

// externalMemoryBufferCreateInfo says a buffer will be bound to imported
// memory, which the buffer has to be created knowing.
type externalMemoryBufferCreateInfo struct {
	sType       uint32
	_           uint32
	pNext       uintptr
	handleTypes uint32
	_           uint32
}

// memoryBudgetProperties is what the driver says is available and in use on
// each heap, which is not the same as each heap's size. VK_MAX_MEMORY_HEAPS is
// sixteen.
type memoryBudgetProperties struct {
	sType  uint32
	_      uint32
	pNext  uintptr
	budget [16]uint64
	usage  [16]uint64
}

// externalMemoryHostProperties carries the one limit that decides whether a
// pointer can be imported at all.
type externalMemoryHostProperties struct {
	sType                           uint32
	_                               uint32
	pNext                           uintptr
	minImportedHostPointerAlignment uint64
}

// memoryHostPointerProperties is which memory types an imported pointer may be
// allocated as.
type memoryHostPointerProperties struct {
	sType          uint32
	_              uint32
	pNext          uintptr
	memoryTypeBits uint32
	_              uint32
}

// The entry points, bound once by load().
var (
	vkCreateInstance                     func(*instanceCreateInfo, uintptr, *instance) int32
	vkEnumerateDeviceExtensionProperties func(physicalDevice, uintptr, *uint32, *extensionProperties) int32
	vkDestroyInstance                    func(instance, uintptr)
	vkEnumeratePhysicalDevices           func(instance, *uint32, *physicalDevice) int32
	vkGetPhysicalDeviceQueueFamilyProps  func(physicalDevice, *uint32, *queueFamilyProperties)
	vkGetPhysicalDeviceMemoryProperties  func(physicalDevice, *physicalDeviceMemoryProperties)
	vkCreateDevice                       func(physicalDevice, *deviceCreateInfo, uintptr, *device) int32
	vkDestroyDevice                      func(device, uintptr)
	vkGetDeviceQueue                     func(device, uint32, uint32, *queue)
	vkCreateBuffer                       func(device, *bufferCreateInfo, uintptr, *uint64) int32
	vkDestroyBuffer                      func(device, uint64, uintptr)
	vkGetBufferMemoryRequirements        func(device, uint64, *memoryRequirements)
	vkAllocateMemory                     func(device, *memoryAllocateInfo, uintptr, *uint64) int32
	vkFreeMemory                         func(device, uint64, uintptr)
	vkBindBufferMemory                   func(device, uint64, uint64, uint64) int32
	vkMapMemory                          func(device, uint64, uint64, uint64, uint32, *uintptr) int32
	vkUnmapMemory                        func(device, uint64)
	vkCreateShaderModule                 func(device, *shaderModuleCreateInfo, uintptr, *uint64) int32
	vkDestroyShaderModule                func(device, uint64, uintptr)
	vkCreateDescriptorSetLayout          func(device, *descriptorSetLayoutCreateInfo, uintptr, *uint64) int32
	vkDestroyDescriptorSetLayout         func(device, uint64, uintptr)
	vkCreatePipelineLayout               func(device, *pipelineLayoutCreateInfo, uintptr, *uint64) int32
	vkDestroyPipelineLayout              func(device, uint64, uintptr)
	vkCreateComputePipelines             func(device, uint64, uint32, *computePipelineCreateInfo, uintptr, *uint64) int32
	vkDestroyPipeline                    func(device, uint64, uintptr)
	vkCreateDescriptorPool               func(device, *descriptorPoolCreateInfo, uintptr, *uint64) int32
	vkDestroyDescriptorPool              func(device, uint64, uintptr)
	vkAllocateDescriptorSets             func(device, *descriptorSetAllocateInfo, *uint64) int32
	vkUpdateDescriptorSets               func(device, uint32, *writeDescriptorSet, uint32, uintptr)
	vkCreateCommandPool                  func(device, *commandPoolCreateInfo, uintptr, *uint64) int32
	vkDestroyCommandPool                 func(device, uint64, uintptr)
	vkAllocateCommandBuffers             func(device, *commandBufferAllocateInfo, *commandBuffer) int32
	vkFreeCommandBuffers                 func(device, uint64, uint32, *commandBuffer)
	vkBeginCommandBuffer                 func(commandBuffer, *commandBufferBeginInfo) int32
	vkEndCommandBuffer                   func(commandBuffer) int32
	vkResetCommandBuffer                 func(commandBuffer, uint32) int32
	vkCmdBindPipeline                    func(commandBuffer, uint32, uint64)
	vkCmdBindDescriptorSets              func(commandBuffer, uint32, uint64, uint32, uint32, *uint64, uint32, uintptr)
	vkCmdPushConstants                   func(commandBuffer, uint64, uint32, uint32, uint32, unsafe.Pointer)
	vkCmdDispatch                        func(commandBuffer, uint32, uint32, uint32)
	vkCmdCopyBuffer                      func(commandBuffer, uint64, uint64, uint32, *bufferCopy)
	vkCmdFillBuffer                      func(commandBuffer, uint64, uint64, uint64, uint32)
	vkCmdPipelineBarrier                 func(commandBuffer, uint32, uint32, uint32, uint32, *memoryBarrier, uint32, uintptr, uint32, uintptr)
	vkCreateQueryPool                    func(device, *queryPoolCreateInfo, uintptr, *uint64) int32
	vkDestroyQueryPool                   func(device, uint64, uintptr)
	vkCmdResetQueryPool                  func(commandBuffer, uint64, uint32, uint32)
	vkCmdWriteTimestamp                  func(commandBuffer, uint32, uint64, uint32)
	vkGetQueryPoolResults                func(device, uint64, uint32, uint32, uint64, unsafe.Pointer, uint64, uint32) int32
	vkQueueSubmit                        func(queue, uint32, *submitInfo, uint64) int32
	vkQueueWaitIdle                      func(queue) int32
	vkCreateFence                        func(device, *fenceCreateInfo, uintptr, *uint64) int32
	vkDestroyFence                       func(device, uint64, uintptr)
	vkResetFences                        func(device, uint32, *uint64) int32
	vkWaitForFences                      func(device, uint32, *uint64, uint32, uint64) int32
	vkGetFenceStatus                     func(device, uint64) int32
	vkGetPhysicalDeviceProperties2       func(physicalDevice, unsafe.Pointer)
	vkGetDeviceProcAddr                  func(device, uintptr) uintptr
	vkGetPhysicalDeviceMemoryProps2      func(physicalDevice, unsafe.Pointer)

	// Resolved per device rather than from the loader: an extension entry point
	// is not required to be an exported symbol, and this one is not on every
	// driver.
	vkGetMemoryHostPointerProperties func(device, uint32, unsafe.Pointer, *memoryHostPointerProperties) int32
)

var loaded bool

// load binds libvulkan.so.1. It is idempotent and safe to call from anywhere;
// the caller that opens a device does it first.
func load() error {
	if loaded {
		return nil
	}
	lib, err := purego.Dlopen("libvulkan.so.1", purego.RTLD_NOW|purego.RTLD_GLOBAL)
	if err != nil {
		return fmt.Errorf("vk: no Vulkan loader: %w", err)
	}
	bind := func(p any, name string) {
		purego.RegisterLibFunc(p, lib, name)
	}
	bind(&vkCreateInstance, "vkCreateInstance")
	bind(&vkEnumerateDeviceExtensionProperties, "vkEnumerateDeviceExtensionProperties")
	bind(&vkDestroyInstance, "vkDestroyInstance")
	bind(&vkEnumeratePhysicalDevices, "vkEnumeratePhysicalDevices")
	bind(&vkGetPhysicalDeviceQueueFamilyProps, "vkGetPhysicalDeviceQueueFamilyProperties")
	bind(&vkGetPhysicalDeviceMemoryProperties, "vkGetPhysicalDeviceMemoryProperties")
	bind(&vkCreateDevice, "vkCreateDevice")
	bind(&vkDestroyDevice, "vkDestroyDevice")
	bind(&vkGetDeviceQueue, "vkGetDeviceQueue")
	bind(&vkCreateBuffer, "vkCreateBuffer")
	bind(&vkDestroyBuffer, "vkDestroyBuffer")
	bind(&vkGetBufferMemoryRequirements, "vkGetBufferMemoryRequirements")
	bind(&vkAllocateMemory, "vkAllocateMemory")
	bind(&vkFreeMemory, "vkFreeMemory")
	bind(&vkBindBufferMemory, "vkBindBufferMemory")
	bind(&vkMapMemory, "vkMapMemory")
	bind(&vkUnmapMemory, "vkUnmapMemory")
	bind(&vkCreateShaderModule, "vkCreateShaderModule")
	bind(&vkDestroyShaderModule, "vkDestroyShaderModule")
	bind(&vkCreateDescriptorSetLayout, "vkCreateDescriptorSetLayout")
	bind(&vkDestroyDescriptorSetLayout, "vkDestroyDescriptorSetLayout")
	bind(&vkCreatePipelineLayout, "vkCreatePipelineLayout")
	bind(&vkDestroyPipelineLayout, "vkDestroyPipelineLayout")
	bind(&vkCreateComputePipelines, "vkCreateComputePipelines")
	bind(&vkDestroyPipeline, "vkDestroyPipeline")
	bind(&vkCreateDescriptorPool, "vkCreateDescriptorPool")
	bind(&vkDestroyDescriptorPool, "vkDestroyDescriptorPool")
	bind(&vkAllocateDescriptorSets, "vkAllocateDescriptorSets")
	bind(&vkUpdateDescriptorSets, "vkUpdateDescriptorSets")
	bind(&vkCreateCommandPool, "vkCreateCommandPool")
	bind(&vkDestroyCommandPool, "vkDestroyCommandPool")
	bind(&vkAllocateCommandBuffers, "vkAllocateCommandBuffers")
	bind(&vkFreeCommandBuffers, "vkFreeCommandBuffers")
	bind(&vkBeginCommandBuffer, "vkBeginCommandBuffer")
	bind(&vkEndCommandBuffer, "vkEndCommandBuffer")
	bind(&vkResetCommandBuffer, "vkResetCommandBuffer")
	bind(&vkCmdBindPipeline, "vkCmdBindPipeline")
	bind(&vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets")
	bind(&vkCmdPushConstants, "vkCmdPushConstants")
	bind(&vkCmdDispatch, "vkCmdDispatch")
	bind(&vkCmdCopyBuffer, "vkCmdCopyBuffer")
	bind(&vkCmdFillBuffer, "vkCmdFillBuffer")
	bind(&vkCmdPipelineBarrier, "vkCmdPipelineBarrier")
	bind(&vkCreateQueryPool, "vkCreateQueryPool")
	bind(&vkDestroyQueryPool, "vkDestroyQueryPool")
	bind(&vkCmdResetQueryPool, "vkCmdResetQueryPool")
	bind(&vkCmdWriteTimestamp, "vkCmdWriteTimestamp")
	bind(&vkGetQueryPoolResults, "vkGetQueryPoolResults")
	bind(&vkQueueSubmit, "vkQueueSubmit")
	bind(&vkQueueWaitIdle, "vkQueueWaitIdle")
	bind(&vkCreateFence, "vkCreateFence")
	bind(&vkDestroyFence, "vkDestroyFence")
	bind(&vkResetFences, "vkResetFences")
	bind(&vkWaitForFences, "vkWaitForFences")
	bind(&vkGetFenceStatus, "vkGetFenceStatus")
	bind(&vkGetPhysicalDeviceProperties2, "vkGetPhysicalDeviceProperties2")
	bind(&vkGetDeviceProcAddr, "vkGetDeviceProcAddr")
	bind(&vkGetPhysicalDeviceMemoryProps2, "vkGetPhysicalDeviceMemoryProperties2")
	loaded = true
	return nil
}

// check turns a VkResult into an error naming the call that produced it.
func check(what string, r int32) error {
	if r != success {
		return fmt.Errorf("vk: %s failed (VkResult %d)", what, r)
	}
	return nil
}

// errBindings is the one shape mismatch a caller can make between a pipeline
// and the buffers handed to it.
func errBindings(given, want int) error {
	return fmt.Errorf("vk: the pipeline reads %d buffers, given %d", want, given)
}
