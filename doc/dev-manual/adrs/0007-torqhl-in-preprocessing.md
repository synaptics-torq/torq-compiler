# ADR0007 - Lowering to TorqHL in preprocessing phase

## Status

**Proposed** | Accepted | Implemented

## Context

Currently the compilation flow of Torq performs the following steps:

At an early stage (before the flow phase) the Torq plugin creates as few dispatches as possible
with the whole computation graph with all operations assigned to the Torq backend. In a network
with no host operations this means that a single dispatch is created for the entire computation 
graph. This single dispatch is then processed in CodeGen phase to produce a corresponding 
executable.

CodeGen itself first transforms the IR to be more suitable for execution on the NPU (e.g. transpose
NHWC to NCHW convolutions) and marks operations that will be fused together into a single kernel 
(e.g. convolution and activations). Then tiles operations taking into account these fusion decisions 
potentially multiple of these fusion groups in the same tile so that all operation operands can fit 
in LRAM. In order to correctly estimate the memory requirement of each tile, the TileAndFuse pass 
runs the whole bufferization pipeline on each candidate tile. After LRAM tiling the CodeGen 
operation proceeds to slice the tiles into smaller sub-tiles that can be executed in parallel 
on the slices of the NPU.

The tiled and sliced IR is then processed to replace as many operations as possible with TorqHL
kernels. This operations may introduce additional operations and temporary buffers (e.g. convolution
weights, scale and biases are transformed into a format suitable for the kernels, stride 2
convolutions are lowered to a segmenation and a convolution operation). The remaining operations 
compatible with CSS are outlined into functions. What remains is then outlined into host functions.

This approach has multiple problems:

- At dispatch formation phase it is not possible to know which operations will need to be lowered
  to host dispatches and therefore it is not possible to assign them to the LLVMCPU backend. This
  entails the need for a custom host dispatch execution mechanism in the Torq runtime.

- At dispatch formation phase it is not possible to know which operations will be fused into the 
  same TorqHL kernel and therefore it is not possible correctly split the computation graph into
  smaller dispatches. This in turns makes it impossible to de-duplicate parts of the graph and 
  makes compilation slower and binaries larger.

- Fusion groups based on attributes used by TileAndFuse are inherently brittle, require dedicated
  matching that will be repeated later in the TorqHL lowering phase and make the code very complex.

- Lowering to TorqHL introduces additional pre-processing operations on the weights. These 
  operations are preformed at compile time when possible but must be done at inference time when 
  the weights are loaded from external resources. This could happen at model load time but it is 
  not currently possible because the operations are not visible to IREE and are buried inside the
  executables.

- Lowering to TorqHL after tiling introduces buffers that may not fit in LRAM and therefore forces
  the tiling to probe tile sizes to discover ones that fit in LRAM which is slow.

- TorqHL kernels have very specific tiling requirements due to hardware constraints, the tiling
  and slicing passes have to respect these constraints, but they don't know yet which kernels will
  be used. This complicates these passes.

## Decision

The decision is to perform IR optimization for the NPU and the lowering to TorqHL in the 
preprocessing phase, before dispatch formation and implement a tiling interface on each
TorqHL kernel.

## Consequences

### Positive

The shortcomings described in the previous section are resolved as follows:

- The need for a custom host dispatch execution mechanism is eliminated because it is now possible 
  to determine at flow time which operations cannot be lowered to TorqHL. The code can then decide
  at that level what will be delegated to CSS and what will be handled by LLVMCPU backend by setting
  the appropriate device affinity for each operation.

- TorqHL kernels are now visible to the dispatch formation phase and therefore it is possible to
  correctly split the computation graph into smaller dispatches based on the kernels that 
  will be used.

- Fusion groups are not necessary anymore. The tile and fuse pass can see the operations and the 
  buffers that are going to actually be used in the computation.

- The pre-processing operations on the weights can now are visible at flow phase and IREE can 
  perform them at compile time when possible or outline them in initializers at model load time.

- The tiling and slicing passes can now see the actual memory usage. They don't need to probe tile
  size to discover this information anymore. Probing may still be needed to optimize NDMA traffic
  but it now has to perform much less work (no more lowering to TorqHL for each tile size)

- Tiling requirements can be directly enforced in the tiling interface of each TorqHL kernel.

### Negative

- We need to implement the tiling interface for each kernel. This adds additional development 
  overhead but is balanced by the fact that tiling code is simpler and there is no more need for
  marking.
