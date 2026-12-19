// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Kernel.h"
#include "torq/Dialect/TorqHW/TorqHWAttrs.h"
#include "torq/Dialect/TorqHW/TorqHWOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>
#include <tuple>

#define DEBUG_TYPE "torq-easy-kernel"

using namespace mlir::syna::torq_hw;
using namespace std;

namespace mlir::syna::torq {

// R: the two NDL sets take turns. P: set 1 produces the addresses (indices) used by set 0.
enum class NdlSyncMode { NONE, R = 'R', P = 'P' };

static int denseDims(const LData &);
static int broadcastDims(const Shape &);
static void fuse(LData &, int count);
static void vectorize(LData &, int vectorSize, int vectorStride);
static void subviewDim(LData &, int dimIndex, int offset, int count);
static void reshapeDim(LData &, int dimIndex, const std::vector<int> &sizes, bool allowNonMultiple);
static void partitionByIndexParity1D(LData &);
static void partitionByIndexParity2D(LData &);
static int getBusWidth(NdlType type);
static int getMaxDataWidth(NdlType type);
static int getBusScatterGather(NdlType type);

// Compute the stride of dimension i by multiplying the dimensions up to i (excluded)
// or the expicit stride if present
// if i < 0 compute the stride (size) of the entire shape
static Stride computeStride(const Shape &dims, int i) {
    int itemSize = 1;
    Stride stride = itemSize;
    for (int j = dims.size() - 1; j >= 0; j--) {
        if (dims[j].stride.hasVal()) {
            stride = dims[j].stride;
        }
        if (j == i) {
            break;
        }
        assert(!dims[j].stride.exprVal.has_value() && "Inner stride expression not supported");
        stride.intVal = stride.intVal.value() * dims[j].count;
    }
    return Stride(stride);
}

// Compute number of elements in the shape by multiplying the dimensions
// if numDims >= 0 only the final numDims dimensions are considered
// return -1 if the shape is not dense
static int denseElementCount(const Shape &dims, int numDims = -1) {
    int count = 1;
    int startDim = numDims < 0 ? 0 : dims.size() - numDims;
    for (int j = dims.size() - 1; j >= startDim; j--) {
        const auto &dim = dims[j];
        if (dim.stride.exprVal.has_value()) {
            return -1;
        }
        if (dim.stride.intVal.has_value()) {
            int stride = dim.stride.intVal.value();
            if (stride != count) {
                return -1;
            }
        }
        count *= dim.count;
    }
    return count;
}

// LRAM scatter-gather block info
struct SGBlockInfo {
    int size{1};           // Number of elements in each sgGroups
    int sgGroups{1};       // Number of scatter-gather groups
    Stride stride{};       // Stride between the groups
    bool isEvenOddSplit{}; // True if the sgGroups represent an even-odd split
    int outerGroups{1};    // Number of elements in outer dimensions
    Stride outerStride{};  // Stride between the outer elements
};

static llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const SGBlockInfo &SGBlockInfo) {
    os << "{ " << "size: " << SGBlockInfo.size << ", sgGroups: " << SGBlockInfo.sgGroups
       << ", stride: " << SGBlockInfo.stride << ", outerGroups: " << SGBlockInfo.outerGroups
       << ", outerStride: " << SGBlockInfo.outerStride
       << ", isEvenOddSplit: " << SGBlockInfo.isEvenOddSplit << " }";
    return os;
}

static bool isEvenOddSplit(const Shape &dims, SGBlockInfo &block) {
    if (dims.size() < 2) {
        return false;
    }
    const auto &dim1 = dims[dims.size() - 1];
    const auto &dim0 = dims[dims.size() - 2];
    bool dim1NaturalStride = !dim1.stride.exprVal.has_value() &&
                             (!dim1.stride.intVal.has_value() ||
                              (dim1.stride.intVal.has_value() && dim1.stride.intVal.value() == 1));
    if (dim1.count != 2 || dim1NaturalStride) {
        return false;
    }
    if (!(dim0.stride.intVal.has_value() && dim0.stride.intVal.value() == 1)) {
        return false;
    }
    block.sgGroups = 2;
    block.size = dim0.count;
    block.stride = dim1.stride;
    block.isEvenOddSplit = true;
    return true;
}

// Express a transfer as a dense block, optional scatter-gather groups and one outer dimension.
// When fuseDims is true any input rank is accepted if fusing the trailing dense dimensions leaves
// a representable shape (if size > busWidthItems use outerGroups to handle the entire tranfer).
// When fuseDims is false dims can be:
// - 1D dense or not dense (if up to sgGroups fitting use scatter-gather)
// - 2D dense or with non-natural stride in dims[0] (if up to sgGroups fitting use scatter-gather)
// - 3D dense or with non-natural stride in dim[0] and/or dims[1]
//      (if up to sgGroups use scatter-gather for dims[1])
// TODO: we could probably drop the case of 1D non-dense and simplify the implementation
static SGBlockInfo sgElementCount(NdlType type, const LData &data, bool fuseDims) {
    const DType elType = data.elementType();
    LData blockData(data.subShape(), elType);
    if (blockData.shape().empty()) {
        return {};
    }

    const int busWidthItems = getBusWidth(type) / sizeofType(elType);
    SGBlockInfo blockInfo;
    if (fuseDims) {
        blockData.fuse(std::max(blockData.denseDims(), 1));
        assert(blockData.shape().size() <= 2 && "Fused block has too many dims");
        blockInfo.size = blockData.dim(-1);
        if (blockData.shape().size() == 2) {
            blockInfo.outerGroups = blockData.dim(0);
            blockInfo.outerStride = blockData.shape()[0].stride;
        }
        if (blockInfo.size > busWidthItems) {
            assert(blockInfo.outerGroups == 1 && "Can't fuse");
            // TODO: actually the 1st target here is to limit the number of transfers
            // the 2nd target (lower priority) is to limit the number of bytes read.
            // It should be ok if the last block goes beyond the actual data count (except for
            // DEQW). So for example if blockInfo.size == 37 and busWidthItems == 36, we should
            // ideally split this in 2 transfers of 19 since this minimizes both the number of
            // transfers and the number of bytes read.
            int transferSize = std::min(blockInfo.size, busWidthItems);
            while (blockInfo.size % transferSize != 0) {
                --transferSize;
            }
            assert(transferSize > 0 && "Expected at least scalar block transfer");

            // Flag sub-bus-width transfers: bus utilization is below 100% per
            // transfer and the total transfer count grows accordingly. Acceptable
            // for unaligned shapes, but worth surfacing during perf investigation.
            LLVM_DEBUG({
                if (blockInfo.size > busWidthItems && transferSize < busWidthItems) {
                    llvm::dbgs() << "sgElementCount: non bus-aligned dense block of size "
                                 << blockInfo.size << " split into "
                                 << (blockInfo.size / transferSize) << " transfers of "
                                 << transferSize << " items (bus width " << busWidthItems << ")\n";
                }
            });

            // Split dense blocks into equal transfers. Prefer full-bus transfers,
            // but use a smaller divisor when the total block is not bus-aligned.
            blockInfo.outerGroups = blockInfo.size / transferSize;
            blockInfo.outerStride = Stride(transferSize);
            blockInfo.size = transferSize;
        }
        return blockInfo;
    }

    const int sgMax = getBusScatterGather(type);
    const Shape &dims = blockData.shape();
    assert(dims.size() <= 3 && "Transfer shape has too many non-fusible dimensions");
    if (isEvenOddSplit(dims, blockInfo)) {
        return blockInfo;
    }
    const bool isRank3 = dims.size() == 3;
    const int groupDim = isRank3 ? 1 : 0;
    const int count = denseElementCount(Shape{dims.begin() + groupDim + 1, dims.end()});
    assert(count >= 0 && "Transfer block is not dense");

    const auto &dim = dims[groupDim];
    if (dim.stride.exprVal.has_value() || dims.size() >= 2 ||
        (dim.stride.intVal.has_value() && dim.stride.intVal.value() != count)) {
        // Use scatter-gather feature if possible. We can't use the bus width directly here because
        // for DEDR it is larger than what CEDR can handle, and since at this point we don't know
        // if all the data will be transferred there we have to be conservative.
        const int transferWidthItems = getMaxDataWidth(type) / sizeofType(elType);
        const auto sgGroups = llvm::PowerOf2Ceil(dim.count);
        if (sgMax >= 0 && dim.count <= sgMax && count <= transferWidthItems / sgGroups) {
            // Use scatter-gather
            blockInfo.sgGroups = sgGroups;
            blockInfo.size = count;
            blockInfo.stride = dim.stride;
        }
        else {
            // Cannot use scatter-gather, use outer dim
            assert(count <= busWidthItems && "Inner dimension larger than bus width");
            blockInfo.size = count;
            blockInfo.outerGroups = dim.count;
            blockInfo.outerStride = dim.stride;
        }
    }
    else {
        // The first dimension is also contiguous
        blockInfo.sgGroups = 1;
        blockInfo.size = count * dim.count;
    }

    if (isRank3) {
        assert(blockInfo.outerGroups == 1 && "Transfer requires more than one outer dimension");
        blockInfo.outerGroups = dims[0].count;
        blockInfo.outerStride = dims[0].stride;
    }

    return blockInfo;
}

int elementCount(const Shape &shape) {
    int count = 1;
    for (const auto &dim : shape) {
        count *= dim.count;
    }
    return count;
}

int maxDivisor(int value, int limit) {
    if (value <= limit) {
        return value;
    }
    int divisor = limit;
    for (; value % divisor != 0 && divisor > 1; divisor--) {
    }
    return divisor;
}

// Compute the total number of H iterations in an NDL
template <typename Dims> static int iterationCount(const Dims &dims) {
    int count = 1;
    for (auto &dim : dims) {
        count *= dim.type == DimType::H ? dim.count : 1;
    }
    return count;
}

// return bus width in bytes
static int getBusWidth(NdlType type) {
    switch (type) {
    case NdlType::DEDR:
        return HwInfo::iram_seg_width;
    case NdlType::DEWR:
        return HwInfo::wram_seg_width;
    case NdlType::DEBR:
        return HwInfo::breg_width * 4;
    case NdlType::DEQW:
        return HwInfo::act_width * sizeof(int32_t);
    default:
        break;
    }
    assert(false && "Unknown NDL type");
    return 0;
}

// return max trasfer width in bytes
static int getMaxDataWidth(NdlType type) {
    switch (type) {
    case NdlType::DEDR:
        // In this case this is less than bus width, because this represents the maxmimum data
        // size that can be sent to ALU
        return HwInfo::max_input;
    default:
        return getBusWidth(type);
    }
}

static int getBusScatterGather(NdlType type) {
    switch (type) {
    case NdlType::DEDR:
        return 4;
    case NdlType::DEQW:
        return 2;
    default:
        break;
    }
    return 0;
}

static const int *acbrValidDataCount() {
    static const int sValidDataSizes[] = {1, 2, 4, 8, 16, 0};
    return sValidDataSizes;
}

// SliceCfg contains the same fields as SliceCFGAttr
struct SliceCfg {
    torq_hw::ALUOp0Mode alu_op0_mode[2]{}; // One mode for each setId
    torq_hw::ALUOp1Mode alu_op1_mode[2]{}; // One mode for each setId
    uint32_t alu_d_unsigned;
    uint32_t alu_w_unsigned;
    torq_hw::ACTMode act_mode;
    SmallVector<uint32_t> act_lsh{0, 0, 0, 0};
    uint8_t act_rsh;
    int32_t act_clip_min;
    int32_t act_clip_max;
    int32_t act_zero_point;
    uint8_t no_p_clear;
    uint8_t no_p_output;
    LRTBDim kernel;
    LRTBDim pad;
    int32_t pad_value;
    int32_t stride;
    int32_t stride_offset;
    torq_hw::RoundingMode act_round_mode;
    torq_hw::WeightFormat weight_format; // Weight format in memory

    // aluDisable: use 16bit to control 256 ALUs, each bit controls 16 ALUs
    // bit is 1 to disable the 16-ALU group
    // 0x0 to enable all ALU accumulation, 0xffff for no operations
    uint32_t alu_disable;

    // actDisable: use 4bit to control 16 ACTs, Each bit controls 4 ACTs;
    // bit is 1 to disable the 4-ACT group.
    // 0x0 to enable all 16 ACT, 0xf for no operations
    uint32_t act_disable;
    NumberFormat alu_format{NumberFormat::I};
    NumberFormat act_format{NumberFormat::I};
    uint32_t act_sum_bits;
    ArrayRef<int32_t> table = {};

    SliceCFGAttr toSliceCFGAttr(MLIRContext *ctx, bool usingSet1) const {
        // When using fp32 and bf16 we normally represent values as float32 (see min,max in clamp())
        // For consistency we do the same for the padding value, but HW expects 16 bits here
        // so we have to adjust the value by discarding the lowest 16 bits of mantissa.
        int padValue16b = alu_format == NumberFormat::BF ? pad_value >> 16 : pad_value;

        // If DEDR uses set 1 then extend unsigned config to 8 bits
        auto alu_d_unsigned_mask = alu_d_unsigned;
        auto alu_w_unsigned_mask = alu_w_unsigned;
        assert(alu_d_unsigned_mask <= 0xf && alu_w_unsigned_mask <= 0xf && "Expected 4-bit config");
        if (usingSet1) {
            alu_d_unsigned_mask |= alu_d_unsigned_mask << 4;
            alu_w_unsigned_mask |= alu_w_unsigned_mask << 4;
        }

        return SliceCFGAttr::get(
            ctx, alu_op0_mode, alu_op1_mode, alu_d_unsigned_mask, alu_w_unsigned_mask, //
            act_mode, act_lsh, act_rsh, act_clip_min, act_clip_max, act_zero_point,    //
            no_p_clear, no_p_output,                                                   //
            kernel.left, kernel.right, kernel.top, kernel.bottom,                      //
            pad.left, pad.right, pad.top, pad.bottom, padValue16b,                     //
            stride, stride_offset, act_round_mode, weight_format,                      //
            alu_disable, act_disable, alu_format, act_format, act_sum_bits, table
        );
    }
};

static void debugTensor(const char *name, const LData &data) {
    LLVM_DEBUG(llvm::dbgs() << name << ": ";
               if (data.value()) { llvm::dbgs() << LData(data.value()); } llvm::dbgs()
               << " -> " << LData(data.shape(), data.elementType()) << "\n";);
}

static void debugTensor(const char *name, const GLData &data) {
    LLVM_DEBUG(llvm::dbgs() << name << ": " << LData(data.shape(), data.elementType()) << "\n";);
}

static void debugData(const Data &data) { LLVM_DEBUG(llvm::dbgs() << data << "\n"); }

// Return the number of elements in the last dimension of the shape or 1 if the shape is empty
static int backDimCount(const Shape &shape) {
    if (shape.empty()) {
        return 1;
    }
    // Note: the last dimension doesn't necessarily have to be dense as long as the stride
    // is small enough to be handled by corresponding NDL.
    return shape.back().count;
}

// Extract block info from shape of data in IRam.
// In a rank-2 shape the outer dim is either the gathered blocks (marked by an explicit stride)
// or the groups (IRAM segments).
// In a rank-3 shape the outer dim is the groups, the middle dim is gathered blocks.
static SGBlockInfo iramBlockInfo(const Shape &shape) {
    assert(shape.size() <= 3 && "Rank >3 not supported");
    SGBlockInfo bi;
    bi.size = backDimCount(shape);
    int i0 = 0;
    if (shape.size() == 3) {
        bi.outerGroups = shape[0].count;
        i0 = 1;
    }
    if (shape.size() >= 2) {
        if (shape[i0].stride.intVal.has_value()) {
            // iramLoadImpl() marks a gathered load by setting the stride
            bi.sgGroups = llvm::PowerOf2Ceil(shape[i0].count);
            bi.stride = shape[i0].stride;
        }
        else {
            assert(bi.outerGroups == 1 && "Unexpected outer groups");
            bi.outerGroups = shape[i0].count;
        }
    }
    return bi;
}

int sizeofTypeBits(DType type) {
    switch (type) {
    case DType::uint8:
    case DType::int8:
    case DType::fp8e4m3fn:
    case DType::fp8e5m2:
        return 8;
    case DType::uint16:
    case DType::int16:
    case DType::bf16:
        return 16;
    case DType::uint32:
    case DType::int32:
    case DType::fp32:
    case DType::int8x4:
    case DType::int16x2:
    case DType::bf16x2:
        return 32;
    case DType::uint1:
    case DType::int1:
        return 1;
    case DType::uint2:
    case DType::int2:
        return 2;
    case DType::uint4:
    case DType::int4:
    case DType::nf4:
    case DType::fp4:
        return 4;
    case DType::uint6:
    case DType::int6:
        return 6;
    case DType::none:
        return 0;
    }
    assert(false && "Unknown data type");
}

int sizeofType(DType type) {
    // For types that have sub-byte size, just return 1 for now
    // This helps when generating NDL strides
    return div_ceil(sizeofTypeBits(type), 8);
}

DType getDType(mlir::Type mlirType) {
    // In MLIR sub-byte values could be either compressed (multiple values per byte) or not.
    // The convention is that signless int1 are *bool* and are *not* compressed,
    // while all other sub-byte values including sint1 and uint1 are.
    // TODO: consider introducing `bool` in DType behaving as uint8 except for the value range
    if (mlirType.isSignlessInteger(1)) {
        return DType::uint8;
    }
    else if (mlirType.isInteger()) {
        DType intType = getIntDType(mlirType.getIntOrFloatBitWidth());
        return mlirType.isUnsignedInteger() ? toUnsigned(intType) : intType;
    }
    else if (mlirType.isBF16()) {
        return DType::bf16;
    }
    else if (mlirType.isF32()) {
        return DType::fp32;
    }
    else if (isa<Float8E4M3FNType>(mlirType)) {
        return DType::fp8e4m3fn;
    }
    else if (isa<Float8E5M2Type>(mlirType)) {
        return DType::fp8e5m2;
    }
    assert(false && "Unsupported data type");
    return DType::none;
}

bool isFloat(DType type) { return type == DType::bf16 || type == DType::fp32; }

bool isInt(DType type) {
    switch (type) {
    case DType::int8:
    case DType::int16:
    case DType::int32:
    case DType::uint8:
    case DType::uint16:
    case DType::uint32:
        return true;
    default:
        return false;
    }
}

DType getPackedType(DType type) {
    switch (type) {
    case DType::int8:
    case DType::uint8:
        return DType::int8x4;
    case DType::int16:
    case DType::uint16:
        return DType::int16x2;
    case DType::bf16:
        return DType::bf16x2;
    case DType::int32:
    case DType::uint32:
        return type;
    default:
        return DType::none;
    }
}

DType getUnpackedType(DType type) {
    switch (type) {
    case DType::int8x4:
        return DType::int8;
    case DType::int16x2:
        return DType::int16;
    case DType::bf16x2:
        return DType::bf16;
    default:
        return type;
    }
}

static int getPackFactor(DType type) {
    return type == DType::none ? 1 : sizeofType(type) / sizeofType(getUnpackedType(type));
}

static bool isPacked(DType type) { return getPackFactor(type) > 1; }

bool isUnsigned(DType dt) {
    return dt == DType::uint8 || dt == DType::uint16 || dt == DType::uint32 || dt == DType::uint1 ||
           dt == DType::uint2 || dt == DType::uint4 || dt == DType::uint6;
}

bool isCompressedInt(DType type) {
    return type == DType::int1 || type == DType::int2 || type == DType::int4 ||
           type == DType::int6 || type == DType::uint1 || type == DType::uint2 ||
           type == DType::uint4 || type == DType::uint6;
}

bool isCompressedFloat(DType type) {
    return type == DType::nf4 || type == DType::fp4 || type == DType::fp8e4m3fn ||
           type == DType::fp8e5m2;
}

bool isCompressed(DType type) { return isCompressedInt(type) || isCompressedFloat(type); }

DType toUnsigned(DType type) {
    switch (type) {
    case DType::int1:
        return DType::uint1;
    case DType::int2:
        return DType::uint2;
    case DType::int4:
        return DType::uint4;
    case DType::int6:
        return DType::uint6;
    case DType::int8:
        return DType::uint8;
    case DType::int16:
        return DType::uint16;
    case DType::int32:
        return DType::uint32;
    default:
        assert(isUnsigned(type) && "toUnsigned expects integer types");
        return type;
    }
}

DType toUncompressed(DType type) {
    DType uncompressedType = type;
    if (isCompressedInt(type)) {
        uncompressedType = isUnsigned(type) ? DType::uint8 : DType::int8;
    }
    else if (isCompressedFloat(type)) {
        uncompressedType = DType::bf16;
    }
    return uncompressedType;
}

DType getIntDType(int sizeInBits) {
    switch (sizeInBits) {
    case 1:
        return DType::int1;
    case 2:
        return DType::int2;
    case 4:
        return DType::int4;
    case 6:
        return DType::int6;
    case 8:
        return DType::int8;
    case 16:
        return DType::int16;
    case 32:
        return DType::int32;
    }
    assert(false && "Unsupported bit size");
    return DType::none;
}

// Deduce the uncompressed weight type to be used according to input and [compressed] weight types
// This will be used to automatically uncompress the weight to the right type on load
static DType deduceUncompressedWType(DType iType, DType wType) {
    if (wType != DType::none) {
        wType = isFloat(iType) ? DType::bf16 : toUncompressed(wType);
    }
    return wType;
}

int32_t maxVal(DType type) {
    constexpr int32_t plusInf = 0x7f800000;
    if (isFloat(type)) {
        return plusInf;
    }
    int bitWidth = sizeofTypeBits(type);
    assert(bitWidth > 0 && "Invalid data type");
    return static_cast<int32_t>((int64_t{1} << (bitWidth - 1)) - 1);
}

int32_t minVal(DType type) {
    constexpr int32_t minusInf = 0xff800000;
    if (isFloat(type)) {
        return minusInf;
    }
    int bitWidth = sizeofTypeBits(type);
    assert(bitWidth > 0 && "Invalid data type");
    return static_cast<int32_t>(-(int64_t{1} << (bitWidth - 1)));
}

bool hasScale(DType type) { return isInt(type); }

int biasScaleWidth(DType type) { return hasScale(type) ? 2 : 1; }

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const DType dtype) {
    switch (dtype) {
    case DType::none:
        os << "none";
        break;
    case DType::uint8:
        os << "uint8";
        break;
    case DType::uint16:
        os << "uint16";
        break;
    case DType::uint32:
        os << "uint32";
        break;
    case DType::int8:
        os << "int8";
        break;
    case DType::int16:
        os << "int16";
        break;
    case DType::int32:
        os << "int32";
        break;
    case DType::bf16:
        os << "bf16";
        break;
    case DType::fp32:
        os << "fp32";
        break;
    case DType::int8x4:
        os << "int8x4";
        break;
    case DType::int16x2:
        os << "int16x2";
        break;
    case DType::bf16x2:
        os << "bf16x2";
        break;
    case DType::int1:
        os << "int1";
        break;
    case DType::int2:
        os << "int2";
        break;
    case DType::int4:
        os << "int4";
        break;
    case DType::int6:
        os << "int6";
        break;
    case DType::uint1:
        os << "uint1";
        break;
    case DType::uint2:
        os << "uint2";
        break;

    case DType::uint4:
        os << "uint4";
        break;
    case DType::uint6:
        os << "uint6";
        break;
    case DType::nf4:
        os << "nf4";
        break;
    case DType::fp4:
        os << "fp4";
        break;
    case DType::fp8e4m3fn:
        os << "fp8e4m3fn";
        break;
    case DType::fp8e5m2:
        os << "fp8e5m2";
        break;
    }
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const IterVar &iv) {
    if (iv.isConstIndex()) {
        os << "Const(" << iv.constIndex() << ")";
    }
    if (iv.isAllItems()) {
        os << ":";
    }
    else if (iv.isReverse())
        os << "R(" << static_cast<int>(iv.iterId()) << ")";
    else
        os << static_cast<int>(iv.iterId());
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Indexes &indexes) {
    os << "[";
    for (size_t i = 0; i < indexes.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << indexes[i];
    }
    os << "]";
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Iterator &iterator) {
    os << static_cast<Indexes>(iterator);
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Stride &stride) {
    if (stride.intVal.has_value()) {
        constexpr int composed = std::numeric_limits<int>::max();
        constexpr int mix = std::numeric_limits<int>::min();
        int intStride = stride.intVal.value();
        os << (intStride == composed ? "composed" : intStride == mix ? "*" : to_string(intStride));
    }
    else if (stride.exprVal.has_value()) {
        os << "expr";
    }
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Shape &shape) {
    os << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i > 0) {
            os << ", ";
        }
        os << shape[i].count;
        if (shape[i].stride.hasVal()) {
            os << ":" << shape[i].stride;
        }
    }
    os << "]";
    return os;
}

//
// LRTBDim class
//

LRTBDim::LRTBDim(::llvm::ArrayRef<int64_t> lrtb) {
    assert(lrtb.size() == 4 && "Expected 4 values for LRTB dimension");
    left = lrtb[0];
    right = lrtb[1];
    top = lrtb[2];
    bottom = lrtb[3];
}

LRTBDim LRTBDim::symmetric(const HWDim &dim) {
    LRTBDim b;
    b.left = (dim.w - 1) / 2;
    b.right = dim.w - b.left - 1;
    b.top = (dim.h - 1) / 2;
    b.bottom = dim.h - b.top - 1;
    return b;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const HWDim &shape) {
    os << "{h:" << shape.h << ", w:" << shape.w << "}";
    return os;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const LRTBDim &shape) {
    os << "{l:" << shape.left << ", r:" << shape.right << ", t:" << shape.top
       << ", b:" << shape.bottom << "}";
    return os;
}

//
// Data class
//

Data::Data(const string &name, const Shape &shape, DType elementType, int offs)
    : _name(name), _shape(shape), _elementType(elementType), _offset(offs) {}

Data::Data(const std::string &name, const Shape &shape, const Indexes &ix, DType elType, int offs)
    : _name(name), _shape(shape), _ix(ix), _elementType(elType), _offset(offs) {
    assert(_ix.size() <= _shape.size());
}

Data::Data(
    const std::string &name, const Shape &shape, const Indexes &ix, DType elType, int offs,
    IterVar index
)
    : Data(name, shape, ix, elType, offs) {
    _ix.push_back(index);
    assert(_ix.size() <= _shape.size());
}

Data::Data(
    const std::string &name, const Shape &shape, const Indexes &ix, DType elType, int offs,
    const Indexes &indexes
)
    : Data(name, shape, ix, elType, offs) {
    _ix.insert(_ix.end(), indexes.begin(), indexes.end());
    assert(_ix.size() <= _shape.size());
}

static int normalizeIndex(int i, int rank, bool iCanBeRank) {
    int normalizedIndex = i;
    if (i < 0) {
        normalizedIndex = rank + i;
    }
    if (normalizedIndex < 0 || normalizedIndex >= rank + iCanBeRank) {
        llvm::errs() << "Error: Index " << i << " out of bounds for shape of rank " << rank << "\n";
        assert(false && "Index out of bounds");
    }
    return normalizedIndex;
}

// return value rounded up to the next valid value, 0 if too big
static int roundUp(int value, const int *validValues) {
    while (int validValue = *validValues++) {
        if (value <= validValue) {
            return validValue;
        }
    }
    return 0;
}

const Indexes &Data::indexes() const { return _ix; }
const Shape &Data::shape() const { return _shape; }
Shape &Data::getShape() { return _shape; }
int Data::normalizeIndex(int i, bool iCanBeRank) const {
    return torq::normalizeIndex(i, _shape.size(), iCanBeRank);
}

int Data::dim(int i) const { return _shape.at(normalizeIndex(i)).count; }
std::vector<int> Data::dims() const {
    std::vector<int> dims;
    for (const auto &dim : _shape) {
        dims.push_back(dim.count);
    }
    return dims;
}
std::vector<int> Data::dims(int begin, int end) const {
    begin = normalizeIndex(begin, true);
    end = normalizeIndex(end, true);
    if (begin > end) {
        llvm::errs() << "Error: begin=" << begin << ", end=" << end << " invalid for shape "
                     << _shape << " of rank " << _shape.size() << "\n";
        assert(false && "Invalid begin end specified");
    }
    std::vector<int> dims;
    for (int i = begin; i < end; ++i) {
        dims.push_back(_shape[i].count);
    }
    return dims;
}

DType Data::elementType() const { return _elementType; }
void Data::setElementType(DType elType) { _elementType = elType; }

void Data::setShape(const Shape &shape) {
    _shape = shape;
    assert(_ix.size() <= _shape.size());
}

Shape Data::subShape() const {
    auto subShape = Shape(&_shape[_ix.size()], &_shape[_shape.size()]);
    // If an index selects all items we need to include the corresponding dimension in the subShape
    int ixIndex = _ix.size() - 1;
    for (const auto &dim : llvm::reverse(_ix)) {
        if (dim.isAllItems()) {
            subShape.insert(subShape.begin(), _shape[ixIndex]);
        }
        ixIndex--;
    }
    return subShape;
}

const std::string &Data::name() const { return _name; }

int Data::offset() const { return _offset; }

void Data::setOffset(int offset) { _offset = offset; }

Data &Data::bitCast(DType newType) {
    DType prevType = elementType();
    int prevSize = sizeofTypeBits(prevType);
    int newSize = sizeofTypeBits(newType);
    setElementType(newType);
    if (prevSize == newSize) {
        return *this;
    }
    assert(!shape().empty() && "Bitcast requires same element size for scalars");
    assert(
        denseElementCount(shape(), 1) > 0 &&
        "Bitcast requires same element size for non-dense inner dim"
    );
    int factor = max(newSize / prevSize, 1);
    assert(shape().back().count % factor == 0 && "Last dim not multiple of new type size");

    getShape().back().count = shape().back().count * prevSize / newSize;
    // Adjust all the strides above the last dimension
    for (int i = 0; i < shape().size() - 1; ++i) {
        auto &stride = getShape()[i].stride;
        if (stride.intVal.has_value()) {
            assert(stride.intVal.value() % factor == 0 && "Stride not multiple of new type size");
            stride.intVal = stride.intVal.value() * prevSize / newSize;
        }
    }

    // Adjust offset
    if (offset() % factor != 0) {
        llvm::errs() << "Error: offset " << offset() << " not multiple of new type size\n";
        assert(false && "Offset not multiple of new type size");
    }
    setOffset(offset() * prevSize / newSize);

    return *this;
}

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Data &shape) {
    os << shape.name() << shape.subShape();
    if (shape.offset()) {
        os << "@" << shape.offset();
    }
    os << ":" << shape.elementType();
    return os;
}

LData::LData(Value value) : LData(cast<MemRefType>(value.getType())) { _d.value = value; }

LData::LData(const MemRefType &type) : DataT(Shape{}, DType::none, 0) {
    const DType elementType = getDType(type.getElementType());
    assert(elementType != DType::none && "Invalid element type");

    Shape dataShape;
    const auto &shape = type.getShape();
    auto strides = getEncodedStridesElements(type);
    for (int i = 0; i < shape.size(); ++i) {
        dataShape.push_back({shape[i], strides[i]});
    }

    setElementType(elementType);
    setShape(dataShape);
}

LData &LData::insertDim(int pos, const ShapeItem &item) {
    pos = normalizeIndex(pos, true);
    auto &shape = getShape();
    shape.insert(shape.begin() + pos, item);
    return *this;
}

IData &IData::bitCast(DType newType) {
    Data::bitCast(newType);
    return *this;
}

IData &IData::repeat(int count) {
    assert((count == 1 || count == 2 || count == 4) && "Invalid repeat count");
    assert(sizeofType(elementType()) == 1 && "Only supported for element type of size 1");
    if (getShape().empty()) {
        getShape().push_back({count, Stride()});
    }
    else {
        getShape().back().count *= count;
    }
    _repeat *= count;
    return *this;
}

WData &WData::repeat(int count) {
    assert(count > 0);
    if (backDimCount(shape()) / _repeat > 1) {
        bool isSupportedRepeat = count == 1 || count == 2 || count == 4;
        assert(isSupportedRepeat && "Invalid repeat count for multi-items inner dimension");
    }
    if (getShape().empty()) {
        getShape().push_back({count, Stride()});
    }
    else {
        getShape().back().count *= count;
    }
    _repeat *= count;
    return *this;
}

LData &LData::eraseDim(int pos) {
    pos = normalizeIndex(pos);
    auto &shape = getShape();
    shape.erase(shape.begin() + pos);
    return *this;
}

LData &LData::moveDim(int fromDimIndex, int toDimIndex) {
    fromDimIndex = normalizeIndex(fromDimIndex, false);
    toDimIndex = normalizeIndex(toDimIndex, true);
    auto &shape = getShape();
    ShapeItem dim = shape[fromDimIndex];
    assert(dim.stride.intVal.has_value() && "Only dims with explicit int stride can be moved");
    if (fromDimIndex > 0 && !shape[fromDimIndex - 1].stride.hasVal()) {
        // Update the stride of the previous dim
        shape[fromDimIndex - 1].stride = dim.stride.intVal.value() * dim.count;
    }
    shape.erase(shape.begin() + fromDimIndex);
    shape.insert(shape.begin() + toDimIndex, dim);
    return *this;
}

int LData::denseDims() const { return torq::denseDims(*this); }

int LData::broadcastDims() const { return torq::broadcastDims(shape()); }

LData &LData::fuse(int count) {
    torq::fuse(*this, count);
    return *this;
}

LData &LData::fuse(const std::vector<int> &dims) {
    int fuseCount = 0;
    for (auto dim : llvm::reverse(dims)) {
        assert(dim == shape().size() - ++fuseCount && "Only trailing dimensions can be fused");
    }
    return fuse(dims.size());
}

LData &LData::vectorize(int vectorSize, int vectorStride) {
    torq::vectorize(*this, vectorSize, vectorStride);
    return *this;
}

LData &LData::subviewDim(int dimIndex, int offset, int count) {
    dimIndex = normalizeIndex(dimIndex);
    torq::subviewDim(*this, dimIndex, offset, count);
    return *this;
}

LData &LData::reshapeDim(int dimIndex, const std::vector<int> &newDims) {
    dimIndex = normalizeIndex(dimIndex);
    torq::reshapeDim(*this, dimIndex, newDims, false);
    return *this;
}

LData &LData::forceReshapeDim(int dimIndex, const std::vector<int> &newDims) {
    dimIndex = normalizeIndex(dimIndex);
    torq::reshapeDim(*this, dimIndex, newDims, true);
    return *this;
}

LData &LData::padReshapeDim(int dimIndex, const std::vector<int> &newDims, int padValue) {
    dimIndex = normalizeIndex(dimIndex);
    assert(_d.unpaddedDimCount == -1 && "padReshapeDim can only be applied once");

    // Mark this dimension as Main: HW uses this tag to control the padding
    if (int rank = shape().size(); rank >= 2 && shape()[rank - 2].tag == ShapeItem::Tag::Main) {
        // Remove the Main tag from the vectorized dimension, we are not doing padding there
        getShape()[rank - 2].tag = ShapeItem::Tag::None;
    }
    getShape()[dimIndex].tag = ShapeItem::Tag::Main;

    int originalDimCount = dim(dimIndex);
    int originalItemCount = elementCount(shape());
    torq::reshapeDim(*this, dimIndex, newDims, true);
    if (elementCount(shape()) != originalItemCount) {
        // Remember the original dimension count before padding
        _d.unpaddedDimCount = originalDimCount;
        _d.padValue = padValue;
    }
    return *this;
}

LData &LData::broadcastAs(const LData &other, int numDims) {
    if (shape().empty() || (shape().size() == 1 && shape()[0].count == 1)) {
        // Broadcasting from scalar or single-element vector
        // Expand shape to match other rank
        setShape(Shape(other.shape().size(), ShapeItem(1, Stride(0))));
    }
    if (shape().size() != other.shape().size()) {
        llvm::errs() << "Error: can't broadcast " << shape() << " to " << other.shape() << "\n";
        assert(false && "Rank mismatch for broadcasting");
    }
    int dimsToCheck =
        (numDims < 0) ? other.shape().size() : std::min(numDims, (int)other.shape().size());
    for (int i = 0; i < dimsToCheck; ++i) {
        auto &shapeItem = getShape()[i];
        const auto &otherItem = other.shape()[i];
        if (shapeItem.count == otherItem.count) {
            continue;
        }
        else if (shapeItem.count != 1) {
            llvm::errs() << "Error: cannot broadcast dimension " << i << " of size "
                         << shapeItem.count << " to size " << otherItem.count << "\n";
            assert(false && "Cannot broadcast mismatching dimension");
        }

        if (i > 0 && !shape()[i - 1].stride.hasVal()) {
            // Update the stride of the previous dim (broadcast will destroy the natural stride)
            getShape()[i - 1].stride = computeStride(shape(), i - 1);
        }
        // Broadcast this dimension
        shapeItem.count = otherItem.count;
        shapeItem.stride = 0;
    }
    return *this;
}

LData &LData::bitCast(DType newType) {
    Data::bitCast(newType);
    return *this;
}

LData &LData::partitionByIndexParity1D() {
    torq::partitionByIndexParity1D(*this);
    return *this;
}

LData &LData::partitionByIndexParity2D() {
    torq::partitionByIndexParity2D(*this);
    return *this;
}

LData LData::stack(OpBuilder &builder, const LData &first, const LData &second, int axis) {
    assert(first.elementType() == second.elementType() && "Data must have the same element type");
    assert(first.shape() == second.shape() && "Data must have the same shape");
    assert(first.offset() == second.offset() && "Data must have the same offset`");
    assert(first.unpaddedDimCount() < 0 && "Padded data not yet supported");
    assert(second.unpaddedDimCount() < 0 && "Padded data not yet supported");

    auto ctx = builder.getContext();
    auto loc = builder.getUnknownLoc();
    auto inputDiff = startAddressDistance(ctx, first.value(), second.value());
    LData stacked(first);

    // Add an additional dimension of size 2 at the beginning to represent the 2 input tensors
    // The difference between the two input addresses is used as offset to fetch the data
    stacked.insertDim(axis, {2, Stride(inputDiff)});

    stacked._d.symbols.push_back(GetAddressOp::create(builder, loc, first.value()).getAddress());
    stacked._d.symbols.push_back(GetAddressOp::create(builder, loc, second.value()).getAddress());
    return stacked;
}

GLData::GLData(const LData &first) : DataT(Shape(first.shape()), first.elementType()) {
    _ldata.push_back(first);
}

GLData GLData::stack(const LData &first, const LData &second, int index) {
    assert(first.elementType() == second.elementType() && "Data must have the same element type");
    assert(first.dims() == second.dims() && "Data must have the same dimensions");
    assert(first.unpaddedDimCount() < 0 && "Padded data not yet supported");
    assert(second.unpaddedDimCount() < 0 && "Padded data not yet supported");
    GLData data(first);
    data._ldata.push_back(second);
    data._dimIx = index;
    data._mode = Mode::stack;

    // In the shape stride information is for debugging/visualization only
    Shape &shape = data.getShape();
    for (int i = 0; i < shape.size(); i++) {
        if (!(shape[i].stride == second.shape()[i].stride)) {
            shape[i].stride = numeric_limits<int>::min();
        }
    }
    shape.insert(shape.begin() + data._dimIx, ShapeItem(2, numeric_limits<int>::max()));

    return data;
}

GLData GLData::operator[](IterVar index) const {
    GLData subData = DataT<GLData>::operator[](index);
    subData._ldata = _ldata;
    subData._dimIx = _dimIx;
    subData._mode = _mode;
    return subData;
}
GLData GLData::operator[](const Indexes &ixs) const {
    GLData subData = DataT<GLData>::operator[](ixs);
    subData._ldata = _ldata;
    subData._dimIx = _dimIx;
    subData._mode = _mode;
    return subData;
}

//
// SlicePrivate class
//

struct SlicePrivate {
    // Represents a for loop in the kernel
    struct Loop {
        int count;
        torq_hw::MemDimTag tag;
    };

    // Internal memory info
    struct Ram {
        Ram(const std::string &n) : name(n) {}
        const std::string name;

        // DType of each element
        DType elementType{DType::none};

        // Loop nesting level at the point the RAM is loaded
        int loadNesting = -1;

        // IRAM only: loaded with IRam::loadIndexed() (DEDR set 1 reads indices, not data)
        bool indexed{};

        // MLIR values used to load (store) this RAM
        SmallVector<Value> values;

        // MLIR values used to load this RAM with setId = 1
        SmallVector<Value> valuesSet1;

        // MLIR symbols in the strides used to load (store) this RAM
        SmallVector<Value> symbols;

        void setContentInfo(DType dType, int nesting) {
            if (loadNesting >= 0) {
                llvm::errs() << "Error: " << name << " already loaded\n";
                assert(false && "Already loaded");
            }
            elementType = dType;
            loadNesting = nesting;
        }

        void clearContentInfo() {
            loadNesting = -1;
            elementType = DType::none;
        }

        void usingData(const LData &data, int setId = 0) {
            setId == 0 ? values.push_back(data.value()) : valuesSet1.push_back(data.value());
            symbols.append(data.symbols().begin(), data.symbols().end());
        }
    };

    // Constructor
    SlicePrivate(const std::string &name);

    // Add dimensions to a mem-based NDL according to the data shape and iteration variables
    // return the NDL offset
    int addMemNdlDims(
        NdlType type, MemNdlDimsData &dims, const LData &data, bool fuse, int appendBlockSize = -1
    );

    // Add dimensions to a reg-based NDL according to the data shape and iteration variables
    void addDims(
        NdlType type, RegNdlDimsData &ndlDims, const Data &data, int loadNesting, bool bigM = false,
        bool fuseW = false
    );

    // Compute the total number of H iterations in a mem-NDL of given type and id
    int getMemNdlIterationCount(NdlType type, int id = 0);

    // Compute the total iteration count of all loops inside and including the iv loop
    int innerIterCount(const std::vector<Loop> &forStack, int iv);

    // Compute the total iteration count of all loops outside the iv loop
    int outerIterCount(const std::vector<Loop> &forStack, int iv);

    // ALU instructions
    void aluSetMode(torq_hw::ALUOp0Mode op0, torq_hw::ALUOp1Mode op1);
    void aluSetNumberFormat(DType dtype);
    DType aluGetWeightType() const;
    PData aluPData(int blockSize, DType dataType, bool isMulAcc);
    PData aluAccumulate(const IData &idata, torq_hw::ALUOp1Mode acc, bool transpose, bool split);
    PData aluWAccumulate(const WData &wdata);
    PData aluProductAccumulate(
        const IData &idata, const WData &wdata, ALUOp1Mode acc, bool outer, bool repeatWeight
    );

    // ACT instructions
    void actSetNumberFormat(DType dtype);
    QData actClamp(
        const PData &pdata, int actShift, int actZeroPoint, int actClipMin, int actClipMax,
        torq_hw::ACTMode actMode
    );
    QData actRescaleClamp(
        const PData &pdata, const BData &bdata, int actShift, int actZeroPoint, int actClipMin,
        int actClipMax
    );
    int actWidth(DType iType, DType wType, bool biasScalePerItem);
    int wramTransposeHeight() const { return 4; }
    int wramTransposeWidth(DType type) const {
        if (type == DType::none) {
            // If type not specified, iWith() must have been called before to infer the weight type
            assert(_wram.elementType != DType::none && "Unable to infer weight type");
            type = _wram.elementType;
        }
        return 8 / sizeofType(toUncompressed(type));
    }

    MemNdlData memNdl(
        NdlType ndlType, const LData &data, bool fuse, NdlSyncMode syncMode = NdlSyncMode::NONE,
        int appendBlockSize = -1
    );
    void dedr(const LData &data, NdlSyncMode syncMode);
    void dewr(const LData &data, bool fuse);
    void debr(const LData &data);
    void deqw(const LData &output, int appendBlockSize = -1);

    void setKernel(const LRTBDim &lrtb);
    void setOutputChannelShape(int height, int width);
    void setPadding(const LRTBDim &lrtb, int padValue);

    void ref(const LData &data);

    void cedr(const IData &idata, uint32_t weightSize, bool transpose, int outerGroupBytes = 0);
    void cedw(const IData &idata, int setId);

    void
    cewr(const WData &wdata, bool outer = false, bool repeatWeight = false, int gatheredBlocks = 1);
    void ceww(const WData &wdata, bool transpose);

    void acbr(const BData &bdata);
    void acbw(const BData &bdata);
    void acpr(const PData &pdata);
    void acpw(DType dataType, const uint32_t weightSize);

    void cepr(const PData &pdata);

    // Internal RAMs info
    Ram _iram{"IRAM"};
    Ram _wram{"WRAM"};
    Ram _bram{"BRAM"};
    Ram _pram{"PRAM"};

    // Current for-loop stack
    std::vector<Loop> _forStack;

    // Copy of the for-loop stack when the ALU operation was called
    std::vector<Loop> _stackCopy;

    // Slice configuration
    SliceCfg _cfg{};

    // NDLs conviguration
    torq_hw::Ndls _ndls{};

    // Height and width of an input channel (used for convolutions)
    int _outputChannelHeight{};
    int _outputChannelWidth{};

    // Use hybrid mode: ALU in NumberFormat::BF and ACT in NumberFormat::I
    bool _useHybridMode{};

    // Name of the kernel
    std::string _name;

    // Return true if HW supports ACPR with S:32 in non-MAC mode
    bool supportACPRs32() const { return false; }

    // Return true if HW supports DEQW split writes (G dim in LDIMs) with a stride between the
    // groups that is not a multiple of 8 bytes
    bool supportDEQWMisalignedWrite() const { return false; }

    // Return true if DEDR set 1 loads data to process in turn with set 0 (not indices)
    bool usingDedr1Data() const {
        return _ndls.getMemNdl(NdlType::DEDR, 0, 1) != nullptr && !_iram.indexed;
    }

    // Applying bias,scale per-item in ACT
    bool _biasScalePerItem{false};

    // IterId to be skipped during HDIM generation in DEDR NDL because this is handled explicitly
    // by having two DEDR (id0 and id1)
    int _skipDedrIterId{-1};
};

SlicePrivate::SlicePrivate(const string &name) : _name(name) {
    LLVM_DEBUG(llvm::dbgs() << "- Kernel " << _name << " ----------------------------\n");
}

// Decompose number into two factors a, b both <= kMaxFactor.
// Returns {-1, -1} if no such factorization exists.
std::pair<int64_t, int64_t> decomposeIntoTwoFactors(int64_t number) {
    const int64_t kMaxFactor = 0x7fff;
    // Start from ceil(number / kMaxFactor), since for any smaller i,
    // the paired factor j = number / i would exceed kMaxFactor.
    // It is sufficient to search up to sqrt(number), because any factorization
    // number = i * j must have at least one factor less than or equal to sqrt(number).
    // Also, since kMaxFactor < number <= kMaxFactor * kMaxFactor, we know
    // sqrt(number) <= kMaxFactor.
    for (int64_t i = div_ceil(number, kMaxFactor); i <= std::sqrt((double)number) + 1; ++i) {
        if (number % i == 0) {
            int64_t j = number / i;
            if (j <= kMaxFactor) {
                return {i, j};
            }
        }
    }
    return {-1, -1};
}

static torq_hw::MemDimTag tagToMemDimTag(ShapeItem::Tag tag, torq_hw::MemDimTag defaultTag) {
    switch (tag) {
    case ShapeItem::Tag::None:
        return defaultTag;
    case ShapeItem::Tag::Main:
        return torq_hw::MemDimTag::A;
    case ShapeItem::Tag::KernelRows:
        return torq_hw::MemDimTag::J;
    case ShapeItem::Tag::KernelCols:
        return torq_hw::MemDimTag::I;
    }
    assert(false && "Unknown ShapeItem::Tag");
}

// Return number of LDIMs
static int getLdimCount(torq_hw::MemNdlDimsData &ndlDims) {
    return count_if(ndlDims.begin(), ndlDims.end(), [](auto &d) { return d.type == DimType::L; });
}

// Ensure the NDL doesn't contain too many (or too few) HDIMs
// If beyond the max number of HDIMs supported by the HW, try to compact them if possible
static void compactHDims(NdlType type, torq_hw::MemNdlDimsData &ndlDims) {
    const int ldimCount = getLdimCount(ndlDims);
    int hdimCount = ndlDims.size() - ldimCount;
    if (hdimCount <= HwInfo::hdim_count) {
        if (hdimCount < 1) {
            // Ensure ndlDims contains at least 1 HDIM for _mem_ndl_desc_gen()
            ndlDims.push_back({DimType::H, MemDimTag::O, 1});
        }
        return;
    }
    LLVM_DEBUG(llvm::dbgs() << "Warning: " << type << " contains " << hdimCount << " HDIMs");

    // Remove dummy dimensions with only 1 iteration
    // Never remove dims with special stride of -1 since might have been inserted on purpose
    ndlDims.erase(
        remove_if(
            ndlDims.begin(), ndlDims.end(),
            [](auto &d) {
                return d.type == DimType::H && d.count == 1 && d.getIntStride().value_or(0) != -1;
            }
        ),
        ndlDims.end()
    );
    hdimCount = ndlDims.size() - ldimCount;

    if (hdimCount > HwInfo::hdim_count) {
        // Still beyond limit, join nearby HDIMs working on dense or 0 strides
        MemNdlDimsData compactedDims;
        int denseStride = 0;
        for (const MemNdlDimData &d : ndlDims) {
            if (d.type == DimType::H) {
                const auto stride = d.getIntStride();
                // Only general-porpose dimensions (O-tag) can be compacted
                if (stride.has_value() && d.tag == torq_hw::MemDimTag::O) {
                    if (stride.value() == denseStride && !compactedDims.empty() &&
                        compactedDims.back().count * d.count <= HwInfo::hdim_max_count) {
                        compactedDims.back().count *= d.count;
                        denseStride *= d.count;
                        continue;
                    }
                    denseStride = stride.value() * d.count;
                }
                else {
                    denseStride = std::numeric_limits<int>::min();
                }
            }
            compactedDims.push_back(d);
        }
        ndlDims = compactedDims;
        hdimCount = ndlDims.size() - ldimCount;
    }
    LLVM_DEBUG(llvm::dbgs() << " reduced to " << hdimCount << "\n");

    if (hdimCount > HwInfo::hdim_count) {
        llvm::errs() << "Error: " << type << " has " << hdimCount << " HDIMs\n";
        assert(false && "Too many HDIMs");
    }
}

static MemNdlDimData makeMemNdlDimData(DimType type, MemDimTag tag, int cnt, Stride s, int elSize) {
    return s.exprVal.has_value() ? MemNdlDimData(type, tag, cnt, s.exprVal.value())
                                 : MemNdlDimData(type, tag, cnt, s.intVal.value() * elSize);
}

int SlicePrivate::addMemNdlDims(
    NdlType type, torq_hw::MemNdlDimsData &ndlDims, const LData &data, bool fuse,
    int appendBlockSize
) {
    bool useSDims = appendBlockSize >= 0;
    Shape dataDims = data.shape();
    const Indexes &ix = data.indexes();
    const auto elementSize = sizeofType(data.elementType());
    auto block = useSDims ? SGBlockInfo{appendBlockSize} : sgElementCount(type, data, fuse);
    assert(block.size && "Block empty or not dense");
    assert(ix.size() <= dataDims.size());
    int offset = data.offset();

    int packFactor = 1;
    if (type == NdlType::DEQW) {
        // packFactor is used with transpose to extract a packed 32-bits partial to multiple 8- or
        // 16-bits elements
        auto pramType = _pram.elementType;
        packFactor = getPackFactor(pramType);
        assert((packFactor <= 1 || elementSize == 4 / packFactor) && "Type mismatch for unpacking");
        assert(block.size % packFactor == 0 && "Block size must be multiple of pack factor");
    }
    else {
        assert(!block.isEvenOddSplit && "Even-odd split only supported for DEQW");
        assert(!useSDims && "SDIMs only supported for DEQW");
    }

    // A split write whose group stride isn't a multiple of 8 bytes gives wrong values on HW that
    // doesn't support it: write the same word through an XY view with one line per group instead
    bool misalignedSplit = false;
    if (type == NdlType::DEQW && block.sgGroups > 1 && block.size > 1 && !block.isEvenOddSplit &&
        !supportDEQWMisalignedWrite() && !useSDims && block.outerGroups == 1 && elementSize <= 2) {
        auto groupStride = block.stride.intVal;
        misalignedSplit = groupStride && (*groupStride * elementSize) % 8 != 0;
    }

    if (type == NdlType::DEBR) {
        // DEBR supports only certain data transfer counts that must match ACBR
        block.size = roundUp(block.size, acbrValidDataCount());
    }

    // Let's start with LDIMs.
    // We handle with LDIMs only the element size, block.size and sgGroups.
    // Any other dimension will be handled with HDIMs.
    // With the XY view, the word holds all the groups.
    int wordItems = misalignedSplit ? block.size * block.sgGroups : block.size;
    ndlDims.push_back({DimType::L, MemDimTag::B, elementSize * packFactor, 1});
    ndlDims.push_back({DimType::L, MemDimTag::D, wordItems / packFactor, elementSize * packFactor});
    if (block.sgGroups > 1 && !misalignedSplit) {
        if ((block.size > 1 || type != NdlType::DEQW) && !block.isEvenOddSplit) {
            ndlDims.push_back(makeMemNdlDimData(
                DimType::L, MemDimTag::G, block.sgGroups, block.stride, elementSize
            ));
        }
        else {
            // Use DEQW even-odd split mode
            // Update D tag dim and count with special meaning
            assert(type == NdlType::DEQW && "EK Internal error");
            assert(block.sgGroups == 2);
            assert(elementSize <= 2);
            ndlDims.back().count = block.sgGroups;
            if (block.stride.exprVal.has_value()) {
                ndlDims.back().setExprStride(block.stride.exprVal.value());
            }
            else {
                ndlDims.back().setIntStride(block.stride.intVal.value() * elementSize);
            }
            ndlDims.push_back({DimType::L, MemDimTag::G, block.size, elementSize});
        }
    }

    // Generate an extra HDIM to load the entire size of the indexed data block
    if (block.outerGroups > 1) {
        ndlDims.push_back(makeMemNdlDimData(
            DimType::H, MemDimTag::V, block.outerGroups, block.outerStride, elementSize
        ));
    }

    // Generate additional HDIMs from loops
    // The NDL will have as many extra H-dimensions as the nesting of the loop we are in
    for (int i = _forStack.size() - 1; i >= 0; i--) {
        if (type == NdlType::DEDR && i == _skipDedrIterId) {
            // This iterator is handled by switching to NDL set 1, we don't have to add a dimension
            continue;
        }
        // Check if this loop appears in the list of indexed dimensions,
        // in this case compute the stride from dataDims.
        // If not, this loop doesn't affect this data load, so this is a repeat with stride 0
        Stride stride(0);
        ShapeItem::Tag tag{};
        int itemsCount = 0;
        const IterVar *iv{};
        int loopIterCount = _forStack[i].count;
        for (int dataDimensionIx = 0; dataDimensionIx < ix.size(); dataDimensionIx++) {
            const IterVar &iterVar{ix[dataDimensionIx]};
            if (iterVar.iterId() == i) {
                if (iterVar.divisor()) {
                    // Special case to split the same loop between mem and reg based NDLs
                    loopIterCount = div_ceil(loopIterCount, iterVar.divisor());
                }
                if (loopIterCount > dataDims[dataDimensionIx].count) {
                    llvm::errs() << "Out of bounds access to dimension " << dataDimensionIx
                                 << " of " << data.name() << data.shape()
                                 << " with iteration count " << loopIterCount
                                 << " while generating " << type << "\n";
                    assert(false && "Out of bounds access");
                }
                stride = computeStride(dataDims, dataDimensionIx);
                itemsCount = dataDims[dataDimensionIx].count;
                tag = dataDims[dataDimensionIx].tag;
                iv = &iterVar;
                break;
            }
        }

        assert((!iv || !iv->modulo()) && "Iteration with modulo not allowed here");
        if (stride.exprVal.has_value()) {
            assert((!iv || !iv->isReverse()) && "Reverse iteration not allowed with expr");
            ndlDims.push_back({DimType::H, _forStack[i].tag, loopIterCount, stride.exprVal.value()}
            );
        }
        else {
            int strideVal = stride.intVal.value();
            if (iv && iv->isReverse()) {
                offset += (itemsCount - 1) * strideVal;
                strideVal = -strideVal;
            }
            // If useSDims and this iter variable is not used to explicitly index the output data,
            // this means that it will be covered by SDims, so use an A tag (with stride 0)
            // as required by the hardware.
            // Note: probably we don't really need to use tha A tag if strideVal == 0
            auto memDimTag = useSDims && !iv ? MemDimTag::A : tagToMemDimTag(tag, _forStack[i].tag);
            ndlDims.push_back({DimType::H, memDimTag, loopIterCount, strideVal * elementSize});
        }
    }

    // Handle constant indexes
    for (int dataDimensionIx = 0; dataDimensionIx < ix.size(); dataDimensionIx++) {
        const IterVar &iterVar{ix[dataDimensionIx]};
        if (iterVar.isConstIndex() && iterVar.constIndex() != 0) {
            Stride stride = computeStride(dataDims, dataDimensionIx);
            assert(!stride.exprVal.has_value() && "Constant index not allowed for expr stride");
            int strideVal = stride.intVal.has_value() ? stride.intVal.value() : 0;
            offset += iterVar.constIndex() * strideVal;
        }
    }

    // Compact HDIMs if needed
    compactHDims(type, ndlDims);

    if (misalignedSplit) {
        // XY view of one line per group: each word fills the whole view, line by line
        ndlDims.push_back({DimType::S, MemDimTag::B, elementSize, 1});
        ndlDims.push_back({DimType::S, MemDimTag::X, block.size, elementSize});
        ndlDims.push_back(
            {DimType::S, MemDimTag::Y, block.sgGroups, block.stride.intVal.value() * elementSize}
        );
    }

    if (useSDims) {
        assert(block.outerGroups == 1 && "SDIMs only supported for single block transfers");

        // Check that we don't have more than 3 A dims (HW limitation)
        // A-dims come from loops whose iteration variable is not used in the indexing
        // Nearby A-dims with 0-stride (most common case) can be merged together
        torq_hw::MemNdlDimsData mergedNdlDims;
        for (const auto &dim : ndlDims) {
            if (dim.tag == MemDimTag::A && dim.getIntStride().has_value() &&
                dim.getIntStride() == 0 && !mergedNdlDims.empty() &&
                mergedNdlDims.back().tag == MemDimTag::A &&
                mergedNdlDims.back().getIntStride().has_value() &&
                mergedNdlDims.back().getIntStride() == 0) {
                mergedNdlDims.back().count *= dim.count;
            }
            else {
                mergedNdlDims.push_back(dim);
            }
        }
        ndlDims = mergedNdlDims;

        // Count A-dims remaining after merge
        int aDimCnt = 0;
        for (auto &dim : ndlDims) {
            aDimCnt += dim.tag == MemDimTag::A;
        }
        if (aDimCnt > 3) {
            llvm::errs() << "Up to 3 unused loop var in append() indexing, got:" << aDimCnt << "\n";
            assert(false && "Too many A-dims");
        }

        // Add special SDIMs to cover the remaining size
        Shape sdimsShape = data.subShape();
        ndlDims.push_back({DimType::S, MemDimTag::B, elementSize, 1});
        int denseCnt = denseElementCount(sdimsShape);
        assert(denseCnt != 0 && "SDIM can't handle empty tensors");
        if (denseCnt > 0) {
            int sdElementSize = elementSize;
            if (sdElementSize == 4) {
                // HW doesn't support elementSize == 4 but if the output is dense we can adjust
                // the data type and the count accordingly
                denseCnt *= 2;
                sdElementSize = 2;
                ndlDims.back().count = sdElementSize;
            }

            // Sequential write to a dense subtensor
            auto cntPair = decomposeIntoTwoFactors(denseCnt);
            assert(cntPair.first != -1 && "SDIM dense count is a prime number too large");
            // For optimal performance put the bigger factor in the X dimension
            ndlDims.push_back({DimType::S, MemDimTag::X, cntPair.second, sdElementSize});
            if (cntPair.first > 1) {
                ndlDims.push_back(
                    {DimType::S, MemDimTag::Y, cntPair.first, sdElementSize * cntPair.second}
                );
            }
        }
        else if (sdimsShape.size() == 2 || sdimsShape.size() == 4) {
            // Should be even-odd split or 4-quadrants even-odd segmentation
            assert(elementSize <= 2 && "Non-dense SDIMs not supported for element size > 2");
            assert(sdimsShape[1].count == 2 && "Not even-odd split");
            assert((sdimsShape.size() < 4 || sdimsShape[3].count == 2) && "Not even-odd split");
            int i = 0;
            for (const auto &s : llvm::reverse(sdimsShape)) {
                assert(s.stride.intVal.has_value());
                ndlDims.push_back(
                    {DimType::S, i++ < 2 ? MemDimTag::X : MemDimTag::Y, s.count,
                     s.stride.intVal.value() * elementSize}
                );
            }
        }
        else {
            llvm::errs() << "Error: unsupported subshape for SDIM: " << sdimsShape << "\n";
            assert(false && "unsupported subshape for SDIM");
        }
    }
    return offset * elementSize;
}

void SlicePrivate::addDims(
    NdlType type, torq_hw::RegNdlDimsData &ndlDims, const Data &data, int loadNesting, bool bigM,
    bool fuseW
) {
    Shape dataDims = data.shape();
    const Indexes &ix = data.indexes();
    auto elementSize = sizeofType(data.elementType());
    if (loadNesting < 0) {
        llvm::errs() << "Processing NDL " << type << " for data that was never loaded\n";
        assert(false && "Data for NDL was never loaded");
    }

    // Check that the indexes are not referring to some loop before the load point
    // This is allowed only for modulo indexes which generate their own local loop
    bool processLoopContainingLoad = false;
    for (const auto &iterVar : ix) {
        if (iterVar.isConstIndex()) {
            assert(iterVar.constIndex() == 0 && "Indexing with non-0 constant not allowed here");
        }
        if (iterVar.isAllItems()) {
            assert(iterVar.constIndex() == 0 && "Selecting all items not allowed here");
        }
        else if (iterVar.modulo()) {
            assert(iterVar.iterId() == loadNesting - 1 && "% can only refer to innermost loop");
            processLoopContainingLoad = true;
        }
        else if (iterVar.iterId() < loadNesting) {
            llvm::errs() << "Error, " << data << " uses index from loop " << iterVar
                         << " which is before load at level " << loadNesting << "\n";
            assert(false && "Invalid index in data");
        }
    }

    // We only add HDIMs here, LDIMs must have been added by the caller.
    // Generate HDIMs from loops
    // The NDL should have as many H-dims as the nesting of the loop we are in from loadNesting
    // Reg-based NDLs are not so flexible so we should group nearby repetitions in N or M dims,
    // and use W or S for loops that have a non-zero stride.
    torq_hw::RegDimTag repeatTags[] = {RegDimTag::M, RegDimTag::N};
    torq_hw::RegDimTag strideTags[] = {RegDimTag::S, RegDimTag::W};
    int repeatTagIx = 0;
    int strideTagIx = 0;

    for (int i = _forStack.size() - 1; i >= loadNesting - processLoopContainingLoad; i--) {
        // Check if this loop appears in the list of indexed dimensions,
        // in this case compute the stride from dataDims.
        // If not, this loop doesn't affect this data load, so this is a repeat with stride 0
        Stride stride(0);
        int loopIterCount = _forStack[i].count;
        for (int dataDimensionIx = 0; dataDimensionIx < ix.size(); dataDimensionIx++) {
            const IterVar &iterVar{ix[dataDimensionIx]};
            if (iterVar.iterId() == i) {
                assert(!iterVar.isReverse() && "Reverse iteration not allowed here");
                assert(
                    /*iterVar.modulo() ||*/ !iterVar.divisor() &&
                    "Iteration with divisor not allowed here"
                );
                if (iterVar.modulo()) {
                    // Special case to split the same loop between mem and reg based NDLs
                    loopIterCount = min(loopIterCount, iterVar.modulo());
                }
                if (loopIterCount > dataDims[dataDimensionIx].count) {
                    llvm::errs() << "Out of bounds access to dimension " << dataDimensionIx
                                 << " of " << data.name() << data.shape()
                                 << " with iteration count " << loopIterCount
                                 << " while generating " << type << "\n";
                    assert(false && "Out of bounds access");
                }
                stride = computeStride(dataDims, dataDimensionIx);
                break;
            }
        }

        auto strideVal = stride.intVal.value() * elementSize;
        if (strideVal == 0) {
            if (!ndlDims.empty() && ((ndlDims.back().tag == RegDimTag::M && bigM) ||
                                     ndlDims.back().tag == RegDimTag::N)) {
                // Cumulate in the previous repeat tag
                ndlDims.back().count *= loopIterCount;
            }
            else {
                // Use next repeat tag
                if (repeatTagIx >= sizeof(repeatTags) / sizeof(repeatTags[0])) {
                    llvm::errs() << "Error, NDL " << type << " has too many repeats\n";
                    assert(false && "Too many repeats");
                }
                auto tag = repeatTags[repeatTagIx++];
                if (tag == RegDimTag::M && loopIterCount > 256 && !bigM) {
                    // M only support small repeats, use next tag
                    tag = repeatTags[repeatTagIx++];
                }
                ndlDims.push_back({DimType::H, tag, loopIterCount});
            }
        }
        else if (loopIterCount > 1) {
            // We ignore strided loops with only one iteration since they are useless and strided
            // tags very limited.
            if (fuseW && strideTagIx) {
                auto &wDim = ndlDims.back();
                assert(wDim.count * wDim.stride == strideVal && "Cannot fuse");
                wDim.count *= loopIterCount;
            }
            else {
                constexpr int strideTagsCount = sizeof(strideTags) / sizeof(strideTags[0]);
                assert(strideTagIx < strideTagsCount && "Too many strides");
                auto tag = strideTags[strideTagIx++];
                ndlDims.push_back({DimType::H, tag, loopIterCount, strideVal});
            }
        }
    }
}

int SlicePrivate::getMemNdlIterationCount(NdlType type, int id) {
    auto ndl = _ndls.getMemNdl(type, 0, id);
    assert(ndl && "NDL not defined");
    return iterationCount(ndl->dims);
}

int SlicePrivate::innerIterCount(const std::vector<Loop> &forStack, int iv) {
    int count = 1;
    for (int i = forStack.size() - 1; i >= iv; i--) {
        count *= forStack[i].count;
    }
    return count;
}

int SlicePrivate::outerIterCount(const std::vector<Loop> &forStack, int iv) {
    int count = 1;
    for (int i = iv - 1; i >= 0; i--) {
        count *= forStack[i].count;
    }
    return count;
}

void SlicePrivate::aluSetMode(torq_hw::ALUOp0Mode op0, torq_hw::ALUOp1Mode op1) {
    // If DEDR set1 is used we also configure set1 in the same way as set0
    for (int i = 0; i < (usingDedr1Data() ? 2 : 1); i++) {
        _cfg.alu_op0_mode[i] = op0;
        _cfg.alu_op1_mode[i] = op1;
    }
}

void SlicePrivate::aluSetNumberFormat(DType dtype) {
    if (isFloat(dtype)) {
        _cfg.alu_format = torq_hw::NumberFormat::BF;
    }
    else if (isInt(dtype) || isPacked(dtype)) {
        // Packed data type are handled as ints since no computation is supported on them directly
        _cfg.alu_format = torq_hw::NumberFormat::I;
    }
    else {
        assert(false && "Unsupported data type for ALU number format");
    }
}

void SlicePrivate::actSetNumberFormat(DType dtype) {
    if (isFloat(dtype)) {
        _cfg.act_format = torq_hw::NumberFormat::BF;
    }
    else if (isInt(dtype) || isPacked(dtype)) {
        _cfg.act_format = torq_hw::NumberFormat::I;
    }
    else {
        assert(false && "Unsupported data type for ACT number format");
    }
}

void SlicePrivate::cedr(
    const IData &idata, uint32_t weightSize, bool transpose, int outerGroupBytes
) {
    Shape shape = idata.subShape();
    const int elementSize = sizeofType(idata.elementType());
    int biCount = elementSize;
    SGBlockInfo bi = iramBlockInfo(shape);

    // Generate CEDR to load the data from IRAM to ALU
    // For integer operations with 16b weights each data bytes in the block is duplicated so that
    // it will be processed with 2 different weight bytes
    RegNdlDimsData cedrDims;
    if (weightSize > 1 && isInt(idata.elementType())) {
        assert(weightSize == 2 && "Only int8 or int16 weights supported for now");
        cedrDims.push_back({DimType::L, RegDimTag::I, weightSize * idata.getRepeat()});
        biCount *= weightSize;
    }
    else if (idata.getRepeat() > 1) {
        cedrDims.push_back({DimType::L, RegDimTag::I, idata.getRepeat()});
    }
    bi.size /= idata.getRepeat();
    cedrDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    int dCount = biCount * bi.size;
    int dSize;
    if (bi.sgGroups > 1) {
        // CEDR derives its number of ALU groups from its data size (256 / D), not from its G,
        // and splits each IRAM segment in (groups / segmentCount) parts (segmentCount is 4).
        // For this to work we have to set D to 64 / sgGroups even when the groups hold less data.
        assert(bi.sgGroups == 2 || bi.sgGroups == 4);
        int partBytes = HwInfo::max_input / bi.sgGroups;
        assert(dCount <= partBytes && "Gathered block larger than its part of the ALU group");
        dSize = partBytes / biCount;
    }
    else if (outerGroupBytes > 0 && bi.outerGroups == 1) {
        // Set CEDR D to the outer-product ALU group width (64 for 64x4, 32 for 32x8, 16 for 16x16)
        // so CEDR broadcasts input data to the exact ALU groups that CEWR populates. On hardware,
        // non-transpose D = 8 (cedr_d_size = 1) falls back to 64x4 broadcast while the C model
        // repeats 8 bytes 32x.
        const int dBytesPerUnit = biCount * idata.getRepeat();
        assert(
            dBytesPerUnit * bi.size <= outerGroupBytes &&
            "Block larger than outer-product ALU group"
        );
        dSize = outerGroupBytes / dBytesPerUnit;
    }
    else {
        static const int sValidDataCount[] = {8, 16, 32, 64, 0};
        dSize = roundUp(dCount, sValidDataCount) / biCount;
        if (!dSize) {
            llvm::errs() << "Invalid CEDR block size: " << dSize << "\n";
            assert(false && "Invalid CEDR block size");
        }
    }

    cedrDims.push_back({DimType::L, RegDimTag::D, dSize, elementSize});
    if (transpose) {
        assert(cedrDims.size() >= 2);
        // In Torq API this special stride value is used to indicate transpose
        cedrDims[1].stride = 36;
        cedrDims[1].count = 8;
        // Force G dimension to 32
        bi.outerGroups = 32 / elementSize;
    }

    if (bi.sgGroups > 1 || bi.outerGroups > 1) {
        static const int sValidGroupCount[] = {1, 4, 8, 16, 32, 0};
        // TODO: see how we can combine sgGroups with outerGroups
        int groupCount = bi.sgGroups > 1 ? bi.sgGroups * HwInfo::iram_seg : bi.outerGroups;
        groupCount = roundUp(groupCount, sValidGroupCount);
        if (!groupCount) {
            llvm::errs() << "Invalid CEDR group size: " << groupCount << "\n";
            assert(false && "Invalid CEDR group size");
        }
        // Not sure if stride is actually used by HW here
        cedrDims.push_back({DimType::L, RegDimTag::G, groupCount, HwInfo::iram_seg_width});
    }

    // Now add hdims for each loop deeper the iram load
    addDims(NdlType::CEDR, cedrDims, idata, _iram.loadNesting);

    // Actual T count will be adjusted later
    cedrDims.push_back({DimType::H, RegDimTag::T, 1});

    _ndls.add(NdlType::CEDR, cedrDims);

    // If we use DEDR1 also add CEDR1 configured in the same way as CEDR0
    if (usingDedr1Data()) {
        _ndls.add(NdlType::CEDR, cedrDims, 1);
    }
}

void SlicePrivate::cedw(const IData &idata, int setId) {
    Shape shape = idata.subShape();
    const int elementSize = sizeofType(idata.elementType());
    const SGBlockInfo bi = iramBlockInfo(shape);

    // Generate CEDW to load the data from DEDR to IRAM
    // TODO: check that the data fits IRAM and that dataShape has natural strides
    RegNdlDimsData regDims;
    regDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    // Note we could as well always transfer the entire IRAM segment without penalty here
    int cnt =
        bi.sgGroups > 1 || bi.outerGroups > 1 ? HwInfo::iram_seg_width / elementSize : bi.size;
    regDims.push_back({DimType::L, RegDimTag::D, cnt, elementSize});
    if (bi.outerGroups > 1) {
        // Fill the IRAM with the data from DEDR
        regDims.push_back({DimType::H, RegDimTag::S, bi.outerGroups, HwInfo::iram_seg_width});
    }

    // Repeat for as many times as DEDR
    auto ramWrCount = getMemNdlIterationCount(NdlType::DEDR, setId);
    regDims.push_back({DimType::H, RegDimTag::T, ramWrCount / iterationCount(regDims)});
    _ndls.add(NdlType::CEDW, regDims, setId);
}

// Number of ALU output groups for an outer-product weight vector of length `weightBlockSize`.
// Hardware supports group counts 1, 4 (64x4), 8 (32x8), and 16 (16x16); returns 0 above 16.
static int aluOuterGroupCount(int weightBlockSize) {
    static const int sValidGroupSize[] = {1, 4, 8, 16, 0};
    return roundUp(weightBlockSize, sValidGroupSize);
}

void SlicePrivate::cewr(const WData &wdata, bool outer, bool repeatWeight, int gatheredBlocks) {
    Shape shape = wdata.subShape();
    const int weightSize = sizeofType(wdata.elementType());
    const int weightBlockSize = backDimCount(shape);
    int repeatCount = wdata.getRepeat();
    if (weightBlockSize / repeatCount == 1 && repeatCount > 1) {
        // If the weight block comes from a single element, we can use the repeatWeight flag
        // thus avoiding the limitations of repeatCount
        repeatWeight = true;
        repeatCount = 1;
    }

    RegNdlDimsData cewrDims;

    // Generate CEWR to load the weights from WRAM to ALU
    cewrDims.push_back({DimType::L, RegDimTag::B, weightSize, 1});

    // repeatWeight is true means repeat same weightSize byte weight for
    // 256/weightSize times in alu computation,
    // repeatWeight is false means use weightBlockSize different weight for
    // 256/(weightBlockSize*weightSize) times in alu computation
    // if not repeatWeight avoid using a count of 1 since that would put the ALU in repeat mode
    cewrDims.push_back({DimType::L, RegDimTag::D, repeatWeight ? 1 : max(weightBlockSize, 2), 0});

    // Mainly used for int16/int32 elementwise multiplication operations.
    // For example, for int16, this means repeating the elementSize (2 bytes) times the weight
    // in order to compute with 16-bit data, resulting in a 48-bit output from combining two 24-bit
    // intermediate results.
    if ((_iram.elementType == DType::int16 || _iram.elementType == DType::int32) &&
        _cfg.alu_op0_mode[0] == torq_hw::ALUOp0Mode::MUL && !repeatWeight) {
        cewrDims.push_back(
            {DimType::L, RegDimTag::J, sizeofType(_iram.elementType) * repeatCount, 0}
        );
    }
    else if (repeatCount > 1) {
        cewrDims.push_back({DimType::L, RegDimTag::J, repeatCount, 0});
    }

    WData wdataAdjusted{wdata};
    if (outer) {
        // Distribute the weights over all the MACs
        // It should be possible to do this by default but for some reason the HWAPI doesn't support
        // this if we also have an higher lever S with a stride that doesn't match:
        // (ss==0 || ss==g*b)
        // Not clear if this is an HW limitation or API limitation.
        // Alu has a fixed set of outer group sizes (modes) it supports.
        // If the weightBlockSize is not one of the supported sizes we round it up, this
        // will produce some extra computation on junk data that will just be thrown away
        auto repeat = aluOuterGroupCount(weightBlockSize);
        // A gathered load has one ALU group per gathered block in each IRAM segment
        repeat *= gatheredBlocks;

        cewrDims.push_back({DimType::L, RegDimTag::G, repeat, weightSize});
        if (repeat != weightBlockSize) {
            // If the group size has been adjusted we have to also adjust the count in wdata shape
            // to keep the NDL consistent
            wdataAdjusted.getShape().back().count = repeat;
        }
    }

    // Now add hdims for each loop deeper the wram load
    addDims(NdlType::CEWR, cewrDims, wdataAdjusted, _wram.loadNesting, true, true);

    // Only used in 'SEL' mode: when CEWR's L_size=2, the same weight is sent twice
    // with the value flipped between the 2 cycles.
    if (_cfg.alu_op1_mode[0] == ALUOp1Mode::SEL) {
        auto &backDim = cewrDims.back();
        assert(backDim.count == 2);
        backDim.tag = RegDimTag::L;
    }

    // Actual T count will be adjusted later
    cewrDims.push_back({DimType::H, RegDimTag::T, 1});
    _ndls.add(NdlType::CEWR, cewrDims);
}

void SlicePrivate::ceww(const WData &wdata, bool transpose) {
    Shape shape = wdata.subShape();
    if (broadcastDims(shape) > 0) {
        // Inner dim is a broadcast (stride-0), only load one item, will be materialized in the ALU
        shape.back().stride = 1;
        shape.back().count = 1;
    }
    const int weightSize = sizeofType(wdata.elementType());
    // In case of transpose never fuse the 1st dimension even if dense because we need to use S dim
    int weightBlockSize = denseElementCount(shape, shape.size() - transpose);

    assert(weightBlockSize != 0 && "Block empty");
    bool loadMultiple = false;
    if (weightBlockSize < 0 || transpose) {
        // Non-dense block: only rank 2 supported for now
        assert(shape.size() == 2);
        weightBlockSize = shape[1].count;
        loadMultiple = true;
    }

    // Generate CEWW to load the data from DEWR to WRAM
    // TODO: check that the data fits WRAM and that dataShape has natural strides
    RegNdlDimsData regDims;
    regDims.push_back({DimType::L, RegDimTag::B, weightSize, 1});               // One element
    regDims.push_back({DimType::L, RegDimTag::D, weightBlockSize, weightSize}); // Block
    regDims.push_back({DimType::L, RegDimTag::G});                              // No group

    if (loadMultiple) {
        // Add extra HDIM to load multiple blocks
        const int tHeight = wramTransposeHeight();
        int sn = shape[0].count;
        if (transpose) {
            assert(sn <= tHeight && "Transpose not supported");
            // Force Sn to the only value performing transpose
            sn = tHeight;
        }
        else {
            // This S count is special, will transpose data
            assert((sn != tHeight || weightBlockSize == 1) && "This block count will transpose");
        }
        regDims.push_back({DimType::H, RegDimTag::S, sn, weightBlockSize});
    }

    // Repeat for as many times as DEWR
    auto ramWrCount = getMemNdlIterationCount(NdlType::DEWR);
    regDims.push_back({DimType::H, RegDimTag::T, ramWrCount / iterationCount(regDims)});

    _ndls.add(NdlType::CEWW, regDims);
}

void SlicePrivate::acbr(const BData &bdata) {
    Shape shape = bdata.subShape();
    int elementSize = sizeofType(bdata.elementType()) * backDimCount(shape);
    int blockSize = denseElementCount(shape) / backDimCount(shape);
    blockSize = roundUp(blockSize, acbrValidDataCount());
    assert(blockSize > 0 && "Block empty or not dense");

    // Generate ACBR to load the data from BRAM to ACT
    RegNdlDimsData acbrDims;
    acbrDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    acbrDims.push_back({DimType::L, RegDimTag::D, blockSize, elementSize}); // Block

    // Now add hdims for each loop deeper the bram load
    addDims(NdlType::ACBR, acbrDims, bdata, _bram.loadNesting, true);

    // Number of read from bram must match the number of writes (overall H iterations in DEBR)
    auto ramWrCount = getMemNdlIterationCount(NdlType::DEBR);
    acbrDims.push_back({DimType::H, RegDimTag::T, ramWrCount});

    _ndls.add(NdlType::ACBR, acbrDims);
}

void SlicePrivate::acbw(const BData &bdata) {
    Shape shape = bdata.subShape();
    const int elementSize = sizeofType(bdata.elementType()) * backDimCount(shape);
    int blockSize = denseElementCount(shape) / backDimCount(shape);
    assert(blockSize > 0 && "Block empty or not dense");

    // Generate ACBW to load the data from DEBR to BRAM
    // TODO: check that the data fits BRAM
    RegNdlDimsData regDims;
    // /!\ todo: this sould start from where the previous H loop left!
    regDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    regDims.push_back({DimType::L, RegDimTag::D, blockSize, elementSize});
    regDims.push_back({DimType::L, RegDimTag::G}); // No group

    // Repeat for as many times as DEBR
    auto ramWrCount = getMemNdlIterationCount(NdlType::DEBR);
    regDims.push_back({DimType::H, RegDimTag::T, ramWrCount});

    _ndls.add(NdlType::ACBW, regDims);
}

void SlicePrivate::acpr(const PData &pdata) {
    Shape shape = pdata.subShape();
    int elementSize = sizeofType(pdata.elementType());
    const int blockSize = backDimCount(shape);

    assert(elementSize <= HwInfo::pdat_width && "Invalid data element size");
    assert(blockSize <= HwInfo::act_width && "Block size must fit ACT width");

    // Generate ACPR to load the partials from PRAM to ACT
    RegNdlDimsData acprDims;
    acprDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    static const int sValidDataSizes[] = {2, 4, 8, 16, 0};
    int dSize = roundUp(blockSize, sValidDataSizes);
    if (!dSize) {
        llvm::errs() << "Invalid ACPR block size: " << dSize << "\n";
        assert(false && "Invalid ACPR block size");
    }
    acprDims.push_back({DimType::L, RegDimTag::D, dSize, HwInfo::pdat_width});
    acprDims.push_back({DimType::L, RegDimTag::G});

    // Now add hdims for each loop deeper than the last endfor (end of the ALU accumulate)
    addDims(NdlType::ACPR, acprDims, pdata, _pram.loadNesting, false, true);
    // This limit is for bf16 only, and indexed loads are integer (checked in IRam::loadIndexed())
    if (_wram.elementType == DType::none && !supportACPRs32() && !_iram.indexed) {
        // Only PRAM transfer width of 64 is supported when ALU is in bypass,
        // that is the S dimension, if specified, must have a stride of 64 (even if count is 1)
        // This is a limitation in current HW for non-MAC bf16 accumulate, supported in next release
        if (auto &sDim = acprDims.back(); sDim.tag == RegDimTag::S) {
            assert(
                (sDim.count == 1 || sDim.stride == 64) &&
                "Multiple partial Act vectors not supported for non-MAC bf16 accumulate()"
            );
            sDim.stride = 64;
        }
    }

    // And repeat for the number of executions of ALU
    acprDims.push_back({DimType::H, RegDimTag::T, outerIterCount(_forStack, _pram.loadNesting)});

    _ndls.add(NdlType::ACPR, acprDims);
}

void SlicePrivate::cepr(const PData &pdata) {
    Shape shape = pdata.subShape();
    const int elementSize = sizeofType(pdata.elementType());
    const int blockSize = backDimCount(shape);

    assert(elementSize <= HwInfo::pdat_width && "Invalid data element size");
    assert(blockSize <= HwInfo::mac_count && "Block size must fit ALU width");

    RegNdlDimsData ceprDims;
    // FIXME: should we use always use 4 instead of elementSize here? (not clear if actually used)
    ceprDims.push_back({DimType::L, RegDimTag::B, elementSize, 1});
    ceprDims.push_back({DimType::L, RegDimTag::D, elementCount(pdata.shape()), HwInfo::pdat_width});

    int accumulationCount = innerIterCount(_stackCopy, _pram.loadNesting);
    if (_cfg.stride == 2) {
        // For stride 2 the accumulation steps are distributed over the 4 quadrants.
        // The HW will take care of skipping the spurious additional steps, but we have to
        // explicitly adjust the count in CEPR.  For example for stride2 3x3, the kernel is split
        // in 4 sub-kernels: 2x2, 2x1, 1x2, 1x1, for a total of 9 accumulations instead of 16
        int kh = _cfg.kernel.top + _cfg.kernel.bottom + 1;
        int kw = _cfg.kernel.left + _cfg.kernel.right + 1;
        // int hSteps = div_ceil(kh, 2);
        // int wSteps = div_ceil(kw, 2);
        // assert(accumulationCount == hSteps * wSteps && "Invalid accumulation count for stride
        // 2");
        if (_cfg.alu_op0_mode[0] == ALUOp0Mode::MUL) {
            // Conv2d / depthwise stride-2: kernel loops iterate over full kh and kw, plus IC.
            // innerIterCount = IC * kh * qr * qc * kw; qr=1 when KH=1 else qr=qc=2.
            // KW=1 is not collapsed (ColQuadrant stays 2 in DWToHw), so qc stays 2
            // and quadrantFactor stays 4. Only KH=1 drops a quadrant loop.
            // Divide out the quadrant iterations to get the true count IC * kh * kw.
            // Example: Conv2d IC=3, 3x3 → innerIterCount=108, accumulationCount=27
            // Example: DW     IC=1, 3x3 → innerIterCount=36,  accumulationCount=9
            int quadrantFactor = (kh == 1) ? 2 : 4;
            int input_channels = accumulationCount / (kh * kw * quadrantFactor);
            accumulationCount = kh * kw * input_channels;
        }
        else {
            // MaxPool (DBYP/MAX) stride-2: kernel loops use div_ceil(kh,2) and div_ceil(kw,2),
            // so innerIterCount != IC * kh * kw * 4. The correct value is kh * kw (the true
            // number of valid kernel positions; HW skips the spurious quadrant steps).
            // Example: MaxPool 3x3 → innerIterCount=16, accumulationCount=9
            accumulationCount = kh * kw;
        }
    }
    int outerCount = outerIterCount(_stackCopy, _pram.loadNesting);
    bool usingDedr1 = usingDedr1Data();
    if (usingDedr1) {
        // TODO: if the switch is outside accumulation we might have to divide outerCount
        assert(accumulationCount % 2 == 0 && "Accumulation count must be even with DEDR1");
        accumulationCount /= 2;
        assert(accumulationCount > 0 && "Accumulation count < 2 not supported");
    }
    ceprDims.push_back({DimType::H, RegDimTag::N, accumulationCount});
    ceprDims.push_back({DimType::H, RegDimTag::T, outerCount});

    // Update iteration count for CEDR and CEWR to match CEPR
    // These counters are not really used, but we set them to consistent values to avoid confusion
    int ceprCount = iterationCount(ceprDims);
    if (auto cewr = _ndls.getRegNdl(NdlType::CEWR)) {
        cewr->dims.back().count = div_ceil(ceprCount, iterationCount(cewr->dims));
    }
    if (auto cedr = _ndls.getRegNdl(NdlType::CEDR, 0, 0)) {
        int cedrT = div_ceil(ceprCount, iterationCount(cedr->dims));
        // If elementType is none we are in weight-bypass mode, so use a dummy T of 0
        cedr->dims.back().count = _iram.elementType == DType::none ? 0 : cedrT;
    }
    if (auto cedr = _ndls.getRegNdl(NdlType::CEDR, 0, 1)) {
        cedr->dims.back().count = div_ceil(ceprCount, iterationCount(cedr->dims));
    }

    _ndls.add(NdlType::CEPR, ceprDims);
    if (usingDedr1) {
        _ndls.add(NdlType::CEPR, ceprDims, 1);
    }
}

MemNdlData SlicePrivate::memNdl(
    NdlType ndlType, const LData &data, bool fuse, NdlSyncMode syncMode, int appendBlockSize
) {
    bool first = _ndls.getMemNdl(ndlType, 0, 0) == nullptr;
    MemNdlDimsData ndlDims;
    int offset = addMemNdlDims(ndlType, ndlDims, data, fuse, appendBlockSize);
    if (sizeofTypeBits(data.elementType()) < 8) {
        assert(ndlType == NdlType::DEWR && "Compressed types only supported for DEWR");
        int bitWidth = sizeofTypeBits(data.elementType());
        // For compressed source types, all the strides are expressed in bits
        // Adjust the strides to be in bits instead of bytes
        bool isBdim = true;
        for (auto &dim : ndlDims) {
            assert(!dim.getExprStride().has_value());
            assert(dim.getIntStride().has_value());
            if (isBdim) {
                isBdim = false;
                dim.count = bitWidth;
                dim.tag = MemDimTag::b;
            }
            else {
                dim.setIntStride(dim.getIntStride().value() * bitWidth);
            }
        }
    }

    if (_ndls.getMemNdl(ndlType, 0, 1)) {
        llvm::errs() << "Error: 2 NDLs of type " << ndlType << " already defined\n";
        assert(false && "Too many NDLs of same type");
    }

    int64_t ndl_set_id = 0;
    uint8_t ndl_sync_mode = 0;
    uint8_t ndl_sync_nhd = 0;
    if (syncMode != NdlSyncMode::NONE) {
        ndl_sync_nhd = 0; // TODO: get this from somewhere
        if (!first) {
            // This is the second NDL of this type, use set_id = 1 and set sync mode
            ndl_set_id = 1;
            ndl_sync_mode = static_cast<int>(syncMode);
        }
        if (ndl_sync_nhd == 0) {
            // We want to switch the entire NDL content, that is switch NDL0 and NDL1 at each cycle
            // This requires a dummy HDIM with a counter of 1 as the first HDIM
            // Use a special stride of -1 to ensure this dimension is never removed in compactHDims
            int ldimCount = getLdimCount(ndlDims);
            ndlDims.insert(ndlDims.begin() + ldimCount, {DimType::H, MemDimTag::O, 1, -1});
        }
        else {
            ndl_sync_nhd--;
        }
    }

    return MemNdlData(ndlType, ndlDims, offset, ndl_set_id, ndl_sync_mode, ndl_sync_nhd);
}

// Check that no read in `ndl` crosses a `bankBytes`-byte memory-bank boundary.
// Memory is split into fixed banks of `bankBytes`, and the HW can only fetch
// whole banks. Each inner iteration reads one contiguous datum:
//   - the L dims give its size (`readWidth` bytes);
//   - the H dims give its start offset (which moves with the loop indices).
//
// A datum of W bytes starting at offset A is fine when it either starts on a
// bank boundary or fits inside one bank:
//   A % bankBytes == 0               -> starts on a boundary (reads whole banks), OR
//   A % bankBytes + W <= bankBytes   -> fits inside the bank it starts in.
//
// The H loops can produce many start offsets, but only A % bankBytes matters.
// This check collapses their static strides into an overall alignment against
// `bankBytes`. Assumes the base address is bank-aligned.
static void verifyNdlBankAlignment(const MemNdlData *ndl, int64_t bankBytes) {
    assert(ndl && "NDL must exist");
    assert(bankBytes > 0 && "bank size must be greater than 0");

    // Compute read block len (assume all L-dims are contiguous).
    int64_t readWidth = 1;
    for (const auto &dim : ndl->dims) {
        readWidth *= dim.type == DimType::L ? dim.count : 1;
    }

    // Compute the overall alignment of read addresses with respect to the bank size.
    int64_t alignment = bankBytes;
    for (const auto &dim : ndl->dims) {
        if (dim.type == DimType::H && dim.count > 1) {
            auto stride = dim.getIntStride();
            assert(
                stride.has_value() && "NDL H dimension stride must be static to verify alignment"
            );
            alignment = std::gcd(alignment, stride.value());
        }
    }

    bool alignedToBank = alignment == bankBytes;
    bool crossesBank = (bankBytes - alignment) + readWidth > bankBytes;
    assert((alignedToBank || !crossesBank) && "Read must be aligned to bank or not cross it");

#if 0
    // Previous exact finite-count residue enumeration kept for reference. Unlike the gcd-based
    // check above, this considers each H-dim count and finds every possible in-bank start offset
    // that the finite loop nest can produce.
    // Find every in-bank start position (0 .. bankBytes-1) that some combination
    // of H-loop counters can produce. reachable[r] == true means position r is
    // possible. Start bank-aligned (only position 0), then fold in one H dim at
    // a time.
    SmallVector<bool> reachable(bankBytes, false);
    reachable[0] = true;
    for (const auto &dim : ndl->dims) {
        if (dim.type != DimType::H)
            continue; // L dims are the datum, not a moving offset

        auto stride = dim.getIntStride();

        if (dim.count <= 1)
            continue; // a count<=1 loop only ever adds 0

        assert(stride.has_value() && "NDL H dimension stride must be static to verify alignment");

        // How far one tick of this loop shifts the in-bank position = stride mod
        // bankBytes. % can yield a negative remainder, and strides can be
        // negative (reverse iteration), so ((x % b) + b) % b normalizes into
        // [0, bankBytes). E.g. stride -4, bank 8: -4%8 = -4 -> +8 = 4 -> %8 = 4.
        const int64_t step = ((stride.value() % bankBytes) + bankBytes) % bankBytes;
        if (step == 0)
            continue; // whole-bank jumps never change the in-bank position

        // From each currently reachable position p, this loop reaches
        //   p, p+step, p+2*step, ...  (mod bankBytes).
        // Those positions repeat after at most bankBytes steps, so iterating that
        // many times covers all of them no matter how large the loop count is.
        const int64_t steps = std::min(dim.count, bankBytes);
        SmallVector<bool> updated(bankBytes, false);
        for (int64_t p = 0; p < bankBytes; ++p) {
            if (!reachable[p])
                continue;
            int64_t pos = p;
            for (int64_t k = 0; k < steps; ++k) {
                updated[pos] = true;
                pos = (pos + step) % bankBytes;
            }
        }
        reachable = updated;
    }

    // Every reachable start position must keep the datum inside one bank.
    for (int64_t r = 0; r < bankBytes; ++r) {
        if (!reachable[r])
            continue;
        assert(
            (r == 0 || r + readWidth <= bankBytes) &&
            "NDL read crosses a memory-bank boundary for some H-index combination: "
            "the datum must start bank-aligned or fit within one bank"
        );
    }
#endif
}

void SlicePrivate::dedr(const LData &data, NdlSyncMode syncMode) {
    _ndls.add(memNdl(NdlType::DEDR, data, false, syncMode));
}

void SlicePrivate::dewr(const LData &data, bool fuse) {
    LData dataAdjusted{data};
    if (broadcastDims(data.shape()) > 0) {
        // Inner dim is a broadcast (stride-0), only load one item, will be materialized in the ALU
        dataAdjusted.getShape().back().stride = 1;
        dataAdjusted.getShape().back().count = 1;
    }

    MemNdlData ndlData = memNdl(NdlType::DEWR, dataAdjusted, fuse);
    if (_cfg.stride == 2) {
        // Adjust DEWR
        // In stride 2 mode the ALU automatically select the kernel part (quadrant) to use while
        // we have to iterate explicitely over the 4 input quadrants. These iterations must not
        // appear in DEWR to avoid confusing the HW, so we remove them here.
        // Remove the innermost O2:0 tags from input quadrant loops (one when KH=1).
        // KW=1 still has ColQuadrant count=2, so both O-loops remain when KH!=1.
        const int kh = _cfg.kernel.top + _cfg.kernel.bottom + 1;
        const int expectedQuadrantLoops = (kh == 1) ? 1 : 2;
        MemNdlDimsData dewr;
        int skipCount = 0;
        for (const MemNdlDimData &d : ndlData.dims) {
            if (d.type == DimType::H && d.tag == MemDimTag::O && d.count == 2 &&
                d.getIntStride().value_or(-1) == 0 && skipCount++ < expectedQuadrantLoops)
                continue;
            dewr.push_back(d);
        }
        assert(skipCount >= expectedQuadrantLoops && "Input quadrants loops not found");
        ndlData.dims = dewr;
    }
    _ndls.add(ndlData);
}

void SlicePrivate::debr(const LData &data) {
    MemNdlData ndlData = memNdl(NdlType::DEBR, data, true);

    // TORQ fetches bias from LRAM in B-bus in fixed 8-byte banks and can only read whole
    // banks, so make sure no bias read crosses a bank boundary for any H-index
    // combination.
    constexpr int64_t kLramBankBytes = 8;
    verifyNdlBankAlignment(&ndlData, kLramBankBytes);
    _ndls.add(ndlData);
}

void SlicePrivate::deqw(const LData &output, int appendBlockSize) {
    // Check that the output tensor hasn't been vectorized or contain any dim with "main" tag
    // Main tag is used internally to handle XY dims.
    for (const auto &d : output.shape()) {
        assert(d.tag != ShapeItem::Tag::Main && "Vectorized tensor or with main tag not allowed");
    }
    _ndls.add(memNdl(NdlType::DEQW, output, false, NdlSyncMode::NONE, appendBlockSize));
}

void SlicePrivate::setKernel(const LRTBDim &lrtb) { _cfg.kernel = lrtb; }

void SlicePrivate::setOutputChannelShape(int height, int width) {
    auto refNdl = _ndls.getMemNdl(NdlType::REF);
    assert(!refNdl && "Must be called before storing the output");
    _outputChannelHeight = height;
    _outputChannelWidth = width;
}

void SlicePrivate::setPadding(const LRTBDim &lrtb, int padValue) {
    _cfg.pad.left = lrtb.left > 0;
    _cfg.pad.right = lrtb.right > 0;
    _cfg.pad.top = lrtb.top;
    _cfg.pad.bottom = lrtb.bottom;
    _cfg.pad_value = padValue;
}

void SlicePrivate::ref(const LData &data) {
    if (_ndls.getMemNdl(NdlType::REF)) {
        // REF NDL must be generated only once
        return;
    }
    MemNdlDimsData refNdlDims;
    if (_outputChannelHeight || _outputChannelWidth) {
        refNdlDims.push_back({DimType::H, MemDimTag::X, _outputChannelWidth, 0});
        refNdlDims.push_back({DimType::H, MemDimTag::Y, _outputChannelHeight, 0});
    }

    _ndls.add(NdlType::REF, refNdlDims);
}

void SlicePrivate::acpw(DType dataType, const uint32_t weightSize) {
    const uint32_t dataSize = sizeofType(_iram.elementType);
    if (isInt(dataType) && (weightSize > 1 || (dataSize > 1 && weightSize > 0))) {
        auto actIterationCount = outerIterCount(_forStack, _forStack.size());
        RegNdlDimsData acpwDims;
        acpwDims.push_back({DimType::L, RegDimTag::B, HwInfo::pdat_width, 1});
        acpwDims.push_back({DimType::L, RegDimTag::D, weightSize * dataSize, HwInfo::pdat_width});
        acpwDims.push_back(
            {DimType::L, RegDimTag::G, HwInfo::act_width / (weightSize * dataSize),
             HwInfo::pdat_width * weightSize * dataSize}
        );
        acpwDims.push_back({DimType::H, RegDimTag::T, actIterationCount});

        _ndls.add(NdlType::ACPW, acpwDims);
    }
}

DType SlicePrivate::aluGetWeightType() const {
    DType weightType = _wram.elementType;
    if (weightType == DType::none &&
        (_cfg.alu_op1_mode[0] == ALUOp1Mode::ACC || _cfg.alu_op1_mode[0] == ALUOp1Mode::SACC)) {
        // Accumulate with ACC and SACC are internally implemented as a multiply-accumulate
        // with an implicit internal weight of 1 (for ACC) or (1, -1, 1, -1, ...) for SACC
        weightType = isFloat(_iram.elementType) ? DType::bf16 : DType::int8;
    }
    return weightType;
}

// Infer the shape of the pram (partial result) data.
PData SlicePrivate::aluPData(int blockSize, DType dataType, bool isMulAcc) {
    int actWidth = isFloat(dataType) && !isMulAcc ? HwInfo::act_width / 2 : HwInfo::act_width;
    int actBlockCount = div_ceil(blockSize, actWidth);
    int actBlockSize = actBlockCount > 1 ? actWidth : blockSize;
    DType pDataType = isInt(dataType) ? DType::int32 : isMulAcc ? DType::fp32 : dataType;

    if (isFloat(pDataType) && !isMulAcc && actBlockCount > 1 && !supportACPRs32()) {
        // This pdata will generate ACPR with multiple transfers of width 8*4 which in non-MAC mode
        // are not supported by some HW (only 16*4 is supported).
        // Try to put the slice in hybrid mode so that we can use transfers of full act_width,
        _useHybridMode = true;
        actBlockSize *= 2;
        actBlockCount /= 2;
    }

    Shape pramShape = {actBlockCount, {actBlockSize, (HwInfo::pdat_width / sizeofType(pDataType))}};
    PData pdata(pramShape, pDataType);
    return pdata;
}

// Comparison and arg-max/min operations: their partials are int32 with the result in the upper
// 16 bits (for AMAX/AMIN, the index of the accumulation step that gave the max/min)
static bool isCompareMode(torq_hw::ALUOp1Mode mode) {
    return mode == ALUOp1Mode::EQ || mode == ALUOp1Mode::GT || mode == ALUOp1Mode::GE ||
           mode == ALUOp1Mode::AMAX || mode == ALUOp1Mode::AMIN;
}

PData SlicePrivate::aluAccumulate(const IData &idata, ALUOp1Mode acc, bool transpose, bool split) {
    // Configure the ALU in bypass mode with the specified accumulate operation.
    aluSetMode(ALUOp0Mode::DBYP, acc);
    const DType dataType = idata.elementType();
    aluSetNumberFormat(dataType);

    // Weights are not used in bypass mode (no need to generate cewr, except for implicit weights)
    _wram.elementType = DType::none;
    _iram.elementType = dataType;
    _cfg.alu_d_unsigned = 0;
    if (isUnsigned(dataType)) {
        _cfg.alu_d_unsigned = 0b1111;
    }
    else if (dataType == DType::int16 || dataType == DType::bf16) {
        _cfg.alu_d_unsigned = 0b101;
    }
    else if (dataType == DType::int32 || dataType == DType::fp32 || isPacked(dataType)) {
        _cfg.alu_d_unsigned = 0b0111;
    }
    _cfg.alu_w_unsigned = 0;

    // Some accumulate ops are actually implemented as multiply-accumulate with implicit weights
    // These must be handled as we do in aluProductAccumulate
    int weightSize = sizeofType(aluGetWeightType());
    bool isMulAcc = weightSize > 0;
    // In some cases multiple partials are required to store the ALU result
    int partialElWidth = isMulAcc ? (isFloat(dataType) ? 2 : weightSize * sizeofType(dataType)) : 1;

    // Check the input data
    auto iShape = idata.subShape();
    // TODO: check that iShape[rank - 1] is dense
    int blockSize = elementCount(iShape) * partialElWidth;
    if (blockSize > HwInfo::max_input && !transpose) {
        llvm::errs() << "Actual block size: " << blockSize << " > " << HwInfo::max_input << "\n";
        assert(false && "Block size too big");
    }

    if (isMulAcc) {
        // The HW has auto-generated (implicit) weights that we need to load to the ALU
        // Implicit 1*bf16 Ws: 1, 1, 1, 1, ... for ACC; 1, -1, 1, -1, ... for SACC
        // Implicit 2*int8 Ws: 1.0, 1.0, 1.0, 1.0, ... for ACC; 1.0, -1.0, 1.0, -1.0, ... for SACC
        WData wdata = isFloat(dataType) ? WData({}, DType::bf16) : WData({2}, DType::int8);
        _wram.setContentInfo(wdata.elementType(), 0);
        cewr(wdata, false, false);
    }
    cedr(idata, 0, transpose);

    // Save a copy of current stack, will be needed later to add N and T dimensions
    _stackCopy = _forStack;

    // For comparison operations the partial type is always an integer.
    const DType pDataType = isCompareMode(acc) ? DType::int32 : dataType;

    // Transpose actually works on the entire PRam
    // assert(pData.dim(0) == 4 && pData.dim(1) == 16);
    PData pdata = transpose ? PData({16, 16}, getPackedType(pDataType))
                  : split   ? aluPData(blockSize, pDataType, isMulAcc)
                            : PData(idata.subShape(), isInt(pDataType) ? DType::int32 : pDataType);
    if (!split) {
        // Partials have the same shape as input, but strides must be adjusted
        for (auto &shapeItem : pdata.getShape()) {
            if (shapeItem.stride.intVal.has_value()) {
                // Gathered data is not dense, adjust stride to match the way it is loaded in PRam
                // Gathered or blocked data can have strides of 18, 36 or 72 *bytes* which become
                // respectively 16, 32, 64 *items* in the alu
                int strideBytes = shapeItem.stride.intVal.value() * sizeofType(idata.elementType());
                shapeItem.stride = Stride((strideBytes / 16) * 16);
            }
        }
    }

    // Remember stack nesting level when pram is loaded
    // Will be overwritten if we are inside a for loop
    assert(_pram.loadNesting == -1 && "PRAM already loaded");
    _pram.setContentInfo(pdata.elementType(), _forStack.size());

    debugData(pdata);
    return pdata;
}

PData SlicePrivate::aluWAccumulate(const WData &wdata) {
    // Configure the ALU in MUL mode with the specified accumulate operation.
    aluSetMode(ALUOp0Mode::MUL, ALUOp1Mode::ACC);
    const DType weightType = wdata.elementType();

    // Input data are not used in w-bypass mode generate cewr only to handle implicit weights
    _wram.elementType = weightType;
    _iram.setContentInfo(isFloat(weightType) ? DType::bf16 : DType::int8, 0);
    _cfg.alu_d_unsigned = 0xf;
    _cfg.alu_w_unsigned = weightType == DType::uint8   ? 0b1111
                          : weightType == DType::int16 ? 0b101
                                                       : 0;

    // This op is actually implemented as multiply-accumulate with implicit data
    // These must be handled as we do in aluProductAccumulate
    // In some cases multiple partials are required to store the ALU result
    int partialElWidth = isFloat(weightType) ? 2 : sizeofType(weightType);

    // Multiply-accumulate doesn't work with float32 weights. We might maybe be able to support
    // this in some hybrid mode but this would be tricky and not really helpful.
    assert(weightType != DType::fp32 && "fp32 not supported");

    // Check the weight data
    auto wShape = wdata.subShape();

    bool repeatWeight = false;
    if (int broadcastedDims = broadcastDims(wShape); broadcastedDims > 0) {
        // Materialize the broadcasted dimensions by replicating the weight data
        assert(broadcastedDims == wShape.size() && "Partial broadcast not supported");
        repeatWeight = true;
    }

    // TODO: check that wShape[rank - 1] is dense
    const int blockSize = elementCount(wShape) * partialElWidth;
    if (blockSize > HwInfo::wram_seg_width) {
        llvm::errs() << "Actual block size: " << blockSize << ">" << HwInfo::wram_seg_width << "\n";
        assert(false && "Block size too big");
    }

    // The HW has auto-generated (implicit) input that we need to load to the ALU.
    // The implicit value is taken from the padding value and must be 1
    _cfg.pad_value = isFloat(weightType) ? llvm::bit_cast<int32_t>(1.0f) : 1;
    aluSetNumberFormat(weightType);
    IData idata = IData({}, _iram.elementType);
    cedr(idata, 0, false);
    cewr(wdata, false, repeatWeight);

    // Save a copy of current stack, will be needed later to add N and T dimensions
    _stackCopy = _forStack;

    PData pdata = aluPData(blockSize, weightType, true);

    // Remember stack nesting level when pram is loaded
    // Will be overwritten if we are inside a for loop
    _pram.setContentInfo(pdata.elementType(), _forStack.size());

    debugData(pdata);
    return pdata;
}

PData SlicePrivate::aluProductAccumulate(
    const IData &idata, const WData &wdata, ALUOp1Mode acc, bool outer, bool repeatWeight
) {
    const DType dataType = idata.elementType();
    _iram.elementType = dataType;

    // Configure the required multiply and accumulate operations
    aluSetMode(ALUOp0Mode::MUL, acc);
    aluSetNumberFormat(dataType);

    // Get weight shape
    auto wShape = wdata.subShape();

    const DType weightType = wdata.elementType();
    const int weightSize = sizeofType(weightType);
    const int weightBlockSize = elementCount(wShape);
    _wram.elementType = weightType;

    // Each data bytes is duplicated and processed with each weight byte
    // There will be a total of "weightSize" partials for each data
    auto iShape = idata.subShape();
    LLVM_DEBUG(llvm::dbgs() << "aluProductAccumulate iShape: " << iShape.size() << "\n";);

    _cfg.alu_d_unsigned = dataType == DType::uint8 ? 0b1111 : 0;
    _cfg.alu_w_unsigned = weightType == DType::uint8   ? 0b1111
                          : weightType == DType::int16 ? 0b101
                                                       : 0;
    if (dataType == DType::int16 && weightType == DType::int16) {
        _cfg.alu_d_unsigned = 3;
        _cfg.alu_w_unsigned = 5;
    }

    if (int broadcastedDims = broadcastDims(wShape); broadcastedDims > 0) {
        // Materialize the broadcasted dimensions by replicating the weight data
        assert(broadcastedDims == wShape.size() && "Partial broadcast not supported");
        repeatWeight = true;
    }

    const int gatheredBlocks = iramBlockInfo(iShape).sgGroups;

    // In some cases multiple partials are required to store the ALU result
    int partialElementWidth = isFloat(dataType) ? 2 : weightSize * sizeofType(dataType);
    const int blockSize = backDimCount(iShape) * partialElementWidth;
    // ALU partials per outer-product group: the PRAM stride between groups, and the largest block
    // a group can take. The weight count sets the ALU mode (see aluOuterGroupCount):
    //   up to 4 weights: 64 partials per group (64x4)
    //   5 to 8 weights:  32 partials per group (32x8)
    //   9 to 16 weights: 16 partials per group (16x16)
    // std::max(4, ...) keeps 64 for a single weight (aluOuterGroupCount returns 1) and for more
    // than 16 weights (it returns 0).
    // Gathered loads (gatheredBlocks > 1) and products that aren't outer products keep the
    // 64-partial bound: cewr gives a gathered load one ALU group per gathered block, and those
    // groups sit inside the first 64 partials (see outerStride below).
    const int groupPartials =
        (outer && gatheredBlocks == 1)
            ? HwInfo::mac_count / std::max(4, aluOuterGroupCount(weightBlockSize))
            : HwInfo::max_input;
    if (blockSize > groupPartials) {
        llvm::errs() << "Actual block size: " << blockSize << " > " << groupPartials << "\n";
        assert(false && "Block size too big");
    }

    const int outerGroupBytes = (outer && gatheredBlocks == 1) ? groupPartials : 0;
    cedr(idata, weightSize, false, outerGroupBytes);
    cewr(wdata, outer, repeatWeight, gatheredBlocks);

    // Save a copy of current stack, will be needed later to add N and T dimensions
    _stackCopy = _forStack;

    // Automatically infer the shape of the pram data
    int actWidth = HwInfo::act_width;
    if (_biasScalePerItem) {
        // If a different {bias,scale} pair is required for each output the ACT witdh is reduced.
        // For floating point values there is no actual reduction since there is no scale, so we can
        // load 8 different bias values which corresponds to the floating-point ACT width.
        actWidth = HwInfo::act_limit * partialElementWidth * (hasScale(dataType) ? 1 : 2);
    }
    int actBlockCount = div_ceil(blockSize, actWidth);
    int actBlockSize = actBlockCount > 1 ? actWidth : blockSize;
    bool resUnsigned = isUnsigned(dataType) && isUnsigned(weightType);
    DType resType = isInt(dataType) ? (resUnsigned ? DType::uint32 : DType::int32) : DType::fp32;
    Shape pramShape = {actBlockCount, {actBlockSize, (HwInfo::pdat_width / sizeofType(resType))}};
    if (outer) {
        // In this case pram.shape becomes 3D
        int outerStride = groupPartials * (HwInfo::pdat_width / sizeofType(resType));
        if (gatheredBlocks > 1) {
            // Gathered load: the outer stride is inside the first 64 ALU partials
            outerStride = HwInfo::max_input / gatheredBlocks;
        }
        int outerCount = weightBlockSize;
        if (iShape.size() == 2) {
            // This is a multi-scalar product. Limit outer count to the number of input lines.
            outerCount = min(outerCount, iShape[0].count);
        }
        pramShape.insert(pramShape.begin(), ShapeItem(outerCount, Stride(outerStride)));
        if (pramShape[0].count > 1 && pramShape[1].count > 1) {
            // ACPR can't handle two strided dimensions, so we are forced to use a dense dim[1]
            // This will add "junk" data that hopefully will be thrown away later by DEQW SDIMs.
            pramShape[1].count = outerStride / pramShape[2].count;
        }
    }

    // Remember stack nesting level when pram is loaded
    // Will be overwritten if we are inside a for loop
    _pram.setContentInfo(resType, _forStack.size());

    PData pdata(pramShape, resType);
    debugData(pdata);
    return pdata;
}

QData SlicePrivate::actClamp(
    const PData &pdata, int actShift, int actZeroPoint, int actClipMin, int actClipMax,
    torq_hw::ACTMode actMode
) {
    const DType dataType = _iram.elementType;
    const int dataSize = sizeofType(dataType);
    const DType weightType = aluGetWeightType();
    const int weightSize = sizeofType(weightType);
    DType partialType = pdata.elementType();
    DType resultType = partialType;
    const Shape subShape = pdata.subShape();
    int resultCount = elementCount(subShape);
    if (!(subShape.size() <= 1 || (subShape.size() == 2 && subShape[0].count == 1))) {
        // Note: we have no issues with more generic shapes, this is just to catch usage errors
        llvm::errs() << "Act PData must be scalar, 1D or 2D with 1 row, got: " << subShape << "\n";
        assert(false && "PData shape must be 1D");
    }
    assert(resultCount <= HwInfo::act_width && "pdata size must fit Act width");

    // Check that data and weight types are compatible
    // We can't check the partial type for floats because in some cases (eg. compare) it is an int
    assert(
        (isInt(dataType) && isInt(partialType) && !isFloat(weightType)) ||
        (isFloat(dataType) && !isInt(weightType)) ||
        (isPacked(partialType) && weightType == DType::none)
    );

    if (_useHybridMode) {
        // Use hybrid mode with ALU in NumberFormat::BF and ACT in NumberFormat::I.
        // This only makes sense if the ACT is essentially in bypass.
        assert(
            actMode == ACTMode::ACT && actShift == 0 && actZeroPoint == 0 &&
            actClipMin == minVal(partialType) && actClipMax == maxVal(partialType)
        );
        partialType = partialType == DType::bf16 ? DType::int16 : DType::int32;
        actClipMin = minVal(DType::int32);
        actClipMax = maxVal(DType::int32);
    }
    _pram.elementType = partialType;

    if (actMode == torq_hw::ACTMode::I2F) {
        assert(isInt(partialType) && "I2F requires int data");
        resultType = DType::fp32;
    }
    else if (actMode == torq_hw::ACTMode::F2I) {
        assert(isFloat(partialType) && "F2I requires float data");
        resultType = DType::int32;
    }

    // For ALU comparison operations the partials are somehow shifted by 16 bits
    if (isCompareMode(_cfg.alu_op1_mode[0])) {
        actShift += 16;
    }

    // Configure the ACT unit
    _cfg.act_rsh = actShift;
    _cfg.act_lsh = {0, 0, 0, 0};
    _cfg.act_clip_min = actClipMin;
    _cfg.act_clip_max = actClipMax;
    _cfg.act_zero_point = actZeroPoint;
    _cfg.act_sum_bits = 0;
    _cfg.act_mode = actMode;
    actSetNumberFormat(partialType);

    if (isInt(partialType)) {
        if (actMode == torq_hw::ACTMode::I2F) {
            // The ACT unit converts each int partial to a float, so the integer-only
            // re-typing and partial shifts below do not apply; keep the fp32 result
            // type. Known producers: signed casts and PT2E dequant arrive weightless
            // with 1, 2 or 4-byte data, and unsigned i1/i8 casts (uitofp) arrive as
            // 1-byte data x 1-byte weight MAC partials. Check this list when adding
            // a new I2F producer.
            assert(
                (weightSize == 0 && (dataSize == 1 || dataSize == 2 || dataSize == 4)) ||
                (weightSize == 1 && dataSize == 1) && "Unsupported I2F data/weight combination"
            );
        }
        else if (weightSize == 2 && dataSize == 1) {
            // We have 2 partials for each data
            // Each partial is processed with different left shifts
            _cfg.act_lsh = {0, 8, 0, 8};
            resultCount /= 2;
        }
        else if (dataSize == 2 && weightSize == 1) {
            // We have 2 partials for each data
            // Each partial is processed with different left shifts
            // 5 = low byte zero-extended, high byte sign-extended: the signed i16 value.
            // 0b1111 = both bytes zero-extended: the unsigned u16 value, used when the
            // input is read unsigned (FMAOp input_unsigned).
            _cfg.alu_d_unsigned = isUnsigned(dataType) ? 0b1111 : 5;
            _cfg.alu_w_unsigned = weightType == DType::uint8 ? 0b1111 : 0;
            _cfg.act_lsh = {0, 8, 0, 8};
            resultCount /= 2;
        }
        else if (dataSize == 2 && weightSize == 2) {
            // We have 4 partials for each data
            // Each partial is processed with different left shifts
            _cfg.act_lsh = {0, 8, 8, 16};
            _cfg.act_sum_bits = 32;
            resultCount /= 4;
        }
        else if (dataSize == 4 && weightSize == 1) {
            _cfg.alu_d_unsigned = 7;
            _cfg.alu_w_unsigned = weightType == DType::uint8 ? 0b1111 : 0;
            _cfg.act_lsh = {0, 8, 16, 24};
            _cfg.act_sum_bits = 32;
            resultCount /= 4;
        }
        else if (dataSize == 1 && weightSize == 4) {
            _cfg.alu_w_unsigned = 7;
            _cfg.alu_d_unsigned = dataType == DType::uint8 ? 0b1111 : 0;
            _cfg.act_lsh = {0, 8, 16, 24};
            _cfg.act_sum_bits = 32;
            resultCount /= 4;
        }
        else if (dataSize == 1 && weightSize == 1) {
            _cfg.act_lsh = {0, 0, 0, 0};
        }
        else if (weightSize == 0) {
            // No weight applied, keep original data type
        }
        else if (dataSize == 0) {
            // No input (weight-bypass mode), use weight type
            // resultType = weightType;
        }
        else {
            llvm::errs() << "Unsupported data and weight size combination: dataSize=" << dataSize
                         << ", weightSize=" << weightSize << "\n";
            assert(false && "Invalid data and weight size");
        }
    }
    else if (isFloat(partialType)) {
        _cfg.act_sum_bits = sizeofType(partialType) * 8;
        if (isFloat(weightType)) {
            // ALU floating point results use 2 partials each
            assert(resultCount % 2 == 0);
            resultCount /= 2;
        }
        if (dataType == DType::none) {
            // No input (weight-bypass mode), use weight type
            // resultType = weightType;
        }
    }
    else if (isPacked(partialType)) {
        // resultType = partialType;
    }
    else {
        assert(false && "Unsupported partial type");
    }

    acpr(pdata);
    cepr(pdata);
    acpw(dataType, weightSize);

    assert(
        (actMode != torq_hw::ACTMode::I2F || resultCount <= HwInfo::qram_width) &&
        "an I2F result retires at most qram_width items per ACT pass"
    );

    QData qdata({resultCount}, resultType);
    debugData(qdata);
    return qdata;
}

QData SlicePrivate::actRescaleClamp(
    const PData &pdata, const BData &bdata, int actShift, int actZeroPoint, int actClipMin,
    int actClipMax
) {
    acbr(bdata);
    QData qdata = actClamp(pdata, actShift, actZeroPoint, actClipMin, actClipMax, ACTMode::ACT);
    return qdata;
}

int SlicePrivate::actWidth(DType iType, DType wType, bool biasScalePerItem) {
    // Remember the expected uncompressed weight type to automatically uncompress the weight on load
    _wram.elementType = wType = deduceUncompressedWType(iType, wType);

    if (iType == DType::none && wType != DType::none) {
        // We are in weight-bypass mode, which is implemented as a MAC-mode with implicit data of 1
        iType = isFloat(wType) ? DType::bf16 : DType::int8;
    }
    if (biasScalePerItem) {
        _biasScalePerItem = true;
        // Floating-point values have no scale, so we can double the max number of biases
        return hasScale(iType) ? HwInfo::act_limit : HwInfo::act_limit * 2;
    }
    if (isFloat(iType)) {
        return HwInfo::act_width / 2;
    }
    else if (isInt(iType) || isPacked(iType)) {
        assert(!isFloat(wType) && "Weight type can't be float for int or packed input");
        return HwInfo::act_width /
               (wType == DType::none ? 1 : sizeofType(wType) * sizeofType(iType));
    }
    return 0;
}

//
// Slice class
//

Slice::Slice(const std::string &name)
    : d{new SlicePrivate(name)}, // Internal state common to the slice and its subcomponents
      iram{d.get()}, wram{d.get()}, bram{d.get()}, alu{d.get()}, act{d.get()} {}

Slice::Slice(Slice &&other)
    : d{std::move(other.d)}, // Move internal state
      iram{d.get()}, wram{d.get()}, bram{d.get()}, alu{d.get()}, act{d.get()} {}

Slice::~Slice() {}

const std::string &Slice::name() const { return d->_name; }

IterVar Slice::forall(int count) {
    int nesting = d->_forStack.size();
    d->_forStack.push_back({count, torq_hw::MemDimTag::O});
    return IterVar{nesting, *d};
}

void Slice::endfor() {
    assert(!d->_forStack.empty());
    d->_forStack.pop_back();
    d->_pram.loadNesting = d->_forStack.size();
}

Iterator Slice::iterate(int count) {
    // Just create an iterator object that will take care of calling forall/endfor
    return Iterator(*this, count);
}

Iterator Slice::iterate(const std::vector<int> &counts) { return Iterator(*this, counts); }

static void checkTypeCompatibility(const Data &destData, const Data &sourceData) {
    const DType sType = sourceData.elementType();
    const DType dType = destData.elementType();
    bool elemTypeCompatible = (isFloat(sType) && isFloat(dType)) ||
                              (isInt(sType) && isInt(dType)) ||
                              (isPacked(sType) && getPackedType(dType) == sType);

    if (!elemTypeCompatible) {
        llvm::errs() << "Mismatching assignment. ";
        llvm::errs() << "Destination: " << destData << ", ";
        llvm::errs() << "Source: " << sourceData << "\n";
        assert(false && "Data type mismatch");
    }
}

static void checkCompatibility(const Data &destData, const Data &sourceData) {
    checkTypeCompatibility(destData, sourceData);

    const Shape destShape = destData.subShape();
    const Shape sourceShape = sourceData.subShape();
    const int destRank = destShape.size();
    const int sourceRank = sourceShape.size();
    if (destRank > 2) {
        llvm::errs() << "Invalid assignment. ";
        llvm::errs() << "Destination: " << destData << " has rank " << destRank << "\n";
        assert(false && "Destination rank error");
    }

    int packFactor = getPackFactor(sourceData.elementType());
    bool shapeMatch = destRank == sourceRank;
    if (shapeMatch) {
        for (size_t i = 0; i < destRank; ++i) {
            if (destShape[i].count != sourceShape[i].count * packFactor) {
                shapeMatch = false;
                break;
            }
        }
    }
    else {
        // Accept assignment of a vector with a single element to a scalar
        if (destRank == 0 && sourceRank == 1 && sourceShape[0].count == 1) {
            shapeMatch = true;
        }
        // Also accept a vector assigned to a 2-dim matrix with same total number of elements
        // This is needed to support output scattering
        else if (destRank == 2 && sourceRank == 1 &&
                 destShape[0].count * destShape[1].count == sourceShape[0].count * packFactor) {
            shapeMatch = true;
        }
    }
    if (!shapeMatch) {
        llvm::errs() << "Mismatching assignment. ";
        llvm::errs() << "Destination: " << destData << ", ";
        llvm::errs() << "Source: " << sourceData << "\n";
        assert(false && "Data shape mismatch");
    }
    if (destRank > 1) {
        // Check that the last dimension is dense (except if even-odd split)
        auto innerStride = destShape.back().stride;
        SGBlockInfo dummyBlockInfo;

        if (!isEvenOddSplit(destShape, dummyBlockInfo) &&
            (innerStride.exprVal.has_value() ||
             (innerStride.intVal.has_value() && innerStride.intVal.value() != 1))) {
            llvm::errs() << "Destination inner dimension is not dense: " << destData << "\n";
            assert(false && "Inner dimension must be dense");
        }
    }
}

static int32_t extendPadValue(int32_t value, DType type) {
    switch (sizeofType(type)) {
    case 1:
        value &= 0xFF;
        return value | (value << 8) | (value << 16) | (value << 24);
    case 2:
        value &= 0xFFFF;
        return value | (value << 16);
    case 4:
        return value;
    default:
        assert(false && "Unsupported type for extendPadValue");
        return 0;
    }
}

// Row view of a table accessed with indices: the indexed sub-tensor without its rows dimension.
// The rows must be dense and consecutive, since the hardware computes the address of row i as
// i * row size.
static LData indexedRow(const LData &table) {
    const Shape tableShape = table.subShape();
    assert(tableShape.size() == 2 && "Table must be indexed down to its rows of elements");
    assert(
        denseElementCount(tableShape) >= 0 &&
        "Table rows must be dense and consecutive (row stride == row size)"
    );
    LData row = table;
    row.eraseDim(-2);
    return row;
}

static void checkIndices(const LData &indices, int maxCount) {
    const Shape shape = indices.subShape();
    assert(shape.size() == 1 && indices.denseDims() >= 1 && "Indices must be a dense vector");
    assert(shape[0].count <= maxCount && "Too many indices");
    assert(isInt(indices.elementType()) && sizeofType(indices.elementType()) != 3);
}

void Slice::append(const LData &output, const QData &data) {
    debugTensor("QTensor", output);
    assert(data.indexes().size() == 0 && "QData can't be indexed during append");
    assert(data.shape().size() == 1 && "Unexpected QData rank during append");
    assert(output.unpaddedDimCount() < 0 && "Padded output not supported");
    checkTypeCompatibility(output, data);
    d->deqw(output, backDimCount(data.subShape()));
    d->ref(output);
    d->_pram.usingData(output);
}

void Slice::append(const LData &output, int value) {
    debugTensor("QTensor", output);
    // Check that no values loaded in RAM by mistake
    if (d->_iram.loadNesting >= 0 || d->_wram.loadNesting >= 0 || d->_bram.loadNesting >= 0) {
        llvm::errs() << "Error: values loaded in memory not used";
        assert(false);
    }

    // Be sure ALU and ACT are completely disabled
    d->_cfg.alu_disable = 0xFFFF;
    d->_cfg.act_disable = 0xF;
    d->aluSetMode(torq_hw::ALUOp0Mode::DBYP, torq_hw::ALUOp1Mode::BXOR);

    // Configure the value to be stored as pad value
    d->_cfg.pad_value = extendPadValue(value, output.elementType());
    d->deqw(output, act.width(output.elementType()));
    d->ref(output);
    d->_pram.usingData(output);
}

void Slice::store(const LData &output, const QData &data) {
    debugTensor("QTensor", output);
    assert(data.indexes().size() == 0 && "QData can't be indexed during store");
    assert(data.shape().size() == 1 && "Unexpected QData rank during store");
    assert(output.unpaddedDimCount() < 0 && "Padded output not supported");
    assert(output.subShape().size() <= 2 && "Unexpected output rank");
    checkCompatibility(output, data);
    d->deqw(output);
    d->ref(output);
    d->_pram.usingData(output);
}

void Slice::storeIndexed(const LData &table, const LData &indices, const QData &data) {
    debugTensor("QTable", table);
    debugTensor("QIndices", indices);
    assert(data.indexes().size() == 0 && "QData can't be indexed during store");
    assert(table.unpaddedDimCount() < 0 && "Padded output not supported");
    const LData row = indexedRow(table);
    checkIndices(indices, 1);
    checkCompatibility(row, data);

    // DEBR set 1 reads the indices and gives them to DEQW, which writes the row at
    // index * row size (de_b_rx.c and de_q_w.c in the C model). DEBR set 1 takes turns with DEBR
    // set 0, which reads the bias/scale, so both switch at each transfer (dummy first H dim).
    MemNdlData *biasNdl = d->_ndls.getMemNdl(NdlType::DEBR, 0, 0);
    assert(biasNdl && "storeIndexed() needs a BRam::load()");
    assert(
        d->_bram.loadNesting == (int)d->_forStack.size() &&
        "BRam::load() must be at the same loop level as storeIndexed()"
    );
    // The two sets switch at the end of the first H dim (sync_nhd 0), so a dummy H dim of 1 makes
    // them switch at each transfer. Stride -1 keeps compactHDims() from removing it.
    biasNdl->dims.insert(
        biasNdl->dims.begin() + getLdimCount(biasNdl->dims), {DimType::H, MemDimTag::O, 1, -1}
    );
    biasNdl->sync_mode = static_cast<int>(NdlSyncMode::R);
    d->_ndls.add(d->memNdl(NdlType::DEBR, indices, true, NdlSyncMode::R));
    d->_bram.usingData(indices, 1);

    d->deqw(row);
    // DEQW applies the index to whole words only: no split (G dim) and no XY view (S dims)
    assert(
        llvm::none_of(
            d->_ndls.getMemNdl(NdlType::DEQW, 0, 0)->dims,
            [](const MemNdlDimData &dim) {
                return dim.type == DimType::S ||
                       (dim.type == DimType::L && dim.tag == MemDimTag::G);
            }
        ) &&
        "Indexed store needs a single DEQW word per row"
    );
    d->ref(row);
    d->_pram.usingData(row);
}

void Slice::store(const LData &output, int value) {
    debugTensor("QTensor", output);
    assert(output.unpaddedDimCount() < 0 && "Padded output not supported");
    // Check that no values loaded in RAM by mistake
    if (d->_iram.loadNesting >= 0 || d->_wram.loadNesting >= 0 || d->_bram.loadNesting >= 0) {
        llvm::errs() << "Error: values loaded in memory not used";
        assert(false);
    }
    int itemCount = elementCount(output.subShape());
    assert(itemCount <= act.width(output.elementType()) && "output subtensor too big");

    // Be sure ALU and ACT are completely disabled
    d->_cfg.alu_disable = 0xFFFF;
    d->_cfg.act_disable = 0xF;
    d->aluSetMode(torq_hw::ALUOp0Mode::DBYP, torq_hw::ALUOp1Mode::BXOR);

    // Configure the value to be stored as pad value
    d->_cfg.pad_value = extendPadValue(value, output.elementType());
    d->deqw(output);
    d->ref(output);
    d->_pram.usingData(output);
}

int Slice::scatter() const { return getBusScatterGather(NdlType::DEQW); }

void Slice::setKernel(const LRTBDim &lrtb) { d->setKernel(lrtb); }

void Slice::setStride(int stride) {
    assert(stride <= 2 && "stride value not supported by HW, must be <= 2");
    d->_cfg.stride = stride;
}

void Slice::setStrideOffset(int stride_offset) { d->_cfg.stride_offset = stride_offset; }

void Slice::setPadding(const LRTBDim &lrtb, int padValue) { d->setPadding(lrtb, padValue); }

void Slice::setOutputChannelShape(int height, int width) {
    d->setOutputChannelShape(height, width);
}

// Get top-level count from the specified Reg- or Mem- based NDL
// Return -1 if the specified NDL type not found
static int getTopCount(NdlType type, const torq_hw::Ndls &ndls, int setId = 0) {
    auto regNdl = ndls.getRegNdl(type, 0, setId);
    auto memNdl = ndls.getMemNdl(type, 0, setId);
    int cnt = regNdl   ? (regNdl->dims.size() > 0 ? regNdl->dims[regNdl->dims.size() - 1].count : 0)
              : memNdl ? (memNdl->dims.size() > 0 ? memNdl->dims[memNdl->dims.size() - 1].count : 0)
                       : -1;
    return cnt;
}

// Get overall iteration count of the specified Reg- or Mem- based NDL
// If multiple NDLs of the same type exists the counter is cumulated.
// Return -1 if the specified NDL type not found
static int getIterCount(NdlType type, const torq_hw::Ndls &ndls) {
    int totalCnt = -1;
    for (int index = 0;; index++) {
        auto regNdl = ndls.getRegNdl(type, index);
        auto memNdl = ndls.getMemNdl(type, index);
        int cnt = regNdl   ? iterationCount(regNdl->dims)
                  : memNdl ? iterationCount(memNdl->dims)
                           : -1;
        if (cnt < 0)
            break;
        totalCnt = max(0, totalCnt) + cnt;
        assert(index < 100);
    }
    return totalCnt;
}

// Check if the iteration count of the specified Reg- or Mem- based NDLs matches
static bool
checkNdlConsistency(NdlType type1, NdlType type2, const torq_hw::Ndls &ndls, bool relaxed = false) {
    int cnt1 = getIterCount(type1, ndls);
    int cnt2 = getIterCount(type2, ndls);
    if (cnt1 >= 0 && cnt2 >= 0 && (relaxed ? (cnt1 > cnt2) : (cnt1 != cnt2))) {
        llvm::errs() << "Error: mismatching iterations in " << type1 << " and " << type2 << "\n";
        llvm::errs() << "Mismatching iteration counts:\n";
        llvm::errs() << "  " << type1 << ": " << cnt1 << "\n";
        llvm::errs() << "  " << type2 << ": " << cnt2 << "\n";
        return false;
    }
    return true;
}

// Check if the top count of the specified Reg- or Mem- based NDLs matches
static bool checkNdlTopConsistency(NdlType type1, NdlType type2, const torq_hw::Ndls &ndls) {
    int cnt1 = getTopCount(type1, ndls);
    int cnt2 = getTopCount(type2, ndls);
    if (cnt1 >= 0 && cnt2 >= 0 && cnt1 != cnt2) {
        llvm::errs() << "Error: mismatching dimensions in " << type1 << " and " << type2 << "\n";
        llvm::errs() << "Mismatching dimension counts:\n";
        llvm::errs() << "  " << type1 << " top: " << cnt1 << "\n";
        llvm::errs() << "  " << type2 << " top: " << cnt2 << "\n";
        return false;
    }
    return true;
}

// Check that the iteration counts of the NDLs that work together match
static void checkNdls(const torq_hw::Ndls &ndls) {
    // Check ACT consistency
    bool ok = true;
    ok &= checkNdlConsistency(NdlType::ACPR, NdlType::ACBR, ndls);
    ok &= checkNdlConsistency(NdlType::ACPR, NdlType::DEQW, ndls);

    // Check ALU consistency (CEPR:25, CEDR:27 is ok)
    ok &= checkNdlConsistency(NdlType::CEPR, NdlType::CEDR, ndls, true);
    ok &= checkNdlConsistency(NdlType::CEPR, NdlType::CEWR, ndls, true);
    ok &= checkNdlTopConsistency(NdlType::ACPR, NdlType::CEPR, ndls);

    // Check consistency between Mem- and Reg- based NDLs
    ok &= checkNdlConsistency(NdlType::DEDR, NdlType::CEDW, ndls);
    ok &= checkNdlConsistency(NdlType::DEWR, NdlType::CEWW, ndls);
    ok &= checkNdlConsistency(NdlType::DEBR, NdlType::ACBW, ndls);
    assert(ok && "NDL consistency check failed");
}

// Verify that all the Values in the range are non-null
static const ValueRange &checkNonNull(const ValueRange &range) {
    for (auto v : range) {
        // This may happen if the corresponding LData was not created directly from a Value
        // (e.g. created with the LData(Shape, DType) constructor instead of LData(Value))
        assert(v && "LData has no associated Value");
    }
    return range;
}

Operation *Slice::createOp(::mlir::OpBuilder &builder, Location loc, ValueRange symbols) const {
    SmallVector<Value> allSymbols(symbols);
    for (const auto &syms :
         {d->_iram.symbols, d->_wram.symbols, d->_bram.symbols, d->_pram.symbols}) {
        allSymbols.append(syms.begin(), syms.end());
    }
    SliceCFGAttr cfgAttr = d->_cfg.toSliceCFGAttr(builder.getContext(), d->usingDedr1Data());
    LLVM_DEBUG(llvm::dbgs() << cfgAttr << d->_ndls);
    checkNdls(d->_ndls);
    auto sliceTaskOp = SliceTaskOp::create(
        builder,
        loc,                               // Operation to replace
        name(),                            // Task name
        checkNonNull(d->_iram.values),     // Input tensor
        checkNonNull(d->_wram.values),     // Weights
        checkNonNull(d->_bram.values),     // BiasScale tensor
        checkNonNull(d->_pram.values),     // Output tensor initializer
        checkNonNull(d->_iram.valuesSet1), // Dx
        checkNonNull(d->_bram.valuesSet1), // Bx
        allSymbols,                        // Symbols used to compute the NDLs
        cfgAttr,                           // Slice configuration
        d->_ndls
    );
    return sliceTaskOp.getOperation();
}

//
// Memory Units
//

static void checkLoadSize(const SliceRam *ram, const Data &data) {
    int dataSize = elementCount(data.shape()) * sizeofType(data.elementType());
    if (dataSize > ram->size()) {
        llvm::errs() << ram->name() << " load: " << data << " (" << dataSize
                     << " bytes) exceeds capacity of " << ram->size() << " bytes\n";
        assert(false && "Ram width exceeded");
    }
}

const char *IRam::name() const { return "IRam"; }

int IRam::size() const { return HwInfo::iram_seg_width * HwInfo::iram_seg; }

static IData iramLoadImpl(
    const IRam *iRam, SlicePrivate *d, const LData &data, NdlSyncMode syncMode, int setId
) {
    debugTensor("ITensor", data);
    Shape iramShape = data.subShape();
    assert(broadcastDims(iramShape) == 0 && "Broadcast dimensions not supported for IRAM load");
    d->dedr(data, syncMode);
    d->_iram.setContentInfo(data.elementType(), d->_forStack.size());
    d->_iram.usingData(data, setId);
    d->_iram.indexed = false;

    // Adjust IRAM shape strides to natural strides, in IRAM data is contiguous
    for (auto &iramShapeItem : iramShape) {
        iramShapeItem.stride = {};
    }
    SGBlockInfo bi = sgElementCount(NdlType::DEDR, data, false);
    if (bi.stride.hasVal()) {
        // Set the actual stride in the IRAM
        // The blocks read with gather are not contiguous in IRAM but have a fixed stride.
        iramShape.at(iramShape.size() - 2).stride =
            HwInfo::iram_seg_width / bi.sgGroups / sizeofType(data.elementType());
    }

    auto idata = IData(iramShape, data.elementType());
    d->cedw(idata, setId);

    checkLoadSize(iRam, idata);

    if (int unpaddedDim = data.unpaddedDimCount(); unpaddedDim >= 0) {
        // Apply data padding.
        // The idea is to take advantage of the HW padding support used in convolutions:
        // unpaddedDim contains the number of valid data vectors to read, so we set the
        // channel shape to (unpaddedDim, vectorSize). Any additional vector read
        // after this will be automatically filled with padding values by the hardware.
        // For this to work we have to set both the kernel and padding bottom size to 1.
        int vectorSize = data.dim(Vectorized::Elements);
        d->setOutputChannelShape(unpaddedDim, vectorSize);
        d->setKernel(LRTBDim(std::vector<int64_t>{0, 0, 0, 1}));
        d->setPadding(LRTBDim(std::vector<int64_t>{0, 0, 0, 1}), data.padValue());
    }

    return idata;
}

IData IRam::load(const LData &data) {
    IData idata = iramLoadImpl(this, d, data, NdlSyncMode::NONE, 0);
    debugData(idata);
    return idata;
}

IData IRam::loadIndexed(const LData &table, const LData &indices) {
    debugTensor("ITable", table);
    debugTensor("IIndices", indices);
    const DType elementType = table.elementType();
    assert(isInt(elementType) && "Indexed table must be integer (bit-cast float tables)");
    const int elementSize = sizeofType(elementType);
    const LData row = indexedRow(table);
    checkIndices(indices, gather());
    const int rows = indices.subShape()[0].count;
    assert((rows == 1 || rows == 2 || rows == 4) && "Unsupported number of indices");
    const int rowElements = elementCount(row.subShape());
    // The ALU reads each row as its part of an ALU group
    const int partBytes = HwInfo::max_input / rows;
    assert(rowElements * elementSize <= partBytes && "Table row too large");
    // With several indices, rows of more than 4 bytes in all come out wrong on SL2610 HW (only the
    // low byte of the first 2 rows arrives; the C model and SR200 HW are right).
    // synaptics-torq/torq-compiler-dev#2817
    assert(
        (rows == 1 || rows * rowElements * elementSize <= 4) &&
        "Several indices need rows of 4 bytes or less in all"
    );

    // DEDR set 1 reads the indices and gives them to DEDR set 0, which reads each row at
    // index * row size (de_d_rx.c and de_d_r.c in the C model) and gathers them in the parts of
    // one bus word (G dimension, with stride 0 since the addresses come from the indices).
    // Set 0 must be defined first.
    d->_iram.indexed = true;
    MemNdlData rowNdl = d->memNdl(NdlType::DEDR, row, true, NdlSyncMode::P);
    rowNdl.dims.insert(
        rowNdl.dims.begin() + getLdimCount(rowNdl.dims), {DimType::L, MemDimTag::G, rows, 0}
    );
    d->_ndls.add(rowNdl);
    d->_ndls.add(d->memNdl(NdlType::DEDR, indices, true, NdlSyncMode::P));

    d->_iram.setContentInfo(elementType, d->_forStack.size());
    d->_iram.usingData(table, 0);
    d->_iram.usingData(indices, 1);

    // Each row lands in its part of the IRAM segment, and the ALU reads 64 / rows bytes of it
    const int partStride = HwInfo::iram_seg_width / rows / elementSize;
    d->cedw(IData({{rows, partStride}, {rowElements, 1}}, elementType), 0);
    IData idata({{rows, partStride}, {partBytes / elementSize, 1}}, elementType);
    checkLoadSize(this, idata);
    debugData(idata);
    return idata;
}

IData IRam::load(const GLData &data) {

    // Get the index which is used to select the DEDR
    Indexes indexes = data.indexes();

    debugTensor("GITensor", data);
    IData iData({}, DType::none);
    switch (data.mode()) {
    case GLData::Mode::none:
        // Fall-back to normal load
        iData = load(data.ldata()[0][indexes]);
        break;
    case GLData::Mode::stack: {
        const IterVar iterVar = indexes.at(data.composedDimIx());
        assert(iterVar.iterId() >= 0);

        // Remove this index because we are handling it explicitly by switching the DEDRs
        indexes.erase(indexes.begin() + data.composedDimIx());

        // Get the iteration count
        int loopIterCount = d->_forStack[iterVar.iterId()].count;
        assert(loopIterCount == 2);
        d->_skipDedrIterId = iterVar.iterId();

        // HW starts executions from set1, so load second data tensor first
        IData iData1 = iramLoadImpl(this, d, data.ldata()[1][indexes], NdlSyncMode::R, 0);
        d->_iram.clearContentInfo();
        IData iData0 = iramLoadImpl(this, d, data.ldata()[0][indexes], NdlSyncMode::R, 1);
        assert(iData0.shape() == iData1.shape() && "Stacked load data shape mismatch");

        // Do not clear PRAM when switching from set 1 to set 0 (always start set 1 first)
        d->_cfg.no_p_clear = true;
        iData = iData0;
    } break;
    }
    debugData(iData);
    return iData;
}

int IRam::gather() const { return getBusScatterGather(NdlType::DEDR); }

const char *WRam::name() const { return "WRam"; }

int WRam::size() const {
    // WRam can store up to 36 elements
    return HwInfo::wram_seg_width + 4;
}

int WRam::transposeHeight() const { return d->wramTransposeHeight(); }

int WRam::transposeWidth(DType type) const { return d->wramTransposeWidth(type); }

int WRam::optimalTransposeWidth(int rowSize, bool exactFit, DType type) const {
    int rowChunkSizeMax = transposeWidth(type);
    if (exactFit) {
        // Get the largest value that divides rowSize exactly without exceeding the max width
        return maxDivisor(rowSize, rowChunkSizeMax);
    }

    // Transposing a chunk takes transposeHeight() cycles (CEWW reads one row per cycle), which
    // overlaps with the computation on the previous chunk, so a chunk of width w costs about
    // max(w, transposeHeight()) steps. Pick the width with the lowest total cost.
    // In case of tie prefer the width with less padding (fewer data values read from LRAM and
    // no row overflow when it divides rowSize), then the largest one (fewer chunks).
    auto cost = [&](int w) {
        int chunks = div_ceil(rowSize, w);
        return std::make_tuple(chunks * std::max(w, transposeHeight()), chunks * w - rowSize, -w);
    };
    int rowChunkSize = 1;
    for (int w = 2; w <= rowChunkSizeMax; w++) {
        if (cost(w) < cost(rowChunkSize)) {
            rowChunkSize = w;
        }
    }
    return rowChunkSize;
}

// Determine the weight memory format
// Asserts if in-memory weight type not compatible with the destination (wbus) weight type
static WeightFormat getWeightMemoryFormat(DType memType, DType dstType) {
    // Check the conversion is supported
    bool validCvt = memType == dstType;
    bool i8Dst = dstType == DType::int8 || dstType == DType::uint8;
    if (memType == DType::bf16 || isCompressedFloat(memType)) {
        validCvt = dstType == DType::bf16;
    }
    else if (isCompressedInt(memType)) {
        validCvt = dstType == DType::bf16 || i8Dst;
    }
    else if (memType == DType::int8 || memType == DType::uint8) {
        validCvt = (dstType == DType::bf16 && memType == DType::int8) || i8Dst;
    }
    if (!validCvt) {
        llvm::errs() << "Invalid weight conversion from " << memType << " to " << dstType << "\n";
        assert(false && "Invalid weight memory format conversion");
    }

    // Determine the weight memory format
    WeightFormat wMemFmt;
    if (isInt(memType) || isCompressedInt(memType)) {
        wMemFmt = isUnsigned(memType) ? WeightFormat::UI : WeightFormat::SI;
    }
    else if (memType == DType::bf16) {
        wMemFmt = WeightFormat::BF;
    }
    else if (memType == DType::fp32 || memType == DType::fp8e5m2 || memType == DType::fp4) {
        wMemFmt = WeightFormat::FP;
    }
    else if (memType == DType::nf4) {
        wMemFmt = WeightFormat::NF;
    }
    else if (memType == DType::fp8e4m3fn) {
        wMemFmt = WeightFormat::FN;
    }
    else {
        assert(false && "Invalid weight type");
    }

    return wMemFmt;
}

WData WRam::load(const LData &data, DType dstType, bool transpose) {
    debugTensor("WTensor", data);
    assert(data.unpaddedDimCount() < 0 && "Padded data not supported");
    DType inMemWType = data.elementType();
    if (dstType == DType::none) {
        // Use deduced weight type if any, or use default deduction from the in-memory type
        DType deducedWeightType = d->_wram.elementType;
        dstType = deducedWeightType != DType::none ? deducedWeightType : toUncompressed(inMemWType);
    }
    d->_cfg.weight_format = getWeightMemoryFormat(inMemWType, dstType);

    d->dewr(data, !transpose);

    d->_wram.setContentInfo(dstType, d->_forStack.size());
    d->_wram.usingData(data);

    assert(!isCompressed(dstType) && "Compressed weights must be expanded on load");

    auto wdata = WData(data.subShape(), dstType);
    d->ceww(wdata, transpose);

    return wdata;
}

WData WRam::load(const LData &data, DType dstType) {
    auto wdata = load(data, dstType, false);
    checkLoadSize(this, wdata);
    debugData(wdata);
    return wdata;
}

WData WRam::transpose(const LData &data, DType dstType) {
    Shape shape = data.subShape();
    int rank = shape.size();
    assert(rank == 2 && "Transpose only supported for rank 2");
    assert(shape[0].count <= transposeHeight() && "Transpose not supported");
    int innerSize = denseElementCount(shape, rank - 1);
    assert(innerSize > 0 && "Transpose not supported for non-dense inner dimension");

    LData dataAdjusted{data};
    bool transpose = false;
    // Shape may contain additional dimensions if ":" syntax has been used
    int extraDims = shape.size() - (data.shape().size() - data.indexes().size());
    if (shape[0].count > 1 && shape[1].count > 1) {
        // We really have to transpose data
        transpose = true;
        // Fix the count of the rows dimension to be the only value supprted by transpose.
        // It means that in some cases we are forced to read more data to be able to transpose them
        dataAdjusted.getShape()[data.shape().size() - rank - extraDims].count = transposeHeight();
    }
    else if (shape[0].count > 1 && shape[0].count < transposeHeight() && shape[1].count == 1 &&
             denseElementCount(shape) < 0) {
        // No transpose needed, but CEWW:S cannot place 2 or 3 non-dense rows next to each
        // other. S=3 is not supported. S=2 writes the 2nd cycle at byte 18 of the WRAM word,
        // not after the 1st row (HW_notes, "Can I use CEWW to transpose weights?"). S=4
        // transposes, which for one column writes the rows next to each other. As in the
        // transpose case above, the rows past shape[0].count are read but never used, because
        // wdata keeps shape[0].count rows.
        dataAdjusted.getShape()[data.shape().size() - rank - extraDims].count = transposeHeight();
    }

    WData wdata = load(dataAdjusted, dstType, transpose);
    int stride = transpose ? transposeHeight() : shape[0].count;
    wdata.setShape({{wdata.dim(1), Stride(stride)}, shape[0].count});

    assert(innerSize <= transposeWidth(wdata.elementType()) && "Inner dim too big to transpose");
    checkLoadSize(this, wdata);
    debugData(wdata);
    return wdata;
}

const char *BRam::name() const { return "BRam"; }

int BRam::size() const { return width() * HwInfo::breg_width; }

int BRam::width() const {
    // BRam can store up to 4 {bias,scale} pairs
    return 4;
}

BData BRam::load(const LData &data) {
    debugTensor("BTensor", data);
    assert(data.unpaddedDimCount() < 0 && "Padded data not supported");
    DType elType = data.elementType();
    assert(elType == DType::fp32 || elType == DType::int32 || elType == DType::uint32);

    // Last dim must be 1 for float (bias), 2 for ints (bias:scale)
    // We could automatically reshape here as needed but better for the user to be explicit
    // in case in the future we can support scale also for floating point values.
    int backCnt = backDimCount(data.subShape());
    assert(elType == DType::fp32 && backCnt == 1 || isInt(elType) && backCnt == 2);
    d->debr(data);

    d->_bram.setContentInfo(elType, d->_forStack.size());
    d->_bram.usingData(data);
    auto bdata = BData(data.subShape(), data.elementType());
    d->acbw(bdata);

    checkLoadSize(this, bdata);
    debugData(bdata);
    return bdata;
}

//
// Arithmetic Logic Unit
//

static ALUOp1Mode toHw(Alu::Mode mode) {
    switch (mode) {
    case Alu::Mode::acc:
        return ALUOp1Mode::ACC;
    case Alu::Mode::mul:
        return ALUOp1Mode::MUL;
    case Alu::Mode::max:
        return ALUOp1Mode::MAX;
    case Alu::Mode::min:
        return ALUOp1Mode::MIN;
    case Alu::Mode::argMax:
        return ALUOp1Mode::AMAX;
    case Alu::Mode::argMin:
        return ALUOp1Mode::AMIN;
    case Alu::Mode::gt:
        return ALUOp1Mode::GT;
    case Alu::Mode::ge:
        return ALUOp1Mode::GE;
    case Alu::Mode::eq:
        return ALUOp1Mode::EQ;
    case Alu::Mode::logicalOr:
        return ALUOp1Mode::OR;
    case Alu::Mode::logicalAnd:
        return ALUOp1Mode::AND;
    case Alu::Mode::logicalXor:
        return ALUOp1Mode::XOR;
    case Alu::Mode::logicalNot:
        return ALUOp1Mode::NOT;
    case Alu::Mode::bitOr:
        return ALUOp1Mode::BOR;
    case Alu::Mode::bitAnd:
        return ALUOp1Mode::BAND;
    case Alu::Mode::bitXor:
        return ALUOp1Mode::BXOR;
    case Alu::Mode::bitNot:
        return ALUOp1Mode::BNOT;
    case Alu::Mode::select:
        return ALUOp1Mode::SEL;
    }
    llvm_unreachable("Unknown ALU mode");
}

PData Alu::accumulate(const IData &idata, Mode acc) {
    return d->aluAccumulate(idata, toHw(acc), false, true);
}

PData Alu::load(const IData &idata) {
    const int maxWidth = d->actWidth(idata.elementType(), DType::none, false);
    assert(backDimCount(idata.subShape()) <= maxWidth && "ALU load can't exceed ACT width");
    assert(idata.subShape().size() <= 3 && "ALU load supports data up to rank 3");
    return d->aluAccumulate(idata, ALUOp1Mode::BOR, false, false);
}

PData Alu::transpose(const IData &idata) {
    assert(sizeofType(idata.elementType()) <= 2);
    assert(idata.shape().size() == 3 && idata.dim(0) == 4 && idata.dim(1) == 2);
    assert(idata.dim(2) * sizeofType(idata.elementType()) == 32);

    // Todo: can we accept rank 2?? maybe it already works */

    PData pData = d->aluAccumulate(idata, ALUOp1Mode::BYP, true, false);
    // Transpose reorders and packs input data together in 32 bits values
    d->_iram.elementType = DType::int32;

    // HW requires the data to be transposed to be loaded as 32 vectors (sub-rows) of 32 byte each.
    // These vectors must be loaded in a special order. While it would be possible to express this
    // order in the transpose kernel itself, this would make the kernel much harder to read and
    // would require handling a subtensor of rank4 in iram::load().
    // Furthermore this order is an HW implementation detail and depends on the data type,
    // so to keep thing simple we require the transpose kernel to load the 32 vectors in order
    // as 4 groups of 4 pairs and do the reordering here by adjusting DEDR.
    auto dedr = d->_ndls.getMemNdl(NdlType::DEDR);
    assert(dedr && "DEDR NDL not defined");
    int hdim4Count = 0;
    for (auto [ix, dim] : llvm::enumerate(dedr->dims)) {
        if (dim.type == DimType::H && dim.count == 4 && ++hdim4Count == 2) {
            // This is the dimension representing the 4 groups
            auto stride = dim.getIntStride().value();
            if (sizeofType(idata.elementType()) == 2) {
                // Swap order of groups vs pairs
                std::swap(dedr->dims[ix - 1], dedr->dims[ix]);
            }
            else {
                // Split the dimension in two pairs
                dim.setIntStride(stride / 2);
                dedr->dims[ix - 1].count /= 2;
                dedr->dims.insert(
                    dedr->dims.begin() + ix, {DimType::H, MemDimTag::O, 2, stride * 2}
                );
            }
            break;
        }
    }
    assert(hdim4Count == 2 && "Transpose data must have 4 groups of 4 pairs");

    // Furthermore in case of W of 32 DEDR will load 2 contiguous lines with D64 instead of {D32G2}
    // but this would not match CEDR expecting 8 groups of 32, so force the use of {D32G2}.
    if (dedr->dims[1].count == 64) {
        dedr->dims[1].count = 32;
        dedr->dims.insert(dedr->dims.begin() + 2, {DimType::L, MemDimTag::G, 2, 32});
    }

    return pData;
}

PData Alu::load(const WData &wdata) {
    assert(wdata.elementType() != DType::fp32 && "float32 not supported");
    PData pData = d->aluWAccumulate(wdata);
    assert(pData.dim(0) == 1 && "ALU load can't exceed ACT width");
    // Make PData 1D
    return PData({pData.shape()[1]}, pData.elementType());
}

PData Alu::scalarProductAccumulate(const IData &idata, const WData &wdata, Mode acc) {
    // Check wdata is a scalar or tensor with shape {1}
    auto iShape = idata.subShape();
    auto wShape = wdata.subShape();
    if (iShape.size() > 1) {
        llvm::errs() << "Invalid input shape for scalarProductAccumulate: " << iShape << "\n";
        assert(false && "Invalid input shape");
    }
    if (wShape.size() > 1 || (wShape.size() == 1 && wShape[0].count != 1)) {
        llvm::errs() << "Invalid weight shape for scalarProductAccumulate: " << wShape << "\n";
        assert(false && "Invalid weight shape");
    }

    return d->aluProductAccumulate(idata, wdata, toHw(acc), false, true);
}

PData Alu::multiScalarProductAccumulate(const IData &idata, const WData &wdata, Mode acc) {
    // Check wdata is a scalar or tensor with shape {1}
    auto iShape = idata.subShape();
    auto wShape = wdata.subShape();
    if (iShape.size() != 2) {
        llvm::errs() << "Invalid input shape for multiScalarProductAccumulate: " << iShape << "\n";
        assert(false && "Invalid input shape");
    }
    if (wShape.size() != 1) {
        llvm::errs() << "Invalid weight shape for multiScalarProductAccumulate: " << wShape << "\n";
        assert(false && "Invalid weight shape");
    }

    // Enable "outer" mode since we have multiple weights to apply them to different input vectors
    return d->aluProductAccumulate(idata, wdata, toHw(acc), true, true);
}

PData Alu::outerProductAccumulate(const IData &idata, const WData &wdata, Mode acc) {
    return d->aluProductAccumulate(idata, wdata, toHw(acc), true, true);
}

PData Alu::elementwiseProductAccumulate(const IData &idata, const WData &wdata, Mode acc) {
    return d->aluProductAccumulate(idata, wdata, toHw(acc), false, false);
}

int Alu::iWidth(DType iType, DType wType, int weightWidth) const {
    assert(!isCompressed(iType) && "Compressed iType not supported here");
    // Remember the expected uncompressed weight type to automatically uncompress the weight on load
    d->_wram.elementType = wType = deduceUncompressedWType(iType, wType);

    if (isFloat(iType)) {
        assert(!isInt(wType) && "Weight type can't be int for float input");
        if (weightWidth <= 0) {
            return HwInfo::max_input / sizeofType(iType);
        }
        else if (weightWidth <= 4) {
            assert(iType == DType::bf16 && wType == DType::bf16);
            return 32;
        }
        else if (weightWidth <= 8) {
            assert(iType == DType::bf16 && wType == DType::bf16);
            return 16;
        }
    }
    else if (isInt(iType)) {
        assert(!isFloat(wType) && "Weight type can't be float for int input");
        int inputElementSize = sizeofType(iType);
        int weightElementSize = wType == DType::none ? 1 : sizeofType(wType);
        assert(inputElementSize * weightElementSize <= sizeof(int32_t));
        int n = HwInfo::max_input / inputElementSize / weightElementSize;
        if (weightWidth <= 4) {
            return n;
        }
        else if (weightWidth <= 8) {
            return n / 2;
        }
        else if (weightWidth <= 16) {
            return n / 4;
        }
    }
    return 0;
}

int Alu::iWidthForAccumulateClamp(DType iType, Mode accMode) const {
    int vectorSize = iWidth(iType, DType::none);
    bool isMACMode = accMode == Mode::acc || accMode == Mode::mul;
    if (!isMACMode && isFloat(iType) && !d->supportACPRs32()) {
        // Limit vector size due to HW limitation
        vectorSize = std::min(vectorSize, d->actWidth(iType, DType::none, false));
    }
    return vectorSize;
}

int Alu::wWidth(DType wType) const {
    wType = toUncompressed(wType);
    int weightSize = wType == DType::none ? 1 : sizeofType(wType);
    return HwInfo::wram_seg_width / weightSize;
}

int Alu::kerWidth() const { return 3; }

//
// Activation Unit
//

QData Act::load(const PData &pdata) {
    DType dataType = pdata.elementType();
    return d->actClamp(pdata, 0, 0, minVal(dataType), maxVal(dataType), ACTMode::ACT);
}

static ACTMode toHw(Act::Mode mode) {
    switch (mode) {
    case Act::Mode::identity:
        return ACTMode::ACT;
    case Act::Mode::abs:
        return ACTMode::ABS;
    case Act::Mode::neg:
        return ACTMode::NEG;
    case Act::Mode::clz:
        return ACTMode::CLZ;
    case Act::Mode::ceil:
        return ACTMode::CEL;
    case Act::Mode::floor:
        return ACTMode::FLR;
    case Act::Mode::intToFloat:
        return ACTMode::I2F;
    case Act::Mode::floatToInt:
        return ACTMode::F2I;
    }
    llvm_unreachable("Unknown ACT mode");
}

static ACTMode toHw(Act::ShiftMode mode) {
    switch (mode) {
    case Act::ShiftMode::lsl:
        return ACTMode::LSL;
    case Act::ShiftMode::lsr:
        return ACTMode::LSR;
    case Act::ShiftMode::asr:
        return ACTMode::ASR;
    }
    llvm_unreachable("Unknown ACT shift mode");
}

static RoundingMode toHw(Act::Rounding mode) {
    switch (mode) {
    case Act::Rounding::off:
        return RoundingMode::OFF;
    case Act::Rounding::nearestEven:
        return RoundingMode::NTE;
    case Act::Rounding::nearestUp:
        return RoundingMode::NTP;
    }
    llvm_unreachable("Unknown ACT rounding mode");
}

QData Act::clamp(const PData &pdata, int clipMin, int clipMax, Mode actMode) {
    assert(!isPacked(pdata.elementType()) && "Packed types not supported here");
    return d->actClamp(pdata, 0, 0, clipMin, clipMax, toHw(actMode));
}

QData Act::shift(const PData &pdata, Act::ShiftMode shiftMode) {
    Shape pShape = pdata.subShape();
    DType pType = pdata.elementType();
    const DType elementType = getUnpackedType(pType);
    const int elementSize = sizeofType(elementType);
    assert(isInt(elementType) && (elementSize == 4 || isPacked(pType)) && "Unsupported data type");
    assert(pShape.size() == 2 && pShape[0].count == 2 && "Partials data must have two rows");
    const int maxResults = elementSize == 4 ? HwInfo::act_width / 2 : HwInfo::act_width;
    assert(pShape[1].count * getPackFactor(pType) <= maxResults && "Too many values to shift");

    // Configure the ACT as for a clamp on the full int32 range
    PData actPData({{HwInfo::act_width}, pType});
    d->actClamp(actPData, 0, 0, minVal(DType::int32), maxVal(DType::int32), toHw(shiftMode));
    d->_cfg.act_sum_bits = elementSize * 8;
    // Avoid packed types that will be unpacked during store or append
    d->_pram.elementType = DType::int32;

    const int resultCount = pShape[1].count * getPackFactor(pType);
    QData qdata({resultCount}, elementType);
    debugData(qdata);
    return qdata;
}

void Act::setRoundingMode(Rounding mode) { d->_cfg.act_round_mode = toHw(mode); }

QData Act::rescaleClamp(
    const PData &pdata, const BData &bdata, int shift, int zeroPoint, int clipMin, int clipMax
) {
    assert(!isPacked(pdata.elementType()) && "Packed types not supported here");
    return d->actRescaleClamp(pdata, bdata, shift, zeroPoint, clipMin, clipMax);
}

int Act::width(DType iType, DType wType, bool biasScalePerItem) const {
    assert(!isCompressed(iType) && "Compressed iType not supported here");
    return d->actWidth(iType, toUncompressed(wType), biasScalePerItem);
}

void Act::setLUT(ArrayRef<int32_t> &lut) {
    assert(
        (lut.size() == 256 || lut.size() == 512) &&
        "Activation LUT must have exactly 256 or 512 entries"
    );
    d->_cfg.table = lut;
}

//
// Iterator class
//

Iterator::Iterator(Slice &kernel, int count) : _kernel{kernel}, _iterVars{kernel.forall(count)} {}

Iterator::Iterator(Slice &kernel, const std::vector<int> &counts) : _kernel{kernel} {
    for (auto count : counts) {
        _iterVars.push_back(kernel.forall(count));
    }
}

Iterator::Iterator(const Iterator &other)
    : _kernel{other._kernel}, _iterVars{other._iterVars}, _isCopy{true} {}

Iterator::Iterator(Iterator &&other)
    : _kernel{other._kernel}, _iterVars{std::move(other._iterVars)}, _isCopy{other._isCopy} {}

Iterator::~Iterator() {
    if (!_isCopy) {
        for (int i = 0; i < _iterVars.size(); ++i) {
            _kernel.endfor();
        }
    }
}

Iterator Iterator::reverse() & {
    // We have been called from a named object, we don't want to change the original so
    // we make a clone and return that one
    Iterator clone(*this);
    for (auto &iv : clone._iterVars) {
        iv.reverse();
    }
    return clone;
}

Iterator Iterator::reverse() && {
    // We have been called from a temporary, this could be the one when the loop is created
    // so if we clone it the for loop will be destroyed immediately when the temporary goes away.
    // In this case we move it so that the temporary destructor will do nothing.
    for (auto &iv : _iterVars) {
        iv.reverse();
    }
    return std::move(*this);
}

Iterator Iterator::operator/(int divisor) {
    assert(_iterVars.size() == 1 && "div can be applied only to single iterators");
    Iterator clone(*this);
    clone._iterVars.back().setDivisor(divisor);
    return clone;
}

Iterator Iterator::operator%(int modulo) {
    assert(_iterVars.size() == 1 && "mod can be applied only to single iterators");
    Iterator clone(*this);
    clone._iterVars.back().setModulo(modulo);
    return clone;
}

//
// Dimension manipulation utilities
//

static void partitionByIndexParity1D(LData &data) {
    Shape shape = data.shape();
    int rank = shape.size();
    assert(rank >= 1 && "Data must have at least 1 dimensions");
    assert(sizeofType(data.elementType()) <= 2 && "Element size must be 1 or 2 bytes");
    Shape subShape(&shape[rank - 1], &shape[rank]);

    // Check the last dim is dense
    assert(denseElementCount(subShape) > 0 && "Not dense inner dimension");
    int w = subShape[0].count;
    // To be verified if the below assert is really needed
    assert(w % 2 == 0 && "Last dimension must be even for partitioning");

    shape.pop_back();
    shape.push_back({(w / 2), 1});
    shape.push_back({2, (w / 2)});

    // Update data shape
    data.setShape(shape);
}

static void partitionByIndexParity2D(LData &data) {
    Shape shape = data.shape();
    int rank = shape.size();
    assert(rank >= 2 && "Data must have at least 2 dimensions");
    assert(sizeofType(data.elementType()) <= 2 && "Element size must be 1 or 2 bytes");
    Shape subShape(&shape[rank - 2], &shape[rank]);

    // Check the last two dims are dense
    // To be verified if subShape[0] really needs to be dense or we can somehow handle a stride
    assert(denseElementCount(subShape) > 0 && "Not dense inner dimension");
    // To be verified if the below assert is really needed
    int h = subShape[0].count;
    int w = subShape[1].count;
    assert(h % 2 == 0 && "Height must be even for partitioning");
    assert(w % 2 == 0 && "Width must be even for partitioning");
    int subFrameSize = (h * w) / 4;

    shape.pop_back();
    shape.pop_back();
    // Note: use normal div here instead of div_ceil, as in the original ndl-based implementation
    shape.push_back({(h / 2), (w / 2)});
    shape.push_back({2, (subFrameSize * 2)});
    shape.push_back({(w / 2), 1});
    shape.push_back({2, subFrameSize});

    // Update data shape
    data.setShape(shape);
}

// Return the number of dense dimensions at the innermost side of the data
static int denseDims(const LData &data) {
    int denseCnt = 0;
    // TODO: we can do better
    while (denseCnt < data.shape().size() && denseElementCount(data.shape(), denseCnt + 1) > 0) {
        denseCnt++;
    }
    return denseCnt;
}

// Return the number of broadcast dimensions at the innermost side of the shape
static int broadcastDims(const Shape &shape) {
    int broadcastCnt = 0;
    while (broadcastCnt < shape.size() &&
           shape[shape.size() - 1 - broadcastCnt].stride.intVal.value_or(-1) == 0) {
        broadcastCnt++;
    }
    return broadcastCnt;
}

static void fuse(LData &data, int count) {
    assert(count >= 0);
    if (count == 0) {
        // Fuse means replacing count dimensions with 1 single dimension.
        // If count is 0 this actually means we have to add one dimension.
        data.getShape().push_back(1);
        return;
    }
    int fused = 1;
    for (; (count < 0 || fused < count) && (data.denseDims() >= 2 || data.broadcastDims() >= 2);
         fused++) {
        // Merge last two dimensions
        int rank = data.shape().size();
        data.getShape()[rank - 2].count *= data.getShape().back().count;
        data.getShape()[rank - 2].stride = data.getShape().back().stride;
        data.getShape().pop_back();
    }
    assert(fused >= count && "Could not fuse the requested number of dimensions");
}

static void vectorize(LData &data, int vectorSize, int vectorStride) {
    assert(vectorSize > 0 && "Vector size must be positive");
    bool isBroadcast = broadcastDims(data.shape()) > 0;
    if (data.denseDims() == 0 && !isBroadcast) {
        // This is a scalar tensor or a tensor where even the innermost dimension is not dense
        // Add a placeholder dense dimension of size 1 to be able to vectorize
        data.getShape().push_back(ShapeItem{1});
    }
    if (vectorStride <= 0) {
        vectorStride = vectorSize;
    }

    // Remove dimension to vectorize
    auto shape = data.shape();
    int rank = shape.size();
    int itemCount = shape.back().count;
    shape.pop_back();

    // Append new vectorized dimensions.
    // Use the 'Main' tag for the count dimension to indicate it's the main vectorized dimension.
    // The exception is if this tensor has been padded, in which case the Main tag is already used
    // on that dimension to control the padding.
    // If itemCount <= vectorSize create one single vector of that size (this optimization is not
    // done if the vectorSize != vectorStride, this is needed for convolution with frame size
    // exactly equal to vectorSize because in that case we have to respect the vectorStride to
    // take into account padding).
    // If the dimension is broadcasted, we keep stride 0 for both the vector and the item dimensions
    int vectCount = div_ceil(itemCount, vectorStride);
    auto tag = data.unpaddedDimCount() < 0 ? ShapeItem::Tag::Main : ShapeItem::Tag::None;
    shape.push_back(ShapeItem{vectCount, isBroadcast ? 0 : vectorStride, tag});
    shape.push_back(ShapeItem{
        vectCount > 1 || vectorSize != vectorStride ? vectorSize : itemCount, isBroadcast ? 0 : 1
    });

    // Set the stride of the previous dim (if any) if it doesn't have a stride yet
    if (rank > 1 && !shape[rank - 1].stride.hasVal()) {
        shape[rank - 1].stride = Stride{isBroadcast ? 1 : itemCount};
    }

    data.setShape(shape);
}

static void subviewDim(LData &data, int dimIndex, int offset, int count) {
    auto shape = data.shape();
    int rank = shape.size();
    assert(dimIndex >= 0 && dimIndex < rank && "Dimension index out of range");
    if (!(count > 0 && offset >= 0 && offset + count <= shape[dimIndex].count)) {
        llvm::errs() << "Subview out of range: dimIndex=" << dimIndex << ", offset=" << offset
                     << ", count=" << count << ", dimSize=" << shape[dimIndex].count << "\n";
        assert(false && "Subview out of range");
    }
    auto stride = computeStride(shape, dimIndex);
    assert(!stride.exprVal.has_value() && "Cannot subview dimension with expr stride");
    int intStride = stride.intVal.value();

    // Adjust dimension & offset
    int itemCountInDim = shape[dimIndex].count;
    data.setOffset(data.offset() + offset * intStride);
    shape[dimIndex].count = count;

    // Set the stride of the previous dim (if any) if it doesn't have a stride yet
    if (dimIndex > 1 && !shape[dimIndex - 1].stride.hasVal()) {
        shape[dimIndex - 1].stride = Stride{itemCountInDim};
    }

    data.setShape(shape);
}

static void
reshapeDim(LData &data, int dimIndex, const std::vector<int> &sizes, bool allowNonMultiple) {
    int rank = data.shape().size();
    assert(dimIndex < rank && "Invalid dimension to reshape");

    // Check the total number of elements in sizes[] corresponds to that in the dimension to reshape
    int itemCount = 1;
    for (auto size : sizes) {
        assert((size > 0 || (size == -1 && itemCount > 0)) && "Sizes must be positive or -1");
        itemCount *= size;
    }
    int implicitDimSize = 0;
    if (itemCount < 0) {
        // Deduce implicit dimension
        itemCount = -itemCount;
        if (data.dim(dimIndex) % itemCount != 0 && !allowNonMultiple) {
            llvm::errs() << "Reshape size mismatch: dimension " << dimIndex << " size "
                         << data.dim(dimIndex) << " not multiple of " << itemCount << "\n";
            assert(false && "Reshape size mismatch");
        }
        implicitDimSize = div_ceil(data.dim(dimIndex), itemCount);
        itemCount *= implicitDimSize;
    }
    else if (!allowNonMultiple && itemCount != data.dim(dimIndex)) {
        llvm::errs() << "Reshape size mismatch: dimension " << dimIndex << " has size "
                     << data.dim(dimIndex) << " but reshape sizes have total size " << itemCount
                     << "\n";
        assert(false && "Reshape size mismatch");
    }
    if (dimIndex > 0 && !data.shape()[dimIndex - 1].stride.hasVal() &&
        itemCount != data.dim(dimIndex)) {
        // Upper dimension is using natural stride but we just changed the number of items
        // so we now have to specify the stride explicitely
        data.getShape()[dimIndex - 1].stride = computeStride(data.shape(), dimIndex - 1);
    }

    // Remove dimension to reshape
    auto shape = data.shape();
    ShapeItem reshapedItem = shape[dimIndex];
    shape.erase(shape.begin() + dimIndex, shape.begin() + dimIndex + 1);

    // Append new reshaped dimensions
    for (auto it = sizes.rbegin(); it != sizes.rend(); ++it) {
        reshapedItem.count = *it > 0 ? *it : implicitDimSize;
        shape.insert(shape.begin() + dimIndex, reshapedItem);
        // Use natural stride for next dimensions
        reshapedItem.stride = reshapedItem.stride.intVal.has_value()
                                  ? Stride(reshapedItem.stride.intVal.value() * reshapedItem.count)
                                  : Stride{};
    }

    data.setShape(shape);
}

AffineExpr startAddressDistance(MLIRContext *ctx, Value first, Value second) {
    int64_t offsetDiff = getMemRefTypeOffsetBytes(cast<MemRefType>(second.getType())) -
                         getMemRefTypeOffsetBytes(cast<MemRefType>(first.getType()));
    return getAffineDimExpr(1, ctx) - getAffineDimExpr(0, ctx) + offsetDiff;
}

GLData stack(OpBuilder &builder, const LData &first, LData &second, int axis) {
    if (first.shape() != second.shape() || first.offset() != second.offset()) {
        return GLData::stack(first, second, axis);
    }
    return LData::stack(builder, first, second, axis);
}

} // namespace mlir::syna::torq
