// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir::syna {

namespace torq {

class Slice;
struct SlicePrivate;
class Iterator;
enum class NdlSyncMode;

// A stride can be specified as either a constant value or an affine expression.
// Constant strides and offsets always represent items (as in memrefs).
// Affine expression represent bytes.
struct Stride {
    Stride() {}
    Stride(const Stride &) = default;
    Stride &operator=(const Stride &) = default;
    Stride(int64_t stride) : intVal(int(stride)) {}
    Stride(AffineExpr stride) : exprVal(stride) {}
    bool hasVal() const { return intVal.has_value() || exprVal.has_value(); }
    bool operator==(const Stride &other) const {
        return intVal == other.intVal && exprVal == other.exprVal;
    }

    std::optional<int> intVal{};
    std::optional<AffineExpr> exprVal{};
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Stride &shape);

// ShapeItem represents a dimension of a tensor in terms of its size and optional stride
struct ShapeItem {
    enum class Tag {
        None,
        Main,       // Main (vectorized) data dimension
        KernelRows, // Dimension associated to kernel row index
        KernelCols  // Dimension associated to kernel column index
    };
    ShapeItem(int64_t count) : count(int(count)) {}
    ShapeItem(int64_t count, Stride stride, Tag tag = Tag::None)
        : count(int(count)), stride(stride), tag(tag) {}
    ShapeItem(const ShapeItem &) = default;
    ShapeItem &operator=(const ShapeItem &) = default;
    bool operator==(const ShapeItem &other) const {
        return count == other.count && stride == other.stride && tag == other.tag;
    }

    int count;
    Stride stride;
    // Tag is only used in input LData to support automatic data padding in convolutions
    Tag tag{Tag::None};
};

// Dimensions and strides of a tensor
class Shape : public std::vector<ShapeItem> {
  public:
    using std::vector<ShapeItem>::vector;
};

llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Shape &shape);

// Index of a tensor dimension, e.g. a loop variable or a constant index
class IterVar {
    enum { ConstIndex = -1, AllItems = -2 }; // Special values for iterId
  public:
    // Create from a constant index. We can make this explicit if needed.
    IterVar(int constIndex) : _iterId(ConstIndex), _constIndex{constIndex} {}

    // Refer to all items in this dimension, equivalent to mat[:] in numpy
    // str must be ":"
    IterVar(const char *str) : _iterId(AllItems) { assert(strcmp(str, ":") == 0); }

    // Create from a loop id. Internal usage only.
    IterVar(int iterId, const SlicePrivate &) : _iterId(iterId) {}

    int iterId() const { return _iterId; }

    void reverse() { _reverse = !_reverse; }
    void setDivisor(int divisor) { _divisor = divisor; }
    void setModulo(int modulo) { _modulo = modulo; }

    bool isReverse() const { return _reverse; }
    int divisor() const { return _divisor; }
    int modulo() const { return _modulo; }
    bool isConstIndex() const { return _iterId == ConstIndex; }
    int constIndex() const {
        assert(isConstIndex());
        return _constIndex;
    }
    bool isAllItems() const { return _iterId == AllItems; }

  private:
    int _iterId;

    // If reverse go backward from last element to the first
    bool _reverse{};

    // Division mode. The actual count for the NDL dim is computed by dividing the
    // corresponding loop count by _divisor.
    int _divisor{0};

    // Modulo mode. An additional dim with count of _modulo is added to the corresponding NDL dim.
    int _modulo{0};

    // Support indexing a dimension with a constant index
    int _constIndex{0};
};

// Indexes of a tensor
using Indexes = std::vector<IterVar>;
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const IterVar &iv);
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Indexes &indexes);

// Data types for tensor elements
enum class DType {
    none,
    uint8,
    uint16,
    uint32,
    int8,
    int16,
    int32,
    bf16,
    fp32,
    // Packed types, can't be directly used for computation
    int8x4,
    int16x2,
    bf16x2,
    // Compressed types, can't be directly used for computation
    uint1,
    uint2,
    uint4,
    uint6,
    int1,
    int2,
    int4,
    int6,
    nf4,
    fp4,
    fp8e4m3fn,
    fp8e5m2
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const DType dtype);

// Dimension indicators for vectorized data
struct Vectorized {
    enum {
        Vectors = -2, // The data vectors
        Elements = -1 // The data elements
    };
};

// Dimension indicators for NCHW data, quite common
struct NCHW {
    enum { N, C, H, W };
};

// Dimension indicators for NHWC data
struct NHWC {
    enum { N, H, W, C };
};

// Dimension structure for Height and Width
struct HWDim {
    HWDim() = default;
    HWDim(int h, int w) : h(h), w(w) {}
    int h{};
    int w{};
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const HWDim &shape);

// Dimension structure for Left, Right, Top, Bottom
// Can be used for 2D kernel size and padding specification
struct LRTBDim {
    enum { Left = 0, Right = 1, Top = 2, Bottom = 3 };
    LRTBDim() = default;
    LRTBDim(::llvm::ArrayRef<int64_t> lrtb);

    // Create symmetric border from kernel h,w size
    static LRTBDim symmetric(const HWDim &dim);

    int left{};
    int right{};
    int top{};
    int bottom{};
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const LRTBDim &shape);

// Represent a data tensor in memory
// Data is defined by a shape, and it is possible to access a subset of it using indexes.
// For example the following represents a 4D tensor with 16 channels:
//  auto tensor = Data({1,16,3,3});
// We can access a channel of the tensor using: tensor[n][c] where "n" and "c" are IterVar
// Only IterVar can be used as indexes, constants and other integers are not allowed.
class Data {
  public:
    // Create a data tensor representation with the given shape and element type
    Data(Data &&) = default;
    Data(const Data &) = default;
    Data &operator=(const Data &) = default;

    // Get data shape
    const Shape &shape() const;

    // Get i-th dimension of the shape, equivalent to shape()[i].count
    // if i is negative it is intended relative to the end of the shape as numpy
    int dim(int i) const;

    // Get all the dimensions of the shape
    std::vector<int> dims() const;

    // Get dimensions of the shape in the range [begin, end)
    // If begin or end is negative it is intended relative to the end of the shape as numpy
    // eg if shape is {1,3,16,8} and begin=1, end=-1 will return {3,16}
    std::vector<int> dims(int begin, int end) const;

    // Get R/W data shape
    Shape &getShape();

    // Set data shape
    void setShape(const Shape &shape);

    // Get data element type
    DType elementType() const;

    // Set data element type
    // Low-level operation, no actual data conversion or adjustment is performed, use responsibly
    // Note: use bitCast() to change the type of an existing tensor while preserving the content
    void setElementType(DType elType);

    // Change the data type of the tensor.
    // Provide a different view of the tensor data by reinterpreting the binary representation
    // as elements of the new type, no actual data conversion is performed (similar to C++ bit_cast)
    // The number of elements in the last dimension and all strides are adjusted accordingly.
    // asserts if the last dimension does not have a size multiple of the new type size.
    // asserts if any stride is not multiple of the new type size.
    // for scalar tensors or with non-dense last dim, newType size must be == current type size.
    Data &bitCast(DType newType);

    // Get current indexes
    const Indexes &indexes() const;

    // Return the shape of the indexed sub-block of the data tensor
    // so if t has shape {1,3,16,8} and ix = {i, j} will return a shape of {16,8}
    Shape subShape() const;

    // Return data name
    const std::string &name() const;

    // Return data offset (in items)
    int offset() const;
    void setOffset(int offset);

  protected:
    Data(const std::string &, const Shape &, DType, int offset);
    Data(const std::string &, const Shape &, const Indexes &ix, DType, int offs);
    Data(const std::string &, const Shape &, const Indexes &ix, DType, int offs, IterVar);
    Data(const std::string &, const Shape &, const Indexes &ix, DType, int offs, const Indexes &);
    // Normalize an index to be non-negative and relative to the end of the shape if negative
    int normalizeIndex(int i, bool iCanBeRank = false) const;

  private:
    std::string _name;
    Shape _shape{};
    Indexes _ix{};
    DType _elementType;
    int _offset;
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Data &shape);

// Wrapper to create different types of Data
template <class T> class DataT : public Data {
  public:
    using Data::Data;
    DataT(const Shape &shape, DType elementType) : Data(T::name(), shape, elementType, 0) {}
    DataT(const Shape &shape, DType elementType, int offset)
        : Data(T::name(), shape, elementType, offset) {}
    T operator[](IterVar index) const {
        return T(T::name(), shape(), indexes(), elementType(), offset(), index);
    }
    T operator[](const Indexes &ixs) const {
        return T(T::name(), shape(), indexes(), elementType(), offset(), ixs);
    }
};

// Data in LRAM
class LData : public DataT<LData> {
    using DataT::DataT;
    LData(const MemRefType &type);

  public:
    LData(const Shape &shape, DType elementType) : DataT(shape, elementType) {}
    LData(const Shape &shape, DType elementType, int offs) : DataT(shape, elementType, offs) {}
    LData(const Value value);
    static std::string name() { return "LData"; }

    LData operator[](IterVar index) const {
        LData subData = DataT<LData>::operator[](index);
        subData._d = _d;
        return subData;
    }
    LData operator[](const Indexes &ixs) const {
        LData subData = DataT<LData>::operator[](ixs);
        subData._d = _d;
        return subData;
    }

    // Dimension manipulation methods

    // Return the number of contiguous dense dimensions at the end of the data shape
    int denseDims() const;

    // Return the number of contiguous broadcast (0-strided) dimensions at the end of the data shape
    int broadcastDims() const;

    // Fuse count dimensions at the end of the data shape into a single dimension.
    // The dimensions must be all dense or all broadcast (0-strided)
    // Asserts if rank < count or some of the dimensions could not be fused.
    LData &fuse(int count);

    // Same as fuse(n) but with explicitly specified dimensions
    // The dimensions must be the last ones in the shape and all dense or all broadcast (0-strided)
    LData &fuse(const std::vector<int> &dims);

    // Vectorize the last dimension into vectors of the specified size and stride.
    // The last dimension must be dense.
    // If the number of elements is not multiple of vectorStride the last vector
    // will actually go beyond the end of the data shape so this must not be used on output tensors.
    // In any case the stride of the dimension above is kept to the actual element count.
    // If vectorStride is not specified it is assumed to be the same as vectorSize
    // Example:
    // data shape: {1, 16, 5, 5}, vectorSize: 4, dims: {2, 3}
    // resulting shape: {1, {16,stride:25}, 7, 4}
    LData &vectorize(int vectorSize, int vectorStride = 0);

    // Create a sub-view of the specified dimension.
    // if dimIndex is negative it is intended relative to the end as numpy
    LData &subviewDim(int dimIndex, int offset, int count);

    // Reshape the specified dimension.
    // dimIndex: index of the dimension to reshape (if negative it is intended relative to the end)
    // newDims: new dimensions that will replace the specified one, if one of them is -1
    // its size is inferred from the size of the original dimension and the other new dimensions
    // asserts if the product of the new dimensions is not equal to the size of the original one
    LData &reshapeDim(int dimIndex, const std::vector<int> &newDims);

    // Same as reshapeDim() but don't assert if size changes.
    // In this case the stride of the dimension above (if any) is kept to the previous element count
    // Should never be applied to output tensors as their size might go beyond the allocated memory
    LData &forceReshapeDim(int dimIndex, const std::vector<int> &newDims);

    // Same as forceReshapeDim() but if the resulting shape is larger than the original one
    // the additional data will be read as padValue by IRam::load().
    // For example in a tensor of shape [17, 64] reshaped to [5, 4, 64] the last 3 vectors will be
    // loaded as padValue.
    // Can only be applied once and only to input tensors.
    LData &padReshapeDim(int dimIndex, const std::vector<int> &newDims, int padValue);

    // Insert a new dimension at the specified index (negative is intended relative to the end)
    LData &insertDim(int dimIndex, const ShapeItem &item);

    // Erase the dimension at the specified index (negative is intended relative to the end)
    LData &eraseDim(int dimIndex);

    // Move a dimension from fromDimIndex to toDimIndex (negative is intended relative to the end)
    // the 'toDimIndex' is the index after removing the dimension at 'fromDimIndex'
    LData &moveDim(int fromDimIndex, int toDimIndex);

    // Broadcast dimensions to match the shape of 'other' data
    // The current shape must have the same rank as 'other' or be a scalar or 1D tensor with 1 value
    // All dimensions with size 1 are expanded to match the corresponding dimension in 'other'
    // but with stride 0, so that no data duplication occours.
    // If numDims >= 0, only the first numDims dimensions are broadcast.
    // Asserts if the shapes are not compatible for broadcasting
    LData &broadcastAs(const LData &other, int numDims = -1);

    // Change the data type of the tensor.
    // See: Data::bitCast.
    LData &bitCast(DType newType);

    // Reorganize the last dimension into two sub-blocks containing elements
    // with even and odd indexes respectively
    LData &partitionByIndexParity1D();

    // Reorganize the last two dimensions into 4 quadrants containing elements
    // with even-even, even-odd, odd-even and odd-odd indexes respectively
    LData &partitionByIndexParity2D();

    // Get the MLIR Value associated to this data (if any)
    Value value() const { return _d.value; }

    // Get the symbols used in the strides of this data (if any)
    mlir::ValueRange symbols() const { return _d.symbols; }

    // Get unpadded dim count
    int unpaddedDimCount() const { return _d.unpaddedDimCount; }

    // Get the padding value used for this data (if any)
    int padValue() const { return _d.padValue; }

    // Join two data tensors along a new axis. Same as numpy.stack
    // The axis parameter specifies the index of the new axis in the dimensions of the result.
    // The operation is virtual in the sense that no data is actually moved
    // The two tensors must have the same data type, offset, dimensions AND strides
    // For more flexibility, consider using the torq::stack() function which returns a GLData.
    static LData stack(OpBuilder &, const LData &first, const LData &second, int axis = 0);

  private:
    struct {
        // MLIR Value (if any) associated to this data
        Value value{};

        // MLIR Values used in expressions associated to this data (if any)
        std::vector<Value> symbols;

        // Number of items in the original dimension before padReshapeDim
        int unpaddedDimCount{-1};

        // Padding value used for this data (if any)
        int padValue{0};
    } _d;
};

// A GLData provides a more generalized data representation than a standard LData can support.
// It can represent a stack of two LData tensors with different strides.
// There is no manipulation possible, we can only get the tensor dimensions and access the elements.
// Loading of GLData tensors is only suppported by IRam.
class GLData : private DataT<GLData> {
    using DataT::DataT;

  public:
    // How the two parts are combined
    enum class Mode { none, stack };

    // Constructors
    GLData(const LData &first);
    static std::string name() { return "GLData"; }

    // Operators and methods have the same behaviour as in LData
    using DataT<GLData>::dim;
    using DataT<GLData>::dims;
    using DataT<GLData>::elementType;
    using DataT<GLData>::indexes;
    using DataT<GLData>::shape;
    GLData operator[](IterVar index) const;
    GLData operator[](const Indexes &ixs) const;

    // Access the individual LData tensors.
    // It's always guaranteed to contain at least one element.
    const std::vector<LData> &ldata() const { return _ldata; }

    // Index of the dimension which is composed of multiple parts
    int composedDimIx() const { return _dimIx; }

    // Get the composition mode
    Mode mode() const { return _mode; }

    // Join two data tensors along a new axis. Same as numpy.stack
    // The axis parameter specifies the index of the new axis in the dimensions of the result.
    // The operation is virtual in the sense that no data is actually moved
    // The two tensors must have the same data type and dimensions. Offset and strides may differ.
    static GLData stack(const LData &first, const LData &second, int axis = 0);

  private:
    // The actual data parts composing the virtual tensor
    // This is guaranteed to contain at least one element
    std::vector<LData> _ldata;

    // Index of the dimension which is composed of multiple parts
    int _dimIx{-1};

    // Composition mode
    Mode _mode{Mode::none};
};

// Data in IRAM
class IData : public DataT<IData> {
    using DataT::DataT;
    IData(const Shape &shape, DType elementType, int offs) = delete;

  public:
    static std::string name() { return "IData"; }

    // Repeat the data along the last dimension count times (similar to numpy.repeat)
    // Only supported for element type of size 1 byte and count of 1, 2 or 4.
    // eg: repeat(2) applied to an idata containing [11, 22, 33] produces [11, 11, 22, 22, 33, 33]
    // For other data types and counts consider using WData::repeat instead, which is more flexible.
    IData &repeat(int count);

    // Get the repeat count
    int getRepeat() const { return _repeat; }

    // Change the data type of the tensor.
    // See: Data::bitCast.
    IData &bitCast(DType newType);

  private:
    int _repeat = 1;
};

// Data in WRAM
class WData : public DataT<WData> {
    using DataT::DataT;
    WData(const Shape &shape, DType elementType, int offs) = delete;

  public:
    static std::string name() { return "WData"; }

    // Repeat the data along the last dimension count times
    // If the last dimension contains one single value count can be any value up to the size of wram
    // If the last dimension contains multiple values count can only be 1, 2 or 4.
    WData &repeat(int count);

    // Get the repeat count
    int getRepeat() const { return _repeat; }

  private:
    int _repeat = 1;
};

// Data in BRAM
class BData : public DataT<BData> {
    using DataT::DataT;
    BData(const Shape &shape, DType elementType, int offs) = delete;

  public:
    static std::string name() { return "BData"; }

    // It's not possible to index BData (not supported by HW)
    BData operator[](IterVar index) const = delete;
    BData operator[](const Indexes &ixs) const = delete;
};

// Data in PRAM
// Nodiscard to ensure results from computations are not discarded since PData must normally
// be declared outside the loop where it can be computed
class [[nodiscard]] PData : public DataT<PData> {
    using DataT::DataT;
    PData(const Shape &shape, DType elementType, int offs) = delete;

  public:
    PData() : DataT(Shape{}, DType::none) {}
    static std::string name() { return "PData"; }

    // PData can be a 2D or 3D tensor. It is already vectorized correctly for the ACT processing.
    // If 3D the Outer dimension represents multiple groups (eg from outer products).
    enum { Outer = -3, Vectors = -2, Elements = -1 };
};

// Output data
class QData : public DataT<QData> {
    using DataT::DataT;
    QData(const Shape &shape, DType elementType, int offs) = delete;

  public:
    static std::string name() { return "QData"; }
};

// Represents a logical component of the Slice
class SliceComponent {
  public:
    SliceComponent(SlicePrivate *priv) : d{priv} {}

  protected:
    SlicePrivate *d;
};

// Slice RAM
class SliceRam : public SliceComponent {
    using SliceComponent::SliceComponent;

  public:
    virtual const char *name() const = 0;
    virtual int size() const = 0;
    virtual ~SliceRam() = default;
};

// Input RAM
class IRam : public SliceRam {
    using SliceRam::SliceRam;

  public:
    // Load the IRAM with (input) data.
    // Data can be the following:
    // - a scalar
    // - a 1D row containing up to iram.size()/elementSize/4 elements
    // - a 2D tensor of up to 4 rows, each containing up to iram.size()/elementSize/4 elements
    //   Best efficiency (1cycle load) for row size up to iWidth(elementType)/PowerOf2Ceil(rowCount)
    // - a 3D tensor of up to 4 groups of up to 4 rows each.
    //   Each row can contain up to iram.size()/elementSize/4/PowerOf2Ceil(rowCount) elements
    // The overall size of the tensor must fit iram.size()
    IData load(const LData &data);

    // Load the rows of a table selected by indices (gather).
    // table: {rows, row elements}, dense, integer; index i selects row i.
    // indices: 1, 2 or 4 integer indices, >= 0.
    // A row can be up to 64 bytes with 1 index. With 2 or 4 indices, the rows can be up to 4 bytes
    // in all (e.g. 4 int8 or 2 int16 rows of one element).
    // return: one IData row per index, padded to the same size.
    IData loadIndexed(const LData &table, const LData &indices);

    // Load the IRAM with generalized (input) data.
    // Support has limitations and is only applicable in specific scenarios:
    // - for stacked data with different strides the stacked dimension can only be used inside
    //   an accumulation loop
    IData load(const GLData &data);

    // Max number of rows load() can read in one transfer (gather)
    int gather() const;

    const char *name() const override;
    int size() const override;
};

// Weight RAM
class WRam : public SliceRam {
    using SliceRam::SliceRam;
    WData load(const LData &data, DType type, bool transpose);

  public:
    // Load the WRAM with (weights) data
    // Weight type fp32 is not supported.
    // Optionally the data can be converted to the specified type (int8, uint8 or bf16)
    // If type not specified, compressed data are automatically expanded to be compatible with
    // the input type (eg bf16 if input is bf16, int8 if input is int) or to its default
    // uncompressed type if the input not used.
    // data can have any rank as long as its inner dimensions are dense and it fits wram.size()
    // Innermost dim can be a brodacast (stride-0) dimension, in this case only one item is loaded
    // from LRAM and the broadcast is materialized later in the ALU.
    WData load(const LData &data, DType type = DType::none);

    // Same as load() but transposes the data tensor
    // Only rank-2 with dense inner dimension supported, asserts otherwise
    // data[0] must <= transposeHeight() and data[1] must be <= transposeWidth()
    // Optimally efficient only for data[0] == 1 and data[0] == transposeHeight()
    WData transpose(const LData &data, DType type = DType::none);

    // The maximum height (number of rows) supported by transpose operation
    int transposeHeight() const;

    // The maximum width (number of columns) supported by transpose operation for the given type
    // If type not specified it will be assumed to be the type inferred by iWidth()
    int transposeWidth(DType type = DType::none) const;

    // The optimal transpose width for the given row size and type
    // If type not specified it will be assumed to be the type inferred by iWidth()
    // The returned width is the value that allows to cover rowSize in the minimum number of steps
    // If exactFit is true the returned width will exactly cover rowSize, otherwise the chunks
    // may cover more than rowSize
    int optimalTransposeWidth(int rowSize, bool exactFit, DType type = DType::none) const;

    const char *name() const override;
    int size() const override;
};

// Bias & Scale RAM
class BRam : public SliceRam {
    using SliceRam::SliceRam;

  public:
    // Load the BRAM with bias and scale.
    // data can have any rank >= 1 as long as it is dense and fits bram.size()
    // For integer computations the last dim must be 2, where the first element contains the bias
    // and the second element the scale.
    // For floating point computations the last dim must be 1 (bias only, scale not supported)
    BData load(const LData &data);

    // Max number of bias/scale pairs that can fit
    int width() const;

    const char *name() const override;
    int size() const override;
};

// Arithmetic Logic Unit
class Alu : SliceComponent {
    using SliceComponent::SliceComponent;

  public:
    // How the accumulation loop combines each value x (the input, or the product with the weight)
    // with the partial p computed by the previous iterations.
    // Comparisons and logical operations give 0 (false) or 1 (true); logical operations treat any
    // non-zero x as true.
    enum class Mode {
        acc,        // p + x
        mul,        // p * x, bf16 data only
        max,        // max(p, x)
        min,        // min(p, x)
        argMax,     // Index of the iteration with the largest x (see accumulate())
        argMin,     // Index of the iteration with the smallest x (see accumulate())
        gt,         // x0 > x1, over a loop of 2 iterations
        ge,         // x0 >= x1, over a loop of 2 iterations
        eq,         // x0 == x1, over a loop of 2 iterations
        logicalOr,  // p || x
        logicalAnd, // p && x
        logicalXor, // p != x (as booleans)
        logicalNot, // !x, over a loop of 1 iteration
        bitOr,      // p | x
        bitAnd,     // p & x
        bitXor,     // p ^ x
        bitNot,     // ~x, over a loop of 1 iteration
        select,     // weight ? x0 : x1, over a loop of 2 iterations
                    // (elementwiseProductAccumulate() only); weight must be 0 or 1, other
                    // values give an undefined result
    };

    // Load input data to PRam.
    // Shape can be {} or {N} or {M, N} or {L, M, N}
    // N can be any value up to act.width(iType)
    // idata: input tensor data in iram
    // return: pram data with the same dims and type int32 for integer inputs, same iType otherwise
    PData load(const IData &idata);

    // Load and transpose input data to PRam
    // Transposition occours on a block of [32, N] where N is 32 for int8 and 16 for int16.
    // Input data must be {4,2,N} and the instruction must be repeated 4 times to fill a full PRam.
    // idata: input tensor data in iram
    // return: pram data of shape {16,16}:int32
    PData transpose(const IData &idata);

    // Load weight data of shape {N} to PRam
    // N can be any value up to act.width(wType)
    // wdata: weight tensor data in wram
    // return: pram data of shape {N}:pType
    // where pType is int32 for integer weight, wType for float weight
    // If wdata is broadcast (stride is 0), all the items will be materialized in PData,
    // that is loading a wdata of shape {N:0} will produce a PData of shape {N:1}. This feature
    // is not available with load(const IData&)
    PData load(const WData &wdata);

    // Accumulate an input of shape {N}
    // N can be any value up to act.width(iType)
    // idata: input tensor data in iram
    // acc: accumulate operation (accumulate with Mode::bitOr is equivalent to load())
    // With argMax (argMin), the result is the index of the iteration of the accumulation loop that
    // gave the largest (smallest) value, the first one if several are equal. Up to 32768
    // iterations.
    // return: pram data of shape {ceil(N/act::width), act::width}:pType
    // where pType is int32 for integer input or comparisons (gt, ge, eq, argMax, argMin),
    // iType for float input
    // if N < act::width the result will be {1, N}:pType
    PData accumulate(const IData &idata, Mode acc = Mode::acc);

    // Multiply an input of shape {N} with a scalar weight (or vector of shape {1}) and accumulate
    // N can be any value up to iWidth(iType, wType)
    // idata: input tensor data in iram (A scalar is also accepted)
    // wdata: weight tensor data in wram
    // acc: accumulate operation
    // return: pram data of shape {ceil(N/act::width), act::width}:pType
    // where pType is int32 for integer input, fp32 for float input
    // if N < act::width the result will be {1, N}:pType
    PData scalarProductAccumulate(const IData &idata, const WData &wdata, Mode acc = Mode::acc);

    // Like scalarProductAccumulate but the input must be [M,N] and the weight a vector of shape [M]
    // the scalarProductAccumulate is performed for each of the M input rows producing an output
    // of shape [M, ceil(N/act::width), act::width]
    PData
    multiScalarProductAccumulate(const IData &idata, const WData &wdata, Mode acc = Mode::acc);

    // Outer product of an input of shape {N} with a weight vector of shape {M} and accumulate
    // N can be up to iWidth(iType, wType, M) (A scalar is also accepted for both input and weight)
    // idata: input tensor data in iram
    // wdata: weight tensor data in wram
    // acc: accumulate operation
    // return: pram data of shape {M, ceil(N/act::width), act::width}:pType
    // where pType is int32 for integer input, fp32 for float input
    PData outerProductAccumulate(const IData &idata, const WData &wdata, Mode acc = Mode::acc);

    // Multiply an input of shape {N} with a weight vector of shape {N} and accumulate
    // N can be any value up to wWidth(wType) (A scalar is also accepted for both input and weight)
    // idata: input tensor data in iram (A scalar is also accepted)
    // wdata: weight tensor data in wram  (A scalar is also accepted)
    //        a broadcast vector {N:0} is supported: its single value is used for all N inputs
    // acc: accumulate operation
    // return: pram data of shape {ceil(N/act::width), act::width}:pType
    // where pType is int32 for integer input, fp32 for float input
    // if N < act::width the result will be {1, N}:pType
    PData
    elementwiseProductAccumulate(const IData &idata, const WData &wdata, Mode acc = Mode::acc);

    // Max number of input items that can be processed in parallel for the given in and weight type
    // weightWidth if specified indicates the number of weights that will be used in outerProduct
    // Will automatically deduce the actual weight type to be used for computation
    // (can be different from wType if the weight is compressed)
    int iWidth(DType iType, DType wType = DType::none, int weightWidth = 0) const;

    // Max number of input items that can be processed in parallel for the given in type
    // when performing accumulate() followed by clamp() or rescaleClamp().
    // Must be used only in this specific case, for all other cases use iWidth() or Act::width()
    int iWidthForAccumulateClamp(DType iType, Mode accMode) const;

    // Max number of weight items that can be processed in parallel
    int wWidth(DType wType) const;

    // Max kernel width that can be handled directly by the ALU.
    // Above this threshold it is necessary to load each row multple times.
    int kerWidth() const;
};

// Activation Unit
class Act : SliceComponent {
    using SliceComponent::SliceComponent;

  public:
    // Operation that clamp() applies to each partial p before clamping it
    enum class Mode {
        identity,   // p
        abs,        // abs(p)
        neg,        // -p
        clz,        // Number of leading zero bits of p (integer partials)
        ceil,       // p rounded up to an integer value (float partials, float result)
        floor,      // p rounded down to an integer value (float partials, float result)
        intToFloat, // (float)p (integer partials)
        floatToInt, // (int)p (float partials)
    };

    // Shift applied by shift() to each value v, by its amount s
    enum class ShiftMode {
        lsl, // v << s
        lsr, // v >> s, filling with zeros
        asr, // v >> s, filling with the sign bit, rounded as set with setRoundingMode()
    };

    // Rounding of the bits dropped by a right shift: the scaling shift of rescaleClamp() and
    // ShiftMode::asr (see setRoundingMode())
    enum class Rounding {
        off,         // Drop the bits (rounds towards negative infinity)
        nearestEven, // Round to nearest, ties to even
        nearestUp,   // Round to nearest, ties towards positive infinity
    };

    // Load partials of shape {N} to QData
    // N can be up to width(iType)
    QData load(const PData &pdata);

    // Perform clamp on partials of shape {}, {N} or {1, N}
    // N can be up to width(iType)
    // clamped return: result data of shape {M}
    // M can be less than M if multiple partials are combined to compute each result value
    // In case of floating point partials clipMax and clipMin are interpreted as float values.
    QData clamp(const PData &pdata, int clipMin, int clipMax, Mode actMode = Mode::identity);

    // Perform rescaling and clamp on partials of shape {}, {N} or {1, N}
    // N can be up to width(iType)
    // return: result data of shape {M}
    // M can be less than N if multiple partials are combined to compute each result value
    //
    // In case of integer partials:
    // bdata must have shape {2}:int32 or {BS,2}:int32 where BS can be 1, 2 or 4
    // Each value i in the generated QData is computed according to the following pseudocode:
    // int32_t t0 = pdata + bdata[i % BS][0];
    // int64_t t1 = t0 * bdata[i % BS][1];
    // int64_t t2 = t1 + (1 << (shift * 4 - 1));
    // int64_t t3 = t2 >> (shift * 4);
    // int64_t t4 = t3 + zeroPoint;
    // int16_t t5 = (t4 < clipMin) ? clipMin : (t4 > clipMax) ? clipMax : t4;
    // qdata = t5;
    //
    // In case of floating point partials the rescaling is not available so
    // bdata must have shape {1}:float32 or {BS,1}:float32 where BS can be 1, 2, 4 or 8
    // Furthermore shift must be 0 and clipMax and clipMin are interpreted as float values.
    // Each value i in the generated QData is computed according to the following pseudocode:
    // float t0 = pdata + bdata[i % BS][0];
    // float t1 = (t0<clipMin) ? clipMin : (t0>clipMax) ? clipMax : t0;
    // qdata = t1;
    //
    // To apply an operation other than Mode::identity, use clamp().
    QData rescaleClamp(
        const PData &pdata, const BData &bdata, int shift, int zeroPoint, int clipMin, int clipMax
    );

    // Shift elementwise values by elementwise amounts.
    // pdata: partials of shape {2, N} and type [u]int32 or packed integers
    // The first row of the partials holds the values, the second row the shift amounts.
    // Only the 5 lower bits of an amount are used.
    // return: { N * (values per partial)} results of the unpacked type
    QData shift(const PData &pdata, ShiftMode shiftMode);

    // Set the rounding mode for the whole slice task.
    // If not set rounds to nearest, ties towards positive infinity (Rounding::nearestUp), as in
    // the rescaleClamp() pseudocode.
    void setRoundingMode(Rounding mode);

    // Max number of output items that can be computed in parallel for the given in and weight type
    // The flag biasScalePerItem indicates if a different bias/scale is required for each item
    // (in which case the width may be reduced)
    int width(DType iType, DType wType = DType::none, bool biasScalePerItem = false) const;

    // Configure the activation lookup table (LUT) for non-linear activation functions.
    // The table contains 256 i32 entries for piecewise-linear interpolation (e.g., sigmoid, swish)
    void setLUT(ArrayRef<int32_t> &lut);
};

// Create a kernel for a slice
class Slice {
    std::unique_ptr<SlicePrivate> d;

  public:
    // Create a slice kernel. Name is for debugging purposes only
    Slice(const std::string &name = {});
    Slice(Slice &&);
    ~Slice();

    // Return the name associated to the slice
    const std::string &name() const;

    // Start a for loop iterating over all the values in the range [0, count - 1]
    // returns the loop iteration variable
    IterVar forall(int count);

    // Terminate a for loop
    void endfor();

    // Create an iterator (equivalent to forall/endfor)
    Iterator iterate(int count);
    Iterator iterate(const std::vector<int> &counts);

    // Store the computed result to LRAM
    // Data types must be compatible, not necessarily the same, fp16 is compatible with float32,
    // integer types are compatible with each other.
    // QData is a vector of shape [n], output can be:
    //  - a dense vector of the same shape [n]
    //  - a scalar if QData has shape [1]
    //  - an array of shape [{g, s}, n] where g is up to Slice::scatter() (2) with dense inner dim.
    //    and s is the stride between the two inner blocks of size n (no need to be contiguous)
    //    In this case it must be s*n == alu.width() or n == 1
    //    The case n == 1 is only supported for item size <= 2
    //  - an array of shape [{n,1},{2,s}] (even-odd split mode) only supported for item size <= 2
    void store(const LData &output, const QData &data);

    // Store data to the row of a table selected by an index (scatter).
    // table: as for IRam::loadIndexed().
    // indices: 1 integer index, >= 0.
    // data: one row.
    // Needs a BRam::load() at the same loop level.
    void storeIndexed(const LData &table, const LData &indices, const QData &data);

    // Store a value to LRAM
    // output must represent a scalar or a subtensor with up to act::width() items
    // In case of a floating point scalar, value is interpreted as a float.
    // Can only be used if iram, wram and bram haven't been loaded
    void store(const LData &output, int value);

    // Append the computed result to the specified position in the output tensor.
    // The result is appended after the other results already appended at that position,
    // according to the shape and stride of the indexed subtensor.
    // In case the result data would go beyond the end of the indexed subtensor
    // the data in excess is discarded.
    // QData is a vector of shape [n], output can be:
    //  - a dense vector of any rank and size
    //  - a scalar if QData has shape [1] (TBV)
    //  - a 2-dim array of shape [{n,1},{2,s}] (even-odd split mode), s is the stride between blocks
    //  - a 4-dim array of shape [{n,1},{2,s},{m,1},{2,t}] (4-quadrants even-odd segmentation mode)
    // Example, filling a tensor of 2 channels of shape 16x3, with a result of shape 5:
    // auto out = LData({2, 16, 3}, DType::int8); // output tensor
    // auto res = QData({5}, DType::int8); // computed result to append
    // For (auto n = kernel.iterate(2))
    //   For (auto i = kernel.iterate(div_ceil(16 * 3, 5)))
    //     kernel.append(out[n], res);
    // The extra 2 elements in each channels are discarded.
    void append(const LData &output, const QData &data);

    // Append value to LRAM
    // The value is appended act::width() times to the specified position in the output tensor.
    // In case the appeend would go beyond the end of the indexed subtensor
    // the data in excess is discarded.
    // In case of a floating point output, value is interpreted as a float.
    // Can only be used if iram, wram and bram haven't been loaded.
    void append(const LData &output, int value);

    // Get max scattering supported by the slice in the store() operation
    // Scattering indicates the max number of different addresses that can be generated in parallel
    int scatter() const;

    // Configure the height and width of each output channel
    // Mandatory for convolutions
    void setOutputChannelShape(int height, int width);

    // Configure the kernel size on each side, for example a 5x5 kernel will have {2, 2, 2, 2}
    // Mandatory for convolutions
    void setKernel(const LRTBDim &lrtb);

    // Configure the input padding margin and value
    // For example a 1-pixel padding on left, right, top, bottom will have {1, 1, 1, 1}
    // Mandatory for convolutions
    void setPadding(const LRTBDim &lrtb, int padValue);

    // Configure the spatial stride for the hardware descriptor.
    // The same stride value applies to both horizontal and vertical directions.
    // Only stride=1 (default, no striding) and stride=2 are supported by the hardware.
    // Any other stride value is not supported and will trigger an assertion failure.
    void setStride(int stride);

    // Configure the stride offset for the hardware descriptor.
    // stride_offset=0: the first output pixel aligns with an even-indexed input pixel.
    // stride_offset=1: the first output pixel aligns with an odd-indexed input pixel.
    void setStrideOffset(int stride_offset);

    // Create the slice task that runs this kernel
    Operation *createOp(::mlir::OpBuilder &builder, Location loc, ValueRange symbols = {}) const;

    // Subunits, each has its own instruction set
    IRam iram;
    WRam wram;
    BRam bram;
    Alu alu;
    Act act;
};

// Helper class that calls forall in the constructor and endfor when going out of scope
class Iterator {
  public:
    Iterator(const Iterator &);
    Iterator(Iterator &&);
    Iterator &operator=(const Iterator &) = delete;
    Iterator(Slice &kernel, int count);
    Iterator(Slice &kernel, const std::vector<int> &counts);
    ~Iterator();

    // Revert the iterator direction, from last to first
    Iterator reverse() &;
    Iterator reverse() &&;

    // Divide the corresponding loop count by divisor
    // Only supported for LRAM-based iterations
    Iterator operator/(int divisor);

    // Add an additional dimension with count of divisor
    // Only supported for internal-memory-based iterations
    // To be used in combination with division mode on the same iter variable with the same value.
    // The two modes together allow to split a loop in two parts, an outer part used to load data
    // from LRam to internal memory, and an inner part to load data from internal memory to ALU.
    // The original loop count doesn't have to be multiple of the modulo.
    Iterator operator%(int divisor);

    operator bool() const { return true; }
    operator Indexes() const { return _iterVars; }
    operator int() const = delete;
    operator float() const = delete;

  private:
    Slice &_kernel;
    Indexes _iterVars;
    bool _isCopy{};
};
llvm::raw_ostream &operator<<(llvm::raw_ostream &os, const Iterator &iterator);

// This macro is just a syntactic helper to write Torq loops with iterators in a natural way eg:
// For (auto block = kernel.iterate(blockCount)) {
//
// }
// Above "block" represents an iterator that calls endfor at the end of the block
#define For if

//
// Utility functions
//

// return the DType corresponding to the given MLIR type
// none if no corresponding type exists
DType getDType(mlir::Type mlirType);

// return size in bytes of the given type
int sizeofType(DType type);

// return size in bits of the given type
int sizeofTypeBits(DType type);

// return true if the given type is an uncompressed floating point type
bool isFloat(DType type);

// return true if the given type is a compressed floating point type
bool isCompressedFloat(DType type);

// return true if the given type is an uncompressed integer type
bool isInt(DType type);

// return true if the given type is a compressed integer type
bool isCompressedInt(DType type);

// return true if the given type is an unsigned type (compressed or not)
bool isUnsigned(DType type);

// return true if the given type is compressed (can't be used directly for computation)
bool isCompressed(DType type);

// convert signed integer types to their corresponding unsigned type
// (int8 -> uint8, int16 -> uint16, int32 -> uint32). Already-unsigned
// integer types are returned unchanged. Non-integer types will assert.
DType toUnsigned(DType type);

// Convert compressed types to their corresponding uncompressed type, eg uint4 -> uint8, nf4-> fp16
// If the type was not compressed, return the type itself
DType toUncompressed(DType type);

// Return signed integer type with the given bit size
DType getIntDType(int sizeInBits);

// Return the packed version of the type if it exists
DType getPackedType(DType type);

// Return the max value for the given DType as an integer constant
int32_t maxVal(DType type);

// Return the min value for the given DType as an integer constant
int32_t minVal(DType type);

// Return true if the given type supports scale in the activation unit
bool hasScale(DType type);

// Return the number of values in each entry of the bias:scale vector for the given type
// (some types don't have scale but just bias)
int biasScaleWidth(DType type);

// Total number of elements in the shape TODO: make this a method
int elementCount(const Shape &shape);

// Return the largest exact divisor of value which is less than or equal to limit
int maxDivisor(int value, int limit);

// Returns the byte distance from the start of buffer `first` to the start of buffer `second`,
// as an affine expression of their base addresses (d0 for `first`, d1 for `second`, from
// torq_hw.get_address). The start of a memref view is its base address plus the offset of its
// layout, so views with different offsets need the offset difference too.
AffineExpr startAddressDistance(MLIRContext *ctx, Value first, Value second);

// Join two data tensors along a new axis. Same as numpy.stack
// The axis parameter specifies the index of the new axis in the dimensions of the result.
// The operation is virtual in the sense that no data is actually moved
// The two tensors must have the same data type and dimensions, possibly with different strides.
// Uses LData::stack if possible, else falls back to GLData::stack
GLData stack(OpBuilder &, const LData &first, LData &second, int axis = 0);

} // namespace torq

} // namespace mlir::syna
