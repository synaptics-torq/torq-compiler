# Block - Vectorizing Kernels with Arbitrary Dimensions on the Torq NPU: A Matrix Multiplication Case Study

## Abstract

This paper has two parts. Part I explains how to implement a matrix multiplication kernel using the Torq NPU. We will go step by step, from a classic scalar implementation to a vectorized implementation to a block-vectorized kernel.
In part II we will see how this kernel can take advantage of multiple NPU features to support input matrices with dimensions that are not multiple of the block vector size.


## Part I: Implementing Matrix Multiplication


A matrix multiplication of two matrices $\mathbf{A} \in \text{T}_A^{M \times K}$ and
$\mathbf{B} \in \text{T}_B^{K \times N}$ computes a result matrix $\mathbf{C} \in \text{T}_C^{M \times N}$
where each element is given by:

$$
C_{m,n} = \sum_{k=0}^{K-1} A_{m,k} B_{k,n},
$$

In Torq the element types ${T}_A$ and ${T}_B$ can be 8-bit or 16-bit integers or `bf16`, while
 ${T}_C$ can also be a 32-bit integer or floating point.
For simplicity we consider only 2-dimensional matrices, the case of batched matrix multiplication or the case when one of the two matrices is a simple vector are trivial extensions.


### I.1. Scalar Matrix Multiplication

The classical implementation of matrix multiplication consists of computing the elements
of the output matrix C one by one by accumulating the product of the elements in the corresponding row and columns in matrix A and B respectively as in the formula above.

In the picture here below we show a graphical representation of this computation where ${T}_A$, ${T}_B$
and  ${T}_C$ are all `int8` and the matrix dimensions are `M` = 8, `K` = 16, `N` = 128.

![Slice Logical View](../images/EK-Matmul-scalar.drawio.svg)

The blue dots in matrix A and B represent the elements being accumulated at each step, and the light green parts represents all the element that have to be accumulated in order to produce the corresponding output element in matrix C (in blue as well). Only one single partial accumulator in the ALU is used for the entire computation (light blue).

The EasyKernel code to express this computation is straightforward:

    struct MatA { // Loaded as weights
        enum { M, K };
    };
    struct MatB  { // Loaded as input data
        enum { K, N };
    };
    struct MatC {
        enum { M, N };
    };

    LData matA(op.getInput1());
    LData matB(op.getInput2());
    LData output(init);
    LData biasScale(op.getScaleBias());

    Slice slice("matmul-scalar");

    BData bdata = slice.bram.load(biasScale);
    For(auto im = slice.iterate(matA.dim(MatA::M))) {
        For(auto in = slice.iterate(matB.dim(MatB::N))) {
            PData pdata;
            For(auto ik = slice.iterate(matA.dim(MatA::K))) {
                WData a = slice.wram.load(matA[batch][im][ik]);
                IData b = slice.iram.load(matB[batch][ik][in]);
                pdata = slice.alu.scalarProductAccumulate(b, a);
            }
            QData res = slice.act.rescaleClamp(
                pdata[a], bdata, op.getShift(), op.getOutputZp(),
                op.getOutputMin(), op.getOutputMax()
            );
            slice.store(output[im][in], res);
        }
    }
    

Two points are worth noticing: 

1. the `rescaleClamp()` operation in the activation block to convert a 32-bits partial into an 8-bits results by applying the appropriate output scale and bias (zero point)

2. the fact that we load the elements of `A` in `WRam` and `B` in `IRam`: there is no advantage in this while we operate on scalars but this will provide better performances 
in the vectorized version of the kernel.


### I.2 Vectorized Matrix Multiplication

The scalar implementation above, albeit functional, is far from using the power of the Torq NPU. An essential step in this direction is that of 'vectorization`.
Please refer to the *kernel development* section in the Torq development manual for a 
detailed discussion of how vectorization works.
To briefly resume here, vectorization is the process of dividing a row in "chunks" or
*vectors*, so that the ALU can then operate on one vector at a time instead of operating on one single scalar.

For matrix multiplication the idea is to vectorize each row of the `B` matrix so that
we can accumulate and generate multiple output columns in parallel.

The picture here below should clarify how the computation works.

![Slice Logical View](../images/EK-Matmul-vectorized.drawio.svg)

In practice we still have to process each row of matrix `A` one element at a time,
but now instead of multiplying it by each element of matrix `B` one column at a time
we can do this with multiple columns at once. For `int8` elements the Torq ALU has a vector lenght of 64, meaning that we can now take advantage of 64 MACs and the corresponding ALU partials at each cycle: the vectorized computation will be 64 times faster than the corresponding scalar computation seen above.

We can now see the reason to load matrix `B` in `IRam`: `IRam` has a greater vector length than `WRam` and this would be wasted if we used it for matrix `A` which we have to process one element at a time.

The EasyKernel code to express this vetorized computation is very similar to the scalar one above: the notable difference is than now we have to vectorize the rows of matrix `B`:

    matB.vectorize(
        slice.alu.iWidth(matB.elementType(), matA.elementType())
    );

The processing loop remains the same, the only major difference is that we now need an additional loop to process the partials with the `ACT` which has a shorter vector lenght. The partials are automatically generated with the right vector size supported by ACT, so the code has just to loop  over `PData::Vectors` and process them.

An additional difference is the use of the `append()` instruction instead of `store()` to write the result to matrix `C`. An introduction to the `append()` instruction can be found in the *kernel development* section in the Torq development manual.
We will also examine it in more details in part II, for now we just mention that this
is fundamental in handling cases where `N` is not multiple of the vector lenght.


    struct MatA { // Loaded as weights
        enum { M, K };
    };
    struct MatB : Vectorized { // Loaded as input data
        enum { K, N };
    };
    struct MatC {
        enum { M, N };
    };

    LData matA(op.getInput1());
    LData matB(op.getInput2());
    LData output(init);
    LData biasScale(op.getScaleBias());

    Slice slice("matmul-vectorized");

    matB.vectorize(
        slice.alu.iWidth(matB.elementType(), matA.elementType())
    );

    BData bdata = slice.bram.load(biasScale);
    For(auto im = slice.iterate(matA.dim(MatA::M))) {
        For(auto in = slice.iterate(matB.dim(MatB::N))) {
            PData pdata;
            For(auto ik = slice.iterate(matA.dim(MatA::K))) {
                WData a = slice.wram.load(matA[batch][im][ik]);
                IData b = slice.iram.load(matB[batch][ik][in]);
                pdata = slice.alu.scalarProductAccumulate(b, a);
            }
            For(auto a = slice.iterate(pdata.dim(PData::Vectors))) {
                QData res = slice.act.rescaleClamp(
                    pdata[a], bdata, op.getShift(), op.getOutputZp(),
                    op.getOutputMin(), op.getOutputMax()
                );
                slice.append(output[im], res);
            }
        }
    }


### I.3 Block-Vectorized Matrix Multiplication

The vectorized implementation above provides a huge performance improvement compared to the initial
scalar kernel, but it's still not able to use the full power of the ALU in the Torq NPU:
we've seen that the vectorized kernel is able to perform 64 multiply-accumulate per cycle,
but the ALU has 256 MAC units and partials: how to take advantge of them?
The obvious answer would be to use a vector size of 256, unfortunately this doesn't work:
the bus from `LRAM` to `IRAM` is a little more than 64 bytes wide, and it would be impractical to
increase it to 256. In alternative we could fill the `IRAM` with 4 loads of 64 bytes,
but this would require 4 cycles, leaving the ALU idle waiting for data for 3 of them, so this would
bring no improvement at all.

To overcome this limitation the solution is to *vectorize in two dimensions*:
instead of processing matrix `A` one row at a time, we can process it *4* rows at a time:
we scan `A` 4 rows at a time element by element and at each step we multiply each element
by the same vector in matrix `B`, accumulating the partials for each of the 4 rows independently.
This corresponds to computing an *outer product* of 4 by 64 values:
256 MACs that can be computed in a single cycle by the Torq ALU.
The picture below provides a graphical representation of how the processing takes place.

![Slice Logical View](../images/EK-Matmul-vectorized-block.drawio.svg)

Now the first 64 partials will accumulate the product of all the elements in the first row of matrix `A`
with the corresponding vectors in matrix `B`. The second group of 64 partials will accumulate the
product of all the elements in the second row of `A` by the same vectors in matrix `B`. And so on
for the 3rd and 4th row.
In one pass we are then able to generate a block of *4 x 64* values in the result matrix `C`.

There is just one more issue: to read one value in each of the 4 rows we need 4 separate memory
read operations from `LRAM` so we would be back to the same situation as before: 4 cycles 
to be able to collect all the data needed for one ALU operation. Luckily the Torq NPU provides
a workaround: instead of reading one value per row, we can read multiple values per row in one cycle,
and repeat this for the 4 rows, thus filling the `WRAM` with values (light blue cells in the picture),
which are automatically transposed so they can be presented to the `ALU` in the right order
(the pixels of the same column in the 4 rows becomes contiguous in `WRAM`).
As long as we load at least 4 values per row this will be enough to keep the `ALU` fully busy for the
next 4 cycles while the `WRAM` is refilled.
For `int8` data we are actually able to load 8 values per row at each cycle.

To compute the entire matmul we just have to partition the rows of matrix `A` in groups of 4, the
columns of matrix `B` in vectors of 64 and repeat this computation for all combinations of 
row-groups and column-vectors. Here the complete code:


    struct MatA { // Loaded as weights
        enum { M, K };
        enum { RowGroups, RowsInGroup, ColGroups, ColsInGroup }; // After reshaping
    };
    struct MatB : Vectorized { // Loaded as input data
        enum { K, N };
    };
    struct MatC {
        enum { M, N };
    };

    LData matA(op.getInput1());
    LData matB(op.getInput2());
    LData output(init);
    LData biasScale(op.getScaleBias());

    Slice slice("matmul-block-vectorized");

    int outRowVectSize = std::min(slice.wram.transposeHeight(), output.dim(MatC::M));
    int vectSize = slice.alu.iWidth(matB.elementType(), matA.elementType(), outRowVectSize);
    int rowChunkSize = slice.wram.transposeHeight();
    matA.vectorize(rowChunkSize);
    matA.reshapeDim(MatA::M, {-1, outRowVectSize});
    matB.vectorize(vectSize);
    matB.reshapeDim(MatB::K, {-1, rowChunkSize}, 0);
    output.reshapeDim(MatC::M, {-1, outRowVectSize});

    BData bdata = slice.bram.load(biasScale);
    For(auto im = slice.iterate(output.dim(MatA::RowGroups))) {
        For(auto in = slice.iterate(matB.dim(MatB::Vectors))) {
            PData pdata;
            For(auto ik = slice.iterate(matA.dim(MatA::ColGroups))) {
                WData wdata = slice.wram.transpose(matA[batch][im][":"][ik]);
                For(auto ikk = slice.iterate(wdata.dim(0))) {
                    IData idata = slice.iram.load(matB[batch][ik][ikk][in]);
                    pdata = slice.alu.outerProductAccumulate(idata, wdata[ikk]);
                }
            }
            For(auto o = slice.iterate(pdata.dim(PData::Outer))) {
                For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                    QData res = slice.act.rescaleClamp(
                        pdata[o][av], bdata, op.getShift(), op.getOutputZp(),
                        op.getOutputMin(), op.getOutputMax()
                    );
                    slice.append(output[im][o], res);
                }
            }
        }
    }

Interesting points to observe:

1. The overall structure of the code is not changed much. We have an additional inner loop for the `K`
   dimension because we have to process all the groups and then the 4 items (columns in `A`, rows in `B`)
   in each group

2. we now use `alu.outerProductAccumulate()` instead of `alu.scalarProductAccumulate()`

3. the number of `A` rows processed in parallel (`outRowVectSize`) is taken as the maximum number
   of rows that the the NPU can transpose, unless `A` has fewer rows.

4. the call to `iWidth()` to get the vector size for matrix `B` specifies a 3rd parameter
   (the outer product may reduce the vector length in some cases)

5. We split the columns in `A` and the rows in `B` in groups of `rowChunkSize` (4 here)

6. We load and transpose a block of rows and columns from `A` to `WRAM` in one cycle (`wram.transpose()`)

7. We have three `reshapeDim()` on `MatA::M`, `MatB::K` and `MatC::M` so we will get an hard failure
   if any of them is not multiple of the expected value.


All this is straightforward when `M` is a multiple of 4, `K` is a multiple of 4 as well and `N` is
a multiple of 64. Unfortunately in practice this lucky combination doesn't occur very often: matrices
tend to have dimensions with the most weird sizes, including odd and prime numbers.
If we had to limit the use of this algorithm to only the lucky cases it would be essentially useless.

In the second part of this paper we will see how the features of the Torq NPU allow to apply the
block vectorization approach we've just seen to matrices of any dimension with minimal or no 
performance penalty.


## Part II: Block Vectorization with Arbitrary Dimensions

In this part we analyze how to handle the case where the dimensions of the two matrices are not
a multiple of the vectorization block.
There are two techniques commonly used to apply vectorized kernels to data with arbitrary dimensions:

1. peeling: handle the leftover elements that do not fit into the vectorization block separately
   with a less efficient scalar kernel

2. padding: pad the data to the nearest multiple of the vectorization block in each dimension


As an example let's consider a matrix multiplication with dimensions `M` = 7, `K` = 11, `N` = 115:
As explained in the previous section, our block vectorized kernel requires `M` to be a multiple of 4,
`K` to be a multiple of 4 and `N` to be a multiple of 64.
In the picture below, only the white part could be processed by a kernel with these strict requirements,
all the remaining parts would have to be peeled away and handled separately, thus greatly reducing
the benefits of having a vectorized kernel. Particularly annoying is the dark-orange
part: this lies in the accumulating dimension, so peeling is more complicated and less efficient
because it would require to save the intermediate (32-bit) partials for further processing.

![Slice Logical View](../images/EK-Matmul-notmultiple.drawio.svg)

With padding the situation is not better, as all three tensors would have to be padded in two dimensions
(see the picture below).
Even though the padding operation in iself is quite cheap, it still introduces extra memory overhead 
possibly more than doubling the memory requirement if the unpadded input data was already in LRAM.
Same for the output tensor: even if the operations using it are able to handle non-dense data
correctly this still brings exra memory overhead, less efficient processing and can complicate the
flushing of the tensor to external memory. Things would become even worse for *batched*
matrix multiplications where multiple matrices in the batch would need to be padded individually.

![Slice Logical View](../images/EK-Matmul-padding.drawio.svg)

Let's analyze how the Torq NPU can be used to avoid most of the time, memory and complexity overhead.
We will consider one dimension at a time and see how an arbitrary size in that dimension can be
handled efficiently.


### II.1. Handling Arbitrary `N` Dimension

The `N` dimension corresponds to the number of columns in the output matrix and the number of columns in the input matrix `B`. Handling an arbitrary `N` dimension efficiently is crucial for maintaining high performance in the block vectorized matrix multiplication.

As we've seen in the code above this dimension is vectorized so that the ALU can process multiple elements of the `N` dimension simultaneously (64 when both input matrices are `int8`).
We already met the `vectorize()` function in the kernel development manual.
As explained there (see the *Vectorization* section), this function doesn't really require
the dimension to be a multiple of the vector size.
If this is not the case and the dimension is bigger than the provided vector size, 
its size will become a multiple of the specified vector size anyway, with the last part now
containing junk data (for example data beyond the end of the tensor, or at the beginning of the next row).

This is necessary because, due to the nature of the NDL engines, the ALU always operates on fixed-size
blocks of data.
Processing extra data at the end of the dimension doesn't bring any penalty in terms of performance
(the entire vector is processed in one cycle) and it's not a problem in itself as long as the results
of the computations on junk data are ignored.

Here comes the second piece of the solution: the `append()` method.
This method takes in input a vector containing the computed result and appends it to a row of the
output matrix `C`. `append()` knows the size of the dimension it is appending to and will never
write beyond it, effectively discarding any extra junk elements processed due to vectorization.

![Slice Logical View](../images/EK-Matmul-notmultiple-N.drawio.svg)

For `append()` to work correctly it's important that all the vectors of each output row are generated
sequentially, since this allows the HW to keep track of how many data have been written to that
row. This is what the inner loop on `matB.dim(MatB::Vectors)` does.
As we see in the example picture above, the first append in each row will write the full vector,
while the second will reach the limit and only write out a subset of the partials.

So the good news is that we don't need to worry about the dimension being a multiple of the vector size. 
Both our vectorized kernels above already support matices with any `N`.
By following the standard *EasyKernel* coding pattern (`vectorize()` + `append()`), the kernel
will automatically handle arbitrary size of the vectorized dimension in the most efficient way.

#### II.1.1 How this works

It's interesting to understand how all this works behind the scenes.
For `vectorize()` there is nothing special: it simply performs a reshape of the last dimension of the 
tensor in chunks of the specified vector size while preseving the strides of any higher dimensions.
For optimal efficiency, the vector size is automatically reduced if it is bigger than the dimension itself.

The `append()` method, on the other hand, is a bit more sophisticated and takes advantages of
HW features to efficiently manage partial writes to the output row. The NPU contains an NDL agent
called `DEQW` used to write results from `ACT` to LRAM. This agent supports two *special dimensions*
called `X` and `Y` which define the shape of an output channel and have been designed mainly to
control the output of convolutions so that while we generate output channels, the writes stay within
the defined boundaries.

In practice this feature is general enough to be used for managing partial writes in other contexts as well.
The `append()` method basically uses them to create a sort of "virtual output channel" with the size
of the output dimension being written to, in this case 1 x 115. In this way the `DEWQ` agent will automatically enforce the
boundary of the output row, preventing any writes from exceeding the row's limit.



### II.2. Handling Arbitrary `M` Dimension

We've seen that for the `M` dimension, that is the rows of matrices `A` and `C` the block-vectorized
approach requires to process them 4 rows at a time. If `M` is not a multiple of 4, this would corrupt
whatever follows in memory at the end of matrix `C`.

In reality our block-vectorized is a bit more flaxible than this: `M` can be a either a multiple of 4
or *anything smaller that 4*.

With this additional flexibilty it's easier to see how we can use this kernel to handle matrices
with arbitrary `M` dimensions: just partition matrices `A` and `C` in two parts along the `M` dimension:

- the first part containing a multiple of 4 rows
- the second part containing the remaining rows (less than 4)

We then use the same block-vectorized kernel to handle both parts one after the other.
This means that even the last few rows of the matrix, which do not form a complete block,
can still be processed by the fast kernel in one pass withut any performance penalty.

In practice if the second part contains one single row then we process it with the simple vectorized
kernel, since block-vectorization can't provide any benefit in this case.


![Slice Logical View](../images/EK-Matmul-notmultiple-M.drawio.svg)

In the picure above the blue part represent the first part of the matrix containing a multiple of
4 rows, which is processed by the block-vectorized kernel and generates a corresponding number of rows in output.
The yellow part represents the remaining rows (3 in this case) and is processed with a separate instance
of the same block-vectorized kernel. The entire `B` matrix is of course processed by both instances.


#### II.2.1 How this works

The restriction on 4 rows is a real constraint imposed by the HW transposition unit: it can really only
transpose blocks of 4 rows at a time. How can we make it work with 3? Actually we don't. 
When our kernel requires to load and transpose 3 (or fewer) row chunks from matrix `A`, the easykernel
support library will actually always load 4 rows instead, so HW transpose will work normally.
There is no penalty in this because the ALU will always require 4 cycles to process the loaded data.
What do we do with the extra row that was loaded? The ALU will process it as a normal row even if it
contains invalid data, this brings no performance penalty as well because it is done in one cycle.
Then when processing the final computed partials, we will simply skip the extra row(s) to avoid
overflowing the output matrix `C`.

![Slice Logical View](../images/EK-Matmul-notmultiple-M3.drawio.svg)

All this is taken care of automatically by the easykernel support library, the only thing that
our block-vectorized kernel had to do is to consider the case of small number of rows when calling
`matA.reshapeDim` for `MatA::M`.
No other change required in our  above even when the number of rows less than 4.

The only thing that our block-vectorized kernel had to do for this to work is to consider the case of
a small number of rows when calling `matA.reshapeDim` for `MatA::M`.
All the rest is taken care of automatically by the easykernel support library. In particular when the
number of input rows is reduced, the number of rows in the structure representing the partial data
(`pdata.dim(PData::Outer)`) is reduced accordingly so that number of output rows written will be equal
to the actual number of rows in the input matrix `A`, and the remaining invalid data in the partials
is ignored.



### II.3. Handling Arbitrary `K` Dimension

Handling arbitrary `K` is a bit more tricky, this is the accumulating dimension, so the
trick we used before of reading and process junk data does not work here, as these invalid values
would affect and invalidate the accumulation.

Remember that the need to partition the `K` dimension in *chinks* comes from the need to load multiple
values from each row in `WRAM` in one go. Due to the nature of the NDLs the number of values
loaded and processed must be the same for the entire computation, we cannot simply reduce 
this for the last iteration.

The first possibility we have is to adapt the chunk size to the size of the `K` dimension.
As noted before, any chunk size of at lest 4 will provide optimal performance, and for `int8`
it can be increased up to 8. This means that if `K` has any divisor in the range [4, 8]
we can choose that as the chunk size, providing optimal performance without bringing junk data
in the computation.

Unfortunately, for 16-bit data type, the upper bound fo the chunk size is just 4,
so we have much less flexibility. Choosing a chunk size less than 4 will work but hurt performance
considerably.
In the worst case if `K` has no divisor smaller or equal to 4, we will be forced to read one element
per row at a time, completely losing all the benefits of block vectorization.
Even in the 8-bit case, despite the added flexibility, we still have cases where `K` has no suitable
divisor in the range [4, 8], or is a prime number (yes, this really happens).

In this case the only way to achieve full performance is to pad the `K` dimension with zeros to
make it a multiple of 4.
Given that the partials are always updated with the product of elements from `A` and `B`,
if either of the operands is zero, the product of *finite* numbers will be zero,
no matter the value of the other.
This means that with *finite* numbers we can safely pad with zeros only one of the two matrices and
this is surely the case for `int` data.

As mentioned, padding one of the matrices is feasible and not computationally intensive, but comes
with its own drawbacks, like additional data copy and memory usage.
We need a better strategy if possible, and the Torq HW provides one: implicit padding.
This feature is available in the hardware for data loaded in `IRAM`, and consists of replacing
values read from LRAM with a specified padding value, like zero, when the read goes out of bounds.
This means that we can simulate the effect of a padded `B` matrix without actually filling the `LRAM`
with extra zeros. In our example below, we chose a chunk size of 4 so one single padding row is enough.

![Slice Logical View](../images/EK-Matmul-notmultiple-K.drawio.svg)

Let's see how to update our kernel to take advantage of this feature.
In the block-vectorized code presented in section I, dimension `MatB::K` is partitioned in
chunks using `reshapeDim()`. This method will fail if the dimension is not divisible by the chunk size,
which is the case here. So the first change is to replace this call with `padReshapeDim()` instead.
This behaves in a similar way to `reshapeDim()`, with the notable difference that if the dimension
is not divisible by the chunk size, an implicit padding will be added automatically.

The question now is how to chose the chunk size to better partition the `K` dimension. Ideally we
would like to partition `K` evenly if this doesn't affect performance, and switch to a partition
requiring padding only if needed. The `optimalTransposeWidth()` method does exactly this,
so we use it to compute `rowChunkSize` instead of `transposeHeight()` call in the original code.
No other change is needed for the kernel to handle optimally any `K` dimension for *integer* types.


#### II.3.1 How this works

Torq NPU provides HW supports for implicit padding. This feature is normally used to handle convolutions:
the kernel writer has to specify the padding size in each of the four sides (top, bottom, left, right)
of a channel and the hardware will handle the padding automatically, replacing data read outside the
boundary with the specified padding value. 

So the idea here is to pretend that we are reading the input of a convolution with an
input channel of shape `K` x *vectorSize*, this corresponds to the data read at each accumulation.
The padding will ensure reads beyond `K` lines will return padding data instead of the actual memory
content.

The `padReshapeDim()` method will remember the initial size of the dimension in case it was
not a multiple of the specified partition size, together with the padding value.
Later on the `IRam::load()` method will notice that padding is required and configure the channel
shape as *originalDimShape* x *vectorSize*. The kernel shape and padding borders are both
configured as top = 0, bottom = 1, left = 0, right = 0, thus forcing the HW to read any additional
read as padding.



#### II.3.2 Handling floating point matrices

What about floating point types? Here we unfortunately have to be more careful: remember before we
mentioned that the multiplication of any *finite* value with zero is still zero. But floating point
values can also represent non-finite values like `Inf` or `NaN`, and when reading junk data outside
the boundary of our `A` matrix we can't exclude to get one of them.

This would require padding the rows of the floating-point `A` matrix each time `K` is not divisible
by 4. In practice this is normally not needed. In almost all cases the rows of the matrix are dense,
so going beyond the elements of one row we will find elements of the next row, unknown but valid.
(infinites and NaNs values normaly are an indication that the entire computation is already invalid).
This means that for all rows except the last we don't have to care about non-finite values and we
can handle the computation as we do for integers.
The only place where junk data can enter is at the end of the last row, as we can make no assumption
on the content of memory beyond that. The easiest workaround here is simply to peel away the last row
of matrix `A` and handle it separately using the vectorized (non-block) kernel. This is required
only in this specific case and the cost is minimal, as it affects just one row, in some cases the
cost may as well be zero if K modulo 4 is 1 as we would have to process separately this line in any
case.
If a precise handling of non-numbers is required for some applications the higher compiler layers
can always decide to pad the rows of the `A` matrix in this specific case, or accept a
reduced performance.

### II.4 Putting all together

Since all the tecniques discussed above are in a sense "orthogonal", by putting them all toghether
we have a kernel that can handle any size in any dimension with optimal efficiency.

![Slice Logical View](../images/EK-Matmul-notmultiple-NKM.drawio.svg)

Here below the final version of the kernel (the lines with `***` are the changes with respect to the
previous version).


    struct MatA { // Loaded as weights
        enum { M, K };
    };
    struct MatB : Vectorized { // Loaded as input data
        enum { K, N };
    };
    struct MatC {
        enum { M, N };
    };

    LData matA(op.getInput1());
    LData matB(op.getInput2());
    LData output(init);
    LData biasScale(op.getScaleBias());

    Slice slice("matmul-block-vectorized");

    int outRowVectSize = std::min(slice.wram.transposeHeight(), output.dim(MatC::M));
    int vectSize = slice.alu.iWidth(matB.elementType(), matA.elementType(), outRowVectSize);
    bool exactSplit = isFloat(matA.elementType()) && matA.denseDims() < 2;  // ***
    int rowChunkSize = slice.wram.optimalTransposeWidth(matA.dim(MatA::K), exactSplit); // ***
    matA.vectorize(rowChunkSize);
    matA.reshapeDim(MatA::M, {-1, outRowVectSize});
    matB.vectorize(vectSize);
    matB.padReshapeDim(MatB::K, {-1, rowChunkSize}, 0); // ***
    output.reshapeDim(MatC::M, {-1, outRowVectSize});

    BData bdata = slice.bram.load(biasScale);
    For(auto im = slice.iterate(output.dim(MatA::RowGroups))) {
        For(auto in = slice.iterate(matB.dim(MatB::Vectors))) {
            PData pdata;
            For(auto ik = slice.iterate(matA.dim(MatA::ColGroups))) {
                WData wdata = slice.wram.transpose(matA[batch][im][":"][ik]);
                For(auto ikk = slice.iterate(wdata.dim(0))) {
                    IData idata = slice.iram.load(matB[batch][ik][ikk][in]);
                    pdata = slice.alu.outerProductAccumulate(idata, wdata[ikk]);
                }
            }
            For(auto o = slice.iterate(pdata.dim(PData::Outer))) {
                For(auto av = slice.iterate(pdata.dim(PData::Vectors))) {
                    QData res = slice.act.rescaleClamp(
                        pdata[o][av], bdata, op.getShift(), op.getOutputZp(),
                        op.getOutputMin(), op.getOutputMax()
                    );
                    slice.append(output[im][o], res);
                }
            }
        }
    }


### Summary

Block vectorization lets the Torq NPU use its full ALU by processing multiple rows and columns together.
Multiple techniques have been used to handle the non-aligned dimensions.
All these techniques combine to make block vectorization efficient for all dimensions sizes
All this is not specific to matrix multiplication: the same ideas can be applied to other
vectorized kernels whose dimensions do not align with their hardware block sizes.


## References

1. Torq matmul lowering: [`MatMulPattern.cpp`](../compiler/torq/Conversions/TorqHLToTorqHW/MatMulPattern.cpp).
2. EasyKernel tensor, vectorization, padding, and transfer implementation: [`Kernel.cpp`](../compiler/torq/Utils/Kernel.cpp) and [`Kernel.h`](../compiler/torq/Utils/Kernel.h).
