# Gemma 3 270M on the Torq NPU: Up to 22 Tokens/s

A detailed model-to-silicon account of static conversion, graph surgery, quantization, compilation, and autoregressive inference

## Table of Contents

- [1. Introduction](#1-introduction)
- [2. Starting Point: The Official Gemma 3 Model](#2-starting-point-the-official-gemma-3-model)
- [3. Understanding the Engineering Hurdles](#3-understanding-the-engineering-hurdles)
- [4. Stage One: Converting a Dynamic Decoder into a Static NPU Workload](#4-stage-one-converting-a-dynamic-decoder-into-a-static-npu-workload)
- [5. Stage Two: Reshaping the Model Around the Hardware](#5-stage-two-reshaping-the-model-around-the-hardware)
- [6. Stage Three: Block Quantization for Compute and Memory Efficiency](#6-stage-three-block-quantization-for-compute-and-memory-efficiency)
- [7. Stage Four: Hardware-Accelerated GELU and Softmax](#7-stage-four-hardware-accelerated-gelu-and-softmax)
- [8. Stage Five: Compiling Gemma 3 with the Torq Compiler](#8-stage-five-compiling-gemma-3-with-the-torq-compiler)
- [9. Stage Six: Running Gemma 3 End-to-End with Torq Examples](#9-stage-six-running-gemma-3-end-to-end-with-torq-examples)
- [10. Design Trade-offs](#10-design-trade-offs)
- [11. Conclusion](#11-conclusion)
- [Appendix A. Terminology](#appendix-a-terminology)
- [References](#references)

## 1. Introduction

### 1.1 The Goal

This project brings Gemma 3 270M from a Hugging Face model checkpoint to an interactive application running on the Synaptics Astra SL2610. The Torq {term}`NPU` handles the repeated transformer computation that produces each new token, leaving more of the host CPU free to handle the UI for the surrounding application. This demo showcases local inference that keeps user data on the device, continues to work when connectivity is unreliable, and delivers response times that are not dictated by the cloud. This paper shares the implementation and optimizations behind that work, giving developers a practical starting point for building their own on-device applications.

This paper follows the engineering details behind this effort. It traces our work through six stages:

![Figure 1.1 Gemma 3’s deployment pipeline on the Torq NPU, from static model preparation and quantization to compilation and runtime inference.](../images/gemma3-white-paper/deployment-pipeline.svg)

*Figure 1.1 Gemma 3’s deployment pipeline on the Torq NPU, from static model preparation and quantization to compilation and runtime inference.*

### 1.2 Technical issues

An LLM exported from a training-oriented framework is built for flexibility; an edge NPU is built for predictable, pre-planned execution. Closing that gap requires addressing the full inference path:

- Dynamic state versus static compilation: The NPU compiler is most effective when tensor shapes, memory placement, and execution schedules are known before compilation. In LLMs, prompt lengths vary, and the {term}`KV cache` grows with every generated token.
- Compute and memory bandwidth: The decoder combines large matrix multiplications with computationally demanding GELU and Softmax operations. Moving large weight tensors can also slow inference, even when the NPU executes the computations quickly.
- End-to-end latency: The model isn’t the only part that takes time. Tokenization, embedding lookup, host-device transfers, the LM-head projection, sampling, and runtime overhead all add to the wait for the first token and for each token after that.

## 2. Starting Point: The Official Gemma 3 Model

We began with Google’s instruction-tuned Gemma 3 270M model, published on Hugging Face as [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it). The source repository distributes {term}`BF16` safetensors rather than {term}`ONNX`, is accessed under the Gemma license, and requires acceptance of Google’s usage terms.

Gemma 3 270M was a useful target because it is compact enough to make on-device deployment realistic while retaining the structure of a modern decoder-only transformer: repeated attention and feed-forward blocks, a KV cache, nonlinear activations, and a large vocabulary projection. The instruction-tuned variant also provides an immediately usable conversational interface, allowing the project to measure real autoregressive inference rather than isolated operator performance. Its size makes it appropriate for edge applications such as local assistants, summarization, translation, and natural-language control, while still exposing the graph, memory-bandwidth, and runtime challenges that must be solved to run larger language models efficiently on an NPU.

## 3. Understanding the Engineering Hurdles

A language model can run successfully on a developer's laptop and still be a poor fit for an edge device. Edge accelerators strongly favor static execution, and the inference stack typically reflects this. For Gemma 3, the hard part was coordinating several constraints that compound on one another.

To review, LLM inference has two phases: {term}`prefill`, which processes the whole prompt (system and user text), and {term}`decode`, which generates the response one token at a time. Each phase has different costs on the device.

![LLM Inference: Multi-Turn KV-Cache Lifecycle](../images/gemma3-white-paper/kv-cache-lifecycle.gif)

- **Fixed context for a changing workload:** Autoregressive inference changes shape as it runs. The prompt is processed first, then the model generates one token at a time. Each new token advances the position and adds state to the KV cache. That flexible execution pattern is natural in a general-purpose framework, but the workflow in this deployment needed a fixed context capacity so memory and execution could be planned ahead of time. Choosing that capacity also means balancing supported conversation length against cache size.

![Understanding LLM Context: From 32 Tokens to 256 Tokens](../images/gemma3-white-paper/context-capacity.gif)

- **Not all operations are matrix multiplications:** The model’s expensive operations are not all alike. Matrix multiplications dominate much of the transformer’s work, but attention also relies on Softmax, and the feed-forward blocks use GELU. Efficiently running the model therefore means more than accelerating matrix multiplication: nonlinear operations must also map well to the NPU. The compiler’s supported patterns and the hardware’s execution units both shape which transformations are practical.
- **Data movement matters as much as compute**: Moving data can matter as much as doing the math. Weights, activations, KV-cache values, and logits all consume memory and transfer bandwidth. Even when an operation is accelerated, moving its inputs and outputs can affect latency. This makes choices such as where embedding lookup happens, how the vocabulary is represented, and whether the {term}`LM head` runs for every prompt position part of the performance design.
- **Latency is end to end**: The model is only one part of the response time. A user experiences the full path: formatting and tokenizing a prompt, preparing inputs, invoking the model, sampling the next token, and streaming the response. Prefill and decode also behave differently: prefill processes the prompt, while decode repeatedly runs the model for one new token. Measuring only the compiled network would miss much of that experience.

These constraints are connected. A longer context affects cache storage; quantization changes the computation and numerical behavior; {term}`vocabulary trimming` reduces output work but restricts possible tokens; and splitting the LM head can avoid unnecessary prefill computation while adding another runtime artifact to manage.

## 4. Stage One: Converting a Dynamic Decoder into a Static NPU Workload

### 4.1 Why static shape is required

The Torq NPU compiler is most effective when tensor shapes, memory placement, and execution schedules are known before compilation. With fixed dimensions, it can allocate buffers ahead of time, select tile sizes that fit local memory, schedule {term}`DMA` transfers, and generate predictable executables for the target hardware.

Dynamic LLM inference breaks those assumptions. At inference time, two quantities vary: the length of the previous conversation history (tokens already in the KV cache) and the length of the current input (the prompt during prefill, or a single token during decode). The KV cache size and attention mask shape are both derived from these two values. {term}`Static conversion` fixes both: the compiled model supports a chosen maximum context length and a fixed number of input tokens per step, while the runtime tracks which positions in that fixed allocation are currently valid.

:::{note}
The static-shape requirement described here is a current limitation of the Torq compiler as of v2.3.0, not a fundamental constraint of the NPU. Support for dynamic tensor shapes is planned in a future release of the Torq compiler, which will allow models to be compiled without pre-fixing the context capacity. The Static conversion workflow in this article is what enables today's deployment, and it remains the recommended path for predictable memory planning and execution.
:::

### 4.2 The Torq Model-Conversion Tool

Static conversion is not a manual step performed separately; it is applied automatically by the [Torq Gemma 3 export tool](https://github.com/synaptics-torq/torq-tools) the moment the source model is brought in from Hugging Face. The tool downloads the model, rewrites its decoder into a fixed-shape graph, and produces a static ONNX model ready for compilation. The full command, including every option introduced along the way, is shown in [Section 8.1](#81-one-command-from-source-model-to-vmfb).

![Figure 4.1. Converting a dynamic ONNX transformer into a static model using built-in and custom graph-edit passes, followed by inference validation.](../images/gemma3-white-paper/static-conversion-flow.drawio.svg)

*Figure 4.1. Converting a dynamic ONNX transformer into a static model using built-in and custom graph-edit passes, followed by inference validation.*

### 4.3 Pre-allocating the KV Cache

In the original dynamic graph, each decode step extends the KV cache. Static conversion replaces that growing state with fixed-capacity key and value tensors. Position information identifies the active decode location, while attention masking ensures unused cache positions do not contribute to the result. This preserves autoregressive behavior while giving the runtime a stable cache-memory contract.

### 4.4 Pinning Sequence Dimensions

Static conversion selects a fixed context capacity and expresses the decoder around that capacity. The resulting graph uses fixed tensor dimensions instead of dimensions that expand with the prompt and each decode step. Shorter prompts use only the valid portion of the fixed context; increasing the selected limit supports longer conversations but increases KV-cache storage and the work associated with the fixed-size representation.

### 4.5 Static Attention Masking and Position Encoding

The static Gemma 3 export preserves causal attention with a fixed-size mask that allows each token to attend only to valid earlier positions. Future positions and unused KV-cache slots are masked before Softmax, so they cannot affect the attention result. The exporter also exposes position_ids as a runtime input, using it to select the current KV-cache slot and calculate rotary position embeddings. These values are control data rather than arbitrary inputs: inference and validation must keep them within the compiled context capacity and the valid rotary-embedding range.

![Figure 4.2. Dynamic versus static KV caching during decoding. A fixed-capacity cache uses masked updates to preserve tensor shapes, while attention masking prevents future cache positions from contributing to the output.](../images/gemma3-white-paper/static-kv-cache-decode.drawio.svg)

*Figure 4.2. Dynamic versus static KV caching during decoding. A fixed-capacity cache uses masked updates to preserve tensor shapes, while attention masking prevents future cache positions from contributing to the output.*

## 5. Stage Two: Reshaping the Model Around the Hardware

### 5.1 Choosing the Host-NPU Boundary

For efficient end-to-end inference, the Gemma 3 workload is partitioned between the host and Torq NPU. With `--extract-embeddings`, the token-embedding lookup, tokenization, KV-cache position tracking and token sampling run on the host, while the static Gemma graph runs through the Torq runtime. Keeping lightweight control and lookup operations separate reduces unnecessary runtime overhead and lets the NPU focus on transformer computation. This boundary is chosen to reduce total token latency, including runtime invocation and data movement.

### 5.2 Moving Token Embedding Lookup to the Host

A token embedding is a lookup into a constant table: a token ID selects one row from the model’s embedding matrix. The Gemma 3 exporter can extract this table with `--extract-embeddings`, saving it as `token_embeddings.npy` and replacing the in-graph lookup with a `token_embedding` model input. During static inference, the host loads the table, indexes it with each token ID, adds the required batch and sequence dimensions, and passes the resulting embedding vector to the compiled model.

### 5.3 Splitting the LM Head for Faster Prefill

We observed the largest computation in Gemma 3 was the LM head, which consumed 40% of the total runtime. The LM head projects the final hidden state to vocabulary logits. During prefill, only the last prompt token needs logits, so the LM head runs only for that token. During prompt prefill, the transformer must process every prompt token to populate the KV cache, but we usually do not need to sample the next token. [Torq tools](https://github.com/synaptics-torq/torq-tools) adds a `--split-lm-head` option (on by default) to separate the model into two artifacts:

- `transformer.onnx` produces hidden states and updates the KV cache.
- `lm_head.onnx` converts the final hidden state into vocabulary logits.

The [Torq Examples](https://github.com/synaptics-torq/torq-examples) runtime uses this split during prefill:

- During prefill we run the prompt tokens through `transformer.vmfb` and skip sampling with the `lm_head.vmfb` (except for the last prompt token).
- During autoregressive decode, the LM head runs once for every generated token.

This reduces repeated vocabulary-projection work during prompt processing and improves {term}`time to first token <TTFT>`, especially for longer prompts.

### 5.4 Trimming the Vocabulary

To further minimize the LM head impact, we note that its purpose is to sample the next token in the model vocabulary. Its weight matrix has one vector per embedding, so a large vocabulary increases the stored model size, DMA traffic and matrix-multiplication work. Minimizing the size of the vocabulary has a direct impact on tokens/s in the generation phase.

We’ve observed that there are “groups” of tokens that are not always useful in all applications. For example, CJK characters (Chinese, Japanese, Korean) are not generally useful when translating English to Spanish. We can exclude those characters from our vocabulary for a direct speed up.

[Torq-tools](https://github.com/synaptics-torq/torq-tools) introduces a separate export option “`--trim-vocab`”, which reduces this cost: the tool examines the tokenizer vocabulary, selects the token IDs in the requested groups, and rebuilds the LM head using only the corresponding weight rows.

:::{important}
Trimming limits the languages and characters that the model can generate. The exporter keeps only the LM-head rows of the retained tokens and writes `token_id_lut.npy` to map them back to the original token IDs. Prompts are not affected. Test the model only on tasks that the smaller vocabulary supports.
:::

**What we learned.** Pruning the vocabulary by script is simple and works well: for Gemma 3 270M, the default groups keep 162,578 of the 262,144 tokens, which removes about 38% of the LM-head rows. As long as the model can express the answer with the remaining vocabulary, it replies gracefully.

## 6. Stage Three: Block Quantization for Compute and Memory Efficiency

### 6.1 Why Quantization Is Needed?

Gemma 3 generates text one token at a time. For each new token, the NPU must read every weight of the transformer and of the LM head from external memory. The computation for one token is small, but the weight data is large. In the compiler profile, the DMA engine is active for 90% of the transformer time for the bf16 model. Decode speed is therefore limited by memory traffic, not by arithmetic.

The table below shows the size of the matrix-multiplication weights in the exported model (trimmed vocabulary, split LM head):

| Component | Weights (parameters) | BF16 size | {term}`INT4` size (with scales and zero points) |
|---|---:|---:|---:|
| transformer | 100.3 M | 200.5 MB | 58.0 MB |
| lm_head | 104.1 M | 208.1 MB | 60.2 MB |
| Total | 204.3 M | 408.6 MB | 118.2 MB |

With 4-bit weights, the NPU reads approximately 3.5 times less data for each generated token.

### 6.2 What Block INT4 Quantization With GPTQ Means

We quantize only the weights of the matrix multiplications ({term}`W4A16`). The activations stay in BF16.

Each row of a weight matrix is divided into blocks of 32 consecutive weights along the input dimension. Each block has its own scale and zero point, and each weight in the block is stored as a 4-bit integer. A small block follows the local range of the weights, so a few large weights do not decrease the precision of all the other weights in the row. The cost is one scale and one zero point for each 32 weights, approximately 0.6 bits for each weight.

{term}`GPTQ`. Simple rounding of each weight to the nearest 4-bit value ignores how the errors of different weights add together in the layer output. GPTQ quantizes the weights of a layer one column at a time. After each column, it adjusts the weights that are not yet quantized, so that they compensate for the error that it just added. It uses the activations of a {term}`calibration` set to find which errors have the largest effect on the layer output.

For Gemma 3 270M instruct, we used these settings:

- Tool: llmcompressor GPTQModifier
- Weights: INT4, {term}`asymmetric <Asymmetric quantization>`, block size 32 along the input features
- Layers: all 126 linear layers of the transformer, plus the LM head
- Calibration: 512 samples of 2048 tokens from HuggingFaceH4/ultrachat_200k
- GPTQ block size 128, dampening 0.01, static activation ordering

The GPTQ checkpoint is available on [Hugging Face](https://huggingface.co/Synaptics/gemma-3-270-GPTQ-int4-it-torq). GPTQ runs only once, offline: on a CPU with 8 cores, the calibration takes approximately 67 minutes. We supply the result as a checkpoint, and the export command reads it.

On the NPU, the weights stay in packed INT4 format in memory. The NPU expands them to BF16 when it loads them into its weight memory. The multiply-accumulate operations use BF16 inputs and FP32 accumulation, and the compiler applies the block scales and zero points to the partial results.

![Figure 6.1 Block INT4 matrix multiplication in Gemma 3 (W4A16). GPTQ quantizes each block of 32 weights to INT4, with one scale and one zero point for each block. The activations stay in BF16. The Torq compiler lowers this pattern to its Cast-Only MatMul kernel. The NPU expands the INT4 weights to BF16 when it loads them, multiplies them with the BF16 activations, and accumulates in FP32. The kernel then applies the block scales and zero points to the partial sums.](../images/gemma3-white-paper/block-int4-matmul.drawio.svg)

*Figure 6.1 Block INT4 matrix multiplication in Gemma 3 (W4A16). GPTQ quantizes each block of 32 weights to INT4, with one scale and one zero point for each block. The activations stay in BF16. The Torq compiler lowers this pattern to its {term}`Cast-Only MatMul` kernel. The NPU expands the INT4 weights to BF16 when it loads them, multiplies them with the BF16 activations, and accumulates in FP32. The kernel then applies the block scales and zero points to the partial sums.*

### 6.3 Accuracy Validation

We checked accuracy in two stages: first, by comparing the converted graph with the original model, and then by evaluating the compiled INT4 model on the SL2610 board.

#### Graph validation

Before quantization, we ran the original dynamic model and the exported static model on the same five prompts. Both models produced identical text for every prompt. These checks found no change in the generated output after static conversion, KV-cache restructuring, vocabulary trimming, or LM-head splitting. [Torq Tools](https://github.com/synaptics-torq/torq-tools) runs this check automatically during the model export (`torq-export-model`), and it writes the result of each prompt to the export log.

#### Benchmark accuracy

We evaluated the compiled INT4 model using [HellaSwag](https://arxiv.org/abs/1905.07830), a zero-shot benchmark for commonsense reasoning. Each task presents the beginning of a short scene and asks the model to choose from four possible endings. The model scores each ending using its average token log-probability and selects the highest-scoring option. We report this length-normalized accuracy as **acc_norm**.

The evaluation covered 977 tasks from the HellaSwag validation set, using the scoring method implemented in `llama-perplexity --hellaswag`. We compared the NPU results with BF16 and Q4_0 versions of the same model running on a CPU through [llama.cpp](https://github.com/ggml-org/llama.cpp). Both INT4 formats use blocks of 32 weights.

| Model | Weight format | Execution platform | HellaSwag acc_norm |
|---|---|---|---:|
| Gemma 3 270M-it | BF16 | CPU, llama.cpp | 42.9% |
| Gemma 3 270M-it | GPTQ INT4, block size 32 | Torq NPU, SL2610 | 40.8% |
| Gemma 3 270M-it | Q4_0, block size 32 | CPU, llama.cpp | 39.7% |

The compiled INT4 model scored 40.8%, which is 2.1 percentage points below the BF16 baseline and retains approximately 95% of its accuracy. It also scored 1.1 percentage points above the llama.cpp Q4_0 model.

With 977 tasks, the approximate 95% confidence margin for each accuracy estimate is ±3 percentage points. The observed differences are small relative to this margin, although overlapping confidence intervals alone do not establish that the models perform equally. All models use the same 977 tasks (a random sample of 1000 validation tasks, without 23 tasks that contain tokens outside the trimmed vocabulary).

The weight formats shown in the table apply to the complete model, including the LM head. For the Q4_0 version, we also quantized the token embeddings to 4 bits because Gemma 3 shares these weights with the LM head.

#### Vocabulary trimming

We separately checked vocabulary trimming by running the FP32 model on all 977 tasks with both the full and trimmed vocabularies. It selected the same ending for every task in both cases. Vocabulary trimming therefore had no effect on the measured accuracy in this check, supporting the conclusion that it is not responsible for the gap between the compiled INT4 model and the BF16 baseline.

#### On-device validation

Finally, we checked the compiled model in the application running on the board, examining its generated responses, time to first token, and decode speed. [Section 9](#9-stage-six-running-gemma-3-end-to-end-with-torq-examples) presents these results.

## 7. Stage Four: Hardware-Accelerated GELU and Softmax

Transformer models repeatedly use activation functions such as GELU and Softmax. Their standard formulations involve operations such as tanh, exponentiation, and division, which can be costly to implement efficiently on an accelerator. Torq reduces this work by rewriting supported BF16 activation patterns into operations that use precomputed {term}`lookup tables <LUT>` on the NPU.

For GELU, the compiler recognizes the tanh-approximate form used by the Gemma graph and replaces it with a piecewise approximation. The approximation uses lookup tables with input scaling and interpolation; simple input ranges are handled directly. This avoids evaluating the full tanh-based formula for every element. This optimization applies to the recognized BF16 tanh-approximate GELU pattern; other GELU formulations may follow a different path.

Softmax is rewritten as a numerically stable sequence: subtract the maximum value, approximate the exponential with a lookup table, sum the exponentials, approximate the reciprocal of that sum with another lookup table, and multiply to produce the normalized output. Subtracting the maximum preserves the Softmax result while keeping the exponential inputs in a non-positive range.

The table values are embedded as static constants during Torq compilation. The compiler lowers the table operations to the Torq NPU’s activation (ACT) block, which performs lookup and interpolation as part of execution. This lets the NPU handle element-wise nonlinear work instead of relying on repeated general-purpose math operations.

## 8. Stage Five: Compiling Gemma 3 with the Torq Compiler

### 8.1 One Command, from Source Model to VMFB

One export command does all the steps described above: static conversion, KV-cache restructuring, attention masking, host embedding extraction, vocabulary trimming, LM-head splitting, GPTQ INT4 quantization and compilation for the Torq NPU.

:::{note}
Before you run the export command, log in to Hugging Face:

```{code} shell
$ hf auth login
```

You must also accept the [Gemma usage terms](https://huggingface.co/google/gemma-3-270m-it) with the same Hugging Face account. You cannot download the model until you have access.
:::

Follow the steps on [Torq Tools](https://github.com/synaptics-torq/torq-tools) to install the `torq-export-model` tool.

:::{admonition} Version note
:class: note
We tested this workflow with the Torq Compiler and Torq Runtime [v2.3.0](https://github.com/synaptics-torq/torq-compiler/releases/tag/v2.3.0) packages. Install the same version to get the same results as this article.
:::

**Step 1: Download the GPTQ checkpoint.**

```{code} shell
$ hf download Synaptics/gemma-3-270-GPTQ-int4-it-torq --include "gptq/*" --local-dir gemma3-gptq
```

**Step 2: Export, quantize and compile.**

```{code} shell
$ torq-export-model gemma3 -s 270m --instruct-model --trim-vocab --batch-prefill 0 --weight-quantization int4 --gptq-checkpoint gemma3-gptq/gptq
```

The options:

| Option | Value | Purpose |
|---|---|---|
| `--instruct-model` | | Uses the instruction-tuned model google/gemma-3-270m-it. |
| `--trim-vocab` | | Keeps only the Latin-text, punctuation and digit tokens in the LM head ([Section 5.4](#54-trimming-the-vocabulary)). |
| `--batch-prefill` | `0` | Does not make the batched prefill model. The demo runs the prompt one token at a time. |
| `--weight-quantization` | `int4` | Quantizes the matrix-multiplication weights to INT4, block size 32. |
| `--gptq-checkpoint` | `DIR` | Uses the GPTQ weights in DIR ([Section 6.2](#62-what-block-int4-quantization-with-gptq-means)). |

Embedding extraction (`--extract-embeddings`) and the LM-head split (`--split-lm-head`) are on by default.

### 8.2 Compilation Output

Because the LM head is split, the compiler makes two executables: one for the transformer and one for the LM head. The tool writes the files to:

```text
models/google/gemma-3-270m-it/export/trim/split_lm_head/quantized/static/
```

The directory contains:

| File | Description |
|---|---|
| `transformer.onnx`, `lm_head.onnx` | The quantized ONNX models (INT4 weights with {term}`DequantizeLinear`). |
| `tokenizer.json` | Tokenization and detokenization configuration. |
| `config.json` | Gemma 3 architecture and runtime configuration. |
| `compiled/transformer.vmfb` | Compiled Torq NPU binary for the static decoder (64.6 MB). It takes a token embedding, the position and the KV cache, and gives the hidden state and the updated KV cache. |
| `compiled/lm_head.vmfb` | Compiled Torq NPU binary for the vocabulary projection (65.6 MB). It changes the final hidden state into logits. |
| `compiled/transformer.mlir` | Intermediate MLIR for the transformer, for inspection and debugging. |
| `compiled/lm_head.mlir` | Intermediate MLIR for the LM head. |
| `compiled/token_embeddings.npy` | Token-embedding table (BF16) for the embedding lookup on the host. |
| `compiled/token_id_lut.npy` | Maps the reduced-vocabulary logit indices to the original tokenizer IDs. |

The `.vmfb` files are the NPU binaries that you deploy. The `.mlir` files are intermediate representations for inspection. The `.npy` tables, the tokenizer and the config are the host-side runtime assets for the model.

## 9. Stage Six: Running Gemma 3 End-to-End with Torq Examples

The compiled model gives the NPU binaries. A real conversation also needs tokenization, embedding lookup, KV-cache management, sampling and detokenization. We use the reference application from the [Torq Examples](https://github.com/synaptics-torq/torq-examples) repository, which has a complete interactive Gemma 3 chat demo.

### 9.1 What the Runtime Application Does

The Gemma 3 demo wraps the compiled model in a full host-side inference loop. For each user turn it:

- Applies the Gemma 3 instruction-chat template to the prompt
- Tokenizes the text
- Looks up token embeddings on the host using `token_embeddings.npy`
- Runs prefill to populate the KV cache
- Runs the LM head on the final prompt position to produce the first token
- Runs decode repeatedly, one token at a time, reusing the KV cache
- Maps reduced-vocabulary logits back to tokenizer IDs using `token_id_lut.npy`
- Detokenizes and streams the response until a stop token or length limit

The heavy transformer computation runs on the Torq NPU; the lightweight control, lookup, and sampling logic runs on the host.

### 9.2 Prefill and Decode

The demo separates the two phases of generation, which is why it reports **time to first token (TTFT)** and **decode speed** independently.

**Prefill** processes every prompt token to fill the KV cache. Because the model was exported with `--split-lm-head`, the LM head runs only on the final prompt position instead of every position, so the first token is produced without projecting the full vocabulary for the entire prompt. This directly improves TTFT.

**Decode** then generates one token per step: the previous token is embedded on the host, the transformer runs with the current position and cached keys/values, the KV cache is updated in place, the LM head projects the new hidden state to logits, and the next token is sampled. Steady-state throughput is reported as decode tokens per second.

### 9.3 Running the Demo from Torq Examples

To run Gemma 3 end-to-end, follow the Gemma demo steps in the [Torq Examples](https://github.com/synaptics-torq/torq-examples) repository. The demo provides the complete host-side application described above, so no additional inference code is required. We have already hosted a pre-compiled Gemma 3 model, the same GPTQ INT4 model that [Section 8](#8-stage-five-compiling-gemma-3-with-the-torq-compiler) builds, at [Synaptics/gemma-3-270-GPTQ-int4-it-torq](https://huggingface.co/Synaptics/gemma-3-270-GPTQ-int4-it-torq). The demo setup step downloads it automatically, so the demo works out of the box without compiling anything yourself. Follow the repository setup, then download the Gemma assets and run the chat demo:

```{code} shell
$ python setup_demos.py gemma3
$ cd gemma3
$ python src/infer.py --instruct-model
```

To run the model that you compiled in [Section 8](#8-stage-five-compiling-gemma-3-with-the-torq-compiler), copy these files to one directory on the board, for example `/home/root/torq-examples/models/gemma3-int4`:

- `compiled/transformer.vmfb`
- `compiled/lm_head.vmfb`
- `compiled/token_embeddings.npy`
- `compiled/token_id_lut.npy`
- `tokenizer.json`
- `config.json`

Then give the transformer file to the demo:

```{code} shell
$ python src/infer.py --instruct-model -m ../models/gemma3-int4/transformer.vmfb
```

The `-m` option takes the model file, not the directory. The demo finds the LM head and the other assets in the same directory. Run `python src/infer.py -h` to see all the inference options.

### 9.4 Demo in Action

The animation below shows the GPTQ INT4 Gemma 3 model in an interactive session on the SL2610 board with the [Torq Examples](https://github.com/synaptics-torq/torq-examples) demo, from prompt entry to streamed token generation.

![GPTQ INT4 Gemma 3 demo on the SL2610 board](../images/gemma3-white-paper/board-demo.gif)

## 10. Design Trade-offs

Bringing Gemma 3 to the Torq NPU meant balancing execution efficiency, memory use, model behavior, and runtime complexity. The choices below were specific to this deployment; different applications may prefer different settings.

- **Fixed context capacity versus flexibility.** A static model gives the compiler a known sequence and KV-cache capacity to plan around. The selected capacity also bounds the prompt and generation length, and larger capacities require more cache storage. We used static conversion for this deployment; dynamic tensor-shape support is a planned compiler capability, not a limitation of the NPU itself.
- **Split LM head versus a simpler runtime.** Separating the transformer and LM head lets prefill avoid projecting every prompt position across the vocabulary. It also means deploying and coordinating two compiled artifacts instead of one. The split is useful when prefill cost matters enough to justify that added runtime complexity.
- **Smaller vocabulary versus broader output coverage.** Trimming the LM head reduces the number of output tokens the model can score. That can reduce projection work, but it also limits what the model can generate. The retained token groups should match the target languages and application; vocabulary trimming is not a neutral optimization.
- **Host and NPU responsibilities versus data movement.** The host handles tasks such as tokenization, embedding lookup, cache orchestration, and sampling, while the transformer and LM-head computation run on the NPU. This keeps control flow on the host and compute-heavy operations on the accelerator, but requires coordinating data and execution across both.
- **Calibrated quantization versus a simpler export.** GPTQ needs calibration data and an offline step: on a CPU with 8 cores, one run takes approximately 67 minutes. The result also changes a little from run to run. In return, it keeps more of the model accuracy at 4 bits. We supply the calibrated checkpoint, so the export command only reads it. If you fine-tune the model or change its weights, you must run GPTQ again. INT4 also changes some token choices: on our prompts, it matches the FP32 next token at 84.8% of positions.
- **Lookup-table activations versus exact arithmetic.** The compiler maps supported BF16 GELU and BF16 Softmax patterns to NPU lookup-table operations and interpolation. This makes those nonlinear operations suitable for the hardware, while introducing approximation and requiring the graph to match supported patterns. The accuracy and performance impact should be measured on the target model and device.

## 11. Conclusion

Running Gemma 3 on the Torq NPU was not a single compile step — it was a sequence of deliberate engineering decisions, each addressing a specific gap between a training-oriented model and an edge accelerator. A dynamic decoder became a fixed-shape workload, a growing KV cache became a pre-allocated buffer, and causal attention was preserved through static masking rather than runtime concatenation.

From there, the model was reshaped around the hardware. Token embedding lookup moved to the host, the vocabulary was trimmed to what the deployment needs, and the LM head was split out so prefill produces the first token without projecting the full vocabulary for every prompt position. GPTQ {term}`block INT4 quantization <Block quantization>` then reduced the weight data by approximately 3.5 times, while validation confirmed that the quantized outputs stayed close to the floating-point baseline.

The Torq compiler lowered this optimized graph into deployable NPU binaries. It converted the data types, kept the KV cache resident and updated in place, expanded the INT4 weights to BF16 only when it loaded them, and used the {term}`stream schedule` to load the next weights while the NPU computed. The result runs end-to-end through the [Torq Examples](https://github.com/synaptics-torq/torq-examples) application, with the transformer and LM head on the NPU and lightweight control logic on the host. On the SL2610, it decodes at approximately 22 tokens per second, and the first token comes in less than one second.

The broader lesson is that efficient edge LLM inference is a full-stack problem. Model preparation, quantization, compilation, and runtime each expose a different bottleneck, and real performance comes only when all of them agree on shapes, precision, memory movement, and execution order. Gemma 3 270M is small enough to make that end-to-end journey tractable, but the same path — static conversion, graph surgery, quantization, compilation, and a host-plus-NPU runtime — is what it takes to bring larger language models to the edge.

## Appendix A. Terminology

:::{glossary}
Asymmetric quantization
  Quantization that uses a scale and a zero point, so the integer range can follow weight values that are not centered on zero.

BF16
  Brain floating-point format, with 1 sign bit, an 8-bit exponent and a 7-bit fraction. It has the same range as FP32, with less precision.

Block quantization
  Quantization in which each block of consecutive weights (32 in this article) has its own scale and zero point.

Calibration
  A run of sample data through the model to measure the activations that a quantization method such as GPTQ uses.

Cast-Only MatMul
  The Torq NPU kernel for INT4 or INT8 weights with BF16 activations. It expands the integer weights to BF16 when it loads them and applies the block scales and zero points to the partial sums.

Decode
  Repeated single-token generation using the existing KV cache.

DequantizeLinear
  ONNX operation that converts integer values back to floating point with a scale and a zero point. In the exported INT4 model, it holds the INT4 weights and their block scales.

DMA
  Direct memory access. A hardware engine that moves data between external memory and the NPU while the NPU computes.

GPTQ
  A post-training weight quantization method. It quantizes the weights of a layer one column at a time and adjusts the remaining weights to compensate for the error.

INT4
  4-bit integer format. Each weight uses 16 possible values.

KV cache
  Stored attention keys and values reused across autoregressive decode steps.

LM head
  Final projection from the model hidden state to vocabulary logits.

LUT
  Lookup table used to approximate nonlinear mathematical functions efficiently.

NPU
  Neural processing unit.

ONNX
  Open Neural Network Exchange, a standard file format for neural network graphs.

Prefill
  Initial processing of all prompt tokens to populate the KV cache and produce the first output token.

Static conversion
  Transformation of dynamic dimensions and state updates into fixed-shape representations suitable for ahead-of-time compilation.

Stream schedule
  Torq compiler prefetch algorithm (v2.3.0). It orders the program so that the DMA engine loads the weights of the next operations while the NPU computes the current one.

TTFT
  Time to first token. The time from the end of the prompt input to the first generated token. It includes a prefill.

Vocabulary trimming
  Removal of the LM-head rows of tokens that the application does not need, which makes the LM head smaller and faster.

VMFB
  Compiled IREE/Torq flatbuffer executable that the runtime loads.

W4A16
  Weight-only quantization with 4-bit weights and 16-bit (BF16) activations.
:::

## References

1. Synaptics, "The Edge LLM Offload Story: How Synaptics Torq Enables High-Efficiency Gemma Inference," Synaptics blog. <https://www.synaptics.com/company/blog/the-edge-llm-offload-story-how-synaptics-torq-enables-high-efficiency-gemma-inference>
2. Synaptics, Torq Compiler. <https://github.com/synaptics-torq/torq-compiler>
3. Synaptics, Torq Examples. <https://github.com/synaptics-torq/torq-examples>
4. Synaptics, Torq Tools. <https://github.com/synaptics-torq/torq-tools>
5. Google, Gemma 3 270M-it model card. <https://huggingface.co/google/gemma-3-270m-it>
6. R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, Y. Choi, "HellaSwag: Can a Machine Really Finish Your Sentence?," ACL 2019. <https://arxiv.org/abs/1905.07830>
7. HellaSwag dataset. <https://arxiv.org/abs/1905.07830>
8. HellaSwag validation data in llama.cpp format. <https://github.com/klosax/hellaswag_text_data>
9. ggml-org, llama.cpp (commit a37cc46). <https://github.com/ggml-org/llama.cpp>
10. llama.cpp llama-perplexity tool. <https://github.com/ggml-org/llama.cpp/tree/master/tools/perplexity>
11. EleutherAI, LM Evaluation Harness. <https://github.com/EleutherAI/lm-evaluation-harness>
