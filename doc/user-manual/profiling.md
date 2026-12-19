# Performance Profiling Tool

Torq profiling helps you understand the performance characteristics of your models on the Synaptics backend. This includes:
- **Compile-time profiling**: Estimates of approximate clock cycles per operation.
- **Runtime profiling**: Timestamped execution events from hardware or simulator inference runs.

---
## Compile-Time Profiling

The compiler estimates when each DMA transfer, slice program and CSS program of the model starts
and how long it takes. Use these estimates to find the bottlenecks of a model without running it.

The simplest way to see them is `torq-lab compile --profile-compile`. It prints a summary of the
estimates (the time of each NPU unit and the operators with the most estimated time) and writes a
Perfetto trace of them (see [Profile a model](torq_lab_howto.md#profile-a-model)). The steps below
get the same estimates with `torq-compile`.

- Download the MobileNetV2 INT8 TFLite model from the [Synaptics Hugging Face repository](https://huggingface.co/Synaptics/MobileNetV2)
  and convert it to TOSA bytecode, the compiler's input (this needs the `tflite` extra):
  ```shell
  $ curl -L https://huggingface.co/Synaptics/MobileNetV2/resolve/main/MobileNetV2_int8.tflite?download=true -o MobileNetV2_int8.tflite
  $ tosa-converter-for-tflite MobileNetV2_int8.tflite --bytecode -o MobileNetV2_int8.mlirbc
  ```

- Compile it with profiling on. `--torq-dump-profiling` writes the estimates to a CSV file, and
  `--torq-debug-info` the debug information used later to annotate a runtime profile:
  ```shell
  $ torq-compile MobileNetV2_int8.mlirbc -o model.vmfb --torq-enable-profiling --torq-dump-profiling=./trace.csv --torq-debug-info=./model_debug_info
  ```

- Read `trace.csv`: one line per DMA transfer, slice program or CSS program, in the order of the
  NSS program. The times are in NPU cycles.

  | Column | Description |
  |---|---|
  | `taskId` | Index of the operation in the NSS program |
  | `elapsed_time(cycles)` | Estimated duration |
  | `timestamp(cycles)` | Estimated start, from the start of the program |
  | `event` | `DMA In`, `DMA Out`, `CDMA LRAM to DTCM`, `CDMA LRAM to ITCM`, `CDMA DTCM to LRAM`, `Slice <n>` or `CSS` |
  | `location` | Location in the source model of the operation, when known |
  | `bytes` | Bytes transferred, for DMA events |


## Runtime Profiling

Runtime profiling records timestamped execution events when the model runs with `torq-run-module`. It can be used on hardware as well as simulator builds. The `--torq_profile_host` flag writes a runtime CSV on the host side; on hardware, those events can be correlated with compiler debug information to inspect Torq/NPU actions in the executed model.

When you plan to annotate the runtime profile, compile with profiling and debug info enabled:

```shell
$ torq-compile MobileNetV2_int8.mlirbc -o model.vmfb --torq-enable-profiling --torq-debug-info=model_debug
```

Run the model with runtime profiling enabled:

```shell
$ torq-run-module --module=model.vmfb --input="1x224x224x3xi8=1" --torq_profile_host=model_profile.csv
```

### Runtime CSV

The CSV file written by `--torq_profile_host` contains timestamped runtime events. This helps analyze actual performance, identify slow paths, and correlate them with model structure.

| Column        | Description |
|---------------|-------------|
| dispatch_name | Runtime dispatch or host event name. |
| invocation_id | Invocation index for repeated dispatch execution. |
| action_id     | Runtime action index within the dispatch. |
| timestamp_us  | Event timestamp in μs. |
| event         | Event type, such as start or end. |

### Annotating Runtime Profiles

The simplest way to get an annotated profile is `torq-lab profile`: it compiles the model with
profiling and debug info, runs it, annotates the runtime profile and writes a Perfetto viewer.
See [Profile a model](torq_lab_howto.md#profile-a-model).

To annotate a profile you recorded with `torq-run-module`, use the
[annotate_profiling.py](https://github.com/synaptics-torq/torq-compiler/blob/main/scripts/annotate_profiling.py)
script of the torq-compiler repository. It is not installed by the wheels: download it, and
install the `profile` extra of the compiler wheel, which it uses:

```shell
$ curl -LO https://raw.githubusercontent.com/synaptics-torq/torq-compiler/main/scripts/annotate_profiling.py
$ pip install "torq-compiler[profile]"
```

Pass it the debug-info directory generated with `--torq-debug-info`, the runtime CSV produced by
`--torq_profile_host`, the output file to write, and the NPU frequency of the chip in MHz (1000
for SL2610, 800 for SR200), which converts the cycles of the profile to time:

```shell
$ python annotate_profiling.py model_debug model_profile.csv model_profile.pb --npu-frequency-mhz 1000
```

The output can be an annotated `.csv`, an `.xlsx` workbook, or a Perfetto `.pb` trace. Annotation enriches the runtime events with hardware-level details such as DMA operations, kernel launch times, slice usage, and source locations.

### Viewing the Perfetto Trace

A Perfetto `.pb` file is a binary trace in the [Perfetto](https://perfetto.dev/) trace format. Perfetto is an open-source (Apache 2.0) performance analysis tool, and its `.pb` traces can be viewed interactively in the browser-based UI at [https://ui.perfetto.dev](https://ui.perfetto.dev) — just drag and drop the `.pb` file onto the page. No installation is required.

The trace shows each annotated event as a timeline slice, so you can visually inspect how DMA transfers, slice (compute) programs, and CSS operations overlap in time, spot idle gaps, and correlate slow regions with the source locations recorded in the `location` column.

![Perfetto UI showing an annotated Torq runtime trace](../images/mbv2_perfetto_trace.png)

**Annotated CSV Columns:**

| Column | Description |
|--------|-------------|
| action_id | Index of the runtime action |
| job_id | Index of the NSS job associated with the action, if applicable |
| operation | Action being performed |
| invocation_names | Name of the slice programs invoked during the action, if applicable |
| original_operators | Original operators from the input model |
| total_time | Total duration of the operation in μs |
| slice_used_0_in_program | Flag indicating if slice 0 was used by this action |
| slice_used_1_in_program | Flag indicating if slice 1 was used by this action |
| dma_in_used_in_program | Flag indicating if DMA input was used by this action |
| dma_out_used_in_program | Flag indicating if DMA output was used by this action |
| cdma_used_in_program | Flag indicating if CDMA was used by this action |
| css_used_in_program | Flag indicating if CSS was used by this action |
| timestamp_start | Start timestamp in μs |
| timestamp_end | End timestamp in μs |
| location | MLIR source location that generated this operation |
