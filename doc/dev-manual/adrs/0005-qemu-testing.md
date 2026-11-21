# ADR0005 - Introduce QEMU-based testing for simulation and FPGA

## Status

Proposed | **Accepted** | Implemented

## Context

To scale testing beyond the number of available physical devices and provide greater visibility
into execution, we test against a C model of the hardware. This also lets us test devices that are
not yet available and enables developers without access to the hardware to test their code. To
gather hardware-accurate performance metrics and validate hardware-specific behavior, we also run
tests against an FPGA implementation of the hardware.

Currently, testing with the TORQ C model and FPGA requires compiling the IREE runtime for the host
with a special implementation of the TORQ HAL, and compiling models for the `x86_64` architecture.

This has several drawbacks:

- Models that use LLVMCPU HAL dispatches or contain host programs in TORQ dispatches are
  incompatible with the target boards, which use the `aarch64` architecture.

- It is not possible to test bare-metal builds of the runtime.

- We need to maintain three different TORQ HALs: one for the C model, one for the FPGA, and one for
  the target board (`astra_machina`).

- We cannot test the Linux kernel module or the RTOS without deploying to physical boards. These
  boards are unavailable before tapeout and scarce during bring-up.

- It is not possible to evaluate configurations for hardware that does not yet exist.

- Restricting testing to physical boards also makes it more difficult to debug issues.

## Decision

We introduce a new QEMU machine, `astra_sl`, targeting the Astra SL platform. It boots the standard
Astra SDK rootfs and kernel, and runs standard Torq runtime deliverables, emulating the target AArch64
host processor so that LLVMCPU dispatches execute with the same code path as on the board.

The TORQ device itself is emulated by a separate host process, a device model server, which owns a
pluggable device-model backend. Supported backends are the C model and the AWS FPGA.
The server and QEMU communicate over a private, inherited Unix socketpair using a fixed-size,
native-endian protocol; both peers must be 64-bit and same-endian. This approach allows sharing
memory efficiently between the QEMU guest and the server. In the C model implementation, memory
read/write callbacks directly read from the QEMU guest memory descriptor received over the socket and
mapped into the server address space (after address translation) with minimal overhead. For the FPGA
backend, the relevant guest memory is staged into FPGA device memory using an efficient memcpy instead
of socket transfers. To provide accurate timing information for the FPGA, the server publishes
dedicated registers with job duration information.

QEMU retains the device register aperture, SMMUv3 translation state, and interrupt lines. Rather
than subscribing to SMMUv3 `MAP`/`UNMAP` notifications, QEMU snapshots the guest's stage-1 page
tables at job boundaries (before an execution-triggering access such as NSS `START`) and the server 
either, for the FPGA backend, copies the mapped guest bytes into local XRAM at their original IOVAs 
or, for the C model backend, implements memory read/write callbacks that translate the address
and read directly from guest memory. This matches the current driver model, where mappings for a
job are stable from submission to completion, but it does not exercise real `MAP`/`UNMAP` traffic
through the IOMMU.

To reduce overhead, the board uses VirtIO MMIO for the root filesystem and for networking (the
latter via slirp). When running Linux, the board exposes ADB to the host. There is no USB device
controller on the emulated board, so `adbd` runs in TCP mode and the guest's port 5555 is
forwarded to the host.

The C model and FPGA test suites are modified to target the emulated board instead of the
host-based backends. The two host-side TORQ HAL variants (C model and FPGA) become deprecated
and can eventually be dropped.

This emulator also enables testing bare-metal workloads by booting into them directly.

## Additional data

To assess the performance overhead, we ran several tests on a prototype:

- Running a full MBv2 model on the emulated board adds negligible overhead compared with running it on
  the host-based C model.

- Running the full C model test suite on multiple emulated boards allows to complete the test suite
  within the same timeframe as on the host-based C model.

## Weaknesses

The following design and implementation weaknesses are accepted as part of this decision, with the
noted mitigations.

- **IOMMU behaviour diverges from the real SMMUv3.** QEMU snapshots stage-1 tables at job
  boundaries instead of consuming `MAP`/`UNMAP` notifications, does not model nested (stage-2)
  translation, and on the C model backend turns unmapped or prohibited accesses into console warnings
  rather than a guest-visible fault-queue entry. We don't have test cases that depend on these 
  real-IOMMU behaviours.

- **IOMMU traffic is not fully modeled.** Since the TORQ model does not call into the QEMU
  IOMMU emulation for all memory transactions, traffic will not be accurately represented. For the
  C model, the read/write callbacks can be used to trace DMA traffic. TLB cache misses are not
  represented by the QEMU model in any case.

- **IOMMU bypass requires special handling.** When the IOMMU is bypassed, the whole
  guest memory needs to be synchronized to the device server. In FPGA mode this means that the
  entire guest memory must be transferred to the FPGA device and written back. This may create
  problems when the guest main CPU is concurrently modifying memory. This can be solved by 
  restricting the memory areas that are synchronized to the server using parameters of the server
  and are assumed not to be modified by the guest CPU during inference.

- **The "standard Astra SDK rootfs and kernel" claim does not fully hold.** The rootfs is used
  unmodified, but the kernel command line, initrd, and DTS are modified to support the emulated
  environment (e.g. a different root device, tweaks to systemd services).

- **QEMU cannot be used to derive precise timings.** The timing behavior of QEMU does not
  accurately reflect real hardware. Since we do not have a cycle-accurate C model for TORQ,
  this does not change much. For FPGA testing, timing behavior could be more accurate with
  another emulator, but it would add significantly higher overhead and measure properties that are
  less important for the current testing goals. In order to obtain more useful timing qemu is
  executed in emulated time based on instruction counts rather than real wall-clock time. This
  is not accurate but allows to use the same timeouts as on real hardware since it hides the 
  the time spent to emulate the NPU.

- **State leakage between tests is possible.** Reusing the same emulator instance across tests 
  may introduce state leakage, potentially affecting test isolation and reliability. To mitigate 
  this, the emulator provides mechanisms to reset the TORQ IP state between tests. This problem is
  already present in FPGA tests and has been shown to have limited impact. Moreover testing uses high 
  concurrency and therefore it is unlikely that two tests are consistently scheduled concurrently 
  on the same emulator instance at each CI run.

## Alternatives

- Continue testing only on physical hardware and avoid emulation. Rejected: physical boards are
  unavailable before tapeout and scarce during bring-up, which blocks the kernel-driver, RTOS,
  and bare-metal test coverage this ADR is intended to add.
- Use an emulation framework other than QEMU. Rejected: QEMU is widely used, well supported on multiple
  platforms, and provides SMMUv3, GIC, PSCI, and VirtIO MMIO primitives that the Astra SL board
  needs; switching frameworks would forfeit those. QEMU is also quite fast and very battle-tested.
- Emulate only LLVMCPU dispatches (the current host-based C model approach). Rejected: it cannot
  run bare-metal builds, cannot exercise the Linux kernel module, and forces three separate
  TORQ HALs to remain in the tree.
- Use QEMU native vfio-user instead of a custom protocol. Rejected: this is only available for PCI
  devices and does not cover non-PCI peripherals like the TORQ device.
- Maintain C model testing for faster unit tests. Rejected: while it is fast, it adds significant
  complexity, and since the QEMU emulator does not need to be restarted between tests, unit tests
  can still be scheduled efficiently. This approach also doesn't exercise the full runtime and 
  many bugs have been found only when running the full runtime.
- Use QEMU plus the SystemC bridge. Rejected: the SystemC bridge depends on the AMD/Xilinx QEMU fork, 
  which would have to be merged with our own board changes. Given the server’s limited complexity, 
  a small custom protocol on top of our own QEMU patch set is simpler to maintain.

## Consequences

### Positive

- By tweaking C model and QEMU emulator parameters, it is possible to test new hardware configurations.
- Simulation and FPGA HAL variants can be deprecated and eventually dropped.
- CI pipelines can reuse the same compiled models for all configurations.
- Kernel driver functionality can be tested without physical hardware.
- Bare-metal builds can be tested without physical hardware.

### Negative

- Small additional compute overhead compared with running on real hardware.
- Higher memory requirements for CI because it must run full emulated boards with shared RAM.
- The emulated board does not cover all real-hardware IOMMU and driver paths; the physical board
  remains the source of truth for those.
- Maintaining the QEMU-based emulation infrastructure adds complexity and requires ongoing
  effort to keep up to date.
