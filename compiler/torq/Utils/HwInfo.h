#pragma once

#include <cstdint>

// #define CSS_ENABLE_PRINT_DEBUG_BUFFER

namespace mlir::syna::torq {

/** Various constants describing the Torq hardware.
 The constants are used in the NDL generation and in the code generation.
 \todo Switch to a more flexible approach that can support different hardware configurations.
*/
struct HwInfo {
    enum {
        mac_count = 256, // Number MACs in the ALU (TODO: rename to alu_width as for act_width?)
        max_input = 64,  // TODO: rename to alu_group_width ?
        iram_seg_width = 72,
        iram_seg = 4,
        iram_depth = 1,
        wram_seg_width = 32,
        wram_width = 16,
        wram_depth = 1,
        pram_width = mac_count,  // Number of elements in the PRAM
        pram_dsize = 4,          // Size in bytes of each PRAM element
        pdat_width = pram_dsize, // pdat_width is used by hw example to be easy to understand
        pram_depth = 1,
        pram_bank = 2,
        breg_width = 8,
        bdat_width = breg_width, // bdat_width is used by hw example to be easy to understand
        qram_width = 8,
        act_limit = 4,                    // TODO: rename to act_groups ?
        act_width = 16,                   // TODO: rename to act_count as for mac_count ?
        hdim_count = 8,                   // Max number of HDIMs in a MemNDL
        hdim_max_count = ((1 << 28) - 1), // Max countr value for an HDIMs in a MemNDL
        // Derived constants
        iram_width = iram_seg_width * iram_seg,
        bbus_width = breg_width * act_limit,
        table_lookup_count = 2, // ACT can only do 2 lookup at a time
        // bdat_width = breg_width
        // act_group_width = act_limit
        // act_groups = act_limit
        xram_size = 4294967296, // Size of the XRAM in bytes (4 GB)
        xram_page_size = 4096,  // Size of a page in the XRAM in bytes (matches Linux)
        cdma_lram_base_address =
            0x00000000, // REG_ADDR__TORQ_HV_LRAM in torq-hw/reg/torq_regs_host_view.h
        cdma_itcm_base_address =
            0x001c0000, // REG_ADDR__TORQ_HV_ITCM in torq-hw/reg/torq_regs_host_view.h
        cdma_dtcm_base_address =
            0x001d0000,         // REG_ADDR__TORQ_HV_DTCM in torq-hw/reg/torq_regs_host_view.h
        dtcm_size = 0x00008000, // REG_SIZE__TORQ_HV_DTCM in torq-hw/reg/torq_regs_host_view.h
        itcm_size = 0x00002000, // REG_SIZE__TORQ_HV_ITCM in torq-hw/reg/torq_regs_host_view.h
        css_itcm_base_address =
            0x00000000, // REG_ADDR__TORQ_CV_ITCM in torq-hw/reg/torq_regs_css_view.h
        css_dtcm_base_address =
            0x00010000, // REG_ADDR__TORQ_CV_DTCM in torq-hw/reg/torq_regs_css_view.h,
        css_lram_base_address =
            0x20000000, // REG_ADDR__TORQ_CV_LRAM in torq-hw/reg/torq_regs_css_view.h
#ifdef CSS_ENABLE_PRINT_DEBUG_BUFFER
        css_debug_buffer_size =
            16, // size of the CSS debug buffer in bytes (must be multiple of 16)
#else
        css_debug_buffer_size = 0,
#endif
        // NSS writes the table of the argument addresses of a CSS program at the start of the
        // DTCM: one word for the count and one word for each argument.
        css_max_args = 127,
        css_args_table_size = 4 * (css_max_args + 1),
        // The CSS stack takes the rest of the DTCM. A CSS program moves its data between its
        // arguments in LRAM and buffers on its stack with the CDMA.
        css_stack_size = dtcm_size - css_debug_buffer_size - css_args_table_size,
        // The part of the stack that is kept for the call frames of the kernel, of the program
        // and of the library functions, and for the alignment padding of the data buffers. The
        // data buffers of the program can use the remainder.
        css_stack_frames_size = 2048,
        css_stack_data_size = css_stack_size - css_stack_frames_size,
        css_reserved_dtcm_size =
            css_stack_size + css_debug_buffer_size, // size of the DTCM reserved for CSS in bytes
        nss_max_program_size = 0x280,               // maximum size of a NSS program in bytes
        xram_nss_programs_size =
            0x800000, // size of the XRAM segment reserved for NSS programs in bytes

        // The EK conv path is validated for kernels up to 7x7; beyond that the hardware's
        // behaviour is not guaranteed. The axes are kept separate because their limits come from
        // different places and may move independently: width is bound by the 2-bit knl_l / knl_r
        // CE fields, height has no register behind it and is set by validation alone. Moving
        // either needs a hardware run; the simulator does not model the failure.
        // See synaptics-torq/torq-compiler-dev#2160.
        nss_max_kernel_width = 7,
        nss_max_kernel_height = 7,
    };
};

} // namespace mlir::syna::torq
