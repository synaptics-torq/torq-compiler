#include "TorqCssFaults.h"
#include "css_sw/common/css_sw_reg_inc.h"
#include "iree/hal/local/executable_library.h"
#include "torq_regs_host_view.h"
#include <stdint.h>

#ifdef CSS_HW_CORALNPU

static inline void halt() {
    // this is a special CoralNPU instruction that halts the cpu
    asm volatile(".word 0x08000073");
}
#endif
#ifdef CSS_HW_QEMU

static inline void halt() {

    // ensure the whole memory is written before halting
    __asm__ volatile("" ::: "memory");

    // shutdown emulation using the sifive_test device
    asm volatile("li a0, 0x5555\n"   // Exit code (0x3333 fail 0x5555 success)"
                 "li a1, 0x100000\n" // Address of the exit device"
                 "sw a0, 0(a1)\n"    // Write the exit code to the device"
    );

    // Wait for the emulation to exit
    while (1) {
    };
}

#endif

// #define CSS_ENABLE_PRINT_DEBUG_BUFFER

#ifdef CSS_ENABLE_PRINT_REGISTER

static inline void printToRegister(char *data) {
    int uart = 0x10000000;

    for (int i = 0; data[i] != '\0'; i++) {
        *(volatile char *)(uart) = data[i];
    }
}

static inline void printIntToRegister(unsigned int val) {
    int uart = 0x10000000;
    char hexChars[] = "0123456789ABCDEF";

    *(volatile char *)(uart) = '0';
    *(volatile char *)(uart) = 'x';

    for (int pos = 7; pos >= 0; pos--) {
        *(volatile char *)(uart) = hexChars[(val >> (pos * 4)) & 0xF];
    }
}

#endif

#ifdef CSS_ENABLE_PRINT_DEBUG_BUFFER

extern char __debug_buffer_start[];
extern char __debug_buffer_end[];

struct print_buffer {
    uint32_t write_index;
    uint32_t read_index;
    uint8_t buffer[];
};

static void printDataToBuffer(const uint8_t *data, size_t size) {
    volatile struct print_buffer *print_buf = (volatile struct print_buffer *)&__debug_buffer_start;
    const uint32_t capacity =
        ((uint32_t)&__debug_buffer_end - (uint32_t)&__debug_buffer_start -
         sizeof(struct print_buffer));

    for (uint32_t i = 0; i < size; ++i) {
        uint32_t write = print_buf->write_index;
        uint32_t next = (write + 1) % capacity;

        // Busy loop until reader advances read_index and frees one slot.
        while (next == print_buf->read_index) {
        }

        print_buf->buffer[write] = data[i];

        // Ensure payload write is globally ordered before publishing write_index.
        asm volatile("fence rw, w" ::: "memory");

        print_buf->write_index = next;

        // Ensure write_index write is globally ordered before next payload write.
        asm volatile("fence rw, w" ::: "memory");
    }
}

static inline void printIntToBuffer(unsigned int val) {
    int uart = 0x10000000;
    uint8_t hexChars[] = "0123456789ABCDEF";

    printDataToBuffer((const uint8_t *)"0x", 2);

    for (int pos = 7; pos >= 0; pos--) {
        printDataToBuffer(&hexChars[(val >> (pos * 4)) & 0xF], 1);
    }
}

static void printToBuffer(char *data) {
    uint32_t len = 0;
    while (data[len] != '\0') {
        len++;
    }

    printDataToBuffer((const uint8_t *)data, len);
}

#endif

#if defined(CSS_ENABLE_PRINT_DEBUG_BUFFER)

#define print(x) printToBuffer(x)
#define printInt(x) printIntToBuffer(x)

#elif defined(CSS_ENABLE_PRINT_REGISTER)

#define print(x) printToRegister(x)
#define printInt(x) printIntToRegister(x)

#else

#define print(x)
#define printInt(x)

#endif

#ifdef ENABLE_VEC
static inline void riscv_enable_vec(void) {
    unsigned long mstatus;
    asm volatile("csrr %0, mstatus" : "=r"(mstatus));

    // Set VS=Initial (01)
    mstatus |= (1UL << 9); // Set VS=01 (Initial)

    asm volatile("csrw mstatus, %0" ::"r"(mstatus));
}
#endif

#ifdef ENABLE_FP
static inline void riscv_enable_fp(void) {
    unsigned long mstatus;
    asm volatile("csrr %0, mstatus" : "=r"(mstatus));
    // Set FS=Initial (bit13=1, bit14=0).
    mstatus |= (1UL << 13); // FS=01
    asm volatile("csrw mstatus, %0" ::"r"(mstatus));
    // Clear FCSR: fflags=0, frm=round-to-nearest-even (0), fcsr=0
    asm volatile("csrw fcsr, zero");
}
#endif

extern volatile uint32_t css_regs[REG_SIZE__TORQ_CSS_REGS];

static inline uint32_t readCssReg(uint32_t addr) { return css_regs[addr / 4]; }

static inline void writeCssReg(uint32_t addr, uint32_t data) { css_regs[addr / 4] = data; }

static inline void clearIrq0() { writeCssReg(REG_ADDR__TORQ_CSS_REGS_MBX_IRQ_0, 0); }

int mailboxAddress[4] = {
    REG_ADDR__TORQ_CSS_REGS_MBX_DAT_0, REG_ADDR__TORQ_CSS_REGS_MBX_DAT_1,
    REG_ADDR__TORQ_CSS_REGS_MBX_DAT_2, REG_ADDR__TORQ_CSS_REGS_MBX_DAT_3
};

static inline int readMailbox(int id) { return readCssReg(mailboxAddress[id]); }

static inline void writeMailbox(int id, uint32_t value) { writeCssReg(mailboxAddress[id], value); }

static inline void raiseIrq1() { writeCssReg(REG_ADDR__TORQ_CSS_REGS_MBX_IRQ_1, 1); }

static inline void raiseIrq2() { writeCssReg(REG_ADDR__TORQ_CSS_REGS_MBX_IRQ_2, 1); }

static inline void writeReg(uint32_t addr, uint32_t value) { *(volatile uint32_t *)addr = value; }

static inline uint32_t readReg(uint32_t addr) { return *(volatile uint32_t *)addr; }

// Report a CSS fault to the host and halt without raising IRQ1. Hardware NSS treats IRQ1 as
// normal completion without checking mailbox 0, whereas IRQ2 wakes the host driver immediately
// via IEN_HST_MBX2 so the job fails without waiting for a timeout. The simulator inspects
// mailbox 0 and mailbox 1 after halt().
static __attribute__((noinline, noreturn)) void cssFault(uint32_t code, uint32_t detail) {
    writeMailbox(0, code);
    writeMailbox(1, detail);
    // Order mailbox data writes before asserting the host fault interrupt.
    asm volatile("fence iorw, iorw" ::: "memory");
    raiseIrq2();
    // Reset mtvec only right before halt so a nested trap earlier cannot jump to _start (0x0).
    asm volatile("csrw mtvec, %0" ::"r"(0));
    halt();
    while (1) {
    }
}

// The CDMA addresses the memories with the host view of the address map. Translate an address
// that the CSS program uses (DTCM for its stack, LRAM for its arguments, ITCM for its constants)
// and make sure the transfer stays inside that memory. ITCM is read-only and allowed only for src.
static uint32_t cssAddrToCdmaAddr(uint32_t cssAddr, uint32_t size, int allowItcm) {
    if (cssAddr - REG_ADDR__TORQ_CV_DTCM < REG_SIZE__TORQ_CV_DTCM &&
        size <= REG_SIZE__TORQ_CV_DTCM - (cssAddr - REG_ADDR__TORQ_CV_DTCM)) {
        return cssAddr - REG_ADDR__TORQ_CV_DTCM + REG_ADDR__TORQ_HV_DTCM;
    }
    if (cssAddr - REG_ADDR__TORQ_CV_LRAM < REG_SIZE__TORQ_CV_LRAM &&
        size <= REG_SIZE__TORQ_CV_LRAM - (cssAddr - REG_ADDR__TORQ_CV_LRAM)) {
        return cssAddr - REG_ADDR__TORQ_CV_LRAM + REG_ADDR__TORQ_HV_LRAM;
    }
    if (allowItcm && cssAddr - REG_ADDR__TORQ_CV_ITCM < REG_SIZE__TORQ_CV_ITCM &&
        size <= REG_SIZE__TORQ_CV_ITCM - (cssAddr - REG_ADDR__TORQ_CV_ITCM)) {
        return cssAddr - REG_ADDR__TORQ_CV_ITCM + REG_ADDR__TORQ_HV_ITCM;
    }

    print("Invalid address for a CDMA copy\n");
    cssFault(TORQ_CSS_FAULT_CDMA_ADDR, cssAddr);
}

// Start a CDMA transfer of `size` bytes. The register values are the same as the ones NSS uses
// for its own CDMA transfers (see _css_dma_start in torq-hw/ct/torq_api.c), with INTREN_ERR
// also enabled so an error wakes WFI. CSS owns CDMA channel 0 exclusively while running: NSS
// never issues a CDMA transfer between css_start and css_wait.
static void cdmaStart(uint32_t src, uint32_t dst, uint32_t size) {
    // Order prior memory writes to DTCM/LRAM before the CDMA MMIO register writes.
    asm volatile("fence iorw, iorw" ::: "memory");
    writeReg(RA_(CDMA, NSEC_CTRL), RF_LSH(CDMA, NSEC_CTRL_INTREN_ANYCHINTR, 1));
    writeReg(
        RA_(CDMA, DMACH0_CH_INTREN),
        RF_LSH(CDMA, DMACH0_CH_INTREN_INTREN_DONE, 1) | RF_LSH(CDMA, DMACH0_CH_INTREN_INTREN_ERR, 1)
    );
    writeReg(
        RA_(CDMA, DMACH0_CH_CTRL), RF_LSH(CDMA, DMACH0_CH_CTRL_TRANSIZE, 0) |
                                       RF_LSH(CDMA, DMACH0_CH_CTRL_XTYPE, 1) |
                                       RF_LSH(CDMA, DMACH0_CH_CTRL_DONETYPE, 1)
    );
    writeReg(RA_(CDMA, DMACH0_CH_SRCADDR), src);
    writeReg(RA_(CDMA, DMACH0_CH_DESADDR), dst);
    writeReg(
        RA_(CDMA, DMACH0_CH_XSIZE), RF_BMSK_LSH(CDMA, DMACH0_CH_XSIZE_SRCXSIZE, size) |
                                        RF_BMSK_LSH(CDMA, DMACH0_CH_XSIZE_DESXSIZE, size)
    );
    writeReg(
        RA_(CDMA, DMACH0_CH_SRCTRANSCFG), RF_LSH(CDMA, DMACH0_CH_SRCTRANSCFG_SRCMEMATTRLO, 4) |
                                              RF_LSH(CDMA, DMACH0_CH_SRCTRANSCFG_SRCMEMATTRHI, 4) |
                                              RF_LSH(CDMA, DMACH0_CH_SRCTRANSCFG_SRCMAXBURSTLEN, 0)
    );
    writeReg(
        RA_(CDMA, DMACH0_CH_DESTRANSCFG), RF_LSH(CDMA, DMACH0_CH_DESTRANSCFG_DESMEMATTRLO, 4) |
                                              RF_LSH(CDMA, DMACH0_CH_DESTRANSCFG_DESMEMATTRHI, 4) |
                                              RF_LSH(CDMA, DMACH0_CH_DESTRANSCFG_DESMAXBURSTLEN, 0)
    );
    writeReg(
        RA_(CDMA, DMACH0_CH_XADDRINC), RF_LSH(CDMA, DMACH0_CH_XADDRINC_SRCXADDRINC, 1) |
                                           RF_LSH(CDMA, DMACH0_CH_XADDRINC_DESXADDRINC, 1)
    );
    writeReg(RA_(CDMA, DMACH0_CH_CMD), RF_LSH(CDMA, DMACH0_CH_CMD_ENABLECMD, 1));
}

// Wait for the end of the CDMA transfer, then clear its done status. Sleep with WFI while the
// transfer is in flight and IEN_CSS_CDMA is enabled (DMACH0_CH_STATUS stays level-asserted until
// cleared so there is no lost-wakeup race); fall back to status reads if IEN_CSS_CDMA is 0.
// Checking status first skips WFI when the transfer is already done, including on the C-model
// where the first status read runs the transfer synchronously and Mpact treats WFI as exit.
static void cdmaWait() {
    uint32_t status = readReg(RA_(CDMA, DMACH0_CH_STATUS));
    while (!RF_FMSK_RSH(CDMA, DMACH0_CH_STATUS_STAT_DONE, status) &&
           !RF_FMSK_RSH(CDMA, DMACH0_CH_STATUS_STAT_ERR, status)) {
#ifdef CSS_HW_CORALNPU
        if (RF_FMSK_RSH(CSS, IEN_CSS_CDMA, readCssReg(REG_ADDR__TORQ_CSS_REGS_IEN_CSS))) {
            asm volatile("wfi" ::: "memory");
        }
#endif
        status = readReg(RA_(CDMA, DMACH0_CH_STATUS));
    }

    if (RF_FMSK_RSH(CDMA, DMACH0_CH_STATUS_STAT_ERR, status)) {
        writeReg(RA_(CDMA, DMACH0_CH_STATUS), RF_LSH(CDMA, DMACH0_CH_STATUS_STAT_ERR, 1));
        print("CDMA transfer error\n");
        cssFault(TORQ_CSS_FAULT_CDMA_ERR, status);
    }

    writeReg(RA_(CDMA, DMACH0_CH_STATUS), RF_LSH(CDMA, DMACH0_CH_STATUS_STAT_DONE, 1));
    // Read back the status register so the posted clear completes before a later transfer starts.
    (void)readReg(RA_(CDMA, DMACH0_CH_STATUS));
    // Order the CDMA completion status read/clear before subsequent reads of DTCM/LRAM.
    asm volatile("fence iorw, iorw" ::: "memory");
}

// Copy `size` bytes with the CDMA. `dst` and `src` are CSS addresses. The compiled CSS programs
// call this function to move data between their arguments (LRAM) and their stack (DTCM), see
// LowerCdmaCopyToCallPass. The size field of one transfer has 16 bits, thus a large copy is a
// sequence of transfers.
void cdmaCopy(uint32_t dst, uint32_t src, uint32_t size) {
    if (size == 0) {
        return;
    }

    const uint32_t maxTransferSize = RBM_(CDMA, DMACH0_CH_XSIZE_SRCXSIZE);

    // TODO: translate the addresses in the IR, so that the compiler can fold the translation
    uint32_t cdmaDst = cssAddrToCdmaAddr(dst, size, /*allowItcm=*/0);
    uint32_t cdmaSrc = cssAddrToCdmaAddr(src, size, /*allowItcm=*/1);

    while (size > 0) {
        uint32_t transferSize = size < maxTransferSize ? size : maxTransferSize;
        cdmaStart(cdmaSrc, cdmaDst, transferSize);
        cdmaWait();
        cdmaSrc += transferSize;
        cdmaDst += transferSize;
        size -= transferSize;
    }
}

void main(
    iree_hal_executable_environment_v0_t *environment,
    iree_hal_executable_dispatch_state_v0_t *dispatch_state,
    iree_hal_executable_workgroup_state_v0_t *workgroup_state
);

// Not static: clang can turn byte loops and struct clears into memset calls even with
// -fno-builtin, and the hard-float CSS configs link no libc that would provide it.
void *memset(void *ptr, int value, size_t num) {
    for (size_t i = 0; i < num; i++) {
        ((char *)ptr)[i] = (char)value;
    }
    return ptr;
}

void trap_handler(void) {
    unsigned int mcause;
    asm volatile("csrr %0, mcause" : "=r"(mcause));

    unsigned int mtval;
    asm volatile("csrr %0, mtval" : "=r"(mtval));

    print("Writing failure to mailbox...\n");
    cssFault(mcause, mtval);
}

static inline void setup_trap_handler() {
    unsigned int handler_addr = (unsigned int)trap_handler;
    asm volatile("csrw mtvec, %0" ::"r"(handler_addr));
}

extern uint32_t __itcm_start;
extern uint32_t __stack_start;

void css_sw_main(void *cpu) {

    setup_trap_handler();

#ifdef ENABLE_FP
    print("Enabling FP support...\n");
    riscv_enable_fp();
    print("FP support enabled.\n");
#endif

#ifdef ENABLE_VEC
    print("Enabling Vector support...\n");
    riscv_enable_vec();
    print("Vector support enabled.\n");
#endif

    print("Clearing interrupt...\n");

    clearIrq0(); // clear NSS2CSS IRQ

    int32_t disabledValue = (uint32_t)&__itcm_start;

    print("Preparing parameters...\n");

    iree_hal_executable_environment_v0_t environment;
    iree_hal_executable_dispatch_state_v0_t dispatch_state;
    iree_hal_executable_workgroup_state_v0_t workgroup_state;

    memset(&environment, 0, sizeof(environment));
    memset(&dispatch_state, 0, sizeof(dispatch_state));
    memset(&workgroup_state, 0, sizeof(workgroup_state));

    uint32_t *args = (uint32_t *)readMailbox(0);

    int bindingCount = args[0];

    print("Bindings count: ");
    printInt(args[0]);
    print("\n");

    dispatch_state.binding_count += args[0];
    dispatch_state.binding_ptrs = (void **)&args[1];

    print("Number of arguments: ");
    printInt(dispatch_state.binding_count);
    print("\n");

    for (int i = 0; i < dispatch_state.binding_count; i++) {
        print("Argument ");
        printInt(i);
        print(": ");
        printInt((int)dispatch_state.binding_ptrs[i]);
        print("\n");
    }

    print("Stack starts at ");
    printInt((int)&__stack_start);
    print("\n");

    __stack_start = 0xDEADBEEF; // canary value to detect stack overflows

    print("Executing main...\n");
    main(&environment, &dispatch_state, &workgroup_state);

    if (__stack_start != 0xDEADBEEF) {
        print("Stack overflow detected!\n");
        cssFault(TORQ_CSS_FAULT_STACK_OVERFLOW, __stack_start);
    }

    print("main executed successfully\n");

    print("Writing success to mailbox...\n");
    writeMailbox(0, TORQ_CSS_STATUS_OK);

    print("Raising interrupt...\n");
    raiseIrq1();

    print("Halting...\n");
    halt();
}