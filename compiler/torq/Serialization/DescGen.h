#pragma once

#include "torq_bitstream.h"

#include "torq/Dialect/TorqHW/TorqHWAttrs.h"
#include "torq/Utils/HwInfo.h"

#include <cassert>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmultichar"

namespace mlir::syna::torq {

typedef void *TorqHandle;

enum AddressConstants : uint32_t {
    NONE = 1,             ///< No address
    APPEND = (uint32_t)~0 ///< Append to the current address
};

// One address-carrying word inside an assembled NSS CFG bitstream, found by
// scanning the stream (see DescGen::getAddrWords). xram_addr is the XRAM
// address of the segment holding the word; offset_bytes is the word's byte
// offset within that segment; value is the baked address stored there.
struct torq_addr_word_t {
    uint32_t xram_addr;
    uint32_t offset_bytes;
    uint32_t tag;
    uint32_t value;
};

enum {
    TORQ_AW_NONE = 0,
    TORQ_AW_DMA_XR_SRC = 1,   // DMA_XR.SRC.HEAD.a (XRAM read base)
    TORQ_AW_DMA_XW_DST = 2,   // DMA_XW.DST.HEAD.a (XRAM write base)
    TORQ_AW_DMA_XR_LADDR = 3, // DMA_XR.CFG.laddr (LRAM, 24-bit field)
    TORQ_AW_DMA_XW_LADDR = 4, // DMA_XW.CFG.laddr (LRAM, 24-bit field)
    TORQ_AW_LINK_LADDR = 5,   // next-descriptor link word (LRAM, 24-bit field)
    TORQ_AW_SLC_CFG = 6,      // SLC DE_CFG.desc (LRAM slice program, 24-bit field)
    TORQ_AW_CHAIN_TERM = 7,   // chain terminator (0xE wait+last word); recorded only
    TORQ_AW_CHAIN_LINK = 8,   // reserved chain-link word after the terminator
                              // (LRAM, 24-bit field; appended compiler-side)
    TORQ_AW_XDISP_SRC = 9,    // cross-dispatch preload DMA_XR.SRC.HEAD.a (the
                              // successor executable's code section; resolved
                              // by the runtime at command-buffer stitch)
    TORQ_AW_XDISP_LADDR = 10  // cross-dispatch preload DMA_XR.CFG.laddr
                              // (free-slot base, LRAM 24-bit field)
};

class Ndl {
  public:
    Ndl();
    ~Ndl();
    Ndl(Ndl &&d);
    /// Set memory NDL base address (uneeded for register NDL)
    /// \param addr: base address of the NDL
    void setBaseAddress(uint32_t addr);

    /// Set Multi-agent sync mode
    void setSyncMode(uint8_t sync_mode, uint8_t sync_nhd);

    /// \return true if the NDL is empty
    bool empty() const;

  protected:
    struct Private;
    std::unique_ptr<Private> d;
};

class RegNdl : public Ndl {
  public:
    /// Simple NDL descriptors in CFG_REGS
    enum Type : uint32_t {
        ACBW = 'ACBW', ///< Configures ACT.ACBW agent; DE.BBUS to BREG
        ACBR = 'ACBR', ///< Configures ACT.ACBR agent; BREG to ACT
        ACPW = 'ACPW', ///< Configures CE.ACPW agent;  PBUS to ACT
        ACPR = 'ACPR', ///< Configures CE.ACPR agent;  PRAM to PBUS
        CEDW = 'CEDW', ///< Configures CE.CEDW agent;  DBUS to IRAM
        CEDR = 'CEDR', ///< Configures CE.CEDR agent;  IRAM to ALU (read from IRAM)
        CEWW = 'CEWW', ///< Configures CE.CEWW agent;  WBUS to WRAM
        CEWR = 'CEWR', ///< Configures CE.CEWR agent;  WRAM to ALU
        CEPR = 'CEPR', ///< Configures CE.CEPR agent;  PRAM to ALU
        CEPW = 'CEPW', ///< Configures CE.CEPW agent; ALU to PRAM
        ALDW = 'ALDW'  ///< Configures CE.ALDW agent; IRAM to ALU (write to ALU)
    };

    const Type t;
    int setId;
    RegNdl(Type type, int sid = 0) : t(type), setId(sid) {}
    std::string toLogStr() const;
    void addHdim(torq_hw::RegDimTag tag, int size = 1, int stride = 0);
    void addLdim(torq_hw::RegDimTag tag, int size = 1, int stride = 0);
    void addSdim(torq_hw::RegDimTag tag, int size = 1, int stride = 0);
    /// \return true upon success
    bool write(TorqHandle h) const;
};

class MemNdl : public Ndl {
  public:
    /// Full NDL descriptors in LRAM
    enum Type : uint32_t {
        /// Describes the original compute task by definition; Some dimensions affect CFG_REGS
        /// \warning Must be written first
        REF = 'REF',
        DEDR = 'DEDR', ///< LRAM to DBUS
        DEWR = 'DEWR', ///< LRAM to WBUS
        DEBR = 'DEBR', ///< LRAM to DE.BBUS
        DEQW = 'DEQW'  ///< DE.QBUS to LRAM
    };

    Type t;
    int setId;
    MemNdl(Type type, int sid = 0) : t(type), setId(sid) {}
    std::string toLogStr() const;
    void addHdim(torq_hw::MemDimTag tag, int size = 1, int stride = 0);
    void addLdim(torq_hw::MemDimTag tag, int size = 1, int stride = 0);
    void addSdim(torq_hw::MemDimTag tag, int size = 1, int stride = 0);
    /// \return length of generated NDL in memory
    int write(TorqHandle h, uint32_t lramAddr, uint32_t xramAddr) const;
};

class DmaNdl : public Ndl {
  public:
    /// Simple NDL descriptors in CFG_REGS
    enum Type : uint32_t {
        DIXR = 'DIXR', ///< XRAM to DMA.XR
        DILW = 'DILW', ///<
        DOXW = 'DOXW', ///<
        DOLR = 'DOLR'  ///<
    };
    const Type t;
    DmaNdl(Type type) : t(type) {}
    std::string toLogStr() const;
    void addDim(int size, int stride);
    /// \return true upon success
    bool write(TorqHandle h) const;

  private:
    char dimType = '0';
};

class TorqCfg {
  public:
    TorqCfg();
    ~TorqCfg();

    TorqCfg(TorqCfg &&d);

    bool begin(TorqHandle h, uint32_t desc_laddr, uint32_t desc_xaddr) const;

    /// \return total length of generated task descriptor
    int end(TorqHandle h) const;

  protected:
    struct Private;
    std::unique_ptr<Private> d;
};

/// Convolution padding shape and value
struct Pad {
    int32_t left;
    int32_t right;
    int32_t top;
    int32_t bottom;
    int32_t value;
};

/// Convolution kernel shape
struct KernelDim {
    uint32_t left;
    uint32_t right;
    uint32_t top;
    uint32_t bottom;
};

struct ActivationParams {
    uint32_t leftShift[4];
    int32_t rightShift;
    int32_t zeroPoint;
    int32_t clipMin;
    int32_t clipMax;
    torq_hw::ACTMode actMode;
};

struct SliceParams {
    char start;
    char wait;
    uint32_t cfgAddr;
};

struct CssParams {
    char start;
    char wait;
    uint32_t startAddr;
    uint32_t mbx[4];
};

struct CDmaParams {
    bool start;
    bool wait;
    int len;
    int srcAddr;
    int dstAddr;
};

struct DmaParams {
    bool xrStart;
    bool xwStart;
    bool xrWait;
    bool xwWait;
    // AXI burst length: burst = (1 << mtu) beats. Each beat is 8 bytes.
    // e.g. mtu=2 -> 4 beats (32B), mtu=3 -> 8 beats (64B), mtu=4 -> 16 beats (128B).
    uint32_t mtuXr; // MTU for DMA read (XR) channel. Set via --torq-dma-in-mtu.
    uint32_t mtuXw; // MTU for DMA write (XW) channel. Set via --torq-dma-out-mtu.
};

class NssTask : public TorqCfg {
  public:
    DmaNdl dixr{DmaNdl::DIXR};
    DmaNdl dilw{DmaNdl::DILW};
    DmaNdl doxw{DmaNdl::DOXW};
    DmaNdl dolr{DmaNdl::DOLR};

    NssTask() = default;

    int compile(
        TorqHandle h, uint32_t desc_laddr = AddressConstants::APPEND,
        uint32_t desc_xaddr = AddressConstants::APPEND
    ) const;
    std::string toLogStr() const;

    void setSliceParams(size_t sliceId, SliceParams p);
    void setDmaParams(DmaParams p);
    void setCdmaParams(CDmaParams p);
    void setCssParams(CssParams p);
};

enum class AluMode : size_t { UNDEFINED, G64x4 = 4, G32x8 = 8, G16x16 = 16 };

struct DumpMemInfo {
    uint32_t addr{0xDEADBEEF};
    const void *data{};
    size_t size{};
};

/// List of descriptors for a given ALU execution
class SliceTask : public TorqCfg {
  public:
    const AluMode aluMode;

    /// REF is a special NDL and must be the first one written
    MemNdl ref{MemNdl::REF};
    /// Other memory based flexible NDLs
    std::vector<MemNdl> memndls;
    std::vector<RegNdl> regndls;

    std::vector<MemNdl> dedr;
    std::vector<MemNdl> dedr1;
    std::vector<MemNdl> dewr;
    std::vector<MemNdl> debr;
    std::vector<MemNdl> debr1;
    std::vector<MemNdl> deqw;
    /// Fixed register based NDLs
    RegNdl acbw{RegNdl::ACBW};
    RegNdl acbr{RegNdl::ACBR};
    RegNdl acpw{RegNdl::ACPW};
    RegNdl acpr{RegNdl::ACPR};
    RegNdl cedw{RegNdl::CEDW};
    RegNdl cedw1{RegNdl::CEDW, 1};
    RegNdl cedr{RegNdl::CEDR};
    RegNdl cedr1{RegNdl::CEDR, 1};
    RegNdl ceww{RegNdl::CEWW};
    RegNdl cewr{RegNdl::CEWR};
    RegNdl cepr{RegNdl::CEPR};
    RegNdl cepr1{RegNdl::CEPR, 1};
    RegNdl aldw{RegNdl::ALDW};
    std::vector<int32_t> table; ///< Optional activation table

    DumpMemInfo wMem;
    DumpMemInfo bMem;
    DumpMemInfo dMem;

    SliceTask(AluMode m = AluMode::UNDEFINED);

    bool isValid() const { return aluMode != AluMode::UNDEFINED; }

    std::string toLogStr() const;

    void
    setAluOp0(torq_hw::ALUOp0Mode mode, torq_hw::ALUOp0Mode modeSet1 = torq_hw::ALUOp0Mode::UNUSED);
    void
    setAluOp1(torq_hw::ALUOp1Mode mode, torq_hw::ALUOp1Mode modeSet1 = torq_hw::ALUOp1Mode::UNUSED);

    struct AluOpUnsigned {
        bool a0c0; // even ALUs, even cycles
        bool a0c1; // even ALUs, odd cycles
        bool a1c0; // odd ALUs, even cycles
        bool a1c1; // odd ALUs, odd cycles
    };
    void setAluDUnsigned(AluOpUnsigned options);
    void setAluWUnsigned(AluOpUnsigned options);
    void setAluDUnsigned(uint32_t options);
    void setAluWUnsigned(uint32_t options);

    void setActivation(const ActivationParams &p);
    void setKernel(const KernelDim &p);
    void setStride(int32_t stride, int32_t strideOffset);
    void setTable(ArrayRef<int32_t> table);
    void setPad(const Pad &p);

    void setActRoundingMode(torq_hw::RoundingMode mode);
    void setAluActDisable(uint32_t alu_disable, uint32_t act_disable);
    void setWeightFormat(torq_hw::WeightFormat format);
    void setWBusNumberFormat(torq_hw::NumberFormat format);
    void setAluNumberFormat(torq_hw::NumberFormat format);
    void setActNumberFormat(torq_hw::NumberFormat format);
    void setActSumBits(uint32_t actSumBits);
    void setNoPClear(uint32_t noPClear);

    /// Write a Torq task
    /// \param xramAddr will be updated with the next available XRAM address
    /// \param lramAddr will be updated with the next available LRAM address
    /// \param totalCfgSize will be updated with the total length of the generated CFG task
    /// descriptor \param totalNdlSize will be updated with the total length of the generated NDLs
    /// \return true if success, otherwise false
    bool write(
        TorqHandle h, int slcId, uint32_t &lramAddr, uint32_t &xramAddr, uint32_t &totalCfgSize,
        uint32_t &totalNdlSize
    ) const;
};

/// Torq Descriptor Generator
class DescGen {
  public:
    DescGen() : _d(nullptr) {}
    ~DescGen() {
        if (_d)
            close();
    }
    bool open(const std::string &dump_path = "");

    bool close();

    TorqHandle get() const { return _d; }

    bool nssBegin(uint32_t lramAddr, uint32_t xramAddr);

    /// \return total length of generated descriptor
    int nssEnd();

    bool beginCfg(int slcIdx, uint32_t lramAddr, uint32_t xramAddr);

    int getCurrentSliceId() const { return _slcId; }

    /// \return total length of generated descriptor
    int endCfg();

    const torq_bitstream_segment_t *getBitstream() const;

    /// Address-carrying words found by scanning the assembled CFG bitstream.
    /// Returns an empty optional when a stream is malformed; addrWordsError()
    /// then says which grammar rule the stream broke, including the word index
    /// when the shape of the stream is at fault.
    std::optional<std::vector<torq_addr_word_t>> getAddrWords() const;
    const std::string &addrWordsError() const { return _addrWordsError; }

  private:
    TorqHandle _d;
    int _slcId;
    // last getAddrWords() failure reason, for the caller's diagnostic
    mutable std::string _addrWordsError;
};

} // namespace mlir::syna::torq

#pragma clang diagnostic pop
