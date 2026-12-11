#include "DescGen.h"

#include "torq_api.h"
#include "torq_nss_regs_struct.h"

#include <iostream>
#include <sstream>

using namespace std;

namespace mlir::syna::torq {

inline void add_hdim(torq_ndl_cmd_t &cmd, char type, int size, int stride) {
    cmd.n[cmd.nld + cmd.nhd] = size;
    cmd.s[cmd.nld + cmd.nhd] = stride;
    cmd.t[cmd.nld + cmd.nhd++] = type;
}

inline void add_ldim(torq_ndl_cmd_t &cmd, char type, int size, int stride) {
    if (type == 'B') {
        if (stride == 0)
            stride = 1;
        assert(stride == 1);
    }
    cmd.n[cmd.nld] = size;
    cmd.s[cmd.nld] = stride;
    cmd.t[cmd.nld++] = type;
}

inline void add_sdim(torq_ndl_cmd_t &cmd, char type, int size, int stride) {
    cmd.n[cmd.nld + cmd.nhd + cmd.nsd] = size;
    cmd.s[cmd.nld + cmd.nhd + cmd.nsd] = stride;
    cmd.t[cmd.nld + cmd.nhd + cmd.nsd++] = type;
}

static std::string toStr(const torq_ndl_cmd_t &ndl) {
    ostringstream os;
    os << "\t";
    if (ndl.nld) {
        os << "l{";
        for (size_t i = 0; i < ndl.nld; ++i)
            os << ndl.t[i] << "[" << ndl.n[i] << "," << ndl.s[i] << "]";
        os << "} ";
    }
    if (ndl.nhd) {
        os << "h{";
        for (size_t i = ndl.nld; i < ndl.nld + ndl.nhd; ++i)
            os << ndl.t[i] << "[" << ndl.n[i] << "," << ndl.s[i] << "]";
        os << "} ";
    }
    if (ndl.nsd) {
        os << "s{";
        for (size_t i = ndl.nld + ndl.nhd; i < ndl.nld + ndl.nhd + ndl.nsd; ++i)
            os << ndl.t[i] << "[" << ndl.n[i] << "," << ndl.s[i] << "]";
        os << "} ";
    }
    bool padding = false;
    for (auto p : ndl.p) {
        if (p != 0) {
            padding = true;
            break;
        }
    }
    if (padding) {
        os << "p{" << ndl.p[0];
        for (size_t i = 1; i < TORQ_MAX_ND; ++i)
            os << "," << ndl.p[i];
        os << "} ";
    }
    return os.str();
}

static std::string toSliceLogStr(const torq_cfg_t &cfg) {
    ostringstream os;
    os << "ACT: ";
    if (cfg.act_clip_min == -128 && cfg.act_clip_max == 127 && cfg.act_zero_point == 0) {
        os << "BYP";
    }
    else {
        os << "min: " << cfg.act_clip_min << " max: " << cfg.act_clip_max
           << " zp: " << cfg.act_zero_point;
    }
    return os.str();
}

static std::string toNssLogStr(const torq_cfg_t &cfg) {
    ostringstream os;
    for (size_t i = 0; i < 2; ++i) {
        os << "  slc " << i << ":: start: " << (int)cfg.slc_start[i]
           << " wait: " << (int)cfg.slc_wait[i] << " cfg_addr: " << cfg.slc_cfg_addr[i] << "\n";
    }
    os << "  dma xr:: start: " << (int)cfg.dma_xr_start << " wait: " << (int)cfg.dma_xr_wait
       << "\n";
    os << "  dma xw:: start: " << (int)cfg.dma_xw_start << " wait: " << (int)cfg.dma_xw_wait
       << "\n";

    os << "css start: " << (int)cfg.css_start << " wait: " << (int)cfg.css_wait << "\n";
    os << "css mbx: " << cfg.css_mbx[0] << " " << cfg.css_mbx[1] << " " << cfg.css_mbx[2] << " "
       << cfg.css_mbx[3] << "\n";

    os << "cdma start: " << (int)cfg.cdma_start << " wait: " << (int)cfg.cdma_wait
       << " src_addr: " << cfg.cdma_src_addr << " dst_addr: " << cfg.cdma_dst_addr
       << " len: " << cfg.cdma_len << "\n";

    return os.str();
}

struct TorqCfg::Private {
    torq_cfg_t cfg{};
};

TorqCfg::~TorqCfg() {}

TorqCfg::TorqCfg() : d{new Private} {}

TorqCfg::TorqCfg(TorqCfg &&c) : d(std::move(c.d)) {}

string SliceTask::toLogStr() const {
    ostringstream os;
    os << "CFG " << toSliceLogStr(d->cfg) << "\n";
    os << ref.toLogStr() << "\n";
    const std::vector<MemNdl> *memNdls[6] = {&dedr, &dedr1, &dewr, &debr, &debr1, &deqw};
    for (const auto ndlList : memNdls) {
        for (const auto &ndl : *ndlList) {
            if (!ndl.empty())
                os << ndl.toLogStr() << "\n";
        }
    }
    const RegNdl *regNdls[10] = {&acbw, &acbr, &acpw, &acpr, &cedw,
                                 &cedr, &ceww, &cewr, &cepr, &aldw};
    for (const auto &ndl : regNdls)
        os << ndl->toLogStr() << "\n";

    if (!table.empty()) {
        os << "Table size: " << table.size() << "\n";
        os << "Table values: ";
        for (auto v : table) {
            os << (int)v << " ";
        }
        os << "\n";
    }

    return os.str();
}

bool TorqCfg::begin(TorqHandle h, uint32_t desc_laddr, uint32_t desc_xaddr) const {
    // FIXME: ensure taskCfgBegin() is always followed with taskCfgEnd()
    return torq_task_cfg_begin(h, &d->cfg, desc_laddr, desc_xaddr) == 0;
}

int TorqCfg::end(TorqHandle h) const { return torq_task_cfg_end(h); }

string NssTask::toLogStr() const {
    ostringstream os;
    os << "NSS CFG\n" << toNssLogStr(d->cfg) << "\n";
    const DmaNdl *ndls[4] = {&dixr, &dilw, &doxw, &dolr};
    for (const auto ndl : ndls)
        os << ndl->toLogStr() << "\n";
    return os.str();
}

void NssTask::setDmaParams(DmaParams p) {
    d->cfg.dma_xr_start = p.xrStart;
    d->cfg.dma_xw_start = p.xwStart;
    d->cfg.dma_xr_wait = p.xrWait;
    d->cfg.dma_xw_wait = p.xwWait;
    d->cfg.dma_mtu_xr = p.mtuXr;
    d->cfg.dma_mtu_xw = p.mtuXw;
}

void NssTask::setSliceParams(size_t sliceId, SliceParams p) {
    assert(sliceId < TORQ_SLICES && "slice id beyond the NSS task's slices");
    d->cfg.slc_start[sliceId] = p.start;
    d->cfg.slc_wait[sliceId] = p.wait;
    d->cfg.slc_cfg_addr[sliceId] = p.cfgAddr;
}

void NssTask::setCdmaParams(CDmaParams p) {
    d->cfg.cdma_start = p.start;
    d->cfg.cdma_wait = p.wait;
    d->cfg.cdma_src_addr = p.srcAddr;
    d->cfg.cdma_dst_addr = p.dstAddr;
    d->cfg.cdma_len = p.len;
}

void NssTask::setCssParams(CssParams p) {
    d->cfg.css_start = p.start;
    d->cfg.css_wait = p.wait;

    d->cfg.css_start_addr = p.startAddr;

    for (size_t i = 0; i < 4; ++i)
        d->cfg.css_mbx[i] = p.mbx[i];
}

int NssTask::compile(TorqHandle h, uint32_t desc_laddr, uint32_t desc_xaddr) const {
    if (!begin(h, desc_laddr, desc_xaddr)) {
        return -1;
    }
    bool success = true;

    // FIXME: we may want to set NDLs in one task and run them later
    if (d->cfg.dma_xr_start == 1) {
        success &= dixr.write(h) && dilw.write(h);
    }

    // FIXME: we may want to set NDLs in one task and run them later
    if (d->cfg.dma_xw_start == 1) {
        success &= dolr.write(h) && doxw.write(h);
    }

    if (!success) {
        return -1;
    }

    return end(h);
}

static uint32_t toChars(torq_hw::ALUOp0Mode hwOp) {
    switch (hwOp) {
    case torq_hw::ALUOp0Mode::UNUSED:
    case torq_hw::ALUOp0Mode::MUL:
        return 'MUL';
    case torq_hw::ALUOp0Mode::DBYP:
        return 'DBYP';
    }
    return 'MUL';
}

static uint32_t toChars(torq_hw::ALUOp1Mode hwOp) {
    switch (hwOp) {
    case torq_hw::ALUOp1Mode::ACC:
    case torq_hw::ALUOp1Mode::UNUSED:
        return 'ACC';
    case torq_hw::ALUOp1Mode::SACC:
        return 'SACC';
    case torq_hw::ALUOp1Mode::AMAX:
        return 'AMAX';
    case torq_hw::ALUOp1Mode::AMIN:
        return 'AMIN';
    case torq_hw::ALUOp1Mode::MAX:
        return 'MAX';
    case torq_hw::ALUOp1Mode::MIN:
        return 'MIN';
    case torq_hw::ALUOp1Mode::GT:
        return 'GT';
    case torq_hw::ALUOp1Mode::GE:
        return 'GE';
    case torq_hw::ALUOp1Mode::EQ:
        return 'EQ';
    case torq_hw::ALUOp1Mode::OR:
        return 'OR';
    case torq_hw::ALUOp1Mode::AND:
        return 'AND';
    case torq_hw::ALUOp1Mode::XOR:
        return 'XOR';
    case torq_hw::ALUOp1Mode::NOT:
        return 'NOT';
    case torq_hw::ALUOp1Mode::BOR:
        return 'BOR';
    case torq_hw::ALUOp1Mode::BAND:
        return 'BAND';
    case torq_hw::ALUOp1Mode::BXOR:
        return 'BXOR';
    case torq_hw::ALUOp1Mode::BNOT:
        return 'BNOT';
    case torq_hw::ALUOp1Mode::BYP:
        return 'BYP';
    case torq_hw::ALUOp1Mode::MUL:
        return 'MUL';
    case torq_hw::ALUOp1Mode::SEL:
        return 'SEL';
    }
    return 'ACC';
}

static uint32_t toChars(torq_hw::RoundingMode roundingMode) {
    switch (roundingMode) {
    case torq_hw::RoundingMode::OFF:
        return 'OFF';
    case torq_hw::RoundingMode::NTE:
        return 'NTE';
    case torq_hw::RoundingMode::NTO:
        return 'NTO';
    case torq_hw::RoundingMode::NTP:
        return 'NTP';
    case torq_hw::RoundingMode::NTN:
        return 'NTN';
    case torq_hw::RoundingMode::NTI:
        return 'NTI';
    case torq_hw::RoundingMode::NTZ:
        return 'NTZ';
    case torq_hw::RoundingMode::DBL:
        return 'DBL';
    }
    return 'NTP';
}

static uint32_t toChars(torq_hw::WeightFormat weightFormat) {
    switch (weightFormat) {
    case torq_hw::WeightFormat::SI:
        return 'SI';
    case torq_hw::WeightFormat::UI:
        return 'UI';
    case torq_hw::WeightFormat::BF:
        return 'BF';
    case torq_hw::WeightFormat::FP:
        return 'FP';
    case torq_hw::WeightFormat::NF:
        return 'NF';
    case torq_hw::WeightFormat::FN:
        return 'FN';
    }
    return 0;
}

static uint32_t toChars(torq_hw::NumberFormat numberFormat) {
    switch (numberFormat) {
    case torq_hw::NumberFormat::I:
        return 'I';
    case torq_hw::NumberFormat::BF:
        return 'BF';
    }
    return 'I';
}

static uint32_t toChars(torq_hw::ACTMode actMode) {
    switch (actMode) {
    case torq_hw::ACTMode::ACT:
        return 'ACT';
    case torq_hw::ACTMode::ABS:
        return 'ABS';
    case torq_hw::ACTMode::NEG:
        return 'NEG';
    case torq_hw::ACTMode::CLZ:
        return 'CLZ';
    case torq_hw::ACTMode::CEL:
        return 'CEL';
    case torq_hw::ACTMode::FLR:
        return 'FLR';
    case torq_hw::ACTMode::I2F:
        return 'I2F';
    case torq_hw::ACTMode::F2I:
        return 'F2I';
    case torq_hw::ACTMode::LSL:
        return 'LSL';
    case torq_hw::ACTMode::LSR:
        return 'LSR';
    case torq_hw::ACTMode::ASR:
        return 'ASR';
    }
    return 'ACT';
}

SliceTask::SliceTask(AluMode m) : aluMode(m) { d->cfg.stride = 1; }

void SliceTask::setAluOp0(torq_hw::ALUOp0Mode mode, torq_hw::ALUOp0Mode modeSet1) {
    // Only the first and 4th elements are used
    d->cfg.alu_op0_mode[0] = toChars(mode);
    d->cfg.alu_op0_mode[4] = toChars(modeSet1);
}

void SliceTask::setAluOp1(torq_hw::ALUOp1Mode mode, torq_hw::ALUOp1Mode modeSet1) {
    // Only the first and 4th elements are used
    d->cfg.alu_op1_mode[0] = toChars(mode);
    d->cfg.alu_op1_mode[4] = toChars(modeSet1);
}

void SliceTask::setAluDUnsigned(AluOpUnsigned options) {
    d->cfg.alu_d_unsigned = 0;
    if (options.a0c0)
        d->cfg.alu_d_unsigned |= 0b0001;
    if (options.a0c1)
        d->cfg.alu_d_unsigned |= 0b0010;
    if (options.a1c0)
        d->cfg.alu_d_unsigned |= 0b0100;
    if (options.a1c1)
        d->cfg.alu_d_unsigned |= 0b1000;
}

void SliceTask::setAluWUnsigned(AluOpUnsigned options) {
    d->cfg.alu_w_unsigned = 0;
    if (options.a0c0)
        d->cfg.alu_w_unsigned |= 0b0001;
    if (options.a0c1)
        d->cfg.alu_w_unsigned |= 0b0010;
    if (options.a1c0)
        d->cfg.alu_w_unsigned |= 0b0100;
    if (options.a1c1)
        d->cfg.alu_w_unsigned |= 0b1000;
}

void SliceTask::setAluDUnsigned(uint32_t options) { d->cfg.alu_d_unsigned = options; }

void SliceTask::setAluWUnsigned(uint32_t options) { d->cfg.alu_w_unsigned = options; }

void SliceTask::setActivation(const ActivationParams &p) {
    for (size_t i = 0; i < 4; ++i)
        d->cfg.act_lsh[i] = p.leftShift[i];
    d->cfg.act_rsh = p.rightShift;
    d->cfg.act_clip_min = p.clipMin;
    d->cfg.act_clip_max = p.clipMax;
    d->cfg.act_zero_point = p.zeroPoint;
    d->cfg.act_mode = toChars(p.actMode);
}

void SliceTask::setKernel(const KernelDim &p) {
    d->cfg.kernel_left = p.left;
    d->cfg.kernel_right = p.right;
    d->cfg.kernel_top = p.top;
    d->cfg.kernel_bottom = p.bottom;
}

void SliceTask::setStride(int32_t stride, int32_t strideOffset) {
    d->cfg.stride = stride;
    d->cfg.stride_offset = strideOffset;
}

void SliceTask::setTable(ArrayRef<int32_t> arraytable) {
    if (arraytable.empty()) {
        d->cfg.table = nullptr;
        table.clear();
        return;
    }

    // torq_api copies the whole table memory (TBL_MEM, 512 entries) into the descriptor, so a
    // 256-entry LUT is padded with zeros: the copy must not read past the end of the table.
    constexpr size_t kTableMemEntries = 512;
    assert(arraytable.size() <= kTableMemEntries && "LUT larger than the table memory");
    table.assign(arraytable.begin(), arraytable.end());
    table.resize(kTableMemEntries, 0);
    d->cfg.table = reinterpret_cast<uint8_t *>(table.data());
}

void SliceTask::setPad(const Pad &p) {
    d->cfg.pad_left = p.left;
    d->cfg.pad_right = p.right;
    d->cfg.pad_top = p.top;
    d->cfg.pad_bottom = p.bottom;
    d->cfg.pad_value = p.value;
}

void SliceTask::setActRoundingMode(torq_hw::RoundingMode mode) {
    d->cfg.act_round_mode = toChars(mode);
}

void SliceTask::setAluActDisable(uint32_t alu_disable, uint32_t act_disable) {
    d->cfg.alu_disable = alu_disable;
    d->cfg.act_disable = act_disable;
}

void SliceTask::setWeightFormat(torq_hw::WeightFormat format) {
    d->cfg.wmem_format = toChars(format);
}

void SliceTask::setWBusNumberFormat(torq_hw::NumberFormat format) {
    d->cfg.wbus_format = toChars(format);
}

void SliceTask::setAluNumberFormat(torq_hw::NumberFormat format) {
    d->cfg.alu_format = toChars(format);
}

void SliceTask::setActNumberFormat(torq_hw::NumberFormat format) {
    d->cfg.act_format = toChars(format);
}

void SliceTask::setActSumBits(uint32_t actSumBits) { d->cfg.act_sum_bits = actSumBits; }

void SliceTask::setNoPClear(uint32_t noPClear) { d->cfg.no_p_clear = noPClear; }

bool SliceTask::write(
    TorqHandle h, int slcId, uint32_t &lramAddr, uint32_t &xramAddr, uint32_t &totalCfgSize,
    uint32_t &totalNdlSize
) const {
    if (!begin(h, TORQ_LADDR_APPEND, TORQ_XADDR_APPEND)) {
        return false;
    }
    // REF NDL is a special case and must be written first
    if (ref.write(h, 0, 0) < 0) {
        return false;
    }
    const std::vector<MemNdl> *memNdls[6] = {&dedr, &dedr1, &dewr, &debr, &debr1, &deqw};

    totalNdlSize = 0;

    for (const auto ndlList : memNdls) {
        bool first = true;
        for (const auto &ndl : *ndlList) {
            if (ndl.empty()) {
                // Skip serialization of unused NDLs
                continue;
            }
            auto ndlSize = first ? ndl.write(h, lramAddr, xramAddr)
                                 : ndl.write(h, TORQ_LADDR_APPEND, TORQ_XADDR_APPEND);

            if (ndlSize < 0) {
                return ndlSize;
            }
            first = false;
            xramAddr += ndlSize;
            lramAddr += ndlSize;
            totalNdlSize += ndlSize;
        }
    }
    const RegNdl *regNdls[] = {&acbw,  &acbr, &acpw, &acpr, &cedw,  &cedw1, &cedr,
                               &cedr1, &ceww, &cewr, &cepr, &cepr1, &aldw};
    for (const auto &ndl : regNdls) {

        if (ndl->empty()) {
            // Skip serialization of unused NDLs
            continue;
        }

        if (!ndl->write(h)) {
            return -1;
        }
    }
    if (wMem.data)
        torq_xram_write(h, slcId, 'W', wMem.addr, wMem.size, const_cast<void *>(wMem.data));
    if (bMem.data)
        torq_xram_write(h, slcId, 'B', bMem.addr, bMem.size, const_cast<void *>(bMem.data));
    if (dMem.data)
        torq_xram_write(h, slcId, 'D', dMem.addr, dMem.size, const_cast<void *>(dMem.data));

    int maybeTotalCfgSize = end(h);

    if (maybeTotalCfgSize < 0) {
        return false;
    }

    totalCfgSize = maybeTotalCfgSize;
    return true;
}

template <typename T> string ndlTypeToStr(T d) {
    char *t = (char *)(&d);
    return t[3] ? string{t[3], t[2], t[1], t[0]} : string{t[2], t[1], t[0]};
}

struct Ndl::Private {
    torq_ndl_cmd_t cmd{};
};

Ndl::Ndl() : d{new Private} {}
Ndl::~Ndl() {}
Ndl::Ndl(Ndl &&c) : d(std::move(c.d)) {}

bool Ndl::empty() const { return d->cmd.nld + d->cmd.nhd + d->cmd.nsd == 0; }

void Ndl::setBaseAddress(uint32_t addr) {
    d->cmd.base_addr = addr;
    if (d->cmd.nld > 0 && d->cmd.t[0] == 'b') {
        // Address is expressed in bits as well
        d->cmd.base_addr *= 8;
    }
}

void Ndl::setSyncMode(uint8_t sync_mode, uint8_t sync_nhd) {
    d->cmd.sync_mode = sync_mode;
    d->cmd.sync_nhd = sync_nhd;
}

string MemNdl::toLogStr() const {
    ostringstream os;
    os << ndlTypeToStr(t) << (setId ? std::to_string(setId) : "") << " " << toStr(d->cmd)
       << " addr: " << d->cmd.base_addr;
    if (d->cmd.sync_mode) {
        os << " sync_mode: " << d->cmd.sync_mode << " sync_nhd: " << (int)d->cmd.sync_nhd;
    }
    return os.str();
}

static char toChar(torq_hw::MemDimTag tag) {
    switch (tag) {
    case torq_hw::MemDimTag::X:
        return 'X';
    case torq_hw::MemDimTag::Y:
        return 'Y';
    case torq_hw::MemDimTag::A:
        return 'A';
    case torq_hw::MemDimTag::I:
        return 'I';
    case torq_hw::MemDimTag::J:
        return 'J';
    case torq_hw::MemDimTag::U:
        return 'U';
    case torq_hw::MemDimTag::V:
        return 'V';
    case torq_hw::MemDimTag::G:
        return 'G';
    case torq_hw::MemDimTag::O:
        return 'O';
    case torq_hw::MemDimTag::B:
        return 'B';
    case torq_hw::MemDimTag::D:
        return 'D';
    case torq_hw::MemDimTag::b:
        return 'b';
    }
}

void MemNdl::addHdim(torq_hw::MemDimTag tag, int size, int stride) {
    add_hdim(d->cmd, toChar(tag), size, stride);
}
void MemNdl::addLdim(torq_hw::MemDimTag tag, int size, int stride) {
    add_ldim(d->cmd, toChar(tag), size, stride);
}
void MemNdl::addSdim(torq_hw::MemDimTag tag, int size, int stride) {
    add_sdim(d->cmd, toChar(tag), size, stride);
}

int MemNdl::write(TorqHandle h, uint32_t lramAddr, uint32_t xramAddr) const {
    return torq_ndl_desc_write(h, static_cast<uint32_t>(t), setId, &d->cmd, lramAddr, xramAddr);
}

string RegNdl::toLogStr() const {
    ostringstream os;
    os << ndlTypeToStr(t) << (setId ? std::to_string(setId) : "") << " " << toStr(d->cmd);
    return os.str();
}

static char toChar(torq_hw::RegDimTag tag) {
    switch (tag) {
    case torq_hw::RegDimTag::I:
        return 'I';
    case torq_hw::RegDimTag::B:
        return 'B';
    case torq_hw::RegDimTag::J:
        return 'J';
    case torq_hw::RegDimTag::D:
        return 'D';
    case torq_hw::RegDimTag::K:
        return 'K';
    case torq_hw::RegDimTag::G:
        return 'G';
    case torq_hw::RegDimTag::L:
        return 'L';
    case torq_hw::RegDimTag::S:
        return 'S';
    case torq_hw::RegDimTag::M:
        return 'M';
    case torq_hw::RegDimTag::W:
        return 'W';
    case torq_hw::RegDimTag::N:
        return 'N';
    case torq_hw::RegDimTag::T:
        return 'T';
    }
}

void RegNdl::addHdim(torq_hw::RegDimTag tag, int size, int stride) {
    if (t == CEDR && tag == torq_hw::RegDimTag::S && stride == 0) {
        /// \note: stride is used here for an assertion in torq_api.c
        ///        It looks like this is used to make sure that stride==1 in case of convolution
        ///        \sa ConvPattern::transform() in ConvPattern.c
        ///        \sa note in_reg_ndl_desc_gen() in synapi_api.c
        stride = 1;
    }
    add_hdim(d->cmd, toChar(tag), size, stride);
}
void RegNdl::addLdim(torq_hw::RegDimTag tag, int size, int stride) {
    add_ldim(d->cmd, toChar(tag), size, stride);
}
void RegNdl::addSdim(torq_hw::RegDimTag tag, int size, int stride) {
    add_sdim(d->cmd, toChar(tag), size, stride);
}

bool RegNdl::write(TorqHandle h) const {
    // Register NDL have no size, torq_ndl_desc_write() will return 0 on success
    return torq_ndl_desc_write(h, static_cast<uint32_t>(t), setId, &d->cmd, 0, 0) == 0;
}

bool DmaNdl::write(TorqHandle h) const {
    // Register NDL have no size, torq_ndl_desc_write() will return 0 on success
    return torq_ndl_desc_write(h, static_cast<uint32_t>(t), 0, &d->cmd, 0, 0) == 0;
}

string DmaNdl::toLogStr() const {
    ostringstream os;
    os << ndlTypeToStr(t) << " " << toStr(d->cmd) << " addr: " << d->cmd.base_addr;
    return os.str();
}
void DmaNdl::addDim(int size, int stride) { add_hdim(d->cmd, dimType++, size, stride); }

bool DescGen::open(const std::string &dump_path) {
    _d = torq_open(dump_path.c_str());
    return _d;
}

bool DescGen::close() {
    bool ret = torq_close(_d) == 0;
    _d = nullptr;
    return ret;
}

bool DescGen::nssBegin(uint32_t lramAddr, uint32_t xramAddr) {
    _slcId = -1;
    // FIXME: ensure nssBegin() is always followed with nssEnd()
    return torq_cfg_begin(_d, -1, lramAddr, xramAddr) == 0;
}

int DescGen::nssEnd() {

    int ret = torq_cfg_end(_d);

    // For file dump purpose
    if (ret >= 0)
        torq_run(_d);

    return ret;
}

bool DescGen::beginCfg(int slcIdx, uint32_t lramAddr, uint32_t xramAddr) {
    _slcId = slcIdx;
    // FIXME: ensure cfgBegin() is always followed with cfgEnd()
    return torq_cfg_begin(_d, slcIdx, lramAddr, xramAddr) == 0;
}

int DescGen::endCfg() { return torq_cfg_end(_d); }

const torq_bitstream_segment_t *DescGen::getBitstream() const {
    torq_bitstream_segment_t *bitstream{};
    torq_get_bitstream(_d, &bitstream);
    return bitstream;
}

// CFG bitstream grammar (third_party/torq-hw/ct/torq_api.c): a stream of
// 32-bit words.
//   - register block: header 0x10000000|(n<<16)|reg_offset (bit 31 marks the
//     last block of the stream), then n payload words; an empty block (n == 0)
//     is followed by one bare command word
//   - wait word: 0x60000000|wait_flags; bit 31 (making it 0xE...) marks the
//     last command of the stream
//   - link word: 0x70000000|next_descriptor_laddr (low 24 bits)
// This scanner runs on NSS programs only; those carry CFG segments and
// nothing else (DMA NDLs fold into the CFG stream as register blocks).
// Slice programs are not scanned: their CFG addresses are known from
// SliceTask::write's output parameters. A segment that does not start with
// a block header therefore means the bitstream grammar changed underneath
// us; reject it instead of silently skipping it.

// Register-block offsets and payload word positions, all from the hardware
// register layout headers.
static constexpr uint32_t kDmaXrBlock = offsetof(torq_nss_regs_t, DMA.DMA_XR);
static constexpr uint32_t kDmaXwBlock = offsetof(torq_nss_regs_t, DMA.DMA_XW);
static constexpr uint32_t kSlc0CfgBlock = offsetof(torq_nss_regs_t, SLC0.DE_REGS.DE_CFG);
static constexpr uint32_t kSlc1CfgBlock = offsetof(torq_nss_regs_t, SLC1.DE_REGS.DE_CFG);
static constexpr uint32_t kXrSrcWord =
    (offsetof(torq_nss_regs_t, DMA.DMA_XR.SRC.HEAD) - kDmaXrBlock) / 4;
static constexpr uint32_t kXwDstWord =
    (offsetof(torq_nss_regs_t, DMA.DMA_XW.DST.HEAD) - kDmaXwBlock) / 4;
// The laddr word sits two words before the source/destination address word:
// both channel CFGs end with len, laddr, xlen (or nd) before SRC.HEAD /
// DST.HEAD. The two channels pad their CFG differently at the front, so derive
// the offset from the address word instead of a shared word index -- an index
// that held for XR and pointed at xlen for XW.
static constexpr uint32_t kXrLaddrWord =
    (offsetof(torq_nss_regs_t, DMA.DMA_XR.SRC.HEAD) - kDmaXrBlock) / 4 - 2;
static constexpr uint32_t kXwLaddrWord =
    (offsetof(torq_nss_regs_t, DMA.DMA_XW.DST.HEAD) - kDmaXwBlock) / 4 - 2;
// Pin the sites to the register layout the scanner was written against: if a
// future torq-hw header moves laddr, this fails at compile time instead of
// silently tagging a length as an address.
static_assert(kXrLaddrWord == 3, "DMA_XR laddr word moved in the register layout");
static_assert(kXwLaddrWord == 2, "DMA_XW laddr word moved in the register layout");

// Reason strings name the rule and, where it helps, the word index, so the
// caller's error points at the stream shape instead of just "malformed".
static std::string describeAddrWordsFailure(const char *rule, size_t word, size_t nwords) {
    std::ostringstream os;
    os << rule << " (word " << word << " of " << nwords << ")";
    return os.str();
}

// Register words the relocation table covers, by their absolute offset in the
// NSS register map. A register block covers one of them when its payload range
// [a, a + 4n) contains it; the block does not have to start at the group base,
// so a block emitted from SRC.HEAD, or one shorter than the group but still
// reaching the word, is recorded too. All offsets are 4-byte aligned, so a
// block either covers a whole word or none of it.
struct AddrWordSite {
    uint32_t offset;
    uint32_t tag;
};

static constexpr AddrWordSite kAddrWordSites[] = {
    {kDmaXrBlock + 4 * kXrSrcWord, TORQ_AW_DMA_XR_SRC},
    {kDmaXrBlock + 4 * kXrLaddrWord, TORQ_AW_DMA_XR_LADDR},
    {kDmaXwBlock + 4 * kXwDstWord, TORQ_AW_DMA_XW_DST},
    {kDmaXwBlock + 4 * kXwLaddrWord, TORQ_AW_DMA_XW_LADDR},
    {kSlc0CfgBlock, TORQ_AW_SLC_CFG},
    {kSlc1CfgBlock, TORQ_AW_SLC_CFG},
};

std::optional<std::vector<torq_addr_word_t>> DescGen::getAddrWords() const {
    _addrWordsError.clear();
    std::vector<torq_addr_word_t> out;
    // the bitstream list is prepended per segment (reverse generation order);
    // scan in generation order so the record sequence is deterministic
    std::vector<const torq_bitstream_segment_t *> segments;
    for (const torq_bitstream_segment_t *seg = getBitstream(); seg; seg = seg->next) {
        segments.push_back(seg);
    }
    for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
        const torq_bitstream_segment_t *seg = *it;
        if (seg->xram_addr == AddressConstants::NONE) {
            continue; // dry-run segment, never serialized
        }
        if (seg->size < 4 || (seg->size & 3)) {
            _addrWordsError = "segment size is not a whole number of 32-bit words";
            return std::nullopt;
        }
        const uint32_t *w = reinterpret_cast<const uint32_t *>(seg->data);
        size_t nwords = seg->size / 4;
        uint32_t firstTag = w[0] >> 28;
        if (firstTag != 0x1 && firstTag != 0x9) {
            // NSS programs carry CFG segments only
            _addrWordsError = describeAddrWordsFailure(
                "segment does not start with a register-block header", 0, nwords
            );
            return std::nullopt;
        }
        size_t i = 0;
        while (i < nwords) {
            uint32_t word = w[i];
            switch (word >> 28) {
            case 0x1:
            case 0x9: { // register block (0x9 = last-block marker)
                uint32_t n = (word >> 16) & 0xfff;
                uint32_t a = word & 0xffff;
                if (i + 1 + n > nwords) {
                    _addrWordsError = describeAddrWordsFailure(
                        "register block's payload overruns the segment", i, nwords
                    );
                    return std::nullopt;
                }
                // every covered address word, whatever the block's shape
                for (const AddrWordSite &site : kAddrWordSites) {
                    if (a > site.offset || site.offset + 4 > a + 4 * n) {
                        continue;
                    }
                    uint32_t index = (site.offset - a) / 4;
                    out.push_back(
                        {seg->xram_addr, (uint32_t)(i + 1 + index) * 4, site.tag, w[i + 1 + index]}
                    );
                }
                i += 1 + n;
                if (n == 0) {
                    if (i >= nwords) {
                        _addrWordsError = describeAddrWordsFailure(
                            "empty register block ends the segment", i, nwords
                        );
                        return std::nullopt;
                    }
                    i += 1; // bare command word after an empty block
                }
                break;
            }
            case 0x6: // wait
                i += 1;
                break;
            case 0xE: // wait with last-command marker: the chain terminator
                // must be the last word of its stream; anything after it would
                // be dead space the chain-link word cannot be placed after.
                // The terminator comes from nssEnd() (torq_cfg_end), called
                // once after the whole program is assembled, so this holds by
                // construction; if it ever fires, the terminator placement
                // changed, not the scanner.
                if (i + 1 != nwords) {
                    _addrWordsError = describeAddrWordsFailure(
                        "chain terminator is not the last word of its segment, so the chain-link "
                        "word has nowhere to go",
                        i, nwords
                    );
                    return std::nullopt;
                }
                out.push_back({seg->xram_addr, (uint32_t)i * 4, TORQ_AW_CHAIN_TERM, word});
                i += 1;
                break;
            case 0x7: // link
                out.push_back({seg->xram_addr, (uint32_t)i * 4, TORQ_AW_LINK_LADDR, word});
                i += 1;
                break;
            default:
                // unknown word kind: fail loudly, never desync silently
                _addrWordsError = describeAddrWordsFailure("unknown command word", i, nwords);
                return std::nullopt;
            }
        }
        if (i != nwords) {
            _addrWordsError =
                describeAddrWordsFailure("trailing words after the last command", i, nwords);
            return std::nullopt;
        }
    }
    return out;
}

} // namespace mlir::syna::torq
