// SPDX-License-Identifier: GPL-2.0
// Copyright 2025 Synaptics Incorporated

#include "torq_core_linux.h"
#include "torq_kernel_log.h"
#include "torq_reg_define.h"
#include "torq_devfreq.h"

#define SYNA_NPU_DEV_NAME "torq"
#define IOVA_ALIGN 4096
#define NPU_RESET_INTERVAL 10
#define TORQ_IRQ_TIMEOUT_MS 5000

/* Special CSS mailbox 0 status/fault codes (keep in sync with runtime/torq_hw/inc/TorqCssFaults.h) */
#define TORQ_CSS_FAULT_CDMA_ERR       0xFFFFFFFCU
#define TORQ_CSS_FAULT_CDMA_ADDR      0xFFFFFFFDU
#define TORQ_CSS_FAULT_STACK_OVERFLOW 0xFFFFFFFEU
#define TORQ_CSS_STATUS_OK            0xFFFFFFFFU

/* CSS debug ring buffer layout in DTCM */
#define CSS_DEBUG_BUFFER_SIZE       16
#define CSS_DEBUG_BUFFER_DATA_SIZE  (CSS_DEBUG_BUFFER_SIZE - 8)
#define CSS_DEBUG_BUFFER_BASE       (REG_ADDR__SYNPU_HV_DTCM + REG_SIZE__SYNPU_HV_DTCM - CSS_DEBUG_BUFFER_SIZE)
#define CSS_DEBUG_BUFFER_WRITE_ADDR (CSS_DEBUG_BUFFER_BASE)
#define CSS_DEBUG_BUFFER_READ_ADDR  (CSS_DEBUG_BUFFER_BASE + 4)
#define CSS_DEBUG_BUFFER_DATA_ADDR  (CSS_DEBUG_BUFFER_BASE + 8)


static int torq_attach_binding(struct torq_file_inst *inst, struct torq_attach_binding_req *req);
static int torq_detach_binding(struct torq_file_inst *inst, struct torq_detach_binding_req *req);

#define REQUIRE_DEVICE_LOCK(cmd)  ((cmd == TORQ_IOCTL_START_NETWORK) || \
               (cmd == TORQ_IOCTL_RUN_NETWORK) || \
               (cmd == TORQ_IOCTL_WAIT_NETWORK) || \
               (cmd == TORQ_IOCTL_STOP_NETWORK) || \
               (cmd == TORQ_IOCTL_DESTROY_NETWORK) || \
               (cmd == TORQ_IOCTL_ATTACH_BINDING) || \
               (cmd == TORQ_IOCTL_DETACH_BINDING))

/* --------------------------------------------------------------------------
* Sysfs Statistics Interface
*
* /sys/class/misc/torq/statistics/inference_time
*
* Read  : Cumulative inference time in us since last reset
*         NPU Load (%) = (value * 100) / 1000000  (1-sec window)
* Write : Reset counter to 0
* --------------------------------------------------------------------------
*/

static ssize_t torq_inference_time_show(struct device *dev,
                                        struct device_attribute *attr, char *buf)
{
    struct torq_module *torq_dev = dev_get_drvdata(dev->parent);
    return sysfs_emit(buf, "%lld\n",
                      atomic64_read(&torq_dev->total_inference_time_us));
}

static ssize_t torq_inference_time_store(struct device *dev,
                                         struct device_attribute *attr,
                                         const char *buf, size_t count)
{
    struct torq_module *torq_dev = dev_get_drvdata(dev->parent);
    atomic64_set(&torq_dev->total_inference_time_us, 0);
    return count;
}

static DEVICE_ATTR_RW(torq_inference_time);

static struct attribute *torq_stats_attrs[] = {
    &dev_attr_torq_inference_time.attr,
    NULL,
};

static const struct attribute_group torq_stats_group = {
    .name  = "statistics",
    .attrs = torq_stats_attrs,
};

static int torq_power_on(struct torq_module *torq_dev)
{
    int ret;

    LOG_ENTER();
    ret = clk_prepare_enable(torq_dev->core_clk);
    if (ret) {
       KLOGE("error enabling clock");
       return ret;
    }
    return ret;
}

static int torq_power_off(struct torq_module *torq_dev)
{
    LOG_ENTER();
    clk_disable_unprepare(torq_dev->core_clk);
    return 0;
}

static irqreturn_t torq_synpu_irq_handler(int irq, void *ptr)
{
    struct torq_module *torq_dev = (struct torq_module *)ptr;
    uint32_t status;
    uint32_t css_fault_irq;
    bool nss_done;
    bool css_fault;

    status = readl(torq_dev->reg_map + RA_(NSS,STATUS));
    css_fault_irq = readl(torq_dev->reg_map + RA_(CSS,MBX_IRQ_2));
    nss_done = !!(status & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_NSS));
    css_fault = !!(css_fault_irq & 1);

    KLOGD("SYNPU IRQ: status=0x%x css_fault_irq=0x%x", status, css_fault_irq);

    if (css_fault) {
        writel(0, torq_dev->reg_map + RA_(CSS,MBX_IRQ_2));
    }

    if (nss_done) {
        writel(1, torq_dev->reg_map + RA_(NSS,STATUS));
    }

    if (!nss_done && !css_fault)
        return IRQ_NONE;

    /* Latch css_fault before releasing job_running so another CPU sees css_fault if it observes job_running == 0 */
    if (css_fault) {
        WRITE_ONCE(torq_dev->css_fault, true);
    }

    if (!atomic_xchg(&torq_dev->job_running, 0))
        return IRQ_HANDLED;

    torq_dev->interrupt_status = status;

    torq_devfreq_job_complete(torq_dev);
    complete(&torq_dev->job_completion);

    return IRQ_HANDLED;
}

static const char *torq_riscv_mcause_reason(uint32_t cause)
{
    switch (cause) {
    case 0:
        return "instruction address misaligned";
    case 1:
        return "instruction access fault";
    case 2:
        return "illegal instruction";
    case 3:
        return "breakpoint";
    case 4:
        return "load address misaligned";
    case 5:
        return "load access fault";
    case 6:
        return "store/AMO address misaligned";
    case 7:
        return "store/AMO access fault";
    case 8:
        return "environment call from U-mode";
    case 9:
        return "environment call from S-mode";
    case 11:
        return "environment call from M-mode";
    case 12:
        return "instruction page fault";
    case 13:
        return "load page fault";
    case 15:
        return "store/AMO page fault";
    default:
        return "unknown or implementation-defined cause";
    }
}

static void torq_dump_css_mailbox_status(struct torq_module *torq_dev)
{
    uint32_t mbx_dat0;
    uint32_t mbx_dat1;
    uint32_t mbx_irq0;
    uint32_t mbx_irq1;
    uint32_t mbx_irq2;
    uint32_t mbx_irq3;
    bool css_fault;

    css_fault = READ_ONCE(torq_dev->css_fault);
    mbx_dat0 = readl(torq_dev->reg_map + RA_(CSS, MBX_DAT_0));
    mbx_dat1 = readl(torq_dev->reg_map + RA_(CSS, MBX_DAT_1));
    mbx_irq0 = readl(torq_dev->reg_map + RA_(CSS, MBX_IRQ_0)) & 1;
    mbx_irq1 = readl(torq_dev->reg_map + RA_(CSS, MBX_IRQ_1)) & 1;
    mbx_irq2 = readl(torq_dev->reg_map + RA_(CSS, MBX_IRQ_2)) & 1;
    mbx_irq3 = readl(torq_dev->reg_map + RA_(CSS, MBX_IRQ_3)) & 1;

    KLOGE("CSS mailboxes: DAT0=0x%08x DAT1=0x%08x, IRQ=(%u,%u,%u,%u), latched_css_fault=%u",
          mbx_dat0, mbx_dat1, mbx_irq0, mbx_irq1, mbx_irq2, mbx_irq3,
          css_fault ? 1 : 0);

    switch (mbx_dat0) {
    case TORQ_CSS_FAULT_CDMA_ERR:
        KLOGE("CSS fault: CDMA transfer error (status=0x%08x)", mbx_dat1);
        break;
    case TORQ_CSS_FAULT_CDMA_ADDR:
        KLOGE("CSS fault: invalid CDMA address (addr=0x%08x)", mbx_dat1);
        break;
    case TORQ_CSS_FAULT_STACK_OVERFLOW:
        KLOGE("CSS fault: stack overflow detected (canary=0x%08x)", mbx_dat1);
        break;
    case TORQ_CSS_STATUS_OK:
        break;
    default:
        if (css_fault || mbx_irq2) {
            if (mbx_dat0 >> 31) {
                KLOGE("CSS fault: RISC-V interrupt (cause=%u, mcause=0x%08x, mtval=0x%08x)",
                      mbx_dat0 & 0x7fffffff, mbx_dat0, mbx_dat1);
            } else {
                KLOGE("CSS fault: RISC-V exception: %s (cause=%u, mcause=0x%08x, mtval=0x%08x)",
                      torq_riscv_mcause_reason(mbx_dat0), mbx_dat0, mbx_dat0, mbx_dat1);
            }
        }
        break;
    }
}

static void torq_dump_register_status(struct torq_module *torq_dev)
{
    uint32_t nss_status;
    uint32_t cpu_status;
    uint32_t cpu_pcstart;
    uint32_t cpu_csr[8];
    uint64_t mcycle;
    uint64_t minstret;
    int index;

    nss_status = readl(torq_dev->reg_map + RA_(NSS,STATUS));
    cpu_status = readl(torq_dev->reg_map +
                       REG_ADDR__SYNPU_HV_CPU_REGS + REG_ADDR__TORQ_CPU_REGS_STATUS);
    cpu_pcstart = readl(torq_dev->reg_map +
                        REG_ADDR__SYNPU_HV_CPU_REGS + REG_ADDR__TORQ_CPU_REGS_PCSTART);

    for (index = 0; index < ARRAY_SIZE(cpu_csr); index++) {
        cpu_csr[index] = readl(torq_dev->reg_map +
                               REG_ADDR__SYNPU_HV_CPU_REGS +
                               REG_ADDR__TORQ_CPU_REGS_CSR_0 + index * sizeof(uint32_t));
    }

    mcycle = ((uint64_t)cpu_csr[5] << 32) | cpu_csr[4];
    minstret = ((uint64_t)cpu_csr[7] << 32) | cpu_csr[6];

    KLOGE("Register status: NSS=0x%x (NSS=%u XR=%u XW=%u SLC0=%u SLC1=%u), "
          "CPU=0x%x (HALTED=%u FAULT=%u), PCSTART=0x%x",
          nss_status,
          (nss_status >> REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_NSS) & 1,
          (nss_status >> REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_XR) & 1,
          (nss_status >> REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_XW) & 1,
          (nss_status >> REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_SLC0) & 1,
          (nss_status >> REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_SLC1) & 1,
          cpu_status,
          (cpu_status >> REG_FIELD_POS__TORQ_CPU_REGS_STATUS_HALTED) & 1,
          (cpu_status >> REG_FIELD_POS__TORQ_CPU_REGS_STATUS_FAULT) & 1,
          cpu_pcstart);
    KLOGE("RISC-V exported CSRs: PC=0x%x mepc=0x%x mtval=0x%x mcause=0x%x",
          cpu_csr[0], cpu_csr[1], cpu_csr[2], cpu_csr[3]);
    KLOGE("RISC-V counters: mcycle=0x%llx minstret=0x%llx",
          (unsigned long long)mcycle, (unsigned long long)minstret);

    if ((cpu_status >> REG_FIELD_POS__TORQ_CPU_REGS_STATUS_FAULT) & 1) {
        KLOGE("RISC-V CPU fault: %s (cause=%u, interrupt=%u, mepc=0x%x, mtval=0x%x)",
              torq_riscv_mcause_reason(cpu_csr[3] & 0x7fffffff),
              cpu_csr[3] & 0x7fffffff, cpu_csr[3] >> 31,
              cpu_csr[1], cpu_csr[2]);
    }

    torq_dump_css_mailbox_status(torq_dev);
}

static void torq_quiesce_hardware(struct torq_module *torq_dev)
{
    /* 1. Disable all NPU interrupt generation */
    writel(0, torq_dev->reg_map + RA_(NSS,CTRL));
    writel(0, torq_dev->reg_map + RA_(CSS,IEN_HST));

    /* 2. Assert hardware reset to kill in-flight DMA engines and CPU */
    reset_control_assert(torq_dev->core_rst);
    udelay(NPU_RESET_INTERVAL);
    reset_control_deassert(torq_dev->core_rst);

    /* 3. Wait for any active IRQ handler to finish before clearing latched fault state */
    synchronize_irq(torq_dev->job_irq);

    /* 4. Reconcile devfreq and tracking state if aborted mid-flight */
    WRITE_ONCE(torq_dev->css_fault, false);
    if (atomic_xchg(&torq_dev->job_running, 0)) {
        torq_devfreq_job_complete(torq_dev);
        complete_all(&torq_dev->job_completion);
    }
}

/*
 * Take the NPU back from the resident network, if any: quiesce the hardware and move the device
 * from the network's IOMMU domain back to the default one. Called with device_lock held.
 */
static int torq_evict_network(struct torq_module *torq_dev)
{
    struct torq_network *net = torq_dev->resident_network;
    int ret;

    if (!net) {
        return 0;
    }

    if (atomic_read(&torq_dev->job_running)) {
        KLOGE("Evicting network %d while job in flight, forcing hardware reset", net->network_id);
    }
    torq_quiesce_hardware(torq_dev);

    /* Detach network domain from hardware and attach dma domain back */
    iommu_detach_device(net->domain, torq_dev->iommu_device);
    ret = iommu_attach_device(torq_dev->default_domain, torq_dev->iommu_device);
    if (ret < 0) {
        KLOGE("Critical: Failed to revert to default domain for network %d: %d", net->network_id, ret);
        /* Continue cleanup */
    }

    torq_dev->resident_network = NULL;
    torq_dev->active_network = NULL;
    mutex_lock(&torq_dev->css_debug_lock);
    torq_dev->active_inst = NULL;
    mutex_unlock(&torq_dev->css_debug_lock);
    KLOGI("hardware released from network %d usage", net->network_id);

    return ret;
}

static void torq_cleanup_network_resources(struct torq_module *torq_dev, struct torq_network *net)
{
    struct torq_binding_entry *binding, *binding_tmp;
    struct torq_lram_segment *segment, *tmp;

    /* Stop the NPU and detach the network's domain before unmapping anything the NPU can reach */
    if (torq_dev->resident_network == net) {
        torq_evict_network(torq_dev);
    }

    list_for_each_entry_safe(binding, binding_tmp, &net->binding_list, list) {
        list_del(&binding->list);
        if (net->domain && binding->xram_addr && binding->mapped_size) {
            iommu_unmap(net->domain, binding->xram_addr, binding->mapped_size);
        }
        if (binding->attachment && binding->sgt) {
            dma_buf_unmap_attachment(binding->attachment, binding->sgt, DMA_BIDIRECTIONAL);
            dma_buf_detach(binding->dmabuf, binding->attachment);
        }
        if (binding->dmabuf) {
            dma_buf_put(binding->dmabuf);
        }
        kfree(binding);
    }

    list_for_each_entry_safe(segment, tmp, &net->lram_segments, list) {
        list_del(&segment->list);
        kfree(segment->data);
        kfree(segment);
    }

    if (net->domain) {
        if (net->xram_start && net->size) {
            iommu_unmap(net->domain, net->xram_start, net->size);
            net->iova_mapped = false;
            net->xram_start = 0;
            net->size = 0;
        }
        iommu_domain_free(net->domain);
        net->domain = NULL;
    }

    if (net->attachment && net->sgt) {
        dma_buf_unmap_attachment(net->attachment, net->sgt, DMA_BIDIRECTIONAL);
        dma_buf_detach(net->dmabuf, net->attachment);
        net->attachment = NULL;
        net->sgt = NULL;
    }

    if (net->dmabuf) {
        dma_buf_put(net->dmabuf);
        net->dmabuf = NULL;
    }
}

static struct torq_network *torq_find_network_in_instance(struct torq_file_inst *inst, uint32_t network_id)
{
    return xa_load(&inst->networks_xa, network_id);
}

static struct torq_lram_segment *torq_find_lram_segment(struct torq_network *net, uint32_t addr)
{
    struct torq_lram_segment *segment;

    list_for_each_entry(segment, &net->lram_segments, list) {
        if (segment->addr == addr) {
            return segment;
        }
    }
    return NULL;
}

static void torq_commit_lram_to_hw(void __iomem *lram_base, uint32_t addr,
                                   const uint8_t *data, size_t size)
{
    int index = 0;
    size_t bytes_remaining = size;
    size_t memcpy_bytes;
    size_t bytes_for_read_modify;
    uint32_t lram_update;
    uint32_t aligned_addr, offset, mask;

    if (addr + size > REG_SIZE__SYNPU_HV_LRAM) {
        KLOGE("Attempt to write beyond LRAM size: addr=0x%x, size=%zu", addr, size);
        return;
    }

    /* Handle unaligned start */
    if (addr & 0x3) {
        aligned_addr = addr & ~0x03;
        offset = addr & 0x3;
        bytes_for_read_modify = min(bytes_remaining, (size_t)(4 - offset));
        mask = ((1U << (bytes_for_read_modify * 8)) - 1) << (offset * 8);

        lram_update = readl(lram_base + aligned_addr);
        lram_update &= ~mask;

        for (index = 0; index < bytes_for_read_modify; index++) {
            lram_update |= ((uint32_t)data[index]) << ((offset + index) * 8);
        }

        writel(lram_update, lram_base + aligned_addr);
        bytes_remaining -= bytes_for_read_modify;
        addr += bytes_for_read_modify;
        data += bytes_for_read_modify;
    }

    if (bytes_remaining >= 4) {
        memcpy_bytes = bytes_remaining & ~0x03;
        memcpy_toio(lram_base + addr, data, memcpy_bytes);
        bytes_remaining -= memcpy_bytes;
        addr += memcpy_bytes;
        data += memcpy_bytes;
    }

    /* Handle unaligned end */
    if (bytes_remaining) {
        lram_update = readl(lram_base + addr);
        mask = (1U << (bytes_remaining * 8)) - 1;
        lram_update &= ~mask;

        for (index = 0; index < bytes_remaining; index++) {
            lram_update |= ((uint32_t)data[index]) << (index * 8);
        }

        writel(lram_update, lram_base + addr);
    }
}

static void torq_commit_network_lram(struct torq_module *torq_dev, struct torq_network *net)
{
    struct torq_lram_segment *segment;
    int segment_count __maybe_unused = 0; /* only read by the logs */

    if (!list_empty(&net->lram_segments)) {
        KLOGD("Loading LRAM segments to hardware for network %d", net->network_id);
        list_for_each_entry(segment, &net->lram_segments, list) {
            KLOGI("Loading segment %d: %zu bytes at offset 0x%x",
                  segment_count, segment->size, segment->addr);
            /* Copy segment data to hardware at the specified address */
            torq_commit_lram_to_hw(torq_dev->reg_map + REG_ADDR__SYNPU_HV_LRAM, segment->addr, segment->data, segment->size);
            segment_count++;
        }

        KLOGD("Successfully loaded %d LRAM segments for network %d",
              segment_count, net->network_id);
    }
}

static int torq_add_lram_segment(struct torq_network *net, unsigned int addr,
                                 size_t size, const void *data)
{    
    struct torq_lram_segment *segment;

    if (addr + size > REG_SIZE__SYNPU_HV_LRAM) {
        KLOGE("Attempt to add LRAM segment beyond LRAM size: addr=0x%x, size=%zu", addr, size);
        return -EINVAL;
    }

    segment = kzalloc(sizeof(*segment), GFP_KERNEL);
    if (!segment) {
        KLOGE("Failed to allocate LRAM segment");
        return -ENOMEM;
    }

    segment->data = kmalloc(size, GFP_KERNEL);
    if (!segment->data) {
        KLOGE("Failed to allocate LRAM segment data");
        kfree(segment);
        return -ENOMEM;
    }

    segment->addr = addr;
    segment->size = size;
    memcpy(segment->data, data, size);
    list_add_tail(&segment->list, &net->lram_segments);

    KLOGD("Created new LRAM segment at addr 0x%x, size %zu in network:%d", addr, size, net->network_id);
    return 0;
}

static int torq_get_hw_info(struct torq_file_inst *inst, struct torq_get_hw_info_req *req)
{
    // Query hardware information
    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    req->hw_id = HW_ID_SL2610;

    KLOGD("Reporting hardware ID: 0x%x (instance pid:%d)",
          req->hw_id, inst->pid);

    return 0;
}

static int torq_load_network(struct torq_module *torq_dev, struct torq_network *net);

static int torq_create_network(struct torq_file_inst *inst, struct torq_create_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;
    struct dma_buf *dmabuf;
    struct iommu_domain *domain;
    uint32_t network_id;
    int ret;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    if (req->dmabuf_fd < 0) {
        KLOGE("Invalid dmabuf_fd: %d", req->dmabuf_fd);
        return -EINVAL;
    }

    if (req->xram_start & (IOVA_ALIGN - 1)) {
        KLOGE("IOMMU address 0x%x not aligned to %d bytes", req->xram_start, IOVA_ALIGN);
        return -EINVAL;
    }

    KLOGD("(%d) Creating network with dmabuf_fd=%d, xram_start=0x%x",
          inst->pid, req->dmabuf_fd, req->xram_start);

    dmabuf = dma_buf_get(req->dmabuf_fd);
    if (IS_ERR(dmabuf)) {
        KLOGE("Failed to get DMA buffer from fd %d: %ld", req->dmabuf_fd, PTR_ERR(dmabuf));
        return PTR_ERR(dmabuf);
    }

    /* Create new unmanged IOMMU domain to manage networks address space */
    domain = iommu_domain_alloc(torq_dev->pdev->dev.bus);
    if (!domain) {
        KLOGE("Failed to allocate IOMMU domain for network");
        dma_buf_put(dmabuf);
        return -ENOMEM;
    }

    net = kzalloc(sizeof(*net), GFP_KERNEL);
    if (!net) {
        KLOGE("Failed to allocate network structure");
        iommu_domain_free(domain);
        dma_buf_put(dmabuf);
        return -ENOMEM;
    }

    net->dmabuf = dmabuf;
    net->dmabuf_fd = req->dmabuf_fd;
    net->domain = domain;
    net->xram_start = req->xram_start;
    net->size = dmabuf->size;
    net->lram_cached = false;
    INIT_LIST_HEAD(&net->lram_segments);
    INIT_LIST_HEAD(&net->binding_list);

    /* Attach the XRAM dmabuf to the device: its scatter list is mapped into the network's domain */
    KLOGD("(%d) mapping network xram space to device dma domain", inst->pid);
    net->attachment = dma_buf_attach(dmabuf, torq_dev->iommu_device);
    if (IS_ERR(net->attachment)) {
        ret = PTR_ERR(net->attachment);
        KLOGE("Failed to attach DMA buffer: %d", ret);
        goto err_free;
    }
    net->sgt = dma_buf_map_attachment(net->attachment, DMA_BIDIRECTIONAL);
    if (IS_ERR(net->sgt)) {
        ret = PTR_ERR(net->sgt);
        KLOGE("Failed to map DMA buffer attachment: %d", ret);
        dma_buf_detach(dmabuf, net->attachment);
        goto err_free;
    }

    /* store instance in xarry and use allocated id to refer network*/
    ret = xa_alloc(&inst->networks_xa, &network_id, net, XA_LIMIT(1, UINT_MAX), GFP_KERNEL);
    if (ret) {
        KLOGE("Failed to allocate network ID in XArray: %d", ret);
        dma_buf_unmap_attachment(net->attachment, net->sgt, DMA_BIDIRECTIONAL);
        dma_buf_detach(dmabuf, net->attachment);
        goto err_free;
    }

    net->network_id = network_id;
    req->network_id = net->network_id;

    KLOGI("Created network Id %d for pid %d", net->network_id, inst->pid);

    /* raise the NPU frequency while the model loads rather than in its first job */
    torq_devfreq_network_create(torq_dev);

    /*
     * Load the network now, while the model loads, if no other network is resident, so that its
     * first start finds it resident. Otherwise, or if this fails, its first start loads it.
     */
    mutex_lock(&torq_dev->device_lock);
    if (!torq_dev->resident_network && torq_load_network(torq_dev, net) < 0) {
        KLOGI("Network %d not loaded at creation, it loads at its first start", net->network_id);
    }
    mutex_unlock(&torq_dev->device_lock);

    return 0;

err_free:
    iommu_domain_free(domain);
    dma_buf_put(dmabuf);
    kfree(net);
    return ret;
}

/*
 * Give the NPU to a network: attach its IOMMU domain to the device (mapping its XRAM there the
 * first time), load its LRAM and reset the NPU. Called with device_lock held and no network
 * resident.
 */
static int torq_load_network(struct torq_module *torq_dev, struct torq_network *net)
{
    int ret;

    KLOGI("attach iova domain of network %d to device", net->network_id);
    /* Attach network's domain to hardware device */
    ret = iommu_attach_device(net->domain, torq_dev->iommu_device);
    if (ret < 0) {
        KLOGE("Failed to attach network domain to device: %d", ret);
        return ret;
    }

    /* The domain is set up at its first attach, so it can only be mapped after it */
    if (!net->iova_mapped) {
        /* Map DMA buffer to the network's IOMMU domain */
        KLOGD("Mapping DMA buffer of network %d to its domain at 0x%x", net->network_id, net->xram_start);
        ret = iommu_map_sg(net->domain, net->xram_start, net->sgt->sgl,
                           net->sgt->orig_nents, IOMMU_READ | IOMMU_WRITE, GFP_KERNEL);
        if (ret < 0) {
            KLOGE("Failed to map SG table to network IOMMU domain: %d", ret);
            iommu_detach_device(net->domain, torq_dev->iommu_device);
            iommu_attach_device(torq_dev->default_domain, torq_dev->iommu_device);
            return ret;
        }
        net->iova_mapped = true;
    }

    torq_dev->resident_network = net;

    /* write the network specific LRAM space, LRAM updates for network expected to be serialized */
    net->lram_cached = true;
    torq_commit_network_lram(torq_dev, net);

    /* reset the module before running a new network, so that its runs start from the same state */
    reset_control_assert(torq_dev->core_rst);
    udelay(NPU_RESET_INTERVAL);
    reset_control_deassert(torq_dev->core_rst);

    return 0;
}

static int torq_start_network(struct torq_file_inst *inst, struct torq_start_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;
    int ret;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        KLOGE("Network %d not found in instance", req->network_id);
        return -ENOENT;
    }

    KLOGD("Starting network:%d (pid:%d)",req->network_id, inst->pid);

    if (torq_dev->active_network) {
        KLOGE("Hardware busy with network %d",
              torq_dev->active_network->network_id);
        return -EBUSY; /* application can retry on EBUSY return */
    }

    /*
     * A network that is still resident from its previous start keeps its domain, LRAM and NPU
     * state: a job only needs its NSS tasks not to be overwritten while they run, and the reset
     * is only for reproducibility between networks.
     */
    if (torq_dev->resident_network != net) {
        /*
         * The eviction only fails to move the device back to the default domain, which it logs;
         * the load below attaches the new network's domain in its place, so it goes on anyway.
         */
        torq_evict_network(torq_dev);
        ret = torq_load_network(torq_dev, net);
        if (ret < 0) {
            return ret;
        }
    }

    torq_dev->active_network = net;

    mutex_lock(&torq_dev->css_debug_lock);
    torq_dev->active_inst = inst;
    writel(0, torq_dev->reg_map + CSS_DEBUG_BUFFER_WRITE_ADDR);
    writel(0, torq_dev->reg_map + CSS_DEBUG_BUFFER_READ_ADDR);
    mutex_unlock(&torq_dev->css_debug_lock);

    return 0;
}

static int torq_run_network(struct torq_file_inst *inst, struct torq_run_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;
    int ret;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        KLOGE("Network %d not found in instance", req->network_id);
        return -ENOENT;
    }

    if (torq_dev->active_network != net) {
        KLOGE("Network %d not attached to hardware", req->network_id);
        return -ENODEV;
    }

    if (atomic_read_acquire(&torq_dev->job_running)) {
        KLOGE("Network %d: job already in flight", req->network_id);
        return -EBUSY;
    }

    if (READ_ONCE(torq_dev->css_fault)) {
        KLOGE("Network %d: resetting hardware after unhandled CSS fault", req->network_id);
        torq_dump_register_status(torq_dev);
        torq_quiesce_hardware(torq_dev);
    }

    KLOGD("Running job on network %d with code entry 0x%x", req->network_id, req->code_entry);

    /* Clear any stale CSS fault mailbox interrupt before arming job_running */
    writel(0, torq_dev->reg_map + RA_(CSS, MBX_IRQ_2));
    wmb();

    reinit_completion(&torq_dev->job_completion);
    torq_dev->interrupt_status = 0;
    atomic_set(&torq_dev->job_running, 1);

    writel(RF_LSH(NSS, CFG_LINK_EN, 1) | RF_BMSK_LSH(NSS, CFG_DESC, req->code_entry),
           torq_dev->reg_map + RA_(NSS,CFG));

    writel(RF_LSH(NSS, CTRL_IEN_NSS, 1), torq_dev->reg_map + RA_(NSS,CTRL));

    writel(RF_LSH(CSS, IEN_HST_NSS, 1) | RF_LSH(CSS, IEN_HST_MBX2, 1),
           torq_dev->reg_map + RA_(CSS,IEN_HST));

    wmb();

    ret = torq_devfreq_job_start(torq_dev);
    if (ret) {
        atomic_set(&torq_dev->job_running, 0);
        return ret;
    }

    torq_dev->inference_start = ktime_get();

    writel(RF_LSH(NSS, START_NSS, 1), torq_dev->reg_map + RA_(NSS,START));

    wmb();

    return 0;
}

static int torq_wait_network(struct torq_file_inst *inst, struct torq_wait_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;
    uint32_t reg_val;
    int ret;
    bool job_complete;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        KLOGE("Network %d not found in instance", req->network_id);
        return -ENOENT;
    }

    if (torq_dev->active_network != net) {
        KLOGE("Network %d not attached to hardware", req->network_id);
        return -ENODEV;
    }

    KLOGD("Waiting for job completion on network %d with wait_bits=0x%x", req->network_id, req->wait_bits);

    ret = wait_for_completion_timeout(&torq_dev->job_completion,
                                      msecs_to_jiffies(TORQ_IRQ_TIMEOUT_MS));

    if (ret == 0) {
        KLOGE("Job timeout on network %d after %d ms", req->network_id, TORQ_IRQ_TIMEOUT_MS);
        torq_dump_register_status(torq_dev);
        torq_quiesce_hardware(torq_dev);
        return -ETIMEDOUT;
    }

    if (READ_ONCE(torq_dev->css_fault)) {
        KLOGE("CSS fault on network %d", req->network_id);
        torq_dump_register_status(torq_dev);
        torq_quiesce_hardware(torq_dev);
        return -EIO;
    }

    /* Read the final status from interrupt handler */
    reg_val = torq_dev->interrupt_status;
    /* Check if the specific wait bits are satisfied */
    job_complete = true;

    if (req->wait_bits & (1 << TORQ_IOCTL_WAIT_BITMASK_NSS)) {
        job_complete = job_complete && (reg_val & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_NSS));
    }
    if (req->wait_bits & (1 << TORQ_IOCTL_WAIT_BITMASK_DMA_IN)) {
        job_complete = job_complete && (reg_val & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_XR));
    }
    if (req->wait_bits & (1 << TORQ_IOCTL_WAIT_BITMASK_DMA_OUT)) {
        job_complete = job_complete && (reg_val & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_XW));
    }
    if (req->wait_bits & (1 << TORQ_IOCTL_WAIT_BITMASK_SLC_0)) {
        job_complete = job_complete && (reg_val & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_SLC0));
    }
    if (req->wait_bits & (1 << TORQ_IOCTL_WAIT_BITMASK_SLC_1)) {
        job_complete = job_complete && (reg_val & (1 << REG_FIELD_POS__SYNPU_NSS_REGS_STATUS_SLC1));
    }

    if (!job_complete) {
        KLOGE("Interrupt triggered, but all expected bits not set..network: %d, status: 0x%x, wait_bits: 0x%x", 
              req->network_id, reg_val, req->wait_bits);
        torq_dump_register_status(torq_dev);
        torq_quiesce_hardware(torq_dev);
        return -EIO;
    }

    /* Accumulate inference time (in microseconds) for NPU load calculation */
    atomic64_add(ktime_us_delta(ktime_get(), torq_dev->inference_start),
                 &torq_dev->total_inference_time_us);

    return 0;
}

/*
 * End the use of the NPU by a network. The network stays resident (domain attached, LRAM loaded)
 * until another network starts or it is destroyed, so that starting it again costs nothing.
 */
static int torq_stop_network(struct torq_file_inst *inst, struct torq_stop_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    KLOGD("Stopping network %d", req->network_id);

    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        KLOGE("Network %d not found in instance", req->network_id);
        return -ENOENT;
    }

    if (torq_dev->active_network != net) {
        KLOGE("Network %d not currently active (active: %d)", net->network_id,
              torq_dev->active_network ? torq_dev->active_network->network_id : 0);
        return -EPERM;
    }

    if (atomic_read(&torq_dev->job_running)) {
        KLOGE("Stopping network %d while job in flight, forcing hardware reset", net->network_id);
        torq_quiesce_hardware(torq_dev);
    } else {
        /* Disable NPU interrupt generation until the next job */
        writel(0, torq_dev->reg_map + RA_(NSS,CTRL));
        writel(0, torq_dev->reg_map + RA_(CSS,IEN_HST));
    }

    torq_dev->active_network = NULL;
    mutex_lock(&torq_dev->css_debug_lock);
    torq_dev->active_inst = NULL;
    mutex_unlock(&torq_dev->css_debug_lock);

    return 0;
}

static int torq_destroy_network(struct torq_file_inst *inst, struct torq_destroy_network_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;

    if (!inst || !req) {
        KLOGE("Invalid parameters: inst=%p, req=%p", inst, req);
        return -EINVAL;
    }

    KLOGD("Destroying network %d", req->network_id);

    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        KLOGE("Network %d not found in instance", req->network_id);
        return -ENOENT;
    }

    if (torq_dev->active_network == net) {
        KLOGE("Cannot destroy network %d: still attached to hardware", req->network_id);
        return -EBUSY;
    }

    torq_cleanup_network_resources(torq_dev, net);

    xa_erase(&inst->networks_xa, req->network_id);
    kfree(net);

    KLOGI("Network %d destroyed successfully", req->network_id);
    return 0;
}


static int torq_write_lram(struct torq_file_inst *inst, struct torq_write_lram_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    struct torq_network *net;
    void *lram_data;
    int ret;

    if (!req->data || req->size == 0) {
        KLOGE("Invalid LRAM write parameters");
        return -EINVAL;
    }

    lram_data = kmalloc(req->size, GFP_KERNEL);
    if (!lram_data) {
        KLOGE("Failed to allocate kernel buffer for LRAM write");
        return -ENOMEM;
    }

    if (copy_from_user(lram_data, req->data, req->size)) {
        KLOGE("Failed to copy LRAM data from user space");
        kfree(lram_data);
        return -EFAULT;
    }

    net = xa_load(&inst->networks_xa, req->network_id);
    if (!net) {
        KLOGE("Network %d not found for LRAM write", req->network_id);
        kfree(lram_data);
        return -ENOENT;
    }

    /* Skip duplicates to prevent list from growing unnecessarily */
    if (!net->lram_cached) {
        ret = torq_add_lram_segment(net, req->addr, req->size, lram_data);
        if (ret == 0) {
            KLOGI("[LRAM_CACHE] Network %d: LRAM added (first write)", req->network_id);
        }
    } else {
        KLOGI("[LRAM_CACHE] Network %d: LRAM already cached (skipping duplicate write)", req->network_id);
        ret = 0;
    }

    /* commit to HW if the network is already loaded */
    mutex_lock(&torq_dev->device_lock);
    if (torq_dev->resident_network == net) {
        torq_commit_lram_to_hw(torq_dev->reg_map, req->addr, lram_data, req->size);
    }
    mutex_unlock(&torq_dev->device_lock);

    kfree(lram_data);
    return ret;
}

static int torq_read_lram(struct torq_file_inst *inst, struct torq_read_lram_req *req)
{
    struct torq_network *net;
    struct torq_lram_segment *segment;
    size_t copy_size;

    if (!req->data || req->size == 0) {
        KLOGE("Invalid LRAM read parameters");
        return -EINVAL;
    }

    net = xa_load(&inst->networks_xa, req->network_id);
    if (!net) {
        KLOGE("Network %d not found for LRAM read", req->network_id);
        return -ENOENT;
    }

    segment = torq_find_lram_segment(net, req->addr);
    if (!segment) {
        KLOGE("LRAM segment at addr 0x%x not found", req->addr);
        return -ENOENT;
    }

    copy_size = min(req->size, segment->size);
    if (copy_to_user(req->data, segment->data, copy_size)) {
        KLOGE("Failed to copy LRAM data to user space");
        return -EFAULT;
    }

    return 0;
}

static void torq_read_mem_from_hw(void __iomem *reg_base, uint32_t addr,
                                  uint8_t *data, size_t size)
{
    uint32_t offset = addr & 0x3;
    uint32_t aligned_addr = addr & ~0x03;
    uint32_t word;
    size_t chunk;

    /* we can only read aligned 32-bit words */
    while (size) {
        word = readl(reg_base + aligned_addr);
        chunk = min(size, (size_t)(4 - offset));
        memcpy(data, (uint8_t *)&word + offset, chunk);
        size -= chunk;
        data += chunk;
        aligned_addr += 4;
        offset = 0;
    }
}

/* Runs without the device/instance locks so logs can be drained while a job is in flight */
static int torq_read_css_debug_buffer(struct torq_file_inst *inst,
                                      struct torq_read_css_debug_buffer_req *req)
{
    struct torq_module *torq_dev = inst->torq_device;
    uint32_t write_count;
    uint32_t read_count;
    size_t capacity;
    size_t copied = 0;
    size_t chunk;
    uint8_t *buf;
    int ret = 0;

    if (!req->data || req->size == 0) {
        KLOGE("Invalid CSS debug buffer read parameters");
        return -EINVAL;
    }

    capacity = min_t(size_t, (size_t)req->size, (size_t)CSS_DEBUG_BUFFER_DATA_SIZE);
    buf = kmalloc(capacity, GFP_KERNEL);
    if (!buf) {
        return -ENOMEM;
    }

    mutex_lock(&torq_dev->css_debug_lock);

    /* only the instance currently owning the hardware may touch the debug buffer */
    if (!torq_dev->active_network || torq_dev->active_inst != inst) {
        mutex_unlock(&torq_dev->css_debug_lock);
        kfree(buf);
        return -ENODEV;
    }

    write_count = readl(torq_dev->reg_map + CSS_DEBUG_BUFFER_WRITE_ADDR);
    read_count = readl(torq_dev->reg_map + CSS_DEBUG_BUFFER_READ_ADDR);

    if (write_count > CSS_DEBUG_BUFFER_DATA_SIZE || read_count > CSS_DEBUG_BUFFER_DATA_SIZE) {
        KLOGE("Invalid CSS debug buffer counters (write: %u, read: %u)", write_count, read_count);
        mutex_unlock(&torq_dev->css_debug_lock);
        kfree(buf);
        return -EIO;
    }

    if (write_count == read_count) {
        mutex_unlock(&torq_dev->css_debug_lock);
        kfree(buf);
        req->size = 0;
        return 0;
    }

    /* The write counter wrapped, drain up to the end of the ring first */
    if (write_count < read_count) {
        chunk = min(capacity, (size_t)(CSS_DEBUG_BUFFER_DATA_SIZE - read_count));
        torq_read_mem_from_hw(torq_dev->reg_map, CSS_DEBUG_BUFFER_DATA_ADDR + read_count,
                              buf, chunk);
        copied += chunk;
        read_count += chunk;
        if (read_count == CSS_DEBUG_BUFFER_DATA_SIZE) {
            read_count = 0;
        }
    }

    if (read_count < write_count && copied < capacity) {
        chunk = min(capacity - copied, (size_t)(write_count - read_count));
        torq_read_mem_from_hw(torq_dev->reg_map, CSS_DEBUG_BUFFER_DATA_ADDR + read_count,
                              buf + copied, chunk);
        copied += chunk;
        read_count += chunk;
    }

    if (copy_to_user(req->data, buf, copied)) {
        KLOGE("Failed to copy CSS debug buffer data to user space");
        ret = -EFAULT;
    } else {
        writel(read_count, torq_dev->reg_map + CSS_DEBUG_BUFFER_READ_ADDR);
        req->size = copied;
    }

    mutex_unlock(&torq_dev->css_debug_lock);

    kfree(buf);
    return ret;
}


static int torq_iommu_map_sg_at_offset(struct iommu_domain *domain, dma_addr_t iova,
                                       struct sg_table *sgt, size_t byte_offset,
                                       size_t map_size)
{
    struct scatterlist *sg;
    size_t remaining_skip = byte_offset;
    size_t mapped = 0;
    int i;
    int ret;

    for_each_sg(sgt->sgl, sg, sgt->orig_nents, i) {
        phys_addr_t sg_phys_addr = sg_phys(sg);
        size_t sg_len = sg->length;

        if (remaining_skip >= sg_len) {
            remaining_skip -= sg_len;
            continue;
        }

        sg_phys_addr += remaining_skip;
        sg_len -= remaining_skip;
        remaining_skip = 0;

        if (sg_len > map_size - mapped) {
            sg_len = map_size - mapped;
        }

        ret = iommu_map(domain, iova + mapped, sg_phys_addr, sg_len, IOMMU_READ | IOMMU_WRITE,
                        GFP_KERNEL);
        if (ret) {
            if (mapped) {
                iommu_unmap(domain, iova, mapped);
            }
            return ret;
        }

        mapped += sg_len;
        if (mapped == map_size) {
            return 0;
        }
    }

    if (mapped) {
        iommu_unmap(domain, iova, mapped);
    }
    return -EINVAL;
}

static int torq_remap_net_xram_range(struct torq_network *net, unsigned int xram_addr, size_t size)
{
    size_t xram_offset;

    if (!net || !net->domain || !net->sgt) {
        return -EINVAL;
    }
    if (xram_addr < net->xram_start) {
        return -EINVAL;
    }

    xram_offset = xram_addr - net->xram_start;
    if (xram_offset > net->size || size > net->size - xram_offset) {
        return -ERANGE;
    }

    return torq_iommu_map_sg_at_offset(net->domain, xram_addr, net->sgt, xram_offset, size);
}

static int torq_attach_binding(struct torq_file_inst *inst, struct torq_attach_binding_req *req)
{
    struct torq_module *torq_dev;
    struct torq_network *net;
    struct torq_binding_entry *entry;
    struct torq_binding_entry *iter;
    struct dma_buf *dmabuf;
    struct dma_buf_attachment *attachment;
    struct sg_table *sgt;
    dma_addr_t net_start;
    dma_addr_t net_end;
    dma_addr_t bind_start;
    dma_addr_t bind_end;
    bool overlaps_net;
    size_t map_size;
    size_t unmapped;
    int ret;


    if (!inst || !req) {
        return -EINVAL;
    }
    if (req->dmabuf_fd < 0 || !req->binding_size) {
        return -EINVAL;
    }
    if ((req->xram_addr & (IOVA_ALIGN - 1)) || (req->data_offset & (IOVA_ALIGN - 1))) {
        return -EINVAL;
    }

    torq_dev = inst->torq_device;
    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        return -ENOENT;
    }
    if (torq_dev->active_network != net) {
        return -ENODEV;
    }
    if (atomic_read(&torq_dev->job_running)) {
        KLOGE("Cannot attach binding while job is in flight");
        return -EBUSY;
    }

    map_size = ALIGN(req->binding_size, IOVA_ALIGN);
    if (req->xram_addr < net->xram_start) {
        return -ERANGE;
    }

    net_start   = net->xram_start;
    net_end     = net->xram_start + net->size;
    bind_start  = req->xram_addr;
    bind_end    = req->xram_addr + map_size;
    overlaps_net = bind_start < net_end && net_start < bind_end;

    list_for_each_entry(iter, &net->binding_list, list) {
        unsigned int iter_end = iter->xram_addr + iter->mapped_size;
        unsigned int req_end = req->xram_addr + map_size;
        if (req->xram_addr < iter_end && iter->xram_addr < req_end) {
            return -EBUSY;
        }
    }

    dmabuf = dma_buf_get(req->dmabuf_fd);
    if (IS_ERR(dmabuf)) {
        return PTR_ERR(dmabuf);
    }

    if (req->data_offset > dmabuf->size || map_size > dmabuf->size - req->data_offset) {
        ret = -ERANGE;
        goto fail_put_dmabuf;
    }

    attachment = dma_buf_attach(dmabuf, torq_dev->iommu_device);
    if (IS_ERR(attachment)) {
        ret = PTR_ERR(attachment);
        goto fail_put_dmabuf;
    }

    sgt = dma_buf_map_attachment(attachment, DMA_BIDIRECTIONAL);
    if (IS_ERR(sgt)) {
        ret = PTR_ERR(sgt);
        goto fail_detach_dmabuf;
    }

    entry = kzalloc(sizeof(*entry), GFP_KERNEL);
    if (!entry) {
        ret = -ENOMEM;
        goto fail_unmap_attachment;
    }

    if (overlaps_net) {
      unmapped = iommu_unmap(net->domain, req->xram_addr, map_size);
      if (unmapped != map_size) {
        ret = -EFAULT;
        goto fail_free_entry;
      }
    }

    ret = torq_iommu_map_sg_at_offset(net->domain, bind_start, sgt, req->data_offset,
                                      map_size);
    if (ret) {
        torq_remap_net_xram_range(net, req->xram_addr, map_size);
        goto fail_free_entry;
    }

    entry->dmabuf = dmabuf;
    entry->attachment = attachment;
    entry->sgt = sgt;
    entry->xram_addr = req->xram_addr;
    entry->data_offset = req->data_offset;
    entry->mapped_size = map_size;
    entry->replaced_net_mapping = overlaps_net;
    list_add_tail(&entry->list, &net->binding_list);
    return 0;

fail_free_entry:
    kfree(entry);
fail_unmap_attachment:
    dma_buf_unmap_attachment(attachment, sgt, DMA_BIDIRECTIONAL);
fail_detach_dmabuf:
    dma_buf_detach(dmabuf, attachment);
fail_put_dmabuf:
    dma_buf_put(dmabuf);
    return ret;
}

static int torq_detach_binding(struct torq_file_inst *inst, struct torq_detach_binding_req *req)
{
    struct torq_module *torq_dev;
    struct torq_network *net;
    struct torq_binding_entry *entry;
    size_t map_size;
    size_t unmapped;
    int ret;

    if (!inst || !req) {
        return -EINVAL;
    }
    if (!req->binding_size) {
        return -EINVAL;
    }
    if ((req->xram_addr & (IOVA_ALIGN - 1)) || (req->data_offset & (IOVA_ALIGN - 1))) {
        return -EINVAL;
    }

    torq_dev = inst->torq_device;
    net = torq_find_network_in_instance(inst, req->network_id);
    if (!net) {
        return -ENOENT;
    }
    if (torq_dev->active_network != net) {
        return -ENODEV;
    }
    if (atomic_read(&torq_dev->job_running)) {
        KLOGE("Cannot detach binding while job is in flight");
        return -EBUSY;
    }

    map_size = ALIGN(req->binding_size, IOVA_ALIGN);
    entry = NULL;
    list_for_each_entry(entry, &net->binding_list, list) {
        if (entry->xram_addr == req->xram_addr && entry->data_offset == req->data_offset &&
            entry->mapped_size == map_size) {
            break;
        }
    }
    if (!entry || &entry->list == &net->binding_list) {
        return -ENOENT;
    }

    list_del(&entry->list);
    unmapped = iommu_unmap(net->domain, entry->xram_addr, entry->mapped_size);
    ret = (unmapped == entry->mapped_size) ? 0 : -EFAULT;
    if (!ret) {
        if (entry->replaced_net_mapping)
          ret = torq_remap_net_xram_range(net, entry->xram_addr, entry->mapped_size);
    }

    dma_buf_unmap_attachment(entry->attachment, entry->sgt, DMA_BIDIRECTIONAL);
    dma_buf_detach(entry->dmabuf, entry->attachment);
    dma_buf_put(entry->dmabuf);
    kfree(entry);
    return ret;
}

static long torq_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    unsigned int dir;
    union torq_ioctl_arg data;
    struct torq_file_inst *inst = filp->private_data;
    int ret = 0;

    if (inst == NULL) {
        KLOGE("error getting torq_file_inst from file data");
        return -EFAULT;
    }

    dir = _IOC_DIR(cmd);
    if (_IOC_SIZE(cmd) > sizeof(data))
        return -EINVAL;

    if (!(dir & _IOC_WRITE))
        memset(&data, 0, sizeof(data));
    else if (copy_from_user(&data, (void __user *)arg, _IOC_SIZE(cmd)))
        return -EFAULT;

    /* handled outside the instance lock so it can run while a job is being waited on */
    if (cmd == TORQ_IOCTL_READ_CSS_DEBUG_BUFFER) {
        ret = torq_read_css_debug_buffer(inst, &data.css_debug_buffer_read_request);
        if (ret)
            return ret;

        if (copy_to_user((void __user *)arg, &data, _IOC_SIZE(cmd))) {
            KLOGE("error copying css debug buffer details back to user");
            return -EFAULT;
        }
        return 0;
    }

    mutex_lock(&inst->inst_mutex);
    if (REQUIRE_DEVICE_LOCK(cmd)) {
        mutex_lock(&inst->torq_device->device_lock);
    }

    switch (cmd) {

        case TORQ_IOCTL_GET_HW_INFO:
            KLOGD("torq_ioctl get hw info:(pid:%d)", inst->pid);
            ret = torq_get_hw_info(inst, &data.get_hw_info_request);
        break;

        case TORQ_IOCTL_CREATE_NETWORK:
            KLOGD("torq_ioctl create network:(pid:%d)", inst->pid);
            ret = torq_create_network(inst, &data.create_network_request);
            if (ret)
                break;

            if (copy_to_user((void __user *)arg, &data, _IOC_SIZE(cmd))) {
                struct torq_network *net = xa_erase(&inst->networks_xa, data.create_network_request.network_id);
                if (net) {
                    /* the network may already be set up and resident */
                    mutex_lock(&inst->torq_device->device_lock);
                    torq_cleanup_network_resources(inst->torq_device, net);
                    mutex_unlock(&inst->torq_device->device_lock);
                    kfree(net);
                }
                KLOGE("error copying network details back to user");
                ret = -EFAULT;
            }
        break;

        case TORQ_IOCTL_START_NETWORK:
            ret = torq_start_network(inst, &data.start_network_request);
        break;

        case TORQ_IOCTL_RUN_NETWORK:
            KLOGD("torq_ioctl run network:(pid:%d)", inst->pid);
            ret = torq_run_network(inst, &data.run_network_request);
        break;

        case TORQ_IOCTL_WAIT_NETWORK:
            KLOGD("torq_ioctl wait network:(pid:%d)", inst->pid);
            ret = torq_wait_network(inst, &data.wait_network_request);
        break;

        case TORQ_IOCTL_STOP_NETWORK:
            KLOGD("torq_ioctl stop network:(pid:%d)", inst->pid);
            ret = torq_stop_network(inst, &data.stop_network_request);
        break;

        case TORQ_IOCTL_DESTROY_NETWORK:
            KLOGD("torq_ioctl destroy network:(pid:%d)", inst->pid);
            ret = torq_destroy_network(inst, &data.destroy_network_request);
        break;

        case TORQ_IOCTL_WRITE_LRAM:
            KLOGD("torq_ioctl write lram:%d 0x%x:0x%x", inst->pid, TORQ_IOCTL_WRITE_LRAM, TORQ_IOCTL_WRITE_LRAM_32);
            ret = torq_write_lram(inst, &data.lram_write_request);
        break;

        case TORQ_IOCTL_READ_LRAM:
            KLOGD("torq_ioctl read lram:%d", inst->pid);
            ret = torq_read_lram(inst, &data.lram_read_request);
        break;

        case TORQ_IOCTL_ATTACH_BINDING:
            KLOGD("torq_ioctl attach binding:(pid:%d)", inst->pid);
            ret = torq_attach_binding(inst, &data.attach_binding_request);
        break;

        case TORQ_IOCTL_DETACH_BINDING:
            KLOGD("torq_ioctl detach binding:(pid:%d)", inst->pid);
            ret = torq_detach_binding(inst, &data.detach_binding_request);
        break;

        default:
            KLOGE("unknown ioctl cmd::0x%x", cmd);
            ret = -ENOTTY;
    }

    if (REQUIRE_DEVICE_LOCK(cmd)) {
        mutex_unlock(&inst->torq_device->device_lock);
    }
    mutex_unlock(&inst->inst_mutex);
    return ret;
}

static long torq_compat_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
    struct torq_file_inst *inst = filp->private_data;
    struct torq_write_lram_req lram_write_64;
    struct torq_write_lram_req_32compat lram_write_32;
    struct torq_read_lram_req lram_read_64;
    struct torq_read_lram_req_32compat lram_read_32;
    struct torq_read_css_debug_buffer_req debug_read_64;
    struct torq_read_css_debug_buffer_req_32compat debug_read_32;    
    int ret = 0;

    switch (cmd) {
        case TORQ_IOCTL_WRITE_LRAM_32:
            if (copy_from_user(&lram_write_32, (void __user *)arg, _IOC_SIZE(cmd))) {
                KLOGE("error copying lram data from user\n");
                return -EFAULT;
            }
            lram_write_64.network_id = lram_write_32.network_id;
            lram_write_64.addr = lram_write_32.addr;
            lram_write_64.size = lram_write_32.size;
            lram_write_64.data = compat_ptr(lram_write_32.data);
            mutex_lock(&inst->inst_mutex);
            ret = torq_write_lram(inst, &lram_write_64);
            mutex_unlock(&inst->inst_mutex);
        break;

        case TORQ_IOCTL_READ_LRAM_32:
            if (copy_from_user(&lram_read_32, (void __user *)arg, _IOC_SIZE(cmd))) {
                KLOGE("error copying lram data from user\n");
                return -EFAULT;
            }
            lram_read_64.network_id = lram_read_32.network_id;
            lram_read_64.addr = lram_read_32.addr;
            lram_read_64.size = lram_read_32.size;
            lram_read_64.data = compat_ptr(lram_read_32.data);
            mutex_lock(&inst->inst_mutex);
            ret = torq_read_lram(inst, &lram_read_64);
            mutex_unlock(&inst->inst_mutex);
        break;

        case TORQ_IOCTL_READ_CSS_DEBUG_BUFFER_32:
            if (copy_from_user(&debug_read_32, (void __user *)arg, _IOC_SIZE(cmd))) {
                KLOGE("error copying css debug buffer request from user\n");
                return -EFAULT;
            }
            debug_read_64.network_id = debug_read_32.network_id;
            debug_read_64.size = debug_read_32.size;
            debug_read_64.data = compat_ptr(debug_read_32.data);
            ret = torq_read_css_debug_buffer(inst, &debug_read_64);
            if (ret)
                break;

            debug_read_32.size = debug_read_64.size;
            if (copy_to_user((void __user *)arg, &debug_read_32, _IOC_SIZE(cmd))) {
                KLOGE("error copying css debug buffer details back to user\n");
                ret = -EFAULT;
            }
        break;

        default:
            ret = torq_ioctl(filp, cmd, arg);
    }

    return ret;
}

static int torq_open(struct inode *inode, struct file *filp)
{
    struct torq_module *torq_dev;
    struct torq_file_inst *inst = NULL;

    LOG_ENTER();

    torq_dev = container_of(filp->private_data, struct torq_module, misc_dev);

    inst = kzalloc(sizeof(struct torq_file_inst), GFP_KERNEL);
    if (!inst) {
        KLOGE("alloc torq_file_inst failed");
        return -ENOMEM;
    }

    inst->torq_device = torq_dev;
    inst->pid = current->pid;

    xa_init_flags(&inst->networks_xa, XA_FLAGS_TRACK_FREE);
    mutex_init(&inst->inst_mutex);

    mutex_lock(&torq_dev->files_mutex);

    /* Power on when first file instance opens */
    if (list_empty(&torq_dev->files)) {
        torq_power_on(torq_dev);
    }

    list_add(&inst->list, &torq_dev->files);
    mutex_unlock(&torq_dev->files_mutex);

    filp->private_data = inst;
    return 0;
}

static int torq_release(struct inode *inode, struct file *file)
{
    struct torq_file_inst *inst = file->private_data;
    struct torq_module *torq_dev = inst->torq_device;

    LOG_ENTER();

    /* Clean up all networks owned by this file instance */
    mutex_lock(&inst->inst_mutex);
    mutex_lock(&torq_dev->device_lock);

    /* Iterate through XArray and cleanup networks */
    struct torq_network *net;
    unsigned long index;
    xa_for_each(&inst->networks_xa, index, net) {
        if (torq_dev->active_network == net) {
            KLOGI("instance closed without releasing job resources.. force close");
        }
        /* evicts the network first if it is resident, stopping a job still in flight */
        torq_cleanup_network_resources(inst->torq_device, net);
        xa_erase(&inst->networks_xa, net->network_id);
        kfree(net);
    }
    mutex_unlock(&torq_dev->device_lock);
    mutex_unlock(&inst->inst_mutex);

    mutex_lock(&inst->torq_device->files_mutex);
    list_del(&inst->list);

    /* Power off when last file instance closes */
    if (list_empty(&inst->torq_device->files)) {
        torq_power_off(inst->torq_device);
    }

    mutex_unlock(&inst->torq_device->files_mutex);

    kfree(inst);
    return 0;
}

static const struct file_operations torq_fops = {
    .owner = THIS_MODULE,
    .open = torq_open,
    .release = torq_release,
    .unlocked_ioctl = torq_ioctl,
    .compat_ioctl = torq_compat_ioctl,
};


static void torq_remove(struct platform_device *pdev)
{
    struct torq_module *torq_dev = platform_get_drvdata(pdev);
    LOG_ENTER();

    if (torq_dev->default_domain) {
        torq_dev->default_domain = NULL;
    }

    if (torq_dev->misc_registered) {
        sysfs_remove_group(&torq_dev->misc_dev.this_device->kobj, &torq_stats_group);
        misc_deregister(&torq_dev->misc_dev);
    }

    torq_devfreq_exit(torq_dev);
    platform_set_drvdata(pdev, NULL);
}

static int torq_probe(struct platform_device *pdev)
{
    struct torq_module *torq_dev;
    struct resource *res;
    int ret;

    LOG_ENTER();
    torq_dev = devm_kzalloc(&pdev->dev, sizeof(*torq_dev), GFP_KERNEL);
    if (!torq_dev)
        return -ENOMEM;

    /* map npu register space */
    res = platform_get_resource_byname(pdev, IORESOURCE_MEM, "npu_region");
    if (!res)
        return -ENODEV;

    torq_dev->reg_map = devm_ioremap_resource(&pdev->dev, res);
    if (IS_ERR(torq_dev->reg_map)) {
        KLOGE("error in remapping register space");
        return PTR_ERR(torq_dev->reg_map);
    }

    torq_dev->reg_size = resource_size(res);
    torq_dev->reg_base = res->start;

    torq_dev->core_clk = devm_clk_get(&pdev->dev, "core");
    if (IS_ERR(torq_dev->core_clk)) {
        KLOGE("devm_clk_get failed in probe %d", PTR_ERR(torq_dev->core_clk));
        return PTR_ERR(torq_dev->core_clk);
    }

    torq_dev->core_rst = devm_reset_control_get(&pdev->dev, "core_rst");
    if (IS_ERR(torq_dev->core_rst)) {
        KLOGE("devm_reset_control_get failed in probe %d", PTR_ERR(torq_dev->core_rst));
        return PTR_ERR(torq_dev->core_rst);
    }

    mutex_init(&torq_dev->files_mutex);
    mutex_init(&torq_dev->device_lock);
    mutex_init(&torq_dev->css_debug_lock);
    INIT_LIST_HEAD(&torq_dev->files);

    torq_dev->pdev = pdev;
    torq_dev->iommu_device = &torq_dev->pdev->dev;
    platform_set_drvdata(pdev, torq_dev);

    ret = torq_devfreq_init(torq_dev);
    if (ret)
        goto err_clear_drvdata;

    /* get default dma domain of connected smmu */
    torq_dev->default_domain = iommu_get_domain_for_dev(torq_dev->iommu_device);
    if (!torq_dev->default_domain) {
        KLOGE("No default IOMMU domain found, check iommu config in dts");
        ret = -ENODEV;
        goto err_devfreq;
    }
    init_completion(&torq_dev->job_completion);
    torq_dev->interrupt_status = 0;
    atomic_set(&torq_dev->job_running, 0);
    atomic64_set(&torq_dev->total_inference_time_us, 0);
    torq_dev->job_irq = platform_get_irq_byname(pdev, "job");
    if (torq_dev->job_irq < 0) {
        KLOGE("Failed to get SYNPU IRQ: %d", torq_dev->job_irq);
        ret = torq_dev->job_irq;
        goto err_devfreq;
    }

    ret = devm_request_irq(&pdev->dev, torq_dev->job_irq, torq_synpu_irq_handler,
                           IRQF_SHARED, "torq-npu-irq", torq_dev);
    if (ret) {
        KLOGE("Failed to request TORQ IRQ %d: %d", torq_dev->job_irq, ret);
        goto err_devfreq;
    }
    KLOGI("Registered IRQs: NPU:%d", torq_dev->job_irq);

    torq_dev->misc_dev.name = SYNA_NPU_DEV_NAME;
    torq_dev->misc_dev.groups = NULL;
    torq_dev->misc_dev.parent = &pdev->dev;
    torq_dev->misc_dev.fops = &torq_fops;
    torq_dev->misc_dev.minor = MISC_DYNAMIC_MINOR;

    ret = misc_register(&torq_dev->misc_dev);
    if (ret < 0) {
        KLOGE("cannot register character device");
        goto err_devfreq;
    }

    torq_dev->misc_registered = true;

    /* Explicitly create statistics sysfs group under the misc device */
    if (sysfs_create_group(&torq_dev->misc_dev.this_device->kobj, &torq_stats_group)) {
        KLOGE("Failed to create sysfs statistics group");
        /* Non-fatal: driver still functional without statistics */
    }

    KLOGI("NPU driver loaded");
    return 0;

err_devfreq:
    torq_devfreq_exit(torq_dev);
err_clear_drvdata:
    platform_set_drvdata(pdev, NULL);
    return ret;
}

static const struct of_device_id torq_of_match[] = {
    { .compatible = "syna,npu", },
    {},
};

MODULE_DEVICE_TABLE(of, torq_of_match);

static struct platform_driver npu_driver = {
    .probe = torq_probe,
    .remove = torq_remove,
    .driver = {
        .name = SYNA_NPU_DEV_NAME,
        .of_match_table = torq_of_match,
        .owner = THIS_MODULE,
    },
};

module_platform_driver(npu_driver);
MODULE_IMPORT_NS(DMA_BUF);
MODULE_LICENSE("GPL");
