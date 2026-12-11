#pragma once

#include "native_executable.h"
#include "torq_command_buffer.h"
#include "TorqHw.h"
#include "TestVectorWriter.h"
#include "TorqIO.h"
#include "TorqMemoryMap.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>
#include <string>

#include "iree/base/internal/flatcc/parsing.h"

#include "torq_executable_def_reader.h"

#undef ns
#define ns(x) FLATBUFFERS_WRAP_NAMESPACE(iree_hal_torq, x) 

namespace synaptics {

class TorqDispatchEventLog;

class TorqExecutable {

public:
  // Record/replay: the action list is indexed once into replay entries, so a
  // dispatch iterates the list instead of re-reading the action vector and can
  // no-op an action (Alloc/Dealloc) without inspecting the flatbuffer.
  // Everything a dispatch needs from an action -- its params, the host symbol
  // -- is still read when the action runs, through the same processAction body
  // as the legacy walk. Per-inference variance enters only through binding
  // contents and push constants (read from the dispatch state at replay time).
  // Relocatable executables always replay; version 2 keeps the legacy walk, as
  // do the debug modes (test vectors, step-by-step, clear-memory).
  struct ReplayEntry {
    enum class Kind { NssStart, NssWait, HostCopy, HostStart, HostWait, Noop };
    Kind kind;
    int actionIndex{0};  // flatbuffer action index, for eventLog/dump parity
    ns(HostAction_table_t) action{nullptr};  // kept for params access
  };

  // a chainable NSS program boundary: clearing the terminator's last_cmd bit
  // lets the engine follow the chain-link word into the next program, and
  // the Wait/Start action pair becomes a no-op. Boundaries are parsed and
  // checked, but chaining is not armed yet: no load path clears a terminator.
  struct ChainBoundary {
    uint32_t waitActionIndex;
    uint32_t terminatorSection;
    uint32_t terminatorOffset;
    // cross-dispatch boundaries are stitched by the command buffer at
    // finalize; the single-dispatch paths leave their terminators and
    // actions untouched
    bool crossDispatch = false;
  };

  // One entry point of the executable (ADR0008): a HAL export and what is
  // needed to schedule it. Version 4 executables carry a table of them;
  // older executables have one, built from the deprecated image fields.
  struct EntryPoint {
    std::string name;
    ns(Binding_vec_t) bindings{nullptr};
    ns(HostAction_vec_t) actions{nullptr};
    ns(BufferDebugInfo_vec_t) buffersDebugInfo{nullptr};
    flatbuffers_uint8_vec_t hostCode{nullptr};
    ns(Relocation_vec_t) relocations{nullptr};
    ns(ChainBoundary_vec_t) chainBoundariesDef{nullptr};

    // NSS program boundaries of this entry point that may be chained; the
    // wait action indices refer to this entry point's actions
    std::vector<ChainBoundary> chainBoundaries;

    // alloc id -> baked XRAM address, indexed once in parseRelocations so an
    // Alloc relocation resolves without rescanning the action list
    std::unordered_map<uint32_t, uint32_t> allocAddressById;

    // minimum dispatch constant count (highest constant index read + 1)
    iree_host_size_t constantCount{0};

    // host code library and the host functions already resolved out of it,
    // by name; only touched under mutex_
    void* hostCodeLibHandle{nullptr};
    std::unordered_map<std::string, void*> hostFunctions;

    std::unique_ptr<TestVectorWriter> testVectorWriter;

    std::vector<ReplayEntry> replayList;
    bool replayListBuilt{false};
  };

  TorqExecutable(iree_hal_torq_native_executable_t* nativeExecutable) 
    : torq_(nullptr), nativeExecutable_(nativeExecutable), actionIndex_(0) {}

  iree_status_t initialize();

  ns(ExecutableDef_table_t) executableDef() const;

  // name of the entry point selected by the current (or first) dispatch
  std::string executableName();  

  // number of entry points, one per HAL export
  size_t entryPointCount() const { return entryPoints_.size(); }

  // ordinal of the entry point with the given export name
  iree_status_t lookupEntryPoint(iree_string_view_t name, uint32_t* ordinal) const;

  // checks the caller's bindings and constants against the entry point
  iree_status_t validateDispatch(uint32_t ordinal, iree_hal_buffer_ref_list_t bindings,
                                 iree_host_size_t constantCount) const;

  // true if the binding with this id can be attached at this buffer offset
  bool isZeroCopyBinding(uint32_t ordinal, size_t bindingId,
                         iree_device_size_t effectiveOffset) const;

  // returns true if this executable requires hardware i.e. has XRAM footprint
  bool hasHardware() const { return torq_ != nullptr; }

  // execute a dispatch of an entry point using the input/output bindings in the specified state
  iree_status_t executeDispatch(uint32_t ordinal, iree_hal_executable_dispatch_state_v0_t* state);

  // True when this executable will acquire the NPU network at dispatch
  // time. The deferred command buffer sizes its single acquire/release
  // window from this, and an executable whose zero XRAM footprint skipped
  // hardware setup never acquires: counting it as the window's first member
  // would leave every later dispatch skipping the acquire it needs.
  bool needsNpuNetwork() const { return needsNpuNetwork_ && hasHardware(); }

  virtual ~TorqExecutable();

protected:
  virtual iree_status_t loadHostCode();

  bool hasEntryPointHostCode() const;

  virtual iree_status_t resolveHostFunction(const char* functionName, void** hostFunction);

private:

  // Raw pointer used by all execution paths. Owned by torqOwned_ on the
  // legacy (per-executable) path, borrowed from the device memory map on the
  // shared-address-space path.
  TorqHw* torq_{nullptr};
  std::unique_ptr<TorqHw> torqOwned_;
  // test vector writer of the selected entry point (owned by it)
  TestVectorWriter* testVectorWriter_{nullptr};
  iree_hal_torq_native_executable_t* nativeExecutable_;   
  bool pendingHostCopies_{false}; // true if there are host copies pending and therefore bindings are not up to date yet
  bool attachesBindings_{false}; // true when the bindings reach XRAM through TORQ_IOCTL_ATTACH_BINDING instead of a copy
  const std::vector<uint8_t>* zeroCopyAttached_{nullptr}; // while the actions of a dispatch run: per binding, nonzero while attachBinding holds for it
  int actionIndex_;
  int nextJobId_{0};
  int nextInvocationId_{0};
  // false for executables that only move data through XRAM and host programs;
  // those never need the NPU network started for a dispatch
  bool needsNpuNetwork_{true};

  // Shared address-space state: when memoryMap_ is set, this executable's
  // section buffers were mapped into the device address space and fully
  // patched at load (mapSectionsIntoAddressSpace); dispatch does no setup.
  TorqMemoryMap* memoryMap_{nullptr};

  // Window reserved from the memory map at load and handed back at
  // destruction (reservedWindowSize_ == 0 means nothing was reserved).
  uint32_t reservedWindowBase_{0};
  uint64_t reservedWindowSize_{0};

  // Buffers this executable mapped into the device address space at load
  // (unmapped at destruction).
  std::vector<std::pair<uint32_t, TorqDeviceBuffer>> mappedBuffers_;

  // Per-argument staging for host program arguments copied out of XRAM, reused
  // across dispatches. The buffers only grow, so a call that fills less than
  // the whole buffer must clear what it leaves behind. Safe because
  // executeDispatch() serializes on mutex_ and host programs run synchronously
  // inside it.
  std::vector<std::vector<uint8_t>> hostArgumentBuffers_;
  std::vector<void*> hostArgumentAddresses_;

  // this mutex is used to ensure we only run one dispatch at a time, this is important
  // because there is one XRAM per executable so we can only load one state at a time
  io::TorqMutex mutex_;

  // Relocation support (vmfb runtime_version >= 3). The compiler
  // emits poisoned placeholders plus a relocation table; at load time each
  // covered word is patched to the final target address. With
  // --torq_rebase=<bytes> every address is uniformly translated by a
  // page-aligned delta.
  //
  // Per section index, the relocation records touching it and the entry
  // point each belongs to. The pointers address the executable's flatbuffer
  // directly (flatcc table access is a scalar read at a vtable offset); the
  // program buffer is owned by the native executable, which owns this object.
  std::vector<std::vector<std::pair<ns(Relocation_table_t), size_t>>> relocationsBySection_;
  bool requiresRelocation_{false};
  uint32_t rebaseDelta_{0};

  // cross-dispatch chaining. The compiler marks the dispatch-last program's
  // chain end with a preload tail (a DMA of the successor's first block into
  // the free LRAM slot, dead code behind last_cmd) and a cross_dispatch
  // boundary. The deferred command buffer stitches a boundary when the
  // successor's head is pure and the slots line up: clear the terminator's
  // last_cmd, patch the preload source to the successor's first block, skip
  // the predecessor's final WaitNSS and the successor's head
  // HostCopy/StartNSS.
  struct XdispTail {
    uint32_t waitActionIndex;    // the dispatch-final WaitNSS action index
    uint32_t terminatorSection;  // word carrying last_cmd
    uint32_t terminatorOffset;
    uint32_t preloadSrcSection;  // DMA_XR SRC.HEAD word (NextExecutable reloc)
    uint32_t preloadSrcOffset;
    uint32_t freeSlot;           // baked LRAM free-slot base (link addend)
  };
  std::vector<char> xdispTailPresent_;  // per entry point
  std::vector<XdispTail> xdispTails_;   // per entry point
  std::vector<char> xdispStitched_;     // per entry point
  std::vector<uint32_t> xdispStitchedSrc_;
  // Slot shift applied to this entry point's descriptor words for a chained
  // run (0 = none); restored at command-buffer done. The words are the
  // LramDescriptor relocations whose target is one of the two NSS slots.
  std::vector<int32_t> slotShift_;

  // rewrite this entry point's descriptor words by `delta` (one NSS slot)
  iree_status_t patchSlotWords(size_t ordinal, int32_t delta);

  // map a baked descriptor-slot address through this dispatch's slot shift;
  // non-slot addresses are returned unchanged
  uint32_t shiftSlotAddress(uint32_t address) const;

 public:
  struct XdispTailInfo {
    uint32_t waitActionIndex{0};
    uint32_t freeSlot{0};       // baked LRAM base (placement is identity)
    uint32_t preloadBytes{0};   // the tail DMA's length (from the tail image)
    bool pureAfterWait{false};  // no hardware-touching actions after it
  };
  struct XdispHeadInfo {
    uint32_t hostCopyAction{0};  // action index of the first-block load
    uint32_t startAction{0};     // action index of the first StartNSS
    uint32_t entrySlot{0};       // baked LRAM entry of the first program
    uint32_t blockSource{0};     // baked (unrebased) XRAM address of block 0
    uint32_t blockBytes{0};      // first-block copy size
  };

  // false when there is no usable cross-dispatch tail/head for this entry
  // point (no tail, or not on the relocation/replay path)
  bool xdispTailInfo(size_t ordinal, XdispTailInfo& out) const;
  bool xdispHeadInfo(size_t ordinal, XdispHeadInfo& out) const;

  // loading is eager at initialize(); the deferred command buffer calls this
  // before stitching so both orders (load-then-stitch, stitch-after-reload)
  // have one hook
  iree_status_t ensureLoaded();

  // stitch this entry point's chain tail to the successor entry point
  // (successor == nullptr restores the terminator's last_cmd). Writes two
  // words in the loaded XRAM image.
  iree_status_t stitchCrossDispatch(size_t ordinal, TorqExecutable* successor,
                                    size_t successorOrdinal);

  // Shift this entry point's descriptor words by one NSS slot (+/- the slot
  // stride) so it can run from the predecessor's free slot instead of its
  // baked entry slot. Undone by restoreSlotShift; both rewrite the loaded
  // XRAM image and are only valid between stitch and command-buffer done.
  iree_status_t applySlotShift(size_t ordinal, int32_t delta);
  iree_status_t restoreSlotShift(size_t ordinal);

  bool crossDispatchStitched(size_t ordinal) const { return xdispStitched_[ordinal]; }

  // finish the deferred output sync of a mid-chain dispatch after the chain's
  // final engine halt (uses the attachment marks saved when deferring)
  iree_status_t finishDeferredOutputs(size_t ordinal,
                                      iree_hal_executable_dispatch_state_v0_t* state);

  // Abandon any attachments this entry point's chain/deferred output state
  // still holds: detach everything the marks say is attached and clear them.
  // Used on the command buffer's error path; a no-op when nothing is marked.
  iree_status_t detachChainedAttachments(
      size_t ordinal, iree_hal_executable_dispatch_state_v0_t* state);

  // Attach this entry point's writable bindings (called at chain setup for a
  // chained successor, whose writeInputs is skipped: its inputs are forwarded
  // onto the predecessor's attachments, but its outputs still need backing
  // pages before the engine reaches them). The marks land in
  // deferredZeroCopyAttached_ and are adopted by executeDispatch so the
  // readback/cleanup detaches what this attached.
  iree_status_t attachChainedOutputBindings(size_t ordinal,
                                            iree_hal_executable_dispatch_state_v0_t* state);

  // baked -> final XRAM translation (the command buffer needs it to compute
  // forwarding addresses)
  uint32_t finalXramAddress(uint32_t baked) const { return rebaseXram(baked); }

  // Best-effort release of the NPU network lease held by this executable's
  // hardware context. False when nothing was acquired; safe to call on the
  // command buffer's cleanup path.
  bool releaseNpu();

  // Re-point every patched word of binding[vecPos] to a new base address.
  // Cross-dispatch forwarding: the chained successor's engine reads the
  // predecessor's output in place, so the successor's binding words are
  // rewritten to the predecessor's final address; passing the binding's own
  // final address restores the default. Idempotent per (vecPos, base).
  iree_status_t forwardBinding(size_t ordinal, uint32_t bindingVecPos, uint32_t newBase);

  // current forwarded base of binding[vecPos]; false = not forwarded
  bool bindingForwardedBase(size_t ordinal, uint32_t bindingVecPos,
                            uint32_t& outBase) const;

  // entry-point bindings/actions (version 4 entry point tables; legacy images
  // have exactly one entry point)
  ns(Binding_vec_t) bindingsAt(size_t ordinal) const {
    return entryPoints_[ordinal].bindings;
  }
  ns(HostAction_vec_t) actionsAt(size_t ordinal) const {
    return entryPoints_[ordinal].actions;
  }

 private:
  // zero-copy attachment marks saved while outputs are deferred (chain middle)
  std::vector<std::vector<uint8_t>> deferredZeroCopyAttached_;
  // (entry point, binding vector position) -> current forwarded base
  std::unordered_map<uint64_t, uint32_t> forwardedBindings_;

  // parse and index the relocation tables; rejects malformed executables
  iree_status_t parseRelocations();

  // apply a segment's relocations to a private copy of its data
  iree_status_t applyRelocations(uint32_t sectionIndex, std::vector<uint8_t>& data);

  // uniform translation applied at every flatbuffer XRAM address read
  uint32_t rebaseXram(uint32_t address) const { return address + rebaseDelta_; }

  // entry point of the current dispatch; the previous dispatch's is kept to
  // drop cached input copies when a different entry point runs
  size_t currentEntryPoint_{0};
  size_t previousEntryPoint_{0};
  EntryPoint& entry() { return entryPoints_[currentEntryPoint_]; }

  std::vector<EntryPoint> entryPoints_;

  // builds entryPoints_ from the entry point table or the legacy fields
  iree_status_t parseEntryPoints();

  iree_status_t buildReplayList();
  bool replayUsable() const;
  iree_status_t replayActions(TorqDispatchEventLog* eventLog, const iree_hal_executable_dispatch_state_v0_t* state);


  struct PersistentInputCopy {
    bool valid{false};
    iree_hal_buffer_t* buffer{nullptr};
    iree_device_size_t effectiveOffset{0};
    // Part of cache identity so a changed HAL binding view cannot bypass range validation.
    iree_device_size_t bindingRange{0};
    uint32_t xramAddress{0};
    uint32_t bindingSize{0};
  };

  struct PersistentInputCopyXramIndexEntry {
    uint32_t xramAddress{0};
    uint64_t xramEnd{0};
    size_t copyIndex{0};
    uint64_t prefixMaxEnd{0};
  };

  std::vector<PersistentInputCopy> persistentInputCopies_;
  std::vector<PersistentInputCopyXramIndexEntry> persistentInputCopiesByXramAddress_;

  // writes the inputs to XRAM from the user buffers
  iree_status_t writeInputs(iree_hal_executable_dispatch_state_v0_t* state,
                            std::vector<uint8_t>& zeroCopyAttached);

  // reads the outputs from XRAM to the user buffers (of entry point ordinal)
  iree_status_t readOutputs(iree_hal_executable_dispatch_state_v0_t* state,
                            std::vector<uint8_t>& zeroCopyAttached, size_t ordinal);

  iree_status_t loadNpuCode();

  // Shared address-space path: map this executable's section buffers into the
  // device address space and patch every relocated word, at load time.
  iree_status_t mapSectionsIntoAddressSpace();

  iree_status_t processStartHostAction(ns(HostAction_table_t) action, ns(StartHostParams_table_t) params);

  iree_status_t processWaitHostAction(ns(HostAction_table_t) action, ns(WaitHostParams_table_t) params);

  iree_status_t processStartNSSAction(ns(HostAction_table_t) action, ns(StartNSSParams_table_t) params);

  iree_status_t processWaitNSSAction(ns(HostAction_table_t) action, ns(WaitNSSParams_table_t) params);

  iree_status_t processHostCopyAction(ns(HostAction_table_t) action, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state);

  iree_status_t processAllocAction(ns(HostAction_table_t) action, ns(AllocParams_table_t) params);

  iree_status_t processDeallocAction(ns(HostAction_table_t) action, ns(DeallocParams_table_t) params);

  iree_status_t processAction(ns(HostAction_table_t) action, const iree_hal_executable_dispatch_state_v0_t* state);
  
  iree_status_t writeHostCopyDataToTestVector(const std::vector<uint8_t> & data, uint32_t outputAddress, uint32_t inputOffset, uint32_t outputOffset, ns(BufferType_enum_t) inputType, ns(BufferType_enum_t) outputType);

  iree_status_t copyElement(int inputOffset, int outputOffset, int size, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state);

  iree_status_t copyDimension(int dim, int inputOffset, int outputOffset, ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state);

  iree_status_t resolveDynamicByteOffset(ns(HostCopyParams_table_t) params, const iree_hal_executable_dispatch_state_v0_t* state, uint32_t* byteOffset);

  // runs all the host actions in the executable, one after the other
  iree_status_t executeActions(TorqDispatchEventLog* eventLog, const iree_hal_executable_dispatch_state_v0_t* state);

  iree_status_t syncBinding(int binding_id, iree_hal_torq_Binding_table_t binding, iree_hal_executable_dispatch_state_v0_t *state, bool from_host);

#if TORQ_OS_LINUX
  iree_status_t setupDumpDirectories();

  // creates the test vector writer of every entry point, if enabled
  void createTestVectorWriters();

  // writes out the initial XRAM and LRAM state to the test vector dump
  void writeInitialStateToTestVector();
#endif

  void clearPersistentInputCopies();

  void addPersistentInputCopyToXramIndex(size_t copyIndex);

  void removePersistentInputCopyFromXramIndex(size_t copyIndex);

  void refreshPersistentInputCopyXramIndexPrefix(size_t firstEntry);

  void invalidatePersistentInputCopy(size_t copyIndex);

  void invalidatePersistentInputCopiesForXramRange(uint32_t xramAddress, uint64_t size);

};

}

