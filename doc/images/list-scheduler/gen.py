# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Generates the list-scheduler walkthrough figures (SVG) for doc/dev-manual/prefetch_list_scheduler.md.

The example is the one in section 6 of the doc: three weight loads, three programs
(P2 independent of P1, P3 reading P1's output), and the store of P3's result.
"""
import html
import math
import os

OUT = os.path.dirname(os.path.abspath(__file__))
FONT = "DejaVu Sans, Arial, sans-serif"
MONO = "DejaVu Sans Mono, monospace"

KIND = {  # fill, stroke, label
    "load": ("#dbeafe", "#2563eb", "Load (DMA in)"),
    "start": ("#dcfce7", "#16a34a", "start_program (slice)"),
    "wait": ("#f3e8ff", "#9333ea", "wait_program"),
    "store": ("#ffedd5", "#ea580c", "Store (DMA out)"),
}

# id: (kind, label, sub, x, y)
NODES = {
    "L1": ("load", "L1", "load w1  30 cyc", 120, 70),
    "L2": ("load", "L2", "load w2  30 cyc", 330, 70),
    "L3": ("load", "L3", "load w3  30 cyc", 540, 70),
    "sP1": ("start", "start P1", "100 cyc", 120, 190),
    "sP2": ("start", "start P2", "100 cyc", 330, 190),
    "wP1": ("wait", "wait P1", "frees w1", 120, 310),
    "wP2": ("wait", "wait P2", "frees w2", 330, 310),
    "sP3": ("start", "start P3", "100 cyc", 540, 430),
    "wP3": ("wait", "wait P3", "frees w3, y1", 540, 550),
    "S3": ("store", "S3", "store y3  20 cyc", 540, 670),
}
# (src, dst, kind) kind: ssa | prog | mem
EDGES = [
    ("L1", "sP1", "ssa"), ("L2", "sP2", "ssa"), ("L3", "sP3", "ssa"),
    ("sP1", "wP1", "prog"), ("sP2", "wP2", "prog"), ("sP3", "wP3", "prog"),
    ("wP1", "sP3", "mem"), ("wP3", "S3", "mem"),
]
EDGE_STYLE = {
    "ssa": ("#475569", "", "uses the loaded buffer (SSA / read-after-write)"),
    "prog": ("#9333ea", "", "a program's start before its wait"),
    "mem": ("#dc2626", "6,4", "memory: reads bytes an earlier op writes"),
}
ORDER_IN = ["L1", "sP1", "wP1", "L2", "sP2", "wP2", "L3", "sP3", "wP3", "S3"]  # input order

NW, NH = 150, 54


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.p = w, h, []

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, s, size=13, weight="normal", color="#0f172a", anchor="start", mono=False):
        self.add(f'<text x="{x}" y="{y}" font-family="{MONO if mono else FONT}" font-size="{size}" '
                 f'font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{html.escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke, sw=1.5, rx=8, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, color, dash="", width=1.8):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
                 f'stroke-width="{width}"{d}/>')
        a = math.atan2(y2 - y1, x2 - x1)
        pts = [(x2, y2),
               (x2 - 11 * math.cos(a) + 5 * math.sin(a), y2 - 11 * math.sin(a) - 5 * math.cos(a)),
               (x2 - 11 * math.cos(a) - 5 * math.sin(a), y2 - 11 * math.sin(a) + 5 * math.cos(a))]
        self.add(f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{color}"/>')

    def save(self, name):
        body = "\n".join(self.p)
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" xml:space="preserve" width="{self.w}" '
               f'height="{self.h}" viewBox="0 0 {self.w} {self.h}">\n'
               f'<rect width="{self.w}" height="{self.h}" fill="#ffffff"/>\n{body}\n</svg>\n')
        open(os.path.join(OUT, name), "w").write(svg)


def edge_points(src, dst, ox, oy):
    _, _, _, x1, y1 = NODES[src]
    _, _, _, x2, y2 = NODES[dst]
    x1, y1, x2, y2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy
    # leave from the bottom edge, enter at the top edge
    sx, sy = x1, y1 + NH / 2
    tx, ty = x2, y2 - NH / 2
    if x1 != x2:  # diagonal: shift ends toward each other
        sx += (NW / 2 - 12) * (1 if x2 > x1 else -1)
        tx -= (NW / 2 - 12) * (1 if x2 > x1 else -1)
    return sx, sy, tx, ty


def draw_dag(s, ox, oy, state=None, picked=None, step_no=None):
    """state: id -> 'done' | 'ready' | 'blocked' (None = plain)."""
    for src, dst, k in EDGES:
        color, dash, _ = EDGE_STYLE[k]
        if state and state.get(src) == "done" and state.get(dst) == "done":
            color = "#cbd5e1"
        s.arrow(*edge_points(src, dst, ox, oy), color, dash)
    for nid, (kind, label, sub, x, y) in NODES.items():
        fill, stroke, _ = KIND[kind]
        st = state.get(nid) if state else None
        sw, dash = 1.6, ""
        tcol = "#0f172a"
        if st == "done":
            fill, stroke, tcol = "#e2e8f0", "#94a3b8", "#64748b"
        elif st == "ready":
            sw = 3.2
        elif st == "blocked":
            dash = "5,4"
            fill = "#ffffff"
        if nid == picked:
            s.rect(ox + x - NW / 2 - 6, oy + y - NH / 2 - 6, NW + 12, NH + 12, "none", "#f59e0b", 4, 12)
        s.rect(ox + x - NW / 2, oy + y - NH / 2, NW, NH, fill, stroke, sw, 9, dash)
        s.text(ox + x, oy + y - 4, label, 14, "bold", tcol, "middle")
        s.text(ox + x, oy + y + 14, sub, 11, color=tcol if st == "done" else "#475569", anchor="middle")
        if step_no and nid in step_no:
            cx, cy = ox + x + NW / 2 - 2, oy + y - NH / 2 + 2
            s.add(f'<circle cx="{cx}" cy="{cy}" r="12" fill="#334155"/>')
            s.text(cx, cy + 4, str(step_no[nid]), 11, "bold", "#ffffff", "middle")


def legend(s, x, y, with_states=False):
    s.text(x, y, "Node kinds", 13, "bold")
    yy = y + 12
    for k in ["load", "start", "wait", "store"]:
        fill, stroke, label = KIND[k]
        s.rect(x, yy, 26, 16, fill, stroke, 1.5, 4)
        s.text(x + 34, yy + 13, label, 12)
        yy += 22
    s.text(x, yy + 12, "Edges (A -> B: A must come first)", 13, "bold")
    yy += 22
    for k in ["ssa", "prog", "mem"]:
        color, dash, label = EDGE_STYLE[k]
        s.arrow(x, yy + 8, x + 30, yy + 8, color, dash)
        s.text(x + 38, yy + 12, label, 12)
        yy += 22
    if with_states:
        s.text(x, yy + 12, "Node state", 13, "bold")
        yy += 22
        s.rect(x, yy, 26, 16, "#e2e8f0", "#94a3b8", 1.5, 4)
        s.text(x + 34, yy + 13, "done (already in the new order)", 12)
        yy += 22
        s.rect(x, yy, 26, 16, "#ffffff", "#16a34a", 3.2, 4)
        s.text(x + 34, yy + 13, "ready (all predecessors done)", 12)
        yy += 22
        s.rect(x, yy, 26, 16, "#ffffff", "#64748b", 1.5, 4, "5,4")
        s.text(x + 34, yy + 13, "waiting on a predecessor", 12)
        yy += 22
        s.rect(x - 3, yy - 3, 32, 22, "none", "#f59e0b", 3, 6)
        s.text(x + 34, yy + 13, "picked in this step", 12)
        yy += 22
    return yy


# ---------------------------------------------------------------- figure 1: IR -> DAG
def fig_ir_to_dag():
    s = Svg(1640, 800)
    s.text(820, 34, "Step 0: the input IR becomes a dependency graph (StreamGraph)", 22, "bold",
           anchor="middle")
    # IR listing
    s.rect(30, 70, 430, 560, "#f8fafc", "#cbd5e1", 1.2, 10)
    s.text(48, 98, "Input NSS stream (one block, in order)", 14, "bold")
    ir = [
        ("L1", "torq_hl.load  %w1 <- xram"),
        ("sP1", "start_program P1(%w1, %x)"),
        ("wP1", "wait_program  P1      // y1 ready"),
        ("L2", "torq_hl.load  %w2 <- xram"),
        ("sP2", "start_program P2(%w2, %x)"),
        ("wP2", "wait_program  P2"),
        ("L3", "torq_hl.load  %w3 <- xram"),
        ("sP3", "start_program P3(%w3, %y1)"),
        ("wP3", "wait_program  P3      // y3 ready"),
        ("S3", "torq_hl.store %y3 -> xram"),
    ]
    yy = 132
    for i, (nid, line) in enumerate(ir):
        kind = NODES[nid][0]
        fill, stroke, _ = KIND[kind]
        s.rect(46, yy - 16, 398, 26, fill, stroke, 1.2, 5)
        s.text(56, yy + 2, f"{i:>2}", 12, "bold", "#64748b", mono=True)
        s.text(84, yy + 2, line, 12.5, mono=True)
        yy += 36
    s.text(48, yy + 10, "Pure ops (allocs, views, invocations) are not", 12, color="#475569")
    s.text(48, yy + 28, "nodes to schedule: each is emitted right before", 12, color="#475569")
    s.text(48, yy + 46, "the first action that needs it.", 12, color="#475569")
    # arrow
    s.arrow(470, 360, 505, 360, "#334155", width=3)
    # DAG
    draw_dag(s, 470, 80)
    # sources annotation
    s.rect(500, 112, 600, 76, "none", "#16a34a", 2, 14, "6,4")
    s.text(1100, 70, "Sources: no predecessors.", 13, "bold", "#16a34a")
    s.text(1100, 88, "The scheduler starts here, at the TOP:", 12, color="#16a34a")
    s.text(1100, 104, "only these are ready at t = 0.", 12, color="#16a34a")
    s.text(1100, 470, "P3 reads y1, which P1 writes:", 12, color="#dc2626")
    s.text(1100, 486, "memory edge from wait P1", 12, color="#dc2626")
    s.text(1100, 502, "(P1 holds its buffers until its wait).", 12, color="#dc2626")
    s.text(1100, 740, "The store reads y3:", 12, color="#dc2626")
    s.text(1100, 756, "it must follow wait P3.", 12, color="#dc2626")
    legend(s, 1120, 220)
    s.save("00-ir-to-dag.svg")


# ---------------------------------------------------------------- figures 2..: steps
# Per step: node emitted, clock before/after, slice it starts on (or None), and the
# outcome of each rule, checked top to bottom: (state, text), state in
# "fire" | "skip" | "unreached".
NOT = ("unreached", "not reached")
NB = ("skip", "no barrier in the block")
STEPS = [
    ("L1", 0, 30, None, [NB,
        ("skip", "slices 0, 1 free, but the start queue is empty"),
        ("fire", "L1 heads the DMA queue, fits in LRAM; nothing is running"),
        NOT, NOT]),
    ("sP1", 30, 31, 0, [NB,
        ("fire", "slice 0 free; P1 heads the start queue, its buffers fit"),
        NOT, NOT, NOT]),
    ("L2", 31, 61, None, [NB,
        ("skip", "slice 1 free, but the start queue is empty"),
        ("fire", "L2 heads the DMA queue; starts at 31 <= P1's end 130"),
        NOT, NOT]),
    ("sP2", 61, 62, 1, [NB,
        ("fire", "slice 1 free; P2 heads the start queue"),
        NOT, NOT, NOT]),
    ("L3", 62, 92, None, [NB,
        ("skip", "no free slice"),
        ("fire", "L3 heads the DMA queue; starts at 62 <= first end 130"),
        NOT, NOT]),
    ("wP1", 92, 130, None, [NB,
        ("skip", "no free slice"),
        ("skip", "DMA queue empty (S3 still waits on P3)"),
        ("fire", "slice 0 ends first (P1 at 130): wait P1"),
        NOT]),
    ("sP3", 130, 131, 0, [NB,
        ("fire", "slice 0 free; P3 heads the start queue"),
        NOT, NOT, NOT]),
    ("wP2", 131, 161, None, [NB,
        ("skip", "no free slice"),
        ("skip", "DMA queue empty"),
        ("fire", "slice 1 ends first (P2 at 161): wait P2"),
        NOT]),
    ("wP3", 161, 230, None, [NB,
        ("skip", "slice 1 free, but the start queue is empty"),
        ("skip", "DMA queue empty"),
        ("fire", "P3 is the only program running: wait P3"),
        NOT]),
    ("S3", 230, 250, None, [NB,
        ("skip", "slices free, but the start queue is empty"),
        ("fire", "S3 heads the DMA queue; nothing running"),
        NOT, NOT]),
]
RULES = [
    "1  barrier ready?",
    "2  a slice free + a start that fits?",
    "3  DMA: load/store needed first that fits,\n    and starts before a slice ends?",
    "4  wait for the slice that ends first",
    "5  fallback: oldest ready action",
]
QUEUE_OF = {"load": "DMA", "store": "DMA", "start": "Starts", "wait": "Waits"}
QUEUES = [("Starts", "start queue -> a free slice"), ("DMA", "DMA queue -> the DMA engine"),
          ("Waits", "wait queue -> the stream blocks")]
DUR = {"L1": 30, "L2": 30, "L3": 30, "S3": 20, "sP1": 100, "sP2": 100, "sP3": 100}
PROG_OF_WAIT = {"wP1": "sP1", "wP2": "sP2", "wP3": "sP3"}


def preds(nid):
    return [a for a, b, _ in EDGES if b == nid]


def timeline(s, x, y, w, segs, t_now, t_max=420):
    """segs: list of (lane, start, end, label, kind)."""
    lanes = ["DMA", "slice 0", "slice 1"]
    scale = w / t_max
    s.text(x, y - 10, "Simulated hardware (cycles)", 13, "bold")
    for i, lane in enumerate(lanes):
        yy = y + i * 34
        s.text(x, yy + 18, lane, 12, "bold", "#334155")
        s.rect(x + 64, yy, w, 26, "#f8fafc", "#e2e8f0", 1, 4)
    for lane, a, b, label, kind in segs:
        i = lanes.index(lane)
        fill, stroke, _ = KIND[kind]
        s.rect(x + 64 + a * scale, y + i * 34 + 2, max((b - a) * scale, 3), 22, fill, stroke, 1.4, 4)
        s.text(x + 64 + (a + b) / 2 * scale, y + i * 34 + 17, label, 11, "bold", anchor="middle")
    # axis
    for tick in range(0, t_max + 1, 50):
        tx = x + 64 + tick * scale
        s.add(f'<line x1="{tx}" y1="{y + 102}" x2="{tx}" y2="{y + 106}" stroke="#94a3b8"/>')
        s.text(tx, y + 120, str(tick), 10, color="#64748b", anchor="middle")
    tx = x + 64 + t_now * scale
    s.add(f'<line x1="{tx}" y1="{y - 4}" x2="{tx}" y2="{y + 104}" stroke="#f59e0b" stroke-width="2.5"/>')
    s.text(tx, y + 136, f"t = {t_now}", 12, "bold", "#b45309", "middle")


def dma_rank(nid):
    """The rank of a transfer in the DMA queue (dmaPriority in PrefetchInputsPass.cpp): a load by
    the position of the next program that uses its buffer, a store by its own position."""
    if NODES[nid][0] == "load":
        for a, b, _ in EDGES:
            if a == nid and NODES[b][0] == "start":
                return ORDER_IN.index(b)
    return ORDER_IN.index(nid)


def short(nid):
    return NODES[nid][1].replace("start ", "s").replace("wait ", "w")


def chip(s, x, y, nid, outline=None, dash=""):
    fill, stroke, _ = KIND[NODES[nid][0]]
    lab = short(nid)
    w = 9 * len(lab) + 18
    if outline:
        s.rect(x - 4, y - 4, w + 8, 34, "none", outline, 3, 7, dash)
    s.rect(x, y, w, 26, fill, stroke, 1.4, 5)
    s.text(x + w / 2, y + 18, lab, 12, "bold", anchor="middle")
    return w


def fig_steps():
    done = []
    segs = []
    for i, (emit, t0, t1, slc, rules) in enumerate(STEPS, start=1):
        state = {}
        for nid in NODES:
            if nid in done:
                state[nid] = "done"
            elif all(p in done for p in preds(nid)):
                state[nid] = "ready"
            else:
                state[nid] = "blocked"
        ready = sorted([n for n in NODES if state[n] == "ready"], key=ORDER_IN.index)
        after = done + [emit]
        joins = [n for n in NODES if n not in after and n not in ready
                 and all(p in after for p in preds(n))]

        kind = NODES[emit][0]
        if kind in ("load", "store"):
            segs.append(("DMA", t0, t1, emit, kind))
        elif kind == "start":
            segs.append((f"slice {slc}", t0, t0 + DUR[emit], emit.replace("s", ""), "start"))
        step_no = {n: k + 1 for k, n in enumerate(done)}
        step_no[emit] = i

        s = Svg(1720, 860)
        s.text(860, 34, f"Step {i}: emit  {NODES[emit][1]}"
               + (f"  on slice {slc}" if slc is not None else ""), 22, "bold", anchor="middle")
        draw_dag(s, 0, 70, state, picked=emit, step_no=step_no)

        # --- panel A: ready queues (starts and waits oldest first, the DMA queue in order of need)
        ax, ay = 680, 64
        s.rect(ax, ay, 500, 352, "#f8fafc", "#cbd5e1", 1.2, 10)
        s.text(ax + 14, ay + 24, "A. Ready queues before this step", 14, "bold")
        s.text(ax + 14, ay + 42, "head at the left: starts and waits oldest first, DMA needed first",
               11.5, color="#475569")
        yy = ay + 62
        for q, desc in QUEUES:
            s.text(ax + 14, yy + 18, q, 13, "bold")
            s.text(ax + 14, yy + 34, desc, 10.5, color="#64748b")
            xx = ax + 170
            items = [n for n in ready if QUEUE_OF[NODES[n][0]] == q]
            if q == "DMA":
                items.sort(key=dma_rank)
            if not items:
                s.text(xx, yy + 18, "(empty)", 12, color="#94a3b8")
            for n in items:
                w = chip(s, xx, yy, n, "#f59e0b" if n == emit else None)
                if n == emit:
                    s.text(xx + w / 2, yy + 42, "picked", 10.5, "bold", "#b45309", "middle")
                xx += w + 14
            yy += 58
        # joins
        s.text(ax + 14, yy + 12, "After this step:", 12.5, "bold")
        s.text(ax + 140, yy + 12, f"- {short(emit)} leaves its queue (emitted)", 12, color="#b45309")
        yy += 20
        if joins:
            for n in joins:
                last = [p for p in preds(n)]
                s.text(ax + 140, yy + 12, f"+ {short(n)} joins the {QUEUE_OF[NODES[n][0]]} queue: "
                       f"its last predecessor ({', '.join(short(p) for p in last if p == emit) or short(emit)}) "
                       f"is done", 12, color="#15803d")
                yy += 18
        else:
            s.text(ax + 140, yy + 12, "+ nothing joins (no node had only this one left)", 12,
                   color="#64748b")

        # --- panel B: decision priority
        bx, by = 1196, 64
        s.rect(bx, by, 506, 352, "#fffbeb", "#f59e0b", 1.2, 10)
        s.text(bx + 14, by + 24, "B. Decision: rules checked top to bottom", 14, "bold")
        s.text(bx + 14, by + 42, f"clock t = {t0}; the first rule that applies picks", 11.5,
               color="#475569")
        yy = by + 58
        for r, (st, why) in zip(RULES, rules):
            col = {"fire": "#15803d", "skip": "#b91c1c", "unreached": "#94a3b8"}[st]
            mark = {"fire": "FIRES", "skip": "skip", "unreached": "-"}[st]
            fill = "#dcfce7" if st == "fire" else "#ffffff"
            lines = r.split("\n")
            h = 20 + 16 * len(lines) + 14
            s.rect(bx + 12, yy, 482, h, fill, col if st != "unreached" else "#e2e8f0",
                   2 if st == "fire" else 1, 6)
            for k, ln in enumerate(lines):
                s.text(bx + 22, yy + 18 + 16 * k, ln, 12.5, "bold",
                       "#0f172a" if st != "unreached" else "#94a3b8", mono=True)
            s.text(bx + 482, yy + 18, mark, 12, "bold", col, "end")
            s.text(bx + 34, yy + 18 + 16 * len(lines), why, 11.5,
                   color=col if st != "unreached" else "#94a3b8")
            yy += h + 6

        # --- timeline + order
        timeline(s, 690, 470, 900, segs, t1)
        s.text(690, 650, f"clock: t = {t0}  ->  t = {t1}", 13, "bold", "#b45309")
        s.text(690, 690, "New order so far", 13, "bold")
        xx = 690
        for n in after:
            w = chip(s, xx, 702, n, "#f59e0b" if n == emit else None)
            xx += w + 8
        # legend, compact, bottom
        lx, ly = 690, 760
        s.text(lx, ly, "Graph legend:", 12.5, "bold")
        items = [("#e2e8f0", "#94a3b8", "", 1.5, "done (in the new order)"),
                 ("#ffffff", "#16a34a", "", 3.2, "ready (in a queue)"),
                 ("#ffffff", "#64748b", "5,4", 1.5, "waiting on a predecessor"),
                 ("none", "#f59e0b", "", 3, "picked in this step")]
        xx = lx
        for fill, stroke, dash, sw, lab in items:
            s.rect(xx, ly + 12, 26, 16, fill, stroke, sw, 4, dash)
            s.text(xx + 32, ly + 25, lab, 11.5)
            xx += 60 + 7 * len(lab)
        ly += 44
        xx = lx
        for k in ["load", "start", "wait", "store"]:
            fill, stroke, lab = KIND[k]
            s.rect(xx, ly, 26, 16, fill, stroke, 1.5, 4)
            s.text(xx + 32, ly + 13, lab, 11.5)
            xx += 60 + 7 * len(lab)
        ly += 28
        xx = lx
        for k in ["ssa", "prog", "mem"]:
            color, dash, lab = EDGE_STYLE[k]
            s.arrow(xx, ly + 8, xx + 28, ly + 8, color, dash)
            s.text(xx + 34, ly + 12, lab, 11.5)
            xx += 60 + 6.3 * len(lab)
        s.save(f"{i:02d}-step.svg")
        done.append(emit)


# ---------------------------------------------------------------- final comparison
def fig_compare():
    s = Svg(1400, 520)
    s.text(700, 34, "Input order vs list schedule", 22, "bold", anchor="middle")
    s.text(40, 82, "Input order: L1 sP1 wP1 L2 sP2 wP2 L3 sP3 wP3 S3", 13, "bold", mono=True)
    inp = [("DMA", 0, 30, "L1", "load"), ("slice 0", 30, 130, "P1", "start"),
           ("DMA", 130, 160, "L2", "load"), ("slice 0", 160, 260, "P2", "start"),
           ("DMA", 260, 290, "L3", "load"), ("slice 0", 290, 390, "P3", "start"),
           ("DMA", 390, 410, "S3", "store")]
    timeline(s, 40, 120, 1100, inp, 410)
    s.text(40, 300, "List schedule: L1 sP1 L2 sP2 L3 wP1 sP3 wP2 wP3 S3", 13, "bold", mono=True)
    new = [("DMA", 0, 30, "L1", "load"), ("slice 0", 30, 130, "P1", "start"),
           ("DMA", 31, 61, "L2", "load"), ("slice 1", 61, 161, "P2", "start"),
           ("DMA", 62, 92, "L3", "load"), ("slice 0", 130, 230, "P3", "start"),
           ("DMA", 230, 250, "S3", "store")]
    timeline(s, 40, 338, 1100, new, 250)
    s.text(1225, 172, "410 cyc", 16, "bold", "#dc2626")
    s.text(1225, 390, "250 cyc", 16, "bold", "#16a34a")
    s.text(1225, 410, "-39%", 14, "bold", "#16a34a")
    s.save("11-compare.svg")


if __name__ == "__main__":
    fig_ir_to_dag()
    fig_steps()
    fig_compare()
