"""Render the Studio figures from the public evidence using Python alone."""

import json
import sys
from html import escape
from itertools import permutations
from math import log2
from pathlib import Path
from statistics import geometric_mean, mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "autoopt/runs"
STUDY = RUNS / "paper-exp10-platforms"
V10_PATH = RUNS / "paper-v10-self-evolving/v10_summary.json"
OUTPUT = ROOT / "docs/figures"

INK = "#132e40"
MUTED = "#496071"
GRID = "#d3dfe5"
PALE = "#eff4f6"
WHITE = "#ffffff"
BLUE, SKY = "#2460a7", "#dfecfc"
TEAL, MINT = "#007562", "#d1eee5"
AMBER, PEACH = "#ab4b0b", "#ffe7d4"
VIOLET = "#6a4c93"

MODELS = {
    "codex_luna": "Luna",
    "codex_sol": "Sol",
    "opencode_glm5": "GLM",
    "opencode_qwen_max": "Qwen",
}
POLICIES = {
    "vanilla_reactive": "Reactive",
    "single_layer": "Single",
    "autoopt_full": "Full",
}
TIERS = {
    "ampere-rtx3090": "sm_86 GDDR6X",
    "ampere-a100-40g": "sm_80 HBM2",
    "hopper-h20": "sm_90 Hopper*",
}
CUDA = {
    "cuda_flash_attention": "Paged attention",
    "cuda_gemm_epilogue": "GEMM + SiLU",
    "cuda_rmsnorm_residual": "Residual RMSNorm",
    "cuda_softmax_xent": "Cross-entropy",
    "cuda_spmv_csr": "CSR SpMV",
    "cuda_conv2d_halo": "Halo convolution",
}
SIM = {
    "sim_gemm_tiled": "Tiled GEMM",
    "sim_layernorm_affine": "LayerNorm",
    "sim_stencil_conv2d": "Stencil",
    "sim_c2_cnn": "CNN",
}
SHARED = ("sim_gemm_tiled", "sim_stencil_conv2d")


def read(path):
    return json.loads(path.read_bytes())


class Figure:
    """Fixed coordinates keep figures independent of installed fonts and plotting libraries."""

    def __init__(self, height, title, description):
        self.lines = [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="{height}" '
                f'viewBox="0 0 1200 {height}" role="img" aria-labelledby="title description">'
            ),
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
            "<style>text{font-family:Arial,Helvetica,sans-serif;font-variant-numeric:tabular-nums}</style>",
            (
                '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" '
                'markerWidth="6" markerHeight="6" orient="auto-start-reverse">'
                f'<path d="M0 0L10 5L0 10Z" fill="{MUTED}"/></marker></defs>'
            ),
        ]
        self.box(0, 0, 1200, height, WHITE)
        self.text(36, 43, title, 29, INK, True)
        self.text(36, 78, description, 18, MUTED)

    def text(self, x, y, value, size=18, color=INK, bold=False, anchor="start"):
        self.lines.append(
            f'<text x="{x:g}" y="{y:g}" dy="0.34em" font-size="{size}" '
            f'font-weight="{700 if bold else 400}" text-anchor="{anchor}" '
            f'fill="{color}">{escape(str(value))}</text>'
        )

    def box(self, x, y, width, height, color=PALE, radius=0):
        self.lines.append(
            f'<rect x="{x:g}" y="{y:g}" width="{width:g}" height="{height:g}" '
            f'rx="{radius:g}" fill="{color}"/>'
        )

    def path(self, points, color=GRID, width=1.5, arrow=False):
        marker = ' marker-end="url(#arrow)"' if arrow else ""
        self.lines.append(
            f'<path d="{points}" fill="none" stroke="{color}" stroke-width="{width}"{marker}/>'
        )

    def arrow(self, points):
        self.path(points, MUTED, 2, True)

    def row(self, y, headings, size=17, color=MUTED, bold=False):
        for x, label in headings:
            self.text(x, y, label, size, color, bold, "middle")

    def key(self, x, y, color, label):
        self.box(x, y - 7, 14, 14, color, 2)
        self.text(x + 23, y, label, 17)

    def panel(self, x, y, width, title, lines, color=INK, fill=PALE):
        self.box(x, y, width, 64 + 26 * len(lines), fill, 8)
        self.text(x + 18, y + 28, title, 20, color, True)
        for i, label in enumerate(lines):
            self.text(x + 18, y + 61 + 26 * i, label, 17)

    def save(self, number):
        path = OUTPUT / f"f{number}.svg"
        path.write_text("\n".join([*self.lines, "</svg>", ""]), encoding="utf-8")


def architecture(v10):
    f = Figure(
        684,
        "AutoOpt-Evolve self-evolving system architecture",
        "A contract defines legal edits across program, architecture and host layers. The controller aligns boundaries and distills mechanism cards.",
    )
    f.panel(
        36,
        110,
        548,
        "Task contract",
        [
            "Inherit champion parent c* across generations B = 6 → 12 → 18.",
            "Declare editable layers, 16B canary guards and L0 → L3 ladder.",
        ],
        BLUE,
        SKY,
    )
    f.panel(
        616,
        110,
        548,
        "Web Studio and CLI",
        [
            "Select universal NVIDIA targets (sm_70–sm_120) and model roles.",
            "Inspect closed-loop lineage, diffs, counters and device leases.",
        ],
        BLUE,
        SKY,
    )
    f.arrow("M162 226V260")
    f.arrow("M1038 226V260")
    stages = [
        ("Planner", ["Query mechanism bank.", "Predict timer/counter."]),
        ("Coder", ["Edit champion parent.", "Or 0-call 2×2 join."]),
        ("Static checks", ["Freeze timers & files.", "Block vendor bypass."]),
        ("Boundary gate", ["Promote aligned L1→L2.", "Distill + / - cards."]),
    ]
    for i, (name, lines) in enumerate(stages):
        x = 36 + 292 * i
        f.panel(x, 262, 252, name, lines)
        if i:
            f.arrow(f"M{x - 38} 320H{x - 3}")
    f.arrow("M162 412V380")
    f.arrow("M1038 378V410")
    cards = v10["cyclesim"]["distilled_cards_autoopt"]
    p_cnt, r_cnt = cards["positive"], cards["refuted"]
    f.box(36, 412, 1128, 60, INK, 7)
    f.text(57, 442, f"Mechanism Knowledge Bank ({p_cnt}+ / {r_cnt}-)", 20, WHITE, True)
    f.text(
        478,
        442,
        "SHA-256 patches   ·   Device leases   ·   Counters   ·   ABBA/BAAB timings",
        18,
        WHITE,
    )
    for x in (300, 741, 1038):
        f.arrow(f"M{x} 472V504")
    f.box(36, 506, 548, 142, MINT, 8)
    f.text(
        54,
        534,
        "Universal NVIDIA GPU target selector & vendor ceilings",
        19,
        TEAL,
        True,
    )
    f.text(54, 568, "Discover sm_70–sm_120 devices locally or over SSH.")
    f.text(54, 595, "Exclusive leases + cuBLAS/cuSPARSE & OpenTuner anchors.")
    f.text(
        54,
        622,
        "V100  /  A100  /  RTX 3090  /  RTX 4090  /  L40S  /  H100  /  B200",
        16,
        TEAL,
        True,
    )
    ev_b18 = v10["cyclesim"]["geomean_across_workloads"]["autoopt_evolve"]["B18"]["median"]
    pa2_cpu = v10["pa2_gpu"]["by_host"]["rtx3090"]["autoopt_evolve"]["vs_cpu"]["median"]
    f.panel(
        616,
        506,
        252,
        "CycleSim (36 runs)",
        ["3 seeds, B = 6 → 12 → 18", f"AutoOpt-Evolve: {ev_b18:.3f}×", "6 online 2×2 joins"],
        TEAL,
        MINT,
    )
    f.panel(
        912,
        506,
        252,
        "OpenROAD (GPU + CPU)",
        ["28 tiles + Native worker", f"CUDA packed: {pa2_cpu:.2f}× vs CPU", "100% bit-exact paths"],
        TEAL,
        MINT,
    )
    f.save(1)


def workflow():
    f = Figure(
        694,
        "Multi-generation closed-loop self-evolution and transfer",
        "Generations inherit verified champions (B = 6 → 12 → 18), fire zero-call 2×2 joins, and distill mechanism cards.",
    )
    steps = [
        ("Propose", ["Read KB + parent.", "Scoped edit or 2×2."]),
        ("L0   Check", ["16B canary guards", "and oracle check."]),
        ("L1   Screen", ["Aligned boundary", "and counter test."]),
        ("L2   Distill", ["Update champion", "and + / - cards."]),
        ("L3   Holdout", ["Unseen inputs,", "ABBA + BAAB."]),
    ]
    for i, (title, lines) in enumerate(steps):
        x = 36 + 233 * i
        f.panel(
            x, 116, 196, title, lines, TEAL if i >= 3 else BLUE, MINT if i >= 3 else SKY
        )
        if i:
            f.arrow(f"M{x - 35} 174H{x - 3}")
    f.arrow("M600 232V269H134V235")
    f.path("M367 232V269", MUTED, 2)
    f.text(36, 300, "Champion-as-Parent carries sealed gains across generations.", 17)
    f.text(36, 325, "Static cost-divisor penalty removed in V10 in favor of aligned promotion.", 17, MUTED)
    f.text(650, 279, "Online zero-call 2×2 combines best single-axis siblings.", 17)
    f.text(650, 304, "Positive and refuted cards feed subsequent rounds and", 17, MUTED)
    f.text(650, 329, "strict leave-one-workload-out warm-start baselines.", 17, MUTED)
    p_line = "M36 362H1164"
    f.path(p_line)
    f.text(36, 400, "Three transfer & warmup modes against unseen L3 targets", 23, INK, True)
    f.text(
        36,
        433,
        "Donor holdout scores stay hidden. Conditioned runs re-validate on target boundaries alongside cold and direct baselines.",
        17,
        MUTED,
    )
    arms = [
        (
            "Direct / Cold baseline",
            ["Replay source winner unchanged or", "run equal-budget cold search."],
        ),
        (
            "Leave-1-Out KB warmup",
            [
                "Seed positive/refuted mechanism cards",
                "from disjoint workloads (zero leak).",
            ],
        ),
        (
            "Conditioned GPU transfer",
            [
                "Reopen host and kernel choices on",
                "target GPU using donor L2 profile.",
            ],
        ),
    ]
    for i, (title, lines) in enumerate(arms):
        x = 36 + 386 * i
        f.panel(x, 466, 356, title, lines)
        f.arrow(f"M{x + 178} 582V613")
    f.box(36, 615, 1128, 49, INK, 6)
    f.text(
        600,
        639,
        "Target L3   ·   Synchronized request time   ·   ABBA + BAAB   ·   Bit-exact routing paths",
        18,
        WHITE,
        True,
        "middle",
    )
    f.save(2)


def score_color(value):
    if value is None:
        return WHITE
    if value < 1:
        return PEACH
    if value == 1:
        return PALE
    if value < 1.5:
        return SKY
    if value < 2:
        return MINT
    return TEAL


def matrix(sessions):
    f = Figure(
        1005,
        "Held-out speedup by workload, target and policy",
        "Speedup divides reference cost by selected cost at L3. CUDA measures synchronized requests in ABBA order.",
    )
    index = {}
    for row in sessions:
        if (
            row["planner"] != row["coder"]
            or row["planner"] not in MODELS
            or row["policy"] not in POLICIES
        ):
            continue
        key = row["task"], row["platform"], row["planner"], row["policy"]
        if key in index:
            raise ValueError(f"Duplicate primary score for {key}")
        index[key] = row["speedup"] if row["eligible"] else None
    from verify_matrix import verify

    for row in verify(Path(__file__).with_name("policy_matrix.csv")):
        key = row["task"], row["target"], row["model"], row["policy"]
        value = float(row["l3"]) if row["status"] == "eligible" else None
        if row["source"] == "original":
            if key not in index or index[key] != value:
                raise ValueError(f"Original measurement changed: {key}, {index.get(key)}, {value}")
        elif key in index:
            raise ValueError(f"Overlapping policy sessions: {key}")
        index[key] = value
    f.text(36, 142, "Workload", 18, INK, True)
    f.text(232, 142, "Target", 18, INK, True)
    for i, model in enumerate(MODELS.values()):
        x = 388 + 196 * i
        f.text(x + 93, 113, model, 20, INK, True, "middle")
        f.row(
            142,
            [(x + 31 + 62 * j, name) for j, name in enumerate(POLICIES.values())],
            15,
        )
    rows = [
        (task, name, node, tier)
        for task, name in CUDA.items()
        for node, tier in TIERS.items()
    ]
    rows.extend(
        (task, name, "cyclesim-16nsm", "CycleSim") for task, name in SIM.items()
    )
    rows.append(("eda_openroad_drt", "Detailed routing", "hopper-h20", "CPU replay"))
    for i, (task, name, node, tier) in enumerate(rows):
        y = 178 + i * 32
        if i == 0 or task != rows[i - 1][0]:
            f.path(f"M36 {y - 16}H1164")
            f.text(36, y, name, 18, INK, True)
        f.text(232, y, tier, 17)
        for j, model in enumerate(MODELS):
            for k, policy in enumerate(POLICIES):
                x = 388 + 196 * j + 62 * k
                key = task, node, model, policy
                value = index[key]
                label = (
                    f"{value:.3f}"
                    if value is not None
                    else ("NE" if key in index else "—")
                )
                fill = score_color(value)
                f.box(x, y - 15, 60, 30, fill)
                f.text(
                    x + 30,
                    y,
                    label,
                    16,
                    WHITE if fill == TEAL else INK,
                    k == 2,
                    "middle",
                )
    for x, color, label in [
        (36, PEACH, "Below 1×"),
        (185, PALE, "Parity"),
        (310, SKY, "1× < gain < 1.5×"),
        (518, MINT, "1.5× ≤ gain < 2×"),
        (740, TEAL, "At least 2×"),
    ]:
        f.key(x, 925, color, label)
    f.text(
        36,
        958,
        "Single restricts edits to one layer. NE indicates an ineligible session. Evaluated baseline selections count as parity.",
        17,
        MUTED,
    )
    f.text(
        36,
        983,
        "* The virtualized Hopper allocation has long request tails. CycleSim counts cycles. Detailed routing measures process time.",
        17,
        MUTED,
    )
    f.save(3)


def sim_rows(sim, planner, tasks, policy="autoopt_full", coder=None):
    return [
        r
        for r in sim["sessions"]
        if r["planner"] == planner
        and r["coder"] == (coder or planner)
        and r["policy"] == policy
        and r["task"] in tasks
    ]


def convergence(sim, v10):
    cs = v10["cyclesim"]["geomean_across_workloads"]
    ot = v10["open_cuda"]["opentuner"]["rtx3090"]["summary_geomean_3seed"]
    pa2 = v10["pa2_gpu"]["by_host"]["rtx3090"]

    f = Figure(
        485,
        "CycleSim search trajectories and Ampere references",
        "CycleSim shows medians and ranges across three seeds. The Ampere panel shows typed CUDA tuning and held-out routing.",
    )
    f.text(36, 128, "CycleSim 3-seed evolution", 21, INK, True)
    xs = [125, 310, 495]
    for tick in (1.0, 1.6, 2.2, 2.8):
        y = 365 - (tick - 1.0) * 200 / 1.8
        f.text(78, y, f"{tick:.1f}×", 16, MUTED, False, "end")
        f.path(f"M90 {y:.1f}H545")
    for x, lbl in zip(xs, ("B6 (Gen 1)", "B12 (Gen 2)", "B18 (Gen 3)")):
        f.text(x, 392, lbl, 16, MUTED, False, "middle")
    specs = [
        ("program_only", "Program-Only", MUTED),
        ("naive_ai", "Naive AI", AMBER),
        ("autoopt_evolve_kb", "AutoOpt-KB", BLUE),
        ("autoopt_evolve", "AutoOpt-Evolve", TEAL),
    ]
    for mkey, _, col in specs:
        md = cs[mkey]
        vals = [md[b]["median"] for b in ("B6", "B12", "B18")]
        mins = [md[b]["min"] for b in ("B6", "B12", "B18")]
        maxs = [md[b]["max"] for b in ("B6", "B12", "B18")]
        dx = {"program_only": -9, "naive_ai": -3, "autoopt_evolve_kb": 3, "autoopt_evolve": 9}[mkey]
        pts = [(xs[k] + dx, 365 - (vals[k] - 1.0) * 200 / 1.8) for k in range(3)]
        for k in range(3):
            y0 = 365 - (mins[k] - 1.0) * 200 / 1.8
            y1 = 365 - (maxs[k] - 1.0) * 200 / 1.8
            f.path(f"M{xs[k] + dx} {y0:.1f}V{y1:.1f}", col, 2)
        f.path(f"M{pts[0][0]} {pts[0][1]:.1f}L{pts[1][0]} {pts[1][1]:.1f}L{pts[2][0]} {pts[2][1]:.1f}", col, 3.2)
        for px, py in pts:
            f.lines.append(f'<circle cx="{px}" cy="{py:.1f}" r="5.5" fill="{col}"/>')
    for i, (_, lbl, col) in enumerate(specs):
        f.key(36 + i * 142, 442, col, lbl)

    f.text(620, 128, "Typed CUDA tuning and routing on Ampere", 20, INK, True)
    ota = v10["open_cuda"]["opentuner"]["a100"]["summary_geomean_3seed"]
    ot_vals = [ot[b]["median"] for b in ("B6", "B12", "B18")]
    ota_vals = [ota[b]["median"] for b in ("B6", "B12", "B18")]
    bars = [
        ("Typed tuner (sm_86, B18)", ot_vals[-1], BLUE),
        ("Typed tuner (sm_80, B18)", ota_vals[-1], BLUE),
        ("PA2 Kernel-Only (sm_86)", pa2["kernel_only"]["vs_cpu"]["median"], MUTED),
        ("PA2 Naive AI (sm_86)", pa2["naive_ai"]["vs_cpu"]["median"], AMBER),
        ("PA2 AutoOpt (sm_86)", pa2["autoopt_evolve"]["vs_cpu"]["median"], TEAL),
    ]
    scale = 260.0 / max([v for _, v, _ in bars] + [13.0])
    for i, (lbl, v, col) in enumerate(bars):
        yy = 178 + i * 40
        f.text(620, yy, lbl, 16, INK, i == 4)
        f.box(845, yy - 10, v * scale, 20, col)
        f.text(856 + v * scale, yy, f"{v:.2f}×", 16, col if i == 4 else INK, True)
    f.text(620, 392, f"Typed tuner B18 (3 seeds) {ot_vals[2]:.2f}× (sm_86) / {ota_vals[2]:.2f}× (sm_80)", 16, MUTED)
    f.text(620, 442, "PA2 GPU paths match CPU Dijkstra 100% bit-for-bit across 12 unseen L3 tiles.", 16, MUTED)
    f.save(4)


def transfer(cuda):
    f = Figure(
        674,
        "Request costs and transfer across reference tiers",
        "The serial baseline measures host costs. Luna Full compares replaying the source choice with two searches on the target.",
    )
    f.text(36, 124, "Host staging and copy share", 22, INK, True)
    f.text(596, 124, "Target speedup over six workloads", 22, INK, True)
    f.text(36, 156, "Mean fraction of L1 request time", 17, MUTED)
    f.text(
        596,
        156,
        "Geometric means at L3. Bold marks the leader in each order.",
        17,
        MUTED,
    )
    profiles = {
        (r["platform"], r["task"]): r["profile"]
        for r in cuda["sessions"]
        if r["planner"] == "codex_luna" and r["policy"] == "autoopt_full"
    }
    short = {
        node: label.split()[0] + ("*" if label.endswith("*") else "")
        for node, label in TIERS.items()
    }
    colors = (BLUE, AMBER, TEAL)
    for j, (node, name) in enumerate(short.items()):
        x = 267 + j * 108
        f.text(x, 201, name, 17, colors[j], True, "middle")
        for i, (task, title) in enumerate(CUDA.items()):
            y = 247 + i * 53
            if not j:
                f.text(36, y, title)
            share = profiles[node, task]["host_transfer_fraction"]
            f.text(x, y - 3, f"{share:.1%}", 18, INK, False, "middle")
            f.box(x - 41, y + 15, 82, 6, PALE)
            f.box(x - 41, y + 15, 82 * share, 6, colors[j])
    f.text(596, 201, "Transfer", 17, MUTED)
    f.row(201, [(827, "Order"), (918, "Replay"), (1013, "Cold"), (1111, "Conditioned")])
    primary = ("blind_speedup", "cold", "conditioned")
    reverse = ("blind_baab_speedup", "cold_baab", "conditioned_baab")
    cases = []
    for i, (src, dest) in enumerate(permutations(TIERS, 2)):
        rows = [
            r for r in cuda["transfers"] if r["origin"] == src and r["platform"] == dest
        ]
        if (
            len(rows) != len(CUDA)
            or {r["task"] for r in rows} != set(CUDA)
            or not all(r["complete"] for r in rows)
        ):
            raise ValueError(
                "Transfer requires one complete comparison per task and direction"
            )
        cases.extend(rows)
        y = 247 + i * 53
        f.path(f"M596 {y - 26}H1164")
        f.text(596, y, f"{short[src]} → {short[dest]}", 17)
        for order, keys, offset in [("ABBA", primary, -11), ("BAAB", reverse, 11)]:
            values = [geometric_mean(r[k] for r in rows) for k in keys]
            f.text(827, y + offset, order, 15, MUTED, False, "middle")
            for x, v in zip((918, 1013, 1111), values):
                best = v == max(values)
                if best:
                    f.box(x - 39, y + offset - 10, 78, 20, MINT, 3)
                f.text(
                    x, y + offset, f"{v:.3f}", 17, TEAL if best else INK, best, "middle"
                )
    f.path("M36 557H1164")
    for i, (node, label) in enumerate(TIERS.items()):
        f.key(36 + i * 179, 587, colors[i], label)
    f.text(36, 620, "* The Hopper trace covers a virtualized allocation.", 17, MUTED)
    wins = [r for r in cases if r["conditioned"] > r["cold"]]
    stable = sum(r["conditioned_baab"] > r["cold_baab"] for r in wins)
    f.text(
        596,
        587,
        f"Conditioned transfer beats cold search in {len(wins)} of {len(cases)} cases",
        18,
        INK,
        True,
    )
    f.text(
        596,
        620,
        f"under ABBA. The lead persists in both orders in {stable} cases.",
        17,
        MUTED,
    )
    f.save(5)


def ablations(sim, v10):
    cs = v10["cyclesim"]["geomean_across_workloads"]
    f = Figure(
        435,
        "1-generation ablations, V10 static divisor removal & KB warm-start",
        "1-gen ablation revealed cost-divisor over-penalization (1.533× vs 1.955×), guiding V10 boundary-aligned promotion and KB reuse.",
    )
    f.text(36, 130, "1-gen Luna ablations", 22, INK, True)
    f.text(36, 163, "L3 geometric mean across four workloads", 17, MUTED)
    variants = {
        "autoopt_full": "Full (with divisor)",
        "no_cross_layer": "Freeze architecture",
        "no_conditioned_ledger": "Pool histories",
        "no_counter_falsification": "Remove counter veto",
        "no_cost_aware": "Drop cost divisor",
    }
    for i, (policy, title) in enumerate(variants.items()):
        rows = sim_rows(sim, "codex_luna", SIM, policy)
        if len(rows) != len(SIM):
            raise ValueError(f"Incomplete ablation for {policy}")
        value = geometric_mean(r["speedup"] for r in rows)
        y = 212 + 39 * i
        f.text(36, y, title)
        f.box(244, y - 8, 260, 16, PALE)
        f.box(244, y - 8, value * 130, 16, TEAL if i == 0 else AMBER if policy == "no_cost_aware" else BLUE)
        f.text(590, y, f"{value:.3f}×", 19, INK, True, "end")
    f.text(644, 130, "V10 KB warm-start & GLM", 22, INK, True)
    f.text(644, 163, "Leave-one-workload-out B6 geomean & build rates", 17, MUTED)
    b6_cold = cs["autoopt_evolve"]["B6"]["geomean"]
    b6_kb = cs["autoopt_evolve_kb"]["B6"]["geomean"]
    for idx, (lbl, val, col) in enumerate((("Cold Gen-1 B6", b6_cold, BLUE), ("LOO-KB Gen-1 B6", b6_kb, TEAL))):
        yy = 212 + idx * 39
        f.text(644, yy, lbl)
        f.box(825, yy - 8, 190, 16, PALE)
        f.box(825, yy - 8, 95 * val, 16, col)
        f.text(1164, yy, f"{val:.3f}×", 19, col, True, "end")
    for i, (model, name) in enumerate(
        [("opencode_glm", "GLM Flash"), ("opencode_glm5", "GLM-5.3")]
    ):
        result = sim["matched_glm"][model]
        passed, total = result["compile_pass"], result["compile_tested"]
        y = 305 + i * 44
        f.text(644, y, name)
        f.box(785, y - 8, 160, 16, PALE)
        f.box(785, y - 8, 160 * passed / total, 16, BLUE)
        f.text(962, y, f"{passed}/{total}")
        f.text(1164, y, f"{result['geomean']:.3f}×", 19, INK, True, "end")
    f.text(
        644, 398, f"LOO-KB uses 0 target samples. Gen-1 geomean changes by {b6_kb / b6_cold - 1:+.0%}.", 17, MUTED
    )
    f.save(6)


def interactions(sim):
    f = Figure(
        462,
        "Model roles and joint edits in CycleSim",
        "One experiment varies the planner and coder. A separate stencil replay measures two edits from the same parent.",
    )
    f.text(36, 128, "Planner and coder combinations", 22, INK, True)
    f.text(36, 160, "L3 geometric mean on tiled GEMM and stencil", 17, MUTED)
    f.text(36, 204, "Planner", 17, MUTED)
    f.row(204, [(188 + i * 100, name) for i, name in enumerate(MODELS.values())])
    for i, (planner, name) in enumerate(MODELS.items()):
        y = 253 + 42 * i
        f.text(36, y, name, 18, INK, True)
        for j, coder in enumerate(MODELS):
            rows = sim_rows(sim, planner, SHARED, coder=coder)
            if rows and len(rows) != len(SHARED):
                raise ValueError("Incomplete planner and coder comparison")
            v = geometric_mean(r["speedup"] for r in rows) if rows else None
            x = 188 + 100 * j
            fill = score_color(v) if rows else PALE
            f.box(x - 48, y - 19, 96, 38, fill)
            f.text(
                x,
                y,
                f"{v:.3f}×" if rows else "—",
                18,
                WHITE if fill == TEAL else INK,
                bool(rows),
                "middle",
            )
    f.text(
        36, 426, "Columns identify the coder. Dashes mark untested pairs.", 17, MUTED
    )
    f.text(606, 128, "Stencil interaction", 22, INK, True)
    f.text(606, 160, "Held-out cycles, lower is faster", 17, MUTED)
    control = read(STUDY / "sim/positive-control.json")["four_cells"]["L3"]
    cells = {k: v["cycles"] for k, v in control["cells"].items()}
    labels = {"00": "Parent", "10": "Program", "01": "Architecture", "11": "Joint"}
    for i, (key, name) in enumerate(labels.items()):
        y = 215 + 42 * i
        f.text(606, y, name)
        f.box(
            751,
            y - 9,
            300 * cells[key] / max(cells.values()),
            18,
            [MUTED, BLUE, AMBER, TEAL][i],
        )
        f.text(1164, y, f"{cells[key]:,}", 18, INK, True, "end")
    ratio = min(cells["10"], cells["01"]) / cells["11"]
    f.text(
        606,
        391,
        f"Combining both edits beats the faster edit by {ratio:.3f}×.",
        18,
        INK,
        True,
    )
    f.text(
        606,
        426,
        f"Extra cycles saved relative to additive gains   {control['interaction_savings_cycles']:+,}",
        17,
        MUTED,
    )
    f.save(7)


def boundaries(eda, v10):
    f = Figure(
        686,
        "Boundary reversals, PA2 real-GPU positive closure, native worker & sparse sorting",
        "Query-only selection can regress end-to-end; V10 AutoOpt-Evolve closes a bit-exact multi-tile PA2 GPU speedup.",
    )
    tiles = read(RUNS / "paper-exp6-h20-closed-loop/pa2/holdout.json")
    data = {r["candidate"]: r for r in tiles["rows"]}
    f.text(36, 128, "CPU routing replay", 22, INK, True)
    f.key(36, 168, AMBER, "Query time (ms)")
    f.key(246, 168, BLUE, "Process time (ms)")
    for i, (policy, label) in enumerate(
        [("greedy", "Query only"), ("halving", "Halving"), ("autoopt", "Cost-aware")]
    ):
        r = data[tiles["strategies"][policy]["candidate"]]
        y = 224 + i * 66
        f.text(36, y, label)
        for key, color, offset in [
            ("pure_search_ms", AMBER, -11),
            ("process_ms", BLUE, 11),
        ]:
            value = r[key]
            width = 2.7 * value
            f.box(168, y + offset - 7, width, 14, color)
            f.text(181 + width, y + offset, f"{value:.2f}", 17)
    f.text(610, 128, "Native worker + sm_86 PA2 GPU", 22, INK, True)
    f.text(610, 168, "Candidate", 17, MUTED)
    f.text(1017, 168, "Speedup", 17, MUTED, False, "end")
    f.text(1164, 168, "Oracle", 17, MUTED, False, "end")
    worker = eda["worker"]
    archived = read(RUNS / "paper-exp7-h20-live/paper-metrics.json")
    runs = []
    for r in archived["PA2"]["policies"]:
        a, b, c, d = r["process_ms"]
        runs.append((r["candidate"], (a + d) / (b + c), "Reject"))
    for key, label in [
        ("source", "Early rejection"),
        ("allocator", "jemalloc"),
        ("joint", "Both CPU edits"),
    ]:
        arm = worker["arms"][key]
        runs.append((label, arm["speedup"], "Match" if arm["correct"] else "Reject"))
    pa2_3090 = v10["pa2_gpu"]["by_host"]["rtx3090"]["autoopt_evolve"]
    runs.append(("sm_86 vs serial", pa2_3090["vs_serial_gpu"]["median"], "Exact"))
    scale = 148.0 / max([2.5] + [v for _, v, _ in runs])
    for i, (label, value, status) in enumerate(runs):
        y = 198 + 31 * i
        color = TEAL if status in ("Match", "Exact") else AMBER
        f.text(610, y, label)
        f.box(780, y - 7, scale * value, 13, color)
        f.text(1017, y, f"{value:.3f}×", 17, INK, True, "end")
        f.text(1164, y, status, 17, color, False, "end")
    f.path(f"M{780 + scale:.1f} 187V405", INK)
    f.text(780 + scale, 168, "1×", 16, MUTED, False, "middle")
    f.text(
        36,
        426,
        f"V10 sm_86 AutoOpt-Evolve L3 PA2 GPU achieves {pa2_3090['vs_cpu']['median']:.3f}× over exact CPU Dijkstra across 12 unseen tiles.",
        17,
        TEAL,
        True,
    )
    f.path("M36 456H1164")
    f.text(36, 496, "Sorting sparse rows", 22, INK, True)
    f.text(36, 531, "The same warp kernel runs on direct", 17, MUTED)
    f.text(36, 556, "and sorted CSR inputs. Speedup is direct", 17, MUTED)
    f.text(36, 581, "time divided by sorted time.", 17, MUTED)
    f.text(36, 632, "* Virtualized allocation", 17, MUTED)
    f.text(492, 496, "Reference tier", 18, INK, True)
    f.row(496, [(834, "Kernel event"), (1054, "Whole request")], 18, INK, True)
    for i, (node, label) in enumerate(TIERS.items()):
        r = read(STUDY / f"cuda/spmv-{node}.json")["matched_order_summary"]
        y = 537 + 41 * i
        f.text(492, y, label)
        for x, key in [(834, "kernel_ratios"), (1054, "request_ratios")]:
            value = mean(r[key])
            f.box(x - 102, y - 18, 204, 36, score_color(value))
            f.text(x, y, f"{value:.3f}×", 18, INK, True, "middle")
    f.save(8)


def operations(sim):
    f = Figure(
        420,
        "Device admission and search throughput",
        "Each observation records the state of one device at one poll. A device can appear in several polls.",
    )
    cluster = read(STUDY / "cluster/summary.json")
    guards = read(RUNS / "paper-v3-guards/self-test.json")
    f.text(36, 128, "Recorded reference tiers", 22, INK, True)
    states = {
        "idle": TEAL,
        "leased": BLUE,
        "external_busy": AMBER,
        "telemetry_missing": MUTED,
    }
    for x, color, title in zip(
        (36, 139, 260, 398), states.values(), ("Idle", "Leased", "Busy", "Unknown")
    ):
        f.key(x, 173, color, title)
    for i, (node, tier) in enumerate(TIERS.items()):
        counts = cluster["status_counts_over_polls"][node]
        if counts.keys() - states.keys():
            raise ValueError("Unrecognized device state")
        total = sum(counts.values())
        y = 223 + 50 * i
        f.text(36, y, tier)
        x = 208
        for state, color in states.items():
            width = 265 * counts.get(state, 0) / total
            if width:
                f.lines.append(
                    f"<g><title>{state.replace('_', ' ')} · {counts[state]}/{total} polls</title>"
                )
                f.box(x, y - 12, width, 24, color)
                if width >= 25:
                    f.text(x + width / 2, y, counts[state], 15, WHITE, True, "middle")
                f.lines.append("</g>")
                x += width
        f.text(576, y, f"{total} polls", 17, MUTED, False, "end")
    f.text(
        36,
        380,
        "* Virtualized allocation. Bar lengths show shares of polls.",
        17,
        MUTED,
    )
    f.text(622, 128, "Controller measurements", 22, INK, True)
    ops = sim["operations"]
    checks = cluster["guard_checks"]["local"]["checks"]
    values = [
        ("CycleSim sessions per hour", f"{ops['sessions_per_hour']:.2f}"),
        ("Peak concurrent simulator sessions", ops["peak_open_sessions"]),
        (
            "Share of repeated execution keys across sessions",
            f"{ops['cross_session_excess_fraction']:.1%}",
        ),
        ("Device admission checks passed", f"{sum(checks.values())}/{len(checks)}"),
        ("Invalid edits blocked", f"{guards['passed']}/{guards['total']}"),
    ]
    for i, (label, value) in enumerate(values):
        y = 178 + 40 * i
        f.text(622, y, label)
        f.text(1164, y, value, 19, TEAL, True, "end")
        f.path(f"M622 {y + 18}H1164")
    f.text(
        622,
        380,
        "Throughput includes time spent waiting for model responses.",
        17,
        MUTED,
    )
    f.save(9)


def open_cuda_and_routing(v10):
    methods = {"naive_ai": "Naive AI", "kernel_only": "Kernel-Only", "autoopt_evolve": "AutoOpt-Evolve"}
    workloads = {"open_gemm_silu": "GEMM + SiLU", "open_spmv_csr": "CSR SpMV", "open_sdpa": "SDPA"}
    open_cuda = v10["open_cuda"]
    sessions = open_cuda["sessions"].get("a100", {})
    rows = []
    for task, label in workloads.items():
        for key, method in methods.items():
            if key in sessions.get(task, {}):
                rows.append((label, method, sessions[task][key]))
        tuner = open_cuda.get("matched_opentuner", {}).get("a100", {}).get(task)
        if tuner:
            rows.append((label, "OpenTuner", tuner))
        library = open_cuda.get("matched_vendors", {}).get("a100", {}).get(task)
        if library:
            rows.append((label, {"cublas": "cuBLAS", "cusparse": "cuSPARSE", "cuBLAS + softmax": "cuBLAS + softmax"}[library["vendor"]], library))
    routing = v10["pa2_gpu"]["by_host"]["a100"]
    seeds = sorted({seed for run in routing.values() for seed in run["seeds"]})
    vendor_y = 182 + max(1, len(rows)) * 31 + 97
    routing_y = vendor_y + 198
    fig = Figure(routing_y + 120 + 44 * len(seeds),
                 "Open CUDA C++ and detailed routing on Ampere (sm_80)",
                 "Request and kernel speedups use the open program's own baseline. Values are medians across the listed seeds.")
    fig.text(36, 123, "Matched L3 timings · speedup over the frozen baseline and measured candidate latency", 21, INK, True)
    for x, label in ((36, "Workload"), (206, "Method"), (406, "Seeds"), (558, "Req. ABBA"),
                     (701, "Req. BAAB"), (838, "Kernel ABBA"), (1000, "Req. / kernel (ms)")):
        fig.text(x, 158, label, 16, MUTED)
    if not rows:
        fig.text(36, 190, "No completed Open CUDA C++ sessions in this snapshot.", 18)
    for index, (workload, method, data) in enumerate(rows):
        y = 190 + 31 * index
        fig.text(36, y, workload, 17)
        retained = any(o.get("retained_baseline") for o in data.get("observations", []))
        fig.text(206, y, method + (" *" if retained else ""), 17)
        fig.text(406, y, ", ".join(map(str, data["seeds"])), 16)
        for x, key in ((558, "req_abba"), (701, "req_baab"), (838, "kern_abba")):
            value = data[key]["median"]
            if value is None:
                fig.text(x, y, "—", 17, MUTED)
            else:
                fig.text(x, y, f"{value:.3f}×", 17, TEAL if value >= 1 else AMBER, True)
        latency = " / ".join(f"{value:.3f}" if value is not None else "—"
                             for value in (data["request_ms"]["median"], data["kernel_ms"]["median"]))
        fig.text(1000, y, latency, 17)
    fig.text(36, vendor_y - 79, "Kernel times use paired CUPTI activity for model edits and CUDA events for controls. Request times exclude profiling.", 16, MUTED)
    fig.text(36, vendor_y - 53, "* A retained reference has unit request speedup. Its standalone request latency and independently measured kernel time are shown.", 16, MUTED)
    fig.path(f"M36 {vendor_y - 25}H1164")
    fig.text(36, vendor_y, "Standalone vendor runs at the open workloads' L3 shapes (ms)", 21, INK, True)
    fig.text(36, vendor_y + 35, "Library and operation", 16, MUTED)
    for x, label in ((505, "Pageable request"), (710, "Pageable kernel"),
                     (900, "Pinned request"), (1060, "Pinned kernel")):
        fig.text(x, vendor_y + 35, label, 16, MUTED)
    vendors = open_cuda["vendors"]["a100"]
    for i, (name, label) in enumerate((("cublas", "cuBLAS GEMM + bias + SiLU"), ("cusparse", "cuSPARSE SpMV"))):
        y = vendor_y + 69 + 29 * i
        fig.text(36, y, label)
        for x, mode, metric in ((505, "pageable", "request_ms"), (710, "pageable", "kernel_ms"),
                                (900, "pinned", "request_ms"), (1060, "pinned", "kernel_ms")):
            fig.text(x, y, f"{vendors[f'{name}_{mode}'][metric]:.3f}", 17)
    fig.text(36, vendor_y + 141, "The standalone driver times pageable and pinned host buffers for GEMM and SpMV.", 17, MUTED)
    fig.path(f"M36 {routing_y - 25}H1164")
    fig.text(36, routing_y, "Detailed routing on 12 held-out tiles", 21, INK, True)
    fig.text(36, routing_y + 34, "Each pair gives speedup over CPU Dijkstra / serial GPU.", 17, MUTED)
    for x, label in ((36, "Seed / model"), (282, "Packed batch limits"), (562, "Naive AI"), (756, "Kernel-Only"), (969, "AutoOpt-Evolve")):
        fig.text(x, routing_y + 70, label, 16, MUTED)
    for i, seed in enumerate(seeds):
        y = routing_y + 101 + 44 * i
        run = next(r for r in routing.values() if seed in r["seeds"])
        observation = next((r for r in run.get("observations", []) if r["seed"] == seed), {})
        model = observation.get("model", "—")
        model = {"codex_luna": "Codex Luna", "opencode_glm": "GLM Flash"}.get(model, model)
        fig.text(36, y, f"{seed} / {model}", 17)
        limits = observation.get("batch_limits") or {}
        fig.text(282, y, ", ".join(map(str, limits.get("packed", []))) or "—", 17)
        for x, method in zip((562, 756, 969), methods):
            run = routing.get(method, {})
            if seed not in run.get("seeds", []):
                fig.text(x, y, "—", 17, MUTED)
                continue
            index = run["seeds"].index(seed)
            cpu = run["vs_cpu"]["values"][index]
            gpu = run["vs_serial_gpu"]["values"][index]
            fig.text(x, y, f"{cpu:.3f}× / {gpu:.3f}×", 18, INK, True)
    fig.save(10)


def matched_a100(v10):
    study = v10["matched_a100"]
    workloads = {
        "open_gemm_silu": "GEMM + SiLU",
        "open_spmv_csr": "CSR SpMV",
        "open_sdpa": "SDPA",
    }
    selections = {
        "naive_ai": "Naive AI",
        "kernel_only": "Kernel-Only",
        "fixed": "Fixed axes",
        "gated": "Prior gated",
        "opentuner": "OpenTuner",
        "vendor": "Library",
        "transfer_evolve": "V11 controller",
        "cooperative_evolve": "V12 cooperative",
    }
    routers = {
        "naive_ai": "Naive AI",
        "kernel_only": "Kernel-Only",
        "autoopt_evolve_fixed": "Fixed axes",
        "autoopt_evolve": "Prior gated",
        "transfer_evolve": "V11 controller",
        "serial_gpu": "Serial GPU",
    }
    seeds = ("101", "202", "303")
    orders = ("ABBA", "BAAB")
    fig = Figure(
        1192,
        "CUDA requests and routing on NVIDIA A100",
        "Warm, synchronized requests use fixed buffers. Separate correctness checks change the input values.",
    )

    def band(y, title, subtitle):
        fig.path(f"M36 {y - 23}H1164")
        fig.text(36, y + 4, title, 23, INK, True)
        fig.text(36, y + 35, subtitle, 16, MUTED)

    def group(x, y, width, title, fill, color):
        fig.box(x, y - 16, width, 32, fill, 5)
        fig.text(x + width / 2, y, title, 17, color, True, "middle")

    def background(y, row):
        if row % 2 == 0:
            fig.box(36, y - 15, 1128, 30, PALE, 2)

    band(
        122,
        "CUDA request speedup",
        "Each cell gives ABBA / BAAB. GM is the geometric mean over the three workloads.",
    )
    # Four equal-width metric columns per shape set. Headers and values share centers.
    centers = (268, 383, 498, 613, 762, 877, 992, 1107)
    group(212, 195, 458, "Published shapes  ·  primary ABBA", SKY, BLUE)
    group(705, 195, 459, "New shapes and input seed  ·  descriptive", MINT, TEAL)
    fig.text(44, 235, "Frozen selection", 16, MUTED, True)
    fig.row(
        235,
        zip(centers, (*workloads.values(), "GM", *workloads.values(), "GM")),
        15,
        MUTED,
        True,
    )
    for i, (method, label) in enumerate(selections.items()):
        y = 269 + 33 * i
        background(y, i)
        fig.text(44, y, label, 17, INK, True)
        for k, split in enumerate(("replay", "transfer")):
            run = study["cuda"][split][method]
            pairs = [
                [run["tasks"][wl][order]["req_speedup"] for order in orders]
                for wl in workloads
            ]
            pairs.append([run["gm"][order] for order in orders])
            for j, (forward, reverse) in enumerate(pairs):
                color = (BLUE if split == "replay" else TEAL) if j == 3 else INK
                fig.text(
                    centers[4 * k + j],
                    y,
                    f"{forward:.2f} / {reverse:.2f}",
                    15,
                    color,
                    j == 3,
                    "middle",
                )
    fig.text(
        36,
        540,
        "Ratios are reference / candidate. All inputs and outputs are copied on each request; first-time registration is outside the warm clock.",
        15,
        MUTED,
    )
    fig.text(
        36,
        567,
        "V11 and V12 are separate searches. V12 uses cooperative templates and model edits. Timing differences between identical sources are noise.",
        15,
        MUTED,
    )

    band(
        616,
        "Routing  ·  speedup over CPU Dijkstra",
        "Both orders use the same routing files. Each pair gives canonical / permuted order; the three seeds index searches.",
    )
    route_x = (350, 580, 810, 1040)
    fig.text(44, 695, "Frozen selection", 16, MUTED, True)
    fig.row(
        695,
        zip(route_x, ("Seed 101", "Seed 202", "Seed 303", "Three-seed GM")),
        16,
        MUTED,
        True,
    )
    for i, (method, label) in enumerate(routers.items()):
        y = 729 + 31 * i
        background(y, i)
        fig.text(44, y, label, 17, INK, True)
        runs = [study["routing"][order][method] for order in ("canonical", "permuted")]
        for j, seed in enumerate(seeds):
            measured = [run["seeds"][seed] for run in runs]
            if not all(row["exact_match"] is True for row in measured):
                raise ValueError("Routing path verification failed")
            values = " / ".join(f"{row['speedup_vs_cpu']:.2f}" for row in measured)
            fig.text(route_x[j], y, values, 16, INK, False, "middle")
        values = " / ".join(f"{run['gm']:.2f}" for run in runs)
        fig.text(route_x[3], y, values, 16, TEAL, True, "middle")
    fig.text(
        36,
        923,
        "All 59 queries in 12 files matched CPU status, length and ordered arc IDs. V12 reuses the V11 routing observations.",
        15,
        MUTED,
    )

    band(
        975,
        "Common host registration  ·  new-shape request latency (ms)",
        "Each cell gives V11 / V12 runs. V12 is a post hoc diagnostic. All kernels use the same transfer policy within a run.",
    )
    host_x = (370, 590, 810, 1040)
    fig.text(44, 1052, "Workload", 16, MUTED, True)
    fig.row(
        1052,
        zip(host_x, ("Baseline", "V11 / V12 kernel", "OpenTuner", "Library")),
        16,
        MUTED,
        True,
    )
    for i, (workload, label) in enumerate(workloads.items()):
        y = 1086 + i * 32
        background(y, i)
        fig.text(44, y, label, 17, INK, True)
        pairs = []
        for role in ("baseline", "transfer_evolve", "opentuner", "vendor"):
            v11 = study["common_registration"][workload]["means"][role]["request_ms"]
            new_role = "cooperative_evolve" if role == "transfer_evolve" else role
            v12 = study["cooperative_diagnostic"]["common_registration"][workload][
                "means"
            ][new_role]["request_ms"]
            pairs.append(f"{v11:.3f} / {v12:.3f}")
        fig.row(y, zip(host_x, pairs), 16, INK)
    fig.save(10)


def multiseed_a100(study, ablation):
    """Separate normalized replays from direct, same-card comparisons."""
    f = Figure(
        1084,
        "A100   /   Three searches per workload",
        "Warm request speedup over the original GPU program. Each timed arm includes input and output transfers.",
    )
    tasks = ("open_gemm_silu", "open_spmv_csr", "open_sdpa")
    labels = ("GEMM + SiLU", "CSR SpMV", "SDPA")

    def section(y, number, label):
        f.box(36, y - 15, 35, 30, INK, 5)
        f.text(53.5, y, number, 16, WHITE, True, "middle")
        f.text(84, y, label, 21, INK, True)

    section(121, "1", "Original shapes")
    f.text(
        1160,
        121,
        "ABBA order   /   geometric means   /   bars scaled by column",
        16,
        MUTED,
        False,
        "end",
    )
    columns = (266, 485, 704, 934)
    for x, label in zip(columns, (*labels, "Overall"), strict=True):
        f.text(x, 166, label, 17, MUTED, True)
    methods = (
        ("kernel_only", "Kernel-Only"),
        ("naive_ai", "Naive AI"),
        ("opentuner", "OpenTuner"),
        ("cooperative_evolve", "V12 cooperative"),
        ("stream_evolve", "V13"),
        ("vendor", "Library reference"),
    )
    values = []
    for key, name in methods:
        d = study["splits"]["replay"][key]["ABBA"]
        values.append(
            [d["tasks"][w]["speedup"] if d["tasks"][w] else None for w in tasks]
            + [d["gm"]]
        )
    maxima = [max(v for v in col if v is not None) for col in zip(*values, strict=True)]
    for i, ((key, name), row) in enumerate(zip(methods, values, strict=True)):
        y = 207 + 40 * i
        primary = key == "stream_evolve"
        color = TEAL if primary else AMBER if key == "vendor" else BLUE
        if primary:
            f.box(36, y - 19, 1128, 38, MINT, 5)
        f.text(48, y, name, 18, color if primary else INK, primary)
        for x, v, limit in zip(columns, row, maxima, strict=True):
            if v is None:
                f.text(x, y, "Unavailable", 16, MUTED)
                continue
            f.box(x, y - 6, 109, 12, WHITE if primary else PALE, 3)
            f.box(x, y - 6, 109 * v / limit, 12, color, 3)
            f.text(
                x + 193, y, f"{v:.3f}×", 17, TEAL if primary else INK, primary, "end"
            )
    f.text(
        38,
        451,
        "The original cuSPARSE wrapper failed when the sparsity pattern changed. Its later repair is a separate measurement.",
        16,
        MUTED,
    )
    f.path("M36 477 H1164")
    section(510, "2", "Same-card checks")
    f.text(
        1160,
        510,
        "Reference time divided by V13 time   /   above 1× favors V13",
        16,
        MUTED,
        False,
        "end",
    )
    f.key(38, 551, BLUE, "ABBA")
    f.key(141, 551, TEAL, "BAAB")
    scale = lambda x: 342 + (x - 0.8) * 410
    for tick in (1, 1.25, 1.5, 1.75, 2, 2.25):
        x = scale(tick)
        f.path(f"M{x} 570 V737", MUTED if tick == 1 else GRID, 2 if tick == 1 else 1)
        f.text(x, 551, f"{tick:g}×", 15, MUTED, True, "middle")
    f.text(1149, 551, "Mean   /   wins", 16, MUTED, True, "end")
    direct = study["confirmations"]
    for i, (test, name) in enumerate(
        zip(
            direct["contrasts"],
            ("GEMM vs original GPU", "GEMM vs OpenTuner", "SpMV vs OpenTuner"),
            strict=True,
        )
    ):
        y = 595 + 58 * i
        f.text(38, y - 8, name, 17, INK, True)
        f.text(38, y + 13, "Original shapes" if i == 0 else "Second shapes", 15, MUTED)
        rows = [
            r
            for r in direct["rows"]
            if r["split"] == test["split"] and r["workload"] == test["workload"]
        ]
        if len(rows) != 18 or any(not 0.8 <= r["ratio"] <= 2.4 for r in rows):
            raise ValueError("Unexpected direct comparison range")
        for r in rows:
            dy = (-10 if r["order"] == "ABBA" else 10) + (r["seed"] // 101 - 2) * 5
            color = BLUE if r["order"] == "ABBA" else TEAL
            f.lines.append(
                f'<circle cx="{scale(r["ratio"]):.2f}" cy="{y + dy}" r="4.6" stroke="white" stroke-width="0.8" fill="{color}"/>'
            )
        f.text(
            1149,
            y,
            f"{test['both']:.3f}×   /   {test['wins']}/{test['n']}",
            17,
            INK,
            True,
            "end",
        )
    f.text(
        38,
        762,
        "Each point is one timing order within a paired block. The 18 points per row come from three searches and three blocks per search.",
        16,
        MUTED,
    )
    f.path("M36 790 H1164")
    section(826, "3", "What do four model slots add?")
    f.text(
        1160,
        826,
        "Template-only time divided by V13 time   /   above 1× favors V13",
        16,
        MUTED,
        False,
        "end",
    )
    xs = (359, 541, 712, 886, 1074)
    f.text(48, 867, "Input suite", 16, MUTED, True)
    f.row(867, zip(xs, (*labels, "ABBA mean", "BAAB mean")), 16, MUTED, True)
    for i, (key, name) in enumerate(
        zip(
            ("replay", "transfer", "extra"),
            ("Original", "Second", "Third"),
            strict=True,
        )
    ):
        row = ablation["splits"][key]
        y = 907 + i * 38
        if i % 2 == 0:
            f.box(36, y - 18, 1128, 36, PALE, 4)
        f.text(48, y, name, 17, INK, True)
        scores = [row[w]["abba"] for w in tasks] + [
            row["overall"][k] for k in ("abba", "baab")
        ]
        for x, v in zip(xs, scores, strict=True):
            f.text(x, y, f"{v:.3f}×", 17, TEAL if v >= 1 else AMBER, x == 886, "middle")
    f.text(
        38,
        1026,
        f"Both searches used 12 slots. The control used four template combinations in place of model edits. Identical choices in {ablation['same_source']}/9 searches.",
        16,
        INK,
    )
    f.text(
        38,
        1056,
        "Post hoc comparison on known inputs. The original suite has three blocks per search, the other suites one. Inference costs differ.",
        16,
        MUTED,
    )
    f.save(11)


def paired_requests():
    """Show reference dependence and equal-work timing on separate scales."""
    sys.path.insert(0, str(ROOT))
    try:
        from autoopt.v2.paired_evidence import results
    finally:
        sys.path.pop(0)
    data = results()
    six = data["six"]
    f = Figure(
        692,
        "What changes the measured gain?",
        "Each point divides reference time by candidate time. A ratio above 1 favors the candidate.",
    )
    f.box(36, 112, 1128, 258, PALE, 10)
    f.text(58, 143, "A100   /   Six search seeds per workload", 22, INK, True)
    f.text(58, 174, "Equal work across GEMM, CSR SpMV and attention. Matching compilation keys contribute a ratio of 1.", 17, MUTED)
    f.row(210, [(158, "Reference / candidate"), (886, "New values"), (1052, "New sizes")], 16, MUTED, True)

    def x(v):
        return 346 + (v - .90)*3000

    for v in (.90, .95, 1., 1.03, 1.05):
        pos=x(v)
        f.path(f"M{pos:g} 228 V350", INK if v==1 else GRID, 2 if v==1 else 1)
        f.text(pos, 210, f"{v:.2f}", 15, MUTED, v==1, "middle")
    for i,(role,label) in enumerate((("TN","Template / Neutral"), ("TH","Template / Guided"), ("MH","Full menu / Guided"))):
        y = 246+43*i
        f.text(58, y, label, 18, INK, True)
        for j, (p, color) in enumerate((("data", BLUE), ("resize", TEAL))):
            value = six["panels"][p][role]["combined"]["gm"][0]
            row=y-6+12*j
            f.path(f"M{x(1):g} {row} H{x(value):.2f}", color, 3)
            f.box(x(value)-5, row-5, 10, 10, color, 5 if j==0 else 0)
            f.text(886+166*j, y, f"{value:.3f}×", 21, color, True, "middle")
    f.text(58, 406, "Shared H20   /   Two views of the same requests", 22, INK, True)
    f.text(58, 437, "Original divided by jointly optimized time. The logarithmic scale spans 1× to 128×.", 17, MUTED)
    f.row(474, [(886, "Arm medians"), (1052, "Equal work")], 16, MUTED, True)
    for j in range(8):
        pos=305+70*j
        f.path(f"M{pos:g} 492 V618", GRID, 1)
        f.text(pos, 474, str(2**j), 15, MUTED, False, "middle")
    for i,(task,label) in enumerate((("GEMM","GEMM + SiLU"), ("CSR","CSR SpMV"), ("SDPA","Attention"))):
        row = data["crossed"]["H20"][task]
        y=509+45*i
        f.text(58, y, label, 18, INK, True)
        a,b=(305+70*log2(row[k]) for k in ("joint","total"))
        f.path(f"M{a:.2f} {y} H{b:.2f}", GRID, 5)
        for j,(v,p,color) in enumerate(((row["joint"],a,AMBER),(row["total"],b,TEAL))):
            f.box(p-6, y-6, 12,12,color,6 if j==0 else 0)
            f.text(886+166*j, y, f"{v:.2f}×", 21, color, True, "middle")
    f.path("M36 638 H1164", GRID, 1)
    f.text(58, 664, "Equal work includes every timed request. The full menu uses a separate search budget.", 17, MUTED)
    f.save(12)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sim = read(STUDY / "sim/summary.json")
    cuda = read(STUDY / "cuda/summary.json")
    eda = read(STUDY / "eda/summary.json")
    v10 = read(V10_PATH)
    paired_requests()
    architecture(v10)
    workflow()
    matrix(sim["sessions"] + cuda["sessions"] + eda["sessions"])
    convergence(sim, v10)
    transfer(cuda)
    ablations(sim, v10)
    interactions(sim)
    boundaries(eda, v10)
    operations(sim)
    matched_a100(v10)
    multiseed_a100(
        read(RUNS / "paper-v13-multiseed/v13_summary.json"),
        read(RUNS / "paper-v14-ablation/v14_summary.json"),
    )


if __name__ == "__main__":
    main()
