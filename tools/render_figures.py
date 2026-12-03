"""Render the nine Studio figures from the public evidence using Python alone."""

import json
from html import escape
from itertools import permutations
from pathlib import Path
from statistics import geometric_mean, mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "autoopt/runs"
STUDY = RUNS / "paper-exp10-platforms"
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


def architecture():
    f = Figure(
        684,
        "AutoOpt system architecture",
        "A contract defines legal edits to the program, architecture and host. The controller chooses a change and a test to justify it.",
    )
    f.panel(
        36,
        110,
        548,
        "Task contract",
        [
            "Freeze the reference, inputs, correctness checks and timer.",
            "Declare editable layers, resource limits and search budget.",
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
            "Select a target and assign the planner and coder.",
            "Inspect proposed edits, counter changes and device leases.",
        ],
        BLUE,
        SKY,
    )
    f.arrow("M162 226V260")
    f.arrow("M1038 226V260")
    stages = [
        ("Planner", ["Locate the bottleneck.", "Predict a counter change."]),
        ("Coder", ["Edit a parent version.", "Record the source diff."]),
        ("Static checks", ["Enforce file boundaries", "and resource limits."]),
        ("Allocator", ["Rank valid candidates.", "Choose the next test."]),
    ]
    for i, (name, lines) in enumerate(stages):
        x = 36 + 292 * i
        f.panel(x, 262, 252, name, lines)
        if i:
            f.arrow(f"M{x - 38} 320H{x - 3}")
    f.arrow("M162 412V380")
    f.arrow("M1038 378V410")
    f.box(36, 412, 1128, 60, INK, 7)
    f.text(57, 442, "Shared experiment history", 20, WHITE, True)
    f.text(
        352,
        442,
        "Parent and patch hashes   ·   Device identity   ·   Counters   ·   Failures   ·   Paired timings",
        18,
        WHITE,
    )
    for x in (300, 741, 1038):
        f.arrow(f"M{x} 472V504")
    f.box(36, 506, 548, 142, MINT, 8)
    f.text(
        54,
        534,
        "Universal NVIDIA GPU target selector & auto-detection",
        19,
        TEAL,
        True,
    )
    f.text(54, 568, "Discover sm_70–sm_120 devices locally or over SSH.")
    f.text(54, 595, "Share the host with an exclusive lease per timing block.")
    f.text(
        54,
        622,
        "V100  /  A100  /  RTX 3090  /  RTX 4090  /  L40S  /  H100  /  B200",
        16,
        TEAL,
        True,
    )
    f.panel(
        616,
        506,
        252,
        "CycleSim",
        ["Program and architecture", "Fixed SRAM budget", "Cycle counts"],
        TEAL,
        MINT,
    )
    f.panel(
        912,
        506,
        252,
        "OpenROAD",
        ["Detailed routing", "Replay and native worker", "Time and geometry"],
        TEAL,
        MINT,
    )
    f.save(1)


def workflow():
    f = Figure(
        694,
        "Search, selection and transfer across architectures",
        "In the CUDA study each search has six decisions. The controller releases the device while the model proposes an edit.",
    )
    steps = [
        ("Propose", ["Read prior trials.", "Edit and build."]),
        ("L0   Check", ["Verify outputs and", "memory boundaries."]),
        ("L1   Screen", ["Measure the request.", "Test the prediction."]),
        ("L2   Select", ["Validate finalists.", "Freeze the choice."]),
        ("L3   Evaluate", ["Open held-out inputs.", "Time both orders."]),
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
    f.text(36, 300, "Each proposal costs one decision, including failed attempts.", 17)
    f.text(36, 325, "Record the outcome before proposing the next edit.", 17, MUTED)
    f.text(650, 279, "Promote at most two candidates to L2.", 17)
    f.text(650, 304, "Keep the reference unless both paired validation", 17, MUTED)
    f.text(650, 329, "ratios for a candidate reach 1.02×.", 17, MUTED)
    f.path("M36 362H1164")
    f.text(36, 400, "Three comparisons on the same target GPU", 23, INK, True)
    f.text(
        36,
        433,
        "The source can share its L2 choice and screening history. Each arm uses the same target reference. Source holdout scores stay hidden.",
        17,
        MUTED,
    )
    arms = [
        (
            "Direct replay",
            ["Run the source L2 winner unchanged.", "No target search decisions."],
        ),
        (
            "Cold search",
            [
                "Start from the target reference.",
                "Use six decisions and target history.",
            ],
        ),
        (
            "Conditioned transfer",
            [
                "Use source observations as hypotheses.",
                "Recheck candidates in six target decisions.",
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
        "Target L3   ·   Synchronized request time   ·   ABBA primary comparison   ·   BAAB order check",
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
        index[key] = row["speedup"]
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
                value = index.get(key)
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
        "Single restricts edits to one layer. A dash marks an unassigned comparison. NE indicates a search with no evaluable edit.",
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


def convergence(sim):
    f = Figure(
        465,
        "Screening progress in CycleSim",
        "Each step shows the best L1 cycle speedup so far under the full policy. Decision zero is the unmodified reference.",
    )
    colors = (BLUE, AMBER, TEAL, VIOLET)
    for i, (model, label) in enumerate(MODELS.items()):
        f.key(36 + 140 * i, 435, colors[i], label)
    f.text(1164, 435, "Overlapping lines indicate ties.", 17, MUTED, False, "end")
    for i, task in enumerate(SHARED):
        left = 98 + 580 * i
        f.text(left, 128, SIM[task], 21, INK, True)
        for tick in range(5):
            y = 345 - 45 * tick
            f.text(left - 14, y, f"{1 + tick / 4:g}×", 16, MUTED, False, "end")
            f.path(f"M{left} {y}h460")
        f.row(371, [(left + 76 * j, j) for j in range(7)])
        f.text(left + 228, 403, "Decision", 17, MUTED, False, "middle")
        for j, model in enumerate(MODELS):
            (row,) = sim_rows(sim, model, [task])
            values = [1, *row["curve"]]
            if len(values) != 7 or not all(1 <= v <= 2 for v in values):
                raise ValueError("Adjust screening chart axes for this study")
            points = [
                (left + 76 * k, 345 - 180 * (v - 1)) for k, v in enumerate(values)
            ]
            path = f"M{left} 345" + "".join(f"H{x}V{y:.3f}" for x, y in points[1:])
            f.path(path, colors[j], 3)
            for x, y in points:
                f.lines.append(
                    f'<circle cx="{x}" cy="{y:.3f}" r="{7 - j}" fill="{colors[j]}"/>'
                )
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


def ablations(sim):
    f = Figure(
        415,
        "Which parts of the controller affect the result?",
        "CycleSim holds the device budget fixed. Each panel uses matched workloads and one seed per configuration.",
    )
    f.text(36, 130, "Luna component ablations", 22, INK, True)
    f.text(36, 163, "L3 geometric mean across four workloads", 17, MUTED)
    variants = {
        "autoopt_full": "Full controller",
        "no_cross_layer": "Freeze architecture",
        "no_conditioned_ledger": "Pool histories",
        "no_counter_falsification": "Remove counter veto",
        "no_cost_aware": "Remove cost divisor",
    }
    for i, (policy, title) in enumerate(variants.items()):
        rows = sim_rows(sim, "codex_luna", SIM, policy)
        if len(rows) != len(SIM):
            raise ValueError(f"Incomplete ablation for {policy}")
        value = geometric_mean(r["speedup"] for r in rows)
        y = 212 + 39 * i
        f.text(36, y, title)
        f.box(244, y - 8, 260, 16, PALE)
        f.box(244, y - 8, value * 130, 16, TEAL if i == 0 else BLUE)
        f.text(590, y, f"{value:.3f}×", 19, INK, True, "end")
    f.text(644, 130, "GLM model comparison", 22, INK, True)
    f.text(644, 163, "Tiled GEMM and stencil across all three policies", 17, MUTED)
    f.text(644, 202, "Model", 17, MUTED)
    f.text(785, 202, "First builds passed", 17, MUTED)
    f.text(1164, 202, "L3 geomean", 17, MUTED, False, "end")
    for i, (model, name) in enumerate(
        [("opencode_glm", "GLM Flash"), ("opencode_glm5", "GLM-5.3")]
    ):
        result = sim["matched_glm"][model]
        passed, total = result["compile_pass"], result["compile_tested"]
        y = 246 + i * 47
        f.text(644, y, name)
        f.box(785, y - 8, 160, 16, PALE)
        f.box(785, y - 8, 160 * passed / total, 16, BLUE)
        f.text(962, y, f"{passed}/{total}")
        f.text(1164, y, f"{result['geomean']:.3f}×", 19, INK, True, "end")
    f.text(
        644, 344, "Build rates use attempted compilations. Speedups include", 17, MUTED
    )
    f.text(644, 368, "sessions that retained the reference.", 17, MUTED)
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


def boundaries(eda):
    f = Figure(
        668,
        "What changes when the timer includes preparation?",
        "Replay measures total query time and process time. The native worker also checks the full multiset of geometry markers.",
    )
    tiles = read(RUNS / "paper-exp6-h20-closed-loop/pa2/holdout.json")
    data = {r["candidate"]: r for r in tiles["rows"]}
    f.text(36, 128, "Routing replay", 22, INK, True)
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
    f.text(610, 128, "Native detailed-routing worker", 22, INK, True)
    f.text(610, 168, "Candidate", 17, MUTED)
    f.text(1017, 168, "Speedup", 17, MUTED, False, "end")
    f.text(1164, 168, "Geometry", 17, MUTED, False, "end")
    worker = eda["worker"]
    archived = read(RUNS / "paper-exp7-h20-live/paper-metrics.json")
    runs = []
    for r in archived["PA2"]["policies"]:
        a, b, c, d = r["process_ms"]
        runs.append((r["candidate"], (a + d) / (b + c), r["exact_cpu_geometry"]))
    for key, label in [
        ("source", "Early rejection"),
        ("allocator", "jemalloc"),
        ("joint", "Both CPU edits"),
    ]:
        arm = worker["arms"][key]
        runs.append((label, arm["speedup"], arm["correct"]))
    for i, (label, value, correct) in enumerate(runs):
        y = 201 + 34 * i
        color = TEAL if correct else AMBER
        f.text(610, y, label)
        f.box(770, y - 7, 154 * value, 14, color)
        f.text(1017, y, f"{value:.3f}×", 17, INK, True, "end")
        f.text(1164, y, "Match" if correct else "Mismatch", 17, color, False, "end")
    f.path("M924 187V386", INK)
    f.text(924, 168, "1×", 16, MUTED, False, "middle")
    f.text(
        36,
        417,
        "The three GPU routing variants use ratios of ABBA means. CPU edits use geometric means of four paired ratios across both orders.",
        17,
        MUTED,
    )
    f.path("M36 447H1164")
    f.text(36, 488, "Sorting sparse rows", 22, INK, True)
    f.text(36, 523, "The same warp kernel runs on direct", 17, MUTED)
    f.text(36, 548, "and sorted CSR inputs. Speedup is direct", 17, MUTED)
    f.text(36, 573, "time divided by sorted time.", 17, MUTED)
    f.text(36, 624, "* Virtualized allocation", 17, MUTED)
    f.text(492, 488, "Reference tier", 18, INK, True)
    f.row(488, [(834, "Kernel event"), (1054, "Whole request")], 18, INK, True)
    for i, (node, label) in enumerate(TIERS.items()):
        r = read(STUDY / f"cuda/spmv-{node}.json")["matched_order_summary"]
        y = 529 + 41 * i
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


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sim = read(STUDY / "sim/summary.json")
    cuda = read(STUDY / "cuda/summary.json")
    eda = read(STUDY / "eda/summary.json")
    architecture()
    workflow()
    matrix(sim["sessions"] + cuda["sessions"] + eda["sessions"])
    convergence(sim)
    transfer(cuda)
    ablations(sim)
    interactions(sim)
    boundaries(eda)
    operations(sim)


if __name__ == "__main__":
    main()
