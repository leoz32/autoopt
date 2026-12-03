"""Locate external benchmark inputs without coupling evidence browsing to their presence."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK_ALIASES = {
    "cuda-cnn": "pa1-basic",
    "cyclesim-cnn": "pa1-contest",
    "openroad-flow": "pa2-basic",
    "openroad-drt": "pa2-contest",
}
DISPLAY_NAMES = {value: key for key, value in TASK_ALIASES.items()}


def resolve_task(task):
    return TASK_ALIASES.get(task, task)


PA2_DEMO = "python3 -m autoopt.cli step --task openroad-drt --study reviewer-routing --budget-s 60"
SYNC = "gpu_course_sync_20261122"
COURSE_DATA = Path(SYNC) / "wsl_home/gpu_course"
PA1 = COURSE_DATA / "pa1"
PA2 = COURSE_DATA / "pa2"
UNIFIED = Path(SYNC) / "windows_HP/pa1_submit_build/submission_unified_updated_extracted"
GUIDE = PA1 / "part1_cuda/results/guide-confirm-h20-20261022/final_t2_eq6_spin_thp"
SIM = COURSE_DATA / "nutshellgpu/NutShellGPU_sim"
KERNEL = Path(SYNC) / "box_evidence/phase2_evidence_final/runs/control_original_full10k"
RANK = PA2 / "part1_openroad/results"

COURSE_INPUTS = {
    "pa1-basic": [
        GUIDE / "summary.json", GUIDE / "times.csv", GUIDE / "predictions.u8",
        UNIFIED / "main.cu", UNIFIED / "CMakeLists.txt", UNIFIED / "c2_weights.h",
        PA1 / "part1_cuda/src/guide_bench.cu", PA1 / "data/processed/t10k-images-idx3-ubyte",
        PA1 / "data/processed/t10k-labels-idx1-ubyte",
    ],
    "pa1-contest": [
        SIM / "timing/cycle_sim.cpp", SIM / "func/func_sim.cpp",
        KERNEL / "c2f.ntcu", KERNEL / "compiled/c2f.ntas", COURSE_DATA / "nutshellgpu/toolchain/ntasm.py",
        Path(SYNC) / "windows_HP/agent-tools/pa1_fixed_budget_evidence_20261111/manifest.json",
        *[PA1 / "part2_nutshellgpu/sim_mods" / f for f in ("ntsim_c.cpp", "ntsession_ext.py", "ntcc_ext.py")],
        *[PA1 / "models/artifacts" / f for f in ("mnist_c2.f32", "c2_reference_predictions.u8", "c2_reference_logits.f32")],
        *[PA1 / "data/processed" / f for f in ("test_images.u8", "test_labels.u8")],
    ],
    "pa2-basic": [
        PA2 / "NutShellGPUbackend/flow/env.config", PA2 / "docs/experiments/2026-10-20-student-run1-ranking.md",
        *[RANK / f for f in ("student_run1_20261020_160743.log", "baseline_result_run1.csv", "baseline_result_run2_drclvs.csv",
                            "stage_time_summary_run1_ranking.txt", "stage_time_summary_run2_drclvs.txt",
                            "NutShellGPUbackend_annotated.gds", "rpt_run2_drclvs/drc_klayout.lyrdb")],
    ],
}


def course_root():
    return Path(os.environ.get("AUTOOPT_COURSE_ROOT") or ROOT.parent).expanduser().resolve()


def course_path(*parts):
    return course_root().joinpath(*parts)


class MissingCourseAssets(ValueError):
    """An optional external input is required for a new measurement."""


def availability(task):
    task = resolve_task(task)
    if task == "pa2-contest":
        if __package__:
            from .pa2.adapter import HEADERS, resolve_fixtures
        else:
            from pa2.adapter import HEADERS, resolve_fixtures
        archive, headers = resolve_fixtures()
        missing = [p.name for p in (archive, *(headers / h for h in HEADERS)) if not p.is_file()]
        hint = "Restore fixtures/pa2_drt/ or set AUTOOPT_PA2_FIXTURES to a directory containing the snapshot archive and both headers." if missing else ""
        return {"requires_course": False, "available": not missing, "missing": missing, "hint": hint}
    root = course_root()
    missing = [str(p) for p in COURSE_INPUTS.get(task, ()) if not (root / p).is_file()]
    hint = (f"{task} requires external benchmark inputs. Set AUTOOPT_COURSE_ROOT to the parent "
            f"of {SYNC}/. Run the included routing demo with: {PA2_DEMO}") if missing else ""
    return {"requires_course": task in COURSE_INPUTS, "available": not missing, "missing": missing, "hint": hint}


def require_assets(task, paths=None):
    if paths is None:
        status = availability(task)
        if not status["available"]:
            raise MissingCourseAssets(status["hint"] + " Missing: " + status["missing"][0])
    elif any(not Path(p).is_file() for p in paths):
        raise MissingCourseAssets(f"{task} requires external benchmark inputs. Set AUTOOPT_COURSE_ROOT "
                                  f"to the parent of {SYNC}/. Included demo: {PA2_DEMO}")
