"""Audit frozen PA2 ranking data and report separate signoff evidence."""
import hashlib
import csv
import math
import re
import xml.etree.ElementTree as ET

from ...paths import course_root, require_assets

COURSE = course_root()
PA2=COURSE/"gpu_course_sync_20261122/wsl_home/gpu_course/pa2"
RESULT=PA2/"part1_openroad/results"
FIXED={"CORE_UTIL":"30","RTL_NUM_LANES":"4","RTL_SIMT_STACK_DEPTH":"8","KEEP_HIER":"1"}
METRICS="total_cells chip_area_um2 time_synth time_floorplan time_placement time_cts time_global_route time_detail_route time_rcx time_sta time_gds_write WNS TNS DRV_count DRC_result LVS_result".split()

def read_metrics(path):
    with path.open(newline="") as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=METRICS:
            raise ValueError("unexpected flow report CSV schema")
        rows=list(reader)
    if len(rows)!=1 or not all(math.isfinite(float(rows[0][k])) for k in METRICS[:-2]):
        raise ValueError("missing or invalid OpenROAD metrics")
    return rows[0]

def times(path):
    s=path.read_text()
    rows=re.findall(r'^([\w]+)\s+([\d.]+) s\s+([\d.]+)%\s+([\d.]+) MB$',s,re.M)
    total=float(re.search(r'^TOTAL\s+([\d.]+) s$',s,re.M).group(1))
    data={name:dict(seconds=float(seconds),pct=float(pct),peak_rss_mb=float(rss)) for name,seconds,pct,rss in rows}
    if not data or total<=0 or abs(sum(row["seconds"] for row in data.values())-total)>0.1:
        raise ValueError("inconsistent stage TOTAL")
    return total,data

def smoke():
    require_assets("pa2-basic")
    log=(RESULT/"student_run1_20261020_160743.log").read_text()
    env=dict(re.findall(r'(\w+)_EXT=([^\s]+)',log.splitlines()[0]))
    config=dict(re.findall(r'^(\w+)=([^\n]+)$',(PA2/"NutShellGPUbackend/flow/env.config").read_text(),re.M))
    extra={"RTL_NUM_WARPS":"2","RTL_RF_REGS":"8","RTL_IMEM_SIZE":"64","CLOCK_PERIOD_NS":"20","FLOW_THREADS":"2","PDK":"sky130A"}
    rank=read_metrics(RESULT/"baseline_result_run1.csv")
    signoff=read_metrics(RESULT/"baseline_result_run2_drclvs.csv")
    total,stages=times(RESULT/"stage_time_summary_run1_ranking.txt")
    validation_total,other=times(RESULT/"stage_time_summary_run2_drclvs.txt")
    gds=RESULT/"NutShellGPUbackend_annotated.gds"
    with gds.open("rb") as f:
        # GDSII HEADER, two-byte signed integer; terminal ENDLIB has no data.
        header=f.read(4); f.seek(-4,2); tail=f.read(4)
    layout_ok=header==bytes.fromhex("00060002") and tail==bytes.fromhex("00040400")
    foundry=ET.parse(RESULT/"rpt_run2_drclvs/drc_klayout.lyrdb").getroot()
    if foundry.findtext("top-cell")!="NutShellGPUbackend" or foundry.find("items") is None:
        raise ValueError("unexpected foundry design")
    items=len(foundry.findall("items/item"))
    recovery_file=PA2/"docs/experiments/2026-10-20-student-run1-ranking.md"
    first_native_rc=int(re.search(r'\[native\] end .*? rc=([0-9]+)', log)[1])
    # Match the attested line of the original localized log, or an explicit
    # success record in an English reproduction. Other lines may change.
    def confirms_collection(line):
        text = line.strip()
        return text == "Metric collection rerun succeeded" or hashlib.sha256(text.encode()).hexdigest() == (
            "0a967de72540eebf247be5b9574e290bd1a0d49e6b3d61c15131ca1ac0172f89"
        )

    recovered=(first_native_rc==1 and any(confirms_collection(line) for line in recovery_file.read_text().splitlines())
               and "collect_metrics.sh" in log and all(f"[ok ] {k} " in log for k in stages))
    hotspot=max(stages,key=lambda k:stages[k]["seconds"])
    frozen_ok=all(env.get(k)==v for k,v in FIXED.items()) and all(config.get(k)==v for k,v in extra.items())
    correct=((first_native_rc==0 or recovered) and frozen_ok and env.get("SKIP_VALIDATE")=="1" and layout_ok and int(rank["DRV_count"])==0 and
             int(rank["total_cells"])==24275 and rank["DRC_result"]==rank["LVS_result"]=="NA" and
             not any(k.startswith("10_") for k in stages) and any(k.startswith("10_") for k in other)
             and signoff["DRC_result"]==("Fail" if items else "Pass") and rank["total_cells"]==signoff["total_cells"])
    return dict(correct=correct,metric=total,unit="s",scope="archived official student-spec ranking TOTAL with SKIP_VALIDATE=1",
                counters={"stages":len(stages),"cells":int(rank["total_cells"]),"drv":int(rank["DRV_count"]),
                          "hotspot_pct":stages[hotspot]["pct"],"hotspot_s":stages[hotspot]["seconds"]},
                details={"decision":"STOP_COMPLETE" if correct else "CHECK_ARTIFACTS","fresh_eda_run":False,
                         "scope_of_completion":"ranking reproduction artifacts; physical signoff tracked separately",
                         "first_native_exit":first_native_rc,"collector_recovered":recovered,
                         "recovery_note":str(recovery_file.relative_to(COURSE)),"parameters":env,"frozen_defaults":{k:config.get(k) for k in extra},"hotspot":hotspot,
                         "ranking_metrics":rank,"gds":{"bytes":gds.stat().st_size,"format_check":layout_ok},
                         "stages":stages,"validation":{"total_s_with_extra_stages":validation_total,
                         "included_in_ranking":False,"foundry_drc_items":items,"drc":signoff["DRC_result"],
                         "lvs":signoff["LVS_result"],"wns":float(signoff["WNS"]),"tns":float(signoff["TNS"])},
                         "source":str(RESULT.relative_to(COURSE))})

audit = smoke
