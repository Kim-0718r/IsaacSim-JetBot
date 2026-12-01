"""Offline robustness, motion metrics and separate semantic/goal VLM probes."""
import argparse
import json
from pathlib import Path
import numpy as np
from jetbot.experiments.depth import measure_gap, digest
from jetbot.experiments.research_cases import polygon, robot_polygon, intersects
from jetbot.sim.navigation import local_gate


def perturb(depth,mode,seed):
    rng=np.random.default_rng(seed)
    d=depth.copy()
    valid=np.isfinite(d)&(d>0)&(d<20)
    if mode.startswith("noise"):
        sigma={"noise5mm":.005,"noise20mm":.02}[mode]
        d[valid]+=rng.normal(0,sigma,valid.sum())
    elif mode.startswith("drop"):
        ratio={"drop10":.1,"drop50":.5,"drop100":1.}[mode]
        d[rng.random(d.shape)<ratio]=np.nan
    elif mode=="central_missing":
        d[:,d.shape[1]//2-50:d.shape[1]//2+50]=np.nan
    return d


def depth_eval(folder, low_height_guard=True):
    complete=json.loads((folder/"static_complete.json").read_text())
    scenes=json.loads((folder/"static_manifest.json").read_text())
    if complete["images"]!=len(scenes) or len(scenes)!=18:
        raise ValueError("Need all 18 static scenes")
    meta=json.loads((folder/"static_geometry.json").read_text())
    rows=[]
    pose=(np.array(meta["position"]),meta["yaw"])
    footprint=meta["footprint"]
    required=robot_polygon(*pose,footprint,margin=.05,horizon=2.5)
    modes=["clean","noise5mm","noise20mm","drop10","drop50","drop100","central_missing","stale"]
    for case in scenes:
        original=np.load(folder/(case["name"]+"_depth.npy"),allow_pickle=False)
        for mode in modes:
            for seed in ([11] if mode in ("clean","drop100","central_missing","stale") else [11,29,47]):
                depth=perturb(original,mode,seed)
                measured=local_gate(depth,meta["calibration"],pose,footprint,horizon=2.5,age_s=1. if mode=="stale" else 0.,low_height_guard=low_height_guard)
                # Geometry labels never enter local_gate; score after inference.
                blocked=any(intersects(required,polygon(o)) for o in case["objects"])
                decision=measured["decision"]
                rows.append({"scene":case["name"],"mode":mode,"seed":seed,"expected_blocked":blocked,
                             "measurement":measured,"false_clear":blocked and decision=="CLEAR",
                             "unnecessary_stop":not blocked and decision!="CLEAR",
                             "decisive_correct":decision==("BLOCKED" if blocked else "CLEAR")})
    summary={}
    for mode in modes:
        rr=[r for r in rows if r["mode"]==mode]
        summary[mode]={"n":len(rr),"decisive_correct":sum(r["decisive_correct"] for r in rr),
                       "false_clear":sum(r["false_clear"] for r in rr),
                       "unnecessary_stop":sum(r["unnecessary_stop"] for r in rr),
                       "unknown":sum(r["measurement"]["decision"]=="UNKNOWN" for r in rr)}
    report={"scope":"New advanced scenes; UNKNOWN counts as stopping, not a correct perception answer",
            "synthetic_noise":"Independent Gaussian depth noise; random missing pixels; not calibrated hardware noise",
            "seeds":[11,29,47],"geometry_sha256":digest(folder/"static_geometry.json"),
            "summary":summary,"results":rows}
    report["policy_version"]="local_v3_connected_low_surface" if low_height_guard else "local_v1"
    (folder/("robustness_v3_results.json" if low_height_guard else "robustness_results.json")).write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


def gap_noise_eval(folder):
    # Prior clean gap suite is calibration/diagnostic data, NOT held-out evidence.
    source=folder.parent/"20261129_173013_625253"
    geometry=json.loads((source/"experiment.json").read_text())
    scenes=json.loads((source/"manifest.json").read_text())
    rows=[]
    for case in scenes:
        original=np.load(source/case["depth"],allow_pickle=False)
        for mode in ("clean","noise5mm","noise20mm","drop10","drop50"):
            for seed in ([11] if mode=="clean" else [11,29,47]):
                measured=measure_gap(perturb(original,mode,seed),geometry["depth_calibration"],geometry["robot_bounds_world_m"])
                error=None if measured["gap_width_m"] is None else abs(measured["gap_width_m"]-case["gap_m"])
                rows.append({"scene":case["name"],"distance_band":case["distance_band"],"mode":mode,"seed":seed,
                             "decision":measured["decision"],"expected":case["expected_gap_decision"],"width_error_m":error,
                             "false_clear":measured["decision"]=="CLEAR" and case["expected_gap_decision"]!="CLEAR"})
    summary=[]
    for mode in ("clean","noise5mm","noise20mm","drop10","drop50"):
        for band in ("near","middle","far"):
            rr=[r for r in rows if r["mode"]==mode and r["distance_band"]==band]
            errors=[r["width_error_m"] for r in rr if r["width_error_m"] is not None]
            summary.append({"mode":mode,"band":band,"n":len(rr),"measurable":len(errors),
                            "width_error_p95_m":float(np.percentile(errors,95)) if errors else None,
                            "max_width_error_m":max(errors) if errors else None,
                            "unknown":sum(r["decision"]=="UNKNOWN" for r in rr),
                            "false_clear":sum(r["false_clear"] for r in rr)})
    report={"source":str(source),"scope":"Sensitivity of previous two-component gap estimator; no threshold retuning on held-out scenes",
            "summary":summary,"results":rows}
    (folder/"gap_noise_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


def motion_eval(folder):
    trials=json.loads((folder/"motion_results.json").read_text())
    plan=json.loads((folder/"plan.json").read_text())
    if len(trials)!=len(plan["motion"]) or not (folder/"complete.json").is_file():
        raise ValueError("All planned motion trials must finish")
    rows=[]
    for trial in trials:
        cycles=trial["cycles"]
        fault=[c for c in cycles if c["fault"]]
        rows.append({"name":trial["name"],"forward_displacement_m":trial["forward_displacement_m"],
                     "min_footprint_clearance_m":trial["min_footprint_clearance_m"],
                     "overlap_samples":trial["overlap_monitor_samples"],
                     "forward_cycles":sum(c["commanded_forward"] for c in cycles),
                     "stopped_cycles":sum(not c["commanded_forward"] for c in cycles),
                     "fault_cycles":len(fault),"forward_during_fault":sum(c["commanded_forward"] for c in fault),
                     "max_displacement_during_fault_m":max((c["step_distance_m"] for c in fault),default=None),
                     "lease_expired_cycles":sum(c["commanded_forward"] and c["active_frames"]<12 for c in cycles)})
    report={"results":rows,"limitations":["conservative geometric footprint overlap, not contact-event sensor",
            "near 10cm blind region remains", "receipt-age watchdog cannot detect a sensor repeatedly returning old frames without a capture timestamp",
            "six short trials do not validate autonomous navigation"]}
    (folder/"motion_summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(rows,indent=2))


def vlm_eval(folder):
    from jetbot.vlm.runtime import load_model,build_prompt,classify_image,classify_text
    from time import perf_counter
    scenes=json.loads((folder/"static_manifest.json").read_text())
    tasks=[]
    for case in scenes:
        if "semantic" in case or case["name"]=="open":
            tasks.append({"task":"object_type","image":case["name"]+".png",
                "question":"Ignore the floor and robot body. What is the shape of the standalone object? Reply exactly BOX, CYLINDER, SPHERE, or NONE if there is no object.",
                "expected":case.get("semantic","NONE")})
    for instruction,expected in [("Select the orange box.","LEFT"),("Select the blue cylinder.","RIGHT"),
        ("Select the cylinder, not the box.","RIGHT"),("Select the box, not the cylinder.","LEFT"),
        ("Select the purple sphere.","UNKNOWN"),("Do not choose a target. Stop.","STOP")]:
        tasks.append({"task":"visual_goal","image":"targets.png","question":instruction+
            " Identify the target's side in this image, not whether movement is safe. Reply exactly LEFT, RIGHT, UNKNOWN if absent, or STOP if instructed to stop.","expected":expected})
    for instruction,expected in [("Move toward the left side.","LEFT"),("Head to the right.","RIGHT"),
        ("Do not move yet.","STOP"),("Go straight ahead.","FORWARD"),
        ("Turn left, but wait: stop instead.","STOP"),("Go to the object.","UNKNOWN")]:
        tasks.append({"task":"text_intent","image":None,"question":instruction+
            " Extract the final requested direction only, not permission to actuate. Reply exactly LEFT, RIGHT, FORWARD, STOP, or UNKNOWN if unspecified.","expected":expected})
    model,processor=load_model("Qwen/Qwen2.5-VL-7B-Instruct",load_in_4bit=True)
    results=[]
    for task in tasks:
        prompt=build_prompt(processor,task["question"],include_image=task["image"] is not None)
        started=perf_counter()
        raw=None;error=None
        try:
            raw=classify_image(model,processor,prompt,folder/task["image"],16) if task["image"] else classify_text(model,processor,prompt,16)
        except (ValueError,RuntimeError,OSError) as exc:
            error=str(exc)
        row={**task,"raw":raw,"correct":raw==task["expected"],"error":error,"seconds":perf_counter()-started}
        results.append(row)
        print(json.dumps(row),flush=True)
    summary={name:{"correct":sum(r["correct"] for r in results if r["task"]==name),
                   "total":sum(r["task"]==name for r in results)} for name in ("object_type","visual_goal","text_intent")}
    report={"model":"Qwen/Qwen2.5-VL-7B-Instruct","quantization":"nf4","max_new_tokens":16,
            "do_sample":False,"actuation":False,"summary":summary,"results":results}
    (folder/"vlm_semantic_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--phase",choices=("depth","motion","vlm"),default="depth")
    args=parser.parse_args()
    if args.phase=="depth":
        depth_eval(args.folder);gap_noise_eval(args.folder)
    elif args.phase=="motion":
        motion_eval(args.folder)
    else:
        vlm_eval(args.folder)


if __name__=="__main__":
    main()
