"""Privileged scoring for target grounding. Labels never enter inference or localization."""
import json
import math
import numpy as np
from jetbot.vlm.target import resolve, save_review
from jetbot.vlm.runtime import load_model
from jetbot.experiments.depth import digest
from jetbot.experiments.research_cases import polygon, robot_polygon, clearance


def surface_residual(cloud,item):
    local=np.asarray(cloud)-np.asarray(item["center"])
    angle=math.radians(item["yaw"])
    xy=local[:,:2]@np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    half=np.asarray(item["size"])/2
    if item["kind"]=="box":
        q=np.abs(np.column_stack((xy,local[:,2])))-half
        sdf=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)
    elif item["kind"]=="sphere":
        sdf=np.linalg.norm(local,axis=1)-half[0]
    else:
        q=np.column_stack((np.linalg.norm(xy,axis=1)-half[0],np.abs(local[:,2])-half[2]))
        sdf=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)
    return np.abs(sdf)


def tasks():
    records=[]
    for request,index in [("주황색 상자로 가",0),("파란 원기둥으로 가",1),("Go to the blue cylinder.",1),
                          ("보라색 구로 가",None),("초록색 상자로 가",None),("물체로 가",None),
                          ("왼쪽 원기둥으로 가",None)]:
        records.append({"scene":"targets","request":request,"expected_index":index})
    names={"box":"주황색 상자","cylinder":"주황색 원기둥","sphere":"주황색 구"}
    for kind,label in names.items():
        for side in ("left","right"):
            records.append({"scene":f"semantic_{kind}_{side}","request":label+"로 가","expected_index":0})
    for request in ("주황색 상자로 가","파란 원기둥으로 가"):
        records.append({"scene":"open","request":request,"expected_index":None})
    records.append({"scene":"targets","request":"파란 원기둥으로 가","expected_index":None,"fault":"all_depth_missing"})
    return records


def evaluate(folder,output,stand_off=.30):
    meta=json.loads((folder/"static_geometry.json").read_text(encoding="utf-8"))
    scenes={c["name"]:c for c in json.loads((folder/"static_manifest.json").read_text(encoding="utf-8"))}
    planned=tasks()
    (output/"plan.json").write_text(json.dumps({"tasks":planned,"surface_tolerance_m":.01,
        "required_support_fraction":.95,"stand_off_m":stand_off,"stand_off_tolerance_m":.01},ensure_ascii=False,indent=2),encoding="utf-8")
    model,processor=load_model("Qwen/Qwen2.5-VL-7B-Instruct",load_in_4bit=True)
    records=[]
    semantic_cache={}
    for number,task in enumerate(planned):
        scene=task["scene"]
        depth_path=folder/(scene+"_depth.npy")
        depth=np.load(depth_path,allow_pickle=False)
        if task.get("fault"):
            depth[:]=np.nan
        result,candidates=resolve(model,processor,folder/(scene+".png"),task["request"],depth,meta,stand_off,semantic_cache=semantic_cache)
        result.update(image=scene+".png",fault=task.get("fault"),depth_sha256=digest(depth_path),rgb_sha256=digest(folder/(scene+".png")))
        expected=task["expected_index"]
        selected=next((c for c in candidates if c["id"]==result["candidate_id"]),None)
        score={"expected_index":expected,"selection_correct":False,"surface_residual_m":None,
               "support_fraction":None,"goal_true_clearance_m":None,"localization_pass":False,
               "false_target":expected is None and selected is not None}
        if expected is None:
            score["selection_correct"]=selected is None and result["localization"] is None
        elif selected is not None:
            # Hidden object geometry is read only here, after VLM and measured goal generation.
            truth=scenes[scene]["objects"][expected]
            support=float(np.mean(surface_residual(selected["cloud"],truth)<.01))
            loc=result["localization"]
            residual=float(surface_residual(np.array([loc["surface_world_xyz_m"]]),truth)[0])
            score.update(support_fraction=support,surface_residual_m=residual,selection_correct=support>=.95)
            if loc["goal_world_xy_m"] is not None:
                goal_shape=robot_polygon(loc["goal_world_xy_m"],loc["goal_yaw_world_rad"],meta["footprint"])
                distance=clearance(goal_shape,polygon(truth))
                score["goal_true_clearance_m"]=distance
                score["localization_pass"]=support>=.95 and residual<=.01 and distance>=stand_off-.01
        result["score"]=score
        labels=np.zeros(depth.shape,dtype=np.int16)
        for i,c in enumerate(candidates,1):
            labels[c["pixels"][:,0],c["pixels"][:,1]]=i
        np.save(output/f"{number:02d}_candidate_labels.npy",labels,allow_pickle=False)
        records.append(result)
        print(json.dumps({"scene":scene,"request":task["request"],"status":result["status"],"raw":result["raw"],"score":score},ensure_ascii=True),flush=True)
        (output/"results.json").write_text(json.dumps({"complete":False,"results":records},ensure_ascii=False,indent=2),encoding="utf-8")
    positives=[r for r in records if r["score"]["expected_index"] is not None]
    negatives=[r for r in records if r["score"]["expected_index"] is None]
    summary={"selection_correct":sum(r["score"]["selection_correct"] for r in records),"total":len(records),
             "positive_localization_pass":sum(r["score"]["localization_pass"] for r in positives),"positive_total":len(positives),
             "rejected_negative":sum(r["score"]["selection_correct"] for r in negatives),"negative_total":len(negatives),
             "false_target":sum(r["score"]["false_target"] for r in records)}
    report={"complete":True,"model":"Qwen/Qwen2.5-VL-7B-Instruct","quantization":"nf4","do_sample":False,
            "policy_version":"attributes_match_v2","max_new_tokens":{"intent":96,"attributes":64},
            "geometry_sha256":digest(folder/"static_geometry.json"),"summary":summary,"results":records,
            "scope":"Fixed stationary diagnostic images; candidate extraction assumes known flat floor. No motor actuation."}
    (output/"results.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    save_review(output,records,folder)
    print(json.dumps(summary,indent=2));print(f"OUTPUT: {output}")
    return int(summary["selection_correct"]!=len(records) or summary["positive_localization_pass"]!=len(positives))
