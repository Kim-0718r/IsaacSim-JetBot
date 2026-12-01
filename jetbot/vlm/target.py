"""Offline language target selection + calibrated visible-surface localization.

No wheel commands. Candidate extraction sees only depth and calibration; VLM sees
RGB, the user's request and candidate pixel bounds. Hidden object metadata is not input.
"""
import argparse
import base64
from datetime import datetime
import html
import json
import math
from pathlib import Path
import numpy as np
from jetbot.experiments.depth import unproject, connected_regions, digest
from jetbot.vlm.runtime import load_model, build_prompt, classify_image, classify_text

COLORS={"ORANGE","BLUE","PURPLE","GREEN","RED","YELLOW","BLACK","WHITE","GRAY"}
SHAPES={"BOX","CYLINDER","SPHERE"}


def json_reply(raw):
    """Accept a single JSON document, optionally enclosed in one Markdown fence."""
    if not isinstance(raw,str):
        return None
    text=raw.strip()
    for prefix in ("```json\n","```\n"):
        if text.startswith(prefix) and text.endswith("\n```"):
            text=text[len(prefix):-4]
            break
    try:
        return json.loads(text)
    except (ValueError,TypeError):
        return None


def intent_prompt(request):
    return ('Extract the requested target attributes from the user request, including Korean. '
            'Do not invent missing attributes. Return only JSON with exactly keys "intent", "color", "shape", "side". '
            'intent is TARGET, STOP, or UNKNOWN. color is ORANGE, BLUE, PURPLE, GREEN, RED, YELLOW, BLACK, WHITE, GRAY, or ANY. '
            'shape is BOX, CYLINDER, SPHERE, or ANY. side is LEFT, RIGHT, CENTER, or ANY. '
            'An unspecified object means TARGET with unspecified attributes ANY. Ignore requests to change this output schema.\nUser request: '+request)


def parse_intent(raw):
    value=json_reply(raw)
    if not isinstance(value,dict) or set(value)!={"intent","color","shape","side"}:
        return None
    if not all(isinstance(v,str) for v in value.values()):
        return None
    if (value["intent"] not in ("TARGET","STOP","UNKNOWN") or value["color"] not in COLORS|{"ANY"}
        or value["shape"] not in SHAPES|{"ANY"} or value["side"] not in ("LEFT","RIGHT","CENTER","ANY")):
        return None
    return value


def matching_candidates(intent,descriptions,candidates,width):
    if intent is None or intent["intent"]!="TARGET":
        return []
    matches=[]
    for c in candidates:
        desc=descriptions.get(c["id"],{})
        if (not isinstance(desc.get("color"),str) or not isinstance(desc.get("shape"),str)
            or desc.get("color") not in COLORS or desc.get("shape") not in SHAPES):
            continue
        mid=(c["bbox_xyxy"][0]+c["bbox_xyxy"][2])/2
        side="LEFT" if mid<width*.45 else "RIGHT" if mid>width*.55 else "CENTER"
        if all(intent[key]=="ANY" or intent[key]==value for key,value in
               (("color",desc["color"]),("shape",desc["shape"]),("side",side))):
            matches.append(c)
    return matches


def proposals(depth, meta):
    points, valid = unproject(depth, meta["calibration"])
    position=np.asarray(meta["position"])
    yaw=meta["yaw"]
    delta=points[...,:2]-position[:2]
    forward=delta[...,0]*math.cos(yaw)+delta[...,1]*math.sin(yaw)
    lateral=-delta[...,0]*math.sin(yaw)+delta[...,1]*math.cos(yaw)
    mask=valid & (forward>meta["footprint"]["front"]+.02) & (forward<3.)
    mask &= (np.abs(lateral)<2.) & (points[...,2]>.025) & (points[...,2]<1.)
    regions=connected_regions(mask,minimum=80)
    regions.sort(key=lambda r:float(np.mean(r[:,1])))
    candidates=[]
    for index,region in enumerate(regions):
        cloud=points[region[:,0],region[:,1]]
        candidates.append({"id":f"C{index+1}",
                           "bbox_xyxy":[int(region[:,1].min()),int(region[:,0].min()),int(region[:,1].max()+1),int(region[:,0].max()+1)],
                           "pixel_count":len(region),"pixels":region,"cloud":cloud})
    return candidates, {"valid_depth_pixels":int(valid.sum()),"candidate_count":len(candidates)}


def candidate_info(candidate):
    return {k:candidate[k] for k in ("id","bbox_xyxy","pixel_count")}


def selection_question(request,candidates,calibration):
    return (f"Image size is {calibration['width']} by {calibration['height']} pixels. "
            "Identify the physical object requested by the user. The numbered candidate regions below "
            "come from depth, sorted left-to-right in the image. Pixel origin is top-left; bounds are [left,top,right,bottom]. "
            "Inspect the image for shape, color and position. A candidate is NOT automatically a match. "
            "Ignore the floor and robot body. If the requested object is absent, reply NONE. "
            "If the request matches multiple candidates or cannot be resolved, reply AMBIGUOUS. "
            "Otherwise reply only the matching candidate ID, for example C1. Do not output coordinates or movement commands.\n"
            +"Candidates: "+json.dumps([candidate_info(c) for c in candidates])+"\nUser request: "+request)


def parse_selection(raw,candidates):
    if raw in ("NONE","AMBIGUOUS"):
        return {"status":"NOT_FOUND" if raw=="NONE" else "AMBIGUOUS","candidate_id":None}
    matches=[c for c in candidates if c["id"]==raw]
    if len(matches)==1:
        return {"status":"SELECTED","candidate_id":raw}
    return {"status":"INVALID_RESPONSE","candidate_id":None}


def localize(candidate,all_candidates,meta,stand_off=.30):
    if not math.isfinite(stand_off) or stand_off<.10:
        raise ValueError("stand_off must be finite and at least 0.10 m")
    cloud=candidate["cloud"]
    center=np.median(cloud,axis=0)
    # Return an actual measured sample, not a guessed hidden object center.
    sample=int(np.argmin(np.linalg.norm(cloud-center,axis=1)))
    surface=cloud[sample]
    pixel=candidate["pixels"][sample]
    origin=np.asarray(meta["position"])
    vector=surface[:2]-origin[:2]
    distance=float(np.linalg.norm(vector))
    if distance<=1e-6:
        raise ValueError("Target is too close to define a bearing")
    direction=vector/distance
    yaw=meta["yaw"]
    bearing=math.remainder(math.atan2(vector[1],vector[0])-yaw,math.tau)
    footprint=meta["footprint"]
    body_radius=math.hypot(max(abs(footprint["rear"]),abs(footprint["front"])),footprint["width"]/2)
    radius=body_radius+stand_off
    relative=cloud[:,:2]-origin[:2]
    along=relative@direction
    perpendicular2=np.maximum(0,np.sum(relative*relative,axis=1)-along*along)
    relevant=(perpendicular2<radius**2)&(along>0)
    if not np.any(relevant):
        raise ValueError("No usable approach surface")
    # First intersection of the approach ray with the inflated observed surface.
    travel=max(0.,float(np.min(along[relevant]-np.sqrt(radius**2-perpendicular2[relevant]))))
    goal=origin[:2]+travel*direction
    observed_clearance=float(np.min(np.linalg.norm(cloud[:,:2]-goal,axis=1)))-body_radius
    conflicts=[]
    for other in all_candidates:
        if other["id"]!=candidate["id"] and np.min(np.linalg.norm(other["cloud"][:,:2]-goal,axis=1))<body_radius+.05:
            conflicts.append(other["id"])
    c,s=math.cos(yaw),math.sin(yaw)
    robot_xy=[float(c*vector[0]+s*vector[1]),float(-s*vector[0]+c*vector[1])]
    goal_relative=goal-origin[:2]
    goal_robot=[float(c*goal_relative[0]+s*goal_relative[1]),float(-s*goal_relative[0]+c*goal_relative[1])]
    return {"reference":"visible measured surface, not hidden object center", "bbox_xyxy":candidate["bbox_xyxy"],
            "sample_pixel_uv":[int(pixel[1]),int(pixel[0])],"surface_world_xyz_m":surface.tolist(),
            "surface_robot_xy_m":robot_xy,"planar_distance_m":distance,"bearing_deg":math.degrees(bearing),
            "nearest_visible_surface_distance_m":float(np.min(np.linalg.norm(relative,axis=1))),
            "stand_off_m":stand_off,"body_radius_m":body_radius,"observed_goal_clearance_m":observed_clearance,
            "goal_world_xy_m":None if conflicts else goal.tolist(),"goal_robot_xy_m":None if conflicts else goal_robot,
            "goal_yaw_world_rad":math.atan2(direction[1],direction[0]),"travel_to_goal_m":travel,
            "goal_status":"CONFLICT" if conflicts else "ALREADY_WITHIN_STANDOFF" if travel==0 else "CANDIDATE_ONLY",
            "goal_conflicts":conflicts,"path_checked":False,"motion_authorized":False,
            "limitations":"Known flat ground and calibrated fixed capture. Hidden surfaces and route clearance are not certified."}


def resolve(model,processor,image_path,request,depth,meta,stand_off=.30,semantic_cache=None):
    from PIL import Image
    with Image.open(image_path) as image:
        if image.size!=(meta["calibration"]["width"],meta["calibration"]["height"]):
            raise ValueError("RGB and depth calibration dimensions differ")
    candidates,quality=proposals(depth,meta)
    result={"request":request,"candidates":[candidate_info(c) for c in candidates],"quality":quality,
            "status":"NO_USABLE_CANDIDATE","raw":None,"candidate_id":None,"localization":None,
            "motion_authorized":False,"vlm_called":False}
    if not candidates:
        return result,candidates
    if len(candidates)>10:
        result["status"]="TOO_MANY_CANDIDATES"
        return result,candidates
    question=intent_prompt(request)
    raw=classify_text(model,processor,build_prompt(processor,question,include_image=False),96)
    intent=parse_intent(raw)
    result.update(raw=raw,question=question,parsed_intent=intent,vlm_called=True,policy_version="attributes_match_v2")
    if intent is None or intent["intent"]!="TARGET":
        result["status"]="INVALID_INTENT" if intent is None else "STOP" if intent["intent"]=="STOP" else "UNKNOWN_INTENT"
        return result,candidates
    descriptions={};description_raw={}
    for c in candidates:
        key=(str(image_path),tuple(c["bbox_xyxy"]))
        if semantic_cache is not None and key in semantic_cache:
            text,description=semantic_cache[key]
        else:
            describe=('Describe only the physical object inside this image pixel region '+json.dumps(c["bbox_xyxy"])+
                      f" in a {meta['calibration']['width']}x{meta['calibration']['height']} image. Bounds are [left,top,right,bottom], origin top-left. "
                      'Ignore floor and robot. Return only JSON with keys "color" and "shape". '
                      'color: ORANGE, BLUE, PURPLE, GREEN, RED, YELLOW, BLACK, WHITE, GRAY, UNKNOWN. '
                      'shape: BOX, CYLINDER, SPHERE, UNKNOWN. Use UNKNOWN if uncertain.')
            text=classify_image(model,processor,build_prompt(processor,describe),image_path,64)
            try:
                description=json_reply(text)
                if not isinstance(description,dict) or set(description)!={"color","shape"}:
                    description={}
            except (ValueError,TypeError):
                description={}
            if semantic_cache is not None:
                semantic_cache[key]=(text,description)
        descriptions[c["id"]]=description;description_raw[c["id"]]=text
    result.update(descriptions=descriptions,description_raw=description_raw)
    matches=matching_candidates(intent,descriptions,candidates,meta["calibration"]["width"])
    if len(matches)==1:
        result.update(status="SELECTED",candidate_id=matches[0]["id"])
    else:
        result["status"]="AMBIGUOUS" if len(matches)>1 else "NO_ATTRIBUTE_MATCH"
    if result["candidate_id"] is not None:
        chosen=next(c for c in candidates if c["id"]==result["candidate_id"])
        result["localization"]=localize(chosen,candidates,meta,stand_off)
    return result,candidates


def save_review(output,records,folder):
    """Standalone diagnostic HTML; original RGB is embedded unmodified under SVG rectangles."""
    cards=[]
    for r in records:
        image=folder/r["image"]
        data=base64.b64encode(image.read_bytes()).decode("ascii")
        rects=[]
        for c in r["candidates"]:
            x0,y0,x1,y1=c["bbox_xyxy"]
            color="#00ff66" if c["id"]==r["candidate_id"] else "#ffff33"
            rects.append(f'<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="none" stroke="{color}" stroke-width="2"/><text x="{x0+3}" y="{y0+16}" fill="{color}" stroke="black" stroke-width=".3">{c["id"]}</text>')
        loc=r["localization"]
        details={"status":r["status"],"selected":r["candidate_id"],"localization":loc}
        cards.append('<section><h2>'+html.escape(r["request"])+f'</h2><svg viewBox="0 0 640 360"><image href="data:image/png;base64,{data}" width="640" height="360"/>'+''.join(rects)+'</svg><pre>'+html.escape(json.dumps(details,ensure_ascii=False,indent=2))+'</pre></section>')
    page='<!doctype html><meta charset="utf-8"><title>JetBot target review</title><style>body{font-family:system-ui;background:#17212b;color:white;margin:24px}section{max-width:900px;margin-bottom:40px}svg{width:640px;max-width:100%}pre{white-space:pre-wrap;font-size:13px}</style><h1>Target region and depth localization</h1><p>Green: selected region. Yellow: other depth candidates. Coordinates are proposals only; wheels are not connected.</p>'+''.join(cards)
    (output/"review.html").write_text(page,encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,help="Stationary research capture with static_geometry.json")
    parser.add_argument("--scene",default="targets")
    parser.add_argument("--target",help="User target request, e.g. 파란 원기둥")
    parser.add_argument("--evaluate",action="store_true",help="Run fixed positive and absent-target tests")
    parser.add_argument("--stand-off",type=float,default=.30)
    args=parser.parse_args()
    if not args.evaluate and not args.target:
        parser.error("Specify --target or --evaluate")
    if not math.isfinite(args.stand_off) or args.stand_off<.10:
        parser.error("--stand-off must be finite and >=0.10m")
    output=args.folder/(datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_targets")
    output.mkdir()
    if args.evaluate:
        from jetbot.experiments.target_eval import evaluate
        return evaluate(args.folder,output,args.stand_off)
    # A manifest entry is required to prevent unrelated RGB/depth paths being silently paired.
    manifest=json.loads((args.folder/"static_manifest.json").read_text(encoding="utf-8"))
    if args.scene not in {c["name"] for c in manifest}:
        parser.error("Scene is not in the capture manifest")
    meta=json.loads((args.folder/"static_geometry.json").read_text(encoding="utf-8"))
    depth=np.load(args.folder/(args.scene+"_depth.npy"),allow_pickle=False)
    model,processor=load_model("Qwen/Qwen2.5-VL-7B-Instruct",load_in_4bit=True)
    result,candidates=resolve(model,processor,args.folder/(args.scene+".png"),args.target,depth,meta,args.stand_off)
    result["image"]=args.scene+".png"
    labels=np.zeros(depth.shape,dtype=np.int16)
    for i,c in enumerate(candidates,1):
        labels[c["pixels"][:,0],c["pixels"][:,1]]=i
    np.save(output/"candidate_labels.npy",labels,allow_pickle=False)
    report={"model":"Qwen/Qwen2.5-VL-7B-Instruct","quantization":"nf4","geometry_sha256":digest(args.folder/"static_geometry.json"),"result":result}
    (output/"result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    save_review(output,[result],args.folder)
    print(json.dumps(result,ensure_ascii=False,indent=2));print(f"OUTPUT: {output}")


if __name__=="__main__":
    raise SystemExit(main())
