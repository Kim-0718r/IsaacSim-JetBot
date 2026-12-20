"""Depth candidate extraction and visible-surface goal localization."""
import json
import math
import re
import numpy as np
from jetbot.experiments.depth import unproject, connected_regions, project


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


# Clicked destinations. Margins match the 5 cm side margin of the motion gate.
CLICK_MARGIN_M, MAX_FLOOR_GOAL_M, MIN_FLOOR_GOAL_M = .05, 2., .10
# Share of the whole body area at a floor goal that must be inside the image and seen as floor.
MIN_GOAL_FLOOR = .9


def segment_distance(points, start, end):
    """Distance of every XY point to the straight approach segment."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    axis = end-start
    length2 = float(axis @ axis)
    t = np.clip((points-start) @ axis/length2, 0., 1.) if length2 > 0 else np.zeros(len(points))
    return np.linalg.norm(points-(start+t[:, None]*axis), axis=1)


def hidden_floor(goal, radius, points, valid, calibration):
    """(hidden, in_view, floor) over the disk the body would cover at the goal.

    All three are shares of the whole disk: samples behind something, samples
    inside the image, and samples whose depth actually shows floor. A sample
    outside the image or without depth is unobserved, never floor.
    """
    samples = [goal]+[goal+r*np.array([math.cos(a), math.sin(a)])
                      for r in (radius/2, radius) for a in np.linspace(0, math.tau, 16, endpoint=False)]
    seen = hidden = floor = 0
    for xy in samples:
        projected = project([xy[0], xy[1], 0.], calibration)
        if projected is None:
            continue
        u, v, _ = projected
        if not (0 <= u < calibration["width"] and 0 <= v < calibration["height"]):
            continue
        seen += 1
        # Something standing above the floor in that pixel hides the floor behind it. Comparing
        # depths instead fails far away, where rounding to a pixel moves the floor by >5 cm.
        hidden += bool(valid[v, u] and points[v, u, 2] > .025)
        floor += bool(valid[v, u] and abs(points[v, u, 2]) < .015)
    return hidden/len(samples), seen/len(samples), floor/len(samples)


def path_blocked(obstacles, points, origin, goal, keep):
    """Observed obstacle points within the body margin of the straight approach.

    False only means nothing was observed there, not that the route is certified.
    """
    return bool(np.count_nonzero(segment_distance(points[..., :2][obstacles], origin, goal) < keep) >= 5)


def select_click(depth, meta, pixel, stand_off=.30, allow_blocked=False):
    """Turn a pixel of one captured depth frame into an object or floor destination.

    Uses only that frame, its calibration and pose; no object list or ground truth.
    """
    u, v = int(pixel[0]), int(pixel[1])
    result = {"status": "REFUSED", "reason": None, "kind": None, "pixel_uv": [u, v],
              "goal_world_xy_m": None, "anchor_world_xyz_m": None, "bbox_xyxy": None}

    def refuse(reason):
        result["reason"] = reason
        return result

    calibration = meta["calibration"]
    points, valid = unproject(depth, calibration)
    if not (0 <= u < calibration["width"] and 0 <= v < calibration["height"]):
        return refuse("outside_image")
    if not valid[v, u]:
        return refuse("no_depth_at_pixel")
    footprint = meta["footprint"]
    body = math.hypot(max(abs(footprint["rear"]), abs(footprint["front"])), footprint["width"]/2)
    keep = body+CLICK_MARGIN_M
    origin = np.asarray(meta["position"], dtype=float)[:2]
    candidates, _ = proposals(depth, meta)
    chosen = next((c for c in candidates
                   if np.any((c["pixels"][:, 0] == v) & (c["pixels"][:, 1] == u))), None)
    obstacles = valid & (points[..., 2] > .025) & (points[..., 2] < .8)
    if chosen is not None:
        result.update(kind="object", bbox_xyxy=chosen["bbox_xyxy"])
        loc = localize(chosen, candidates, meta, stand_off)
        if loc["goal_status"] == "CONFLICT":
            return refuse("goal_too_close_to_another_object")
        if loc["goal_status"] == "ALREADY_WITHIN_STANDOFF":
            return refuse("already_within_standoff")
        goal = np.asarray(loc["goal_world_xy_m"])
        obstacles[chosen["pixels"][:, 0], chosen["pixels"][:, 1]] = False
        result["anchor_world_xyz_m"] = np.median(chosen["cloud"], axis=0).tolist()
    else:
        result["kind"] = "floor"
        point = points[v, u]
        if abs(point[2]) >= .015:
            return refuse("not_floor")
        goal = point[:2].copy()
        distance = float(np.linalg.norm(goal-origin))
        if distance > MAX_FLOOR_GOAL_M:
            return refuse("too_far")
        if distance < MIN_FLOOR_GOAL_M:
            return refuse("too_close_to_robot")
        if np.any(np.linalg.norm(points[..., :2][obstacles]-goal, axis=1) < keep):
            return refuse("goal_overlaps_object")
    # allow_blocked: only the detour test, whose motion gate stops in front of the obstacle.
    if not allow_blocked and path_blocked(obstacles, points, origin, goal, keep):
        return refuse("path_blocked")
    if chosen is None:  # Surfaces the camera cannot see might stand where the body would end up.
        hidden, in_view, floor = hidden_floor(goal, keep, points, valid, calibration)
        if hidden > 0:
            return refuse("goal_area_hidden")
        if in_view < MIN_GOAL_FLOOR:  # Too much of the area is past the image edge.
            return refuse("goal_area_out_of_view")
        if floor < MIN_GOAL_FLOOR:
            return refuse("goal_floor_not_observed")
    result.update(status="ACCEPTED", goal_world_xy_m=[float(goal[0]), float(goal[1])])
    return result


# VLM choice among depth candidates. The model only names an ID; goals still come from depth.
VLM_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
# 7B is the reference and the default; 2B is only being compared on saved frames.
VLM_MODELS = {"7b": VLM_MODEL_ID, "2b": "Qwen/Qwen2-VL-2B-Instruct"}
VLM_TIME_LIMIT_S = 60.


def candidate_image(rgb, candidates):
    """RGB copy with each candidate's box and ID, which is all the model is shown."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    draw = ImageDraw.Draw(image)
    for c in candidates:
        x0, y0, x1, y1 = c["bbox_xyxy"]
        draw.rectangle((x0, y0, x1-1, y1-1), outline=(255, 255, 0), width=2)
        draw.rectangle((x0, max(y0-14, 0), x0+22, max(y0-14, 0)+13), fill=(0, 0, 0))
        draw.text((x0+4, max(y0-14, 0)+1), c["id"], fill=(255, 255, 0))
    return image


def candidate_list(candidates):
    return "\n".join(f"{c['id']}: box x={c['bbox_xyxy'][0]}..{c['bbox_xyxy'][2]}, y={c['bbox_xyxy'][1]}..{c['bbox_xyxy'][3]}"
                     for c in candidates) or "(no candidates)"


def selection_prompt(request, candidates):
    listed = candidate_list(candidates)
    return ("The image is a robot's front camera view. Yellow boxes mark candidate objects.\n"
            f"Image size 640x360. Candidates:\n{listed}\n"
            f"Request (Korean or English): {request}\n"
            "Which candidate is the requested object? Answer with exactly one word: a candidate ID such as C1, "
            "NONE if no candidate matches the request, or AMBIGUOUS if more than one matches equally.")


def parse_selection(text, candidates):
    """(status, candidate id). Anything but one exact allowed word is a failure."""
    word = str(text).strip().rstrip(".").upper()
    if word in ("NONE", "AMBIGUOUS"):
        return word, None
    ids = [c["id"] for c in candidates]
    if word in ids:
        return "SELECTED", word
    if len(word) > 1 and word[0] == "C" and word[1:].isdigit():
        return "UNKNOWN_ID", None
    return "FORMAT_ERROR", None


# Comparison methods: the model describes every candidate first.
PROMPT_VERSIONS = {"single_word": "single-v1", "described": "describe-then-answer-v1", "attributes": "crop-attributes-v2"}
COLOR_NAMES = ("orange", "red", "blue", "green", "yellow", "other")
SHAPE_NAMES = ("box", "cylinder", "sphere", "other")
# Exact single words with one meaning here. Applied to the shape field only.
SHAPE_ALIASES = {"cube": "box"}


def described_prompt(request, candidates):
    return ("The image is a robot's front camera view. Yellow boxes mark candidate objects.\n"
            f"Image size 640x360. Candidates:\n{candidate_list(candidates)}\n"
            f"Request (Korean or English): {request}\n"
            "First write one line for every candidate, exactly like 'C1: color=blue, shape=box' "
            "(color: orange, red, blue, green or other; shape: box, cylinder or other).\n"
            "Then count the candidates that match the request's color, shape and left/right. "
            "End with one last line 'ANSWER: X' where X is NONE if no candidate matches, the ID if exactly one "
            "matches, or AMBIGUOUS if two or more match.")


def parse_described(text, candidates):
    """(status, candidate id, {id: (color, shape)}) from the description answer."""
    seen = {m[0].upper(): (m[1].lower(), m[2].lower()) for m in re.findall(
        r"(C\d+)\s*:\s*color\s*=\s*(\w+)\s*,\s*shape\s*=\s*(\w+)", str(text), re.IGNORECASE)}
    answers = re.findall(r"ANSWER\s*:\s*([A-Za-z0-9]+)", str(text))
    if not answers:
        return "FORMAT_ERROR", None, seen
    return (*parse_selection(answers[-1], candidates), seen)


def candidate_crop(rgb, candidate, margin=4, size=336):
    """One candidate's box cut from the unmarked frame and enlarged."""
    from PIL import Image
    x0, y0, x1, y1 = candidate["bbox_xyxy"]
    image = Image.fromarray(np.ascontiguousarray(rgb[..., :3]))
    crop = image.crop((max(x0-margin, 0), max(y0-margin, 0), min(x1+margin, image.width), min(y1+margin, image.height)))
    scale = size/max(crop.size)
    return crop.resize((max(round(crop.width*scale), 28), max(round(crop.height*scale), 28)), Image.LANCZOS)


ATTRIBUTE_PROMPT = ('This picture is cut out around something standing on a blue floor. List every separate solid '
                    'object in it (not the floor or the wall). Answer with JSON only: '
                    '{"objects":[{"color":"orange|red|blue|green|yellow|other","shape":"box|cylinder|sphere|other"}]}')


# Words that are not a name of one colour or shape.
UNCLEAR_NAMES = ("unknown", "unclear", "multiple", "mixed", "various", "none", "null", "na", "or", "and", "any")


def read_attributes(text):
    """([(color, shape), ...] or None, mappings).

    Accepts {"objects":[...]} and the bare list the 7B model returns instead. A clear
    single name outside the list, such as "purple", counts as "other" and is recorded.
    Anything else (copied option list, missing or empty field, sentence) is unreadable.
    "other" never matches a colour or shape the user names.
    """
    match = re.search(r"\[.*\]|\{.*\}", str(text), re.DOTALL)
    try:
        value = json.loads(match.group(0))
        if match.group(0).startswith("{"):
            value = value["objects"] if "objects" in value else [value]
        items = [(o["color"], o["shape"]) for o in value]
    except (AttributeError, ValueError, KeyError, TypeError):
        return None, []
    found, mapped = [], []
    for index, item in enumerate(items):
        names = []
        for field, name, allowed in (("color", item[0], COLOR_NAMES), ("shape", item[1], SHAPE_NAMES)):
            word = name.strip().lower() if isinstance(name, str) else ""
            if not re.fullmatch(r"[a-z]+(-[a-z]+)?", word) or word in UNCLEAR_NAMES:
                return None, []
            if field == "shape" and word in SHAPE_ALIASES:
                mapped.append({"object": index, "field": field, "read": name, "used": SHAPE_ALIASES[word],
                               "reason": "alias"})
                word = SHAPE_ALIASES[word]
            elif word not in allowed:
                mapped.append({"object": index, "field": field, "read": name, "used": "other",
                               "reason": "name_not_in_list"})
                word = "other"
            names.append(word)
        found.append(tuple(names))
    return (found or None), (mapped if found else [])


def parse_attributes(text):
    return read_attributes(text)[0]


DECISION_VERSION = "single-match-v4-cube-alias"
COLOR_WORDS = {"orange": ("주황색", "주황", "orange"), "blue": ("파란색", "파란", "blue"),
               "green": ("초록색", "초록", "green"), "red": ("빨간색", "빨간", "빨강", "red"),
               "yellow": ("노란색", "노란", "yellow")}
SHAPE_WORDS = {"box": ("상자", "박스", "box"), "cylinder": ("둥근 기둥", "원기둥", "원통", "cylinder"),
               "sphere": ("구체", "sphere", "ball"), "any": ("물체", "object")}
SIDE_WORDS = {"left": ("왼쪽", "left"), "right": ("오른쪽", "right")}
FILLER_WORDS = ("이동해줘", "이동해", "앞으로", "쪽으로", "으로", "로", "가줘", "가", "go", "to", "the")


def split_request(text):
    """(wanted, unexplained words). wanted is None when the words conflict."""
    rest = str(text).lower().strip().rstrip(".")
    wanted = {"color": None, "shape": None, "side": None}
    conflict = False
    for field, table in (("color", COLOR_WORDS), ("side", SIDE_WORDS), ("shape", SHAPE_WORDS)):
        for value, words in table.items():
            for word in words:
                if word in rest:
                    conflict = conflict or wanted[field] not in (None, value)
                    wanted[field] = value
                    rest = rest.replace(word, " ")
    unknown = []
    for token in rest.split():
        left = token
        for filler in FILLER_WORDS:
            left = left.replace(filler, "")
        if left:
            unknown.append(token)
    return (None if conflict else wanted), unknown


def parse_request(text):
    """Fixed vocabulary. Any word left unexplained means None, so the caller holds."""
    wanted, unknown = split_request(text)
    if wanted is None or unknown:
        return None
    return wanted if wanted["shape"] or wanted["color"] or wanted["side"] else None


def decide_from_attributes(request, candidates, attributes, image_width):
    """(status, candidate id). attributes: {id: [(color, shape), ...] or None}.

    Selection needs exactly one match. A candidate that could not be read, or one
    showing several objects (possibly merged), holds instead of being guessed.
    "Left"/"right" must be true both ways it can be meant: the outermost of the
    matches and on that half of the image. Otherwise the intent is unclear.
    """
    wanted = parse_request(request)
    if wanted is None:
        return "UNPARSED_REQUEST", None
    if any(attributes.get(c["id"]) is None for c in candidates):
        return "UNREADABLE", None

    def fits(item):
        color, shape = item
        return wanted["color"] in (None, color) and wanted["shape"] in (None, "any", shape)

    matches = [c for c in candidates if any(fits(o) for o in attributes[c["id"]])]
    if not matches:
        return "NONE", None
    if wanted["side"]:  # Left/right comes from image geometry, not from the model.
        def center(c): return (c["bbox_xyxy"][0]+c["bbox_xyxy"][2])/2
        sign = 1 if wanted["side"] == "left" else -1
        ordered = sorted(matches, key=lambda c: sign*center(c))
        if len(ordered) > 1 and center(ordered[0]) == center(ordered[1]):
            return "AMBIGUOUS", None
        if sign*(center(ordered[0])-image_width/2) >= 0:
            return "SIDE_UNCLEAR", None
        matches = ordered[:1]
    if len(matches) > 1:
        return "AMBIGUOUS", None
    if len(attributes[matches[0]["id"]]) > 1:
        return "MERGED_SUSPECT", None
    return "SELECTED", matches[0]["id"]


def candidate_anchor(candidate):
    """World position of a depth region; IDs may change between frames, this hardly does."""
    return np.median(candidate["cloud"], axis=0)


# Largest change of a candidate's median colour (0-255) still taken as the same surface.
APPEARANCE_TOLERANCE = 30


def candidate_appearance(rgb, candidate):
    """Median RGB over the candidate's own depth pixels."""
    pixels = candidate["pixels"]
    return [float(v) for v in np.median(rgb[pixels[:, 0], pixels[:, 1], :3], axis=0)]


def select_from_reading(depth, meta, reading, request, rgb, stand_off=.30, allow_blocked=False):
    """Destination for a typed request, using a saved per-candidate reading and this depth frame.

    reading: [{"anchor": [x, y, z], "appearance": [r, g, b], "objects": [[color, shape], ...]
    or None}]. The current frame must show the same candidates, in the same places and
    colours, else nothing is selected: an old label is never put on a new object.
    """
    def refuse(reason, **extra):
        return {"status": "REFUSED", "reason": reason, "kind": "object", "pixel_uv": None,
                "goal_world_xy_m": None, "anchor_world_xyz_m": None, "bbox_xyxy": None,
                "request": request, **extra}

    candidates, _ = proposals(depth, meta)
    attributes = {}
    unused = list(reading)
    for c in candidates:
        match = next((r for r in unused
                      if np.linalg.norm(candidate_anchor(c)[:2]-np.asarray(r["anchor"])[:2]) < .05), None)
        if match is None:
            return refuse("scene_differs_from_saved_reading")
        unused.remove(match)
        if "appearance" not in match:
            return refuse("saved_reading_has_no_appearance")
        if np.max(np.abs(np.subtract(candidate_appearance(rgb, c), match["appearance"]))) > APPEARANCE_TOLERANCE:
            return refuse("appearance_changed_since_reading")
        objects = match["objects"]
        attributes[c["id"]] = None if objects is None else [tuple(o) for o in objects]
    if unused:
        return refuse("scene_differs_from_saved_reading")
    status, chosen = decide_from_attributes(request, candidates, attributes, meta["calibration"]["width"])
    if status != "SELECTED":
        return refuse(status, **({"unknown_words": split_request(request)[1]} if status == "UNPARSED_REQUEST" else {}))
    target = next(c for c in candidates if c["id"] == chosen)
    v, u = target["pixels"][len(target["pixels"])//2]
    result = select_click(depth, meta, (int(u), int(v)), stand_off, allow_blocked)
    # The clicked pixel is only how the chosen candidate is handed over.
    return {**result, "pixel_uv": None, "request": request, "candidate_id": chosen,
            "read_as": [list(o) for o in attributes[chosen]]}


def load_vlm(model_id=VLM_MODEL_ID):
    """Offline 4-bit load. Run in the VLM environment, not in Isaac Sim's Python.

    Returns ask(image, prompt, max_new_tokens=8) -> answer text. ask.load_s is the load time.
    """
    import torch
    from time import perf_counter
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment")
    torch.cuda.reset_peak_memory_stats()
    loading = perf_counter()
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16)
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, local_files_only=True, dtype=torch.float16, device_map={"": "cuda"},
        quantization_config=quantization).eval()

    load_s = perf_counter()-loading

    def ask(image, prompt, max_new_tokens=8):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
        started = perf_counter()
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, max_time=VLM_TIME_LIMIT_S)
        if perf_counter()-started >= VLM_TIME_LIMIT_S:
            raise TimeoutError("VLM generation exceeded the time limit")
        return processor.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)[0].strip()
    ask.load_s = load_s
    return ask


def peak_gpu_mib():
    """Peak memory PyTorch held on the GPU since the model was loaded, or None without CUDA."""
    try:
        import torch
        return round(torch.cuda.max_memory_reserved()/2**20) if torch.cuda.is_available() else None
    except ImportError:
        return None
