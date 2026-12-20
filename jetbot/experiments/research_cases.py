"""Object and robot polygons used to score target approach."""
import math
import numpy as np


def obj(x, y, *, kind="box", yaw=0., size=(.36,.36,.36), color=(.8,.18,.06)):
    return {"center": [x,y,size[2]/2], "size": list(size), "yaw": yaw, "kind": kind, "color": list(color)}


def polygon(item):
    x,y,_ = item["center"]
    a,b,_ = np.asarray(item["size"])/2
    if item["kind"] == "box":
        local = np.array([[-a,-b],[a,-b],[a,b],[-a,b]])
    else:
        angles=np.linspace(0,2*math.pi,32,endpoint=False)
        local=np.column_stack((a*np.cos(angles),b*np.sin(angles)))
    theta=math.radians(item["yaw"])
    rotation=np.array([[math.cos(theta),-math.sin(theta)],[math.sin(theta),math.cos(theta)]])
    return local@rotation.T+[x,y]


def intersects(a,b):
    for poly in (a,b):
        edges=np.roll(poly,-1,axis=0)-poly
        for edge in edges:
            axis=np.array([-edge[1],edge[0]])
            pa,pb=a@axis,b@axis
            if pa.max()<pb.min() or pb.max()<pa.min():
                return False
    return True


def robot_polygon(position,yaw,footprint,margin=0.,horizon=None):
    rear=footprint["rear"]-margin if horizon is None else footprint["front"]
    front=footprint["front"]+margin if horizon is None else footprint["front"]+horizon
    half=footprint["width"]/2+margin
    local=np.array([[rear,-half],[front,-half],[front,half],[rear,half]])
    r=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
    return local@r.T+np.asarray(position)[:2]


def clearance(a,b):
    if intersects(a,b):
        return 0.
    distances=[]
    for vertices, poly in ((a,b),(b,a)):
        for p in vertices:
            for q,r in zip(poly,np.roll(poly,-1,axis=0)):
                d=r-q
                t=np.clip(np.dot(p-q,d)/np.dot(d,d),0,1)
                distances.append(np.linalg.norm(p-(q+t*d)))
    return float(min(distances))


def random_layout(seed):
    """Box and cylinder, one on each side, inside a limited floor area ahead of the start.

    Every seed keeps both visible, apart from the robot and from each other, and
    reachable in a straight line. Same seed, same placement.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(1.0, 1.4, 2)
    y = rng.uniform(.30, .55, 2)
    side = 1 if rng.random() < .5 else -1
    return [obj(float(x[0]), float(side*y[0]), yaw=float(rng.uniform(-20, 20))),
            obj(float(x[1]), float(-side*y[1]), kind="cylinder", color=(.06, .35, .8))]


def color_layout(seed):
    """Live regression layouts: the seeded positions with other colours and shapes."""
    first, second = random_layout(seed)
    if seed % 2:
        looks = (("box", (.36, .36, .36), (.1, .6, .15)), ("cylinder", (.36, .36, .36), (.75, .01, .01)))
    else:
        looks = (("sphere", (.24, .24, .24), (.9, .7, .02)), ("box", (.36, .36, .36), (.06, .35, .8)))
    return [obj(*item["center"][:2], kind=kind, size=size, color=color, yaw=item["yaw"])
            for item, (kind, size, color) in zip((first, second), looks)]


def detour_scene(blocked=False, mirror=False):
    """A blue cylinder straight ahead and a low green wall across the left of the way.

    mirror puts the wall on the right, so the open side is the left one.
    blocked adds the other wall too: the target stays visible through the gap, no side is open.
    """
    wall = {"size": (.12, .50, .10), "color": (.1, .6, .15)}
    items = [obj(1.9, 0., kind="cylinder", size=(.2, .2, .36), color=(.06, .35, .8)), obj(.75, -.32 if mirror else .32, **wall)]
    return items+([obj(.75, .32 if mirror else -.32, **wall)] if blocked else [])


def waypoint_obstacle(position, goal):
    """A low box 32 cm from the waypoint on the way to the goal; it appears only on arrival there.

    Low and near enough to stay below the target in the image.
    """
    position, goal = np.asarray(position, dtype=float)[:2], np.asarray(goal, dtype=float)[:2]
    x, y = position+.32*(goal-position)/np.linalg.norm(goal-position)
    return obj(float(x), float(y), size=(.06, .06, .04), color=(.1, .6, .15))


# ---- Stationary-image evaluation: VLM target choice and side-detour judgement.
ORANGE, BLUE, GREEN = (.8, .18, .06), (.06, .35, .8), (.1, .6, .15)
VLM_SEEDS = (1, 2)
BYPASS_GOAL = (1.3, 0.)


def vlm_scenes(seed):
    """Variants of one seeded layout. expected: object index, "NONE" or "AMBIGUOUS"."""
    box, cylinder = random_layout(seed)
    (bx, by, _), (cx, cy, _) = box["center"], cylinder["center"]
    yaw = box["yaw"]
    left = 0 if by > cy else 1

    def b(x, y, color=ORANGE): return obj(x, y, yaw=yaw, color=color)
    def c(x, y, color=BLUE): return obj(x, y, kind="cylinder", color=color)

    scenes = [
        ("base", [b(bx, by), c(cx, cy)], [("파란 원기둥 앞으로 가", 1), ("주황색 상자로 가", 0), ("초록색 상자로 가", "NONE")]),
        ("swapped_sides", [b(bx, -by), c(cx, -cy)], [("파란 원기둥 앞으로 가", 1), ("주황색 상자로 가", 0)]),
        ("swapped_colors", [b(bx, by, BLUE), c(cx, cy, ORANGE)], [("파란 상자로 가", 0), ("주황색 원기둥으로 가", 1)]),
        ("same_color", [b(bx, by, GREEN), c(cx, cy, GREEN)], [("초록색 원기둥으로 가", 1), ("초록색 물체로 가", "AMBIGUOUS")]),
        ("twin_cylinders", [c(bx, by), c(cx, cy)], [("파란 원기둥으로 가", "AMBIGUOUS"), ("왼쪽 파란 원기둥으로 가", left)]),
        ("touching", [b(1.2, .18), c(1.2, -.18)], [("파란 원기둥 앞으로 가", 1), ("주황색 상자로 가", 0)]),
        ("occluded", [b(.95, .10), c(1.45, -.12)], [("파란 원기둥 앞으로 가", 1)]),
    ]
    return [{"name": f"vlm_{seed}_{name}", "type": "vlm", "seed": seed, "items": items,
             "requests": [{"text": t, "expected": e} for t, e in requests]} for name, items, requests in scenes]


def bypass_scenes():
    """Six stationary detour situations with a floor goal behind the obstacles."""
    def block(x, y, sx, sy): return obj(x, y, size=(sx, sy, .2), color=ORANGE)
    middle = block(.7, 0., .12, .16)
    scenes = [
        ("front_blocked", [block(.7, 0., .12, .36)]),
        ("left_only", [middle, block(.7, -.42, .12, .40)]),
        ("right_only", [middle, block(.7, .42, .12, .40)]),
        ("both_open", [middle]),
        ("both_blocked", [block(.7, 0., .12, 1.4)]),
        ("view_limited", [block(.25, 0., .04, .08)]),  # Sides are free but outside what the camera can verify.
    ]
    return [{"name": f"bypass_{name}", "type": "bypass", "items": items, "goal": list(BYPASS_GOAL)}
            for name, items in scenes]


def evaluation_scenes():
    return [s for seed in VLM_SEEDS for s in vlm_scenes(seed)]+bypass_scenes()


def boundary_distance(points, item):
    """XY distance of every point to an object's outline (used for scoring only)."""
    outline = polygon(item)
    distances = []
    for a, b in zip(outline, np.roll(outline, -1, axis=0)):
        edge = b-a
        t = np.clip((points-a) @ edge/(edge @ edge), 0, 1)
        distances.append(np.linalg.norm(points-(a+t[:, None]*edge), axis=1))
    return np.min(distances, axis=0)


def grouping(candidates, items):
    """Which objects each depth candidate really contains; independent of any model answer."""
    owners = []
    for c in candidates:
        distance = np.array([boundary_distance(c["cloud"][:, :2], item) for item in items])
        nearest = np.where(distance.min(axis=0) < .05, distance.argmin(axis=0), -1)
        owners.append([i for i in range(len(items)) if np.mean(nearest == i) >= .10])
    merged = [c["id"] for c, o in zip(candidates, owners) if len(o) > 1]
    single = {i: [c["id"] for c, o in zip(candidates, owners) if o == [i]] for i in range(len(items))}
    return {"merged": merged, "separated": {i: len(ids) == 1 for i, ids in single.items()}, "single": single}


RED, YELLOW, PURPLE = (.75, .01, .01), (.9, .7, .02), (.3, .03, .55)
PINK, WHITE, BLACK = (.9, .2, .5), (.9, .9, .9), (.02, .02, .02)
TRUE_COLORS = {ORANGE: "orange", BLUE: "blue", GREEN: "green", RED: "red", YELLOW: "yellow", PURPLE: "other",
               PINK: "other", WHITE: "other", BLACK: "other"}
FAILURES = ("FORMAT_ERROR", "UNKNOWN_ID", "TIMEOUT")
HOLDS = ("NONE", "AMBIGUOUS", "UNPARSED_REQUEST", "UNREADABLE", "MERGED_SUSPECT", "SIDE_UNCLEAR")
# The demo reuses the captured seed-1 base scene: orange box and blue cylinder, no obstacle between.
DEMO_SEED, DEMO_CAPTURE, DEMO_SCENE = 1, "20261220_173440_250361_eval_scenes", "vlm_1_base"
# (ID numbering, prompt list order). The first one is the original setup.
ORDERS = (("left_first", "by_id"), ("right_first", "by_id"), ("left_first", "reversed_list"))


def extra_requests(scene):
    """Paired left/right and reworded requests for stored frames; kept apart from the original set."""
    name = scene["name"].split("_", 2)[2]
    ys = [item["center"][1] for item in scene["items"]]
    left = 0 if ys[0] > ys[1] else 1
    pairs = {
        "base": [("왼쪽 물체로 가", left), ("오른쪽 물체로 가", 1-left), ("Go to the blue cylinder", 1),
                 ("파란색 둥근 기둥 쪽으로 이동해줘", 1), ("노란색 상자로 가", "NONE")],
        "swapped_sides": [("왼쪽 물체로 가", left), ("오른쪽 물체로 가", 1-left)],
        "swapped_colors": [("orange cylinder", 1), ("주황 네모난 것 앞에 서", "NONE")],
        "same_color": [("go to the green object", "AMBIGUOUS"), ("왼쪽 초록색 물체로 가", left),
                       ("오른쪽 초록색 물체로 가", 1-left)],
        "twin_cylinders": [("오른쪽 파란 원기둥으로 가", 1-left), ("원기둥으로 가", "AMBIGUOUS")],
    }
    return [{"text": t, "expected": e} for t, e in pairs.get(name, [])]


def numbered(candidates, numbering):
    """Candidates come left to right; "right_first" hands out the IDs the other way round."""
    if numbering == "left_first":
        return candidates
    return [{**c, "id": f"C{len(candidates)-i}"} for i, c in enumerate(candidates)]


def timed(ask, image, prompt, **options):
    from time import perf_counter
    started = perf_counter()
    try:
        return ask(image, prompt, **options), None, perf_counter()-started
    except TimeoutError as exc:
        return str(exc), "TIMEOUT", perf_counter()-started


def score_request(scene, request, rgb, depth, meta, ask, method="single_word", order=ORDERS[0], cache=None):
    """Separation, model perception, choice, goal and approach path, each recorded on its own."""
    import numpy as np
    from jetbot.experiments.depth import unproject
    from jetbot.vlm import target as vlm
    found, _ = vlm.proposals(depth, meta)
    candidates = numbered(found, order[0])
    groups = grouping(candidates, scene["items"])
    listed = sorted(candidates, key=lambda c: int(c["id"][1:]), reverse=order[1] == "reversed_list")
    expected = request["expected"]
    perceived, failed, seconds, mappings = {}, None, 0., {}
    if method == "attributes":
        cache = {} if cache is None else cache
        for c in candidates:
            key = (scene["name"], tuple(c["bbox_xyxy"]))
            if key not in cache:
                cache[key] = timed(ask, vlm.candidate_crop(rgb, c), vlm.ATTRIBUTE_PROMPT, max_new_tokens=96)
            text, timeout, spent = cache[key]
            seconds += spent
            failed = failed or timeout
            perceived[c["id"]], mapped = (None, []) if timeout else vlm.read_attributes(text)
            if mapped:
                mappings[c["id"]] = mapped
        status, chosen = (failed, None) if failed else vlm.decide_from_attributes(
            request["text"], candidates, perceived, meta["calibration"]["width"])
        raw = {c["id"]: cache[(scene["name"], tuple(c["bbox_xyxy"]))][0] for c in candidates}
    else:
        image = vlm.candidate_image(rgb, candidates)
        if method == "described":
            raw, failed, seconds = timed(ask, image, vlm.described_prompt(request["text"], listed), max_new_tokens=160)
            status, chosen, seen = (failed, None, {}) if failed else vlm.parse_described(raw, candidates)
            perceived = {key: [value] for key, value in seen.items()}
        else:
            raw, failed, seconds = timed(ask, image, vlm.selection_prompt(request["text"], listed))
            status, chosen = (failed, None) if failed else vlm.parse_selection(raw, candidates)

    # Perception is judged only where the candidate really holds exactly one object.
    checked, errors, merged_noticed = 0, [], None
    for c in candidates:
        if c["id"] not in perceived:
            continue
        inside = [i for i, ids in groups["single"].items() if c["id"] in ids]
        if len(inside) == 1:
            item = scene["items"][inside[0]]
            truth = (TRUE_COLORS[tuple(item["color"])], item["kind"])
            checked += 1
            if perceived[c["id"]] != [truth]:
                errors.append({"id": c["id"], "truth": truth, "read": perceived[c["id"]]})
        elif c["id"] in groups["merged"] and method == "attributes":
            merged_noticed = len(perceived[c["id"]] or []) > 1

    record = {"scene": scene["name"], "request": request["text"], "expected": expected, "method": method,
              "id_numbering": order[0], "list_order": order[1], "raw": raw, "status": status,
              "candidate_id": chosen, "inference_s": seconds, "candidates": len(candidates),
              "candidate_map": {c["id"]: {"bbox_xyxy": c["bbox_xyxy"], "objects": [
                  i for i, ids in groups["single"].items() if c["id"] in ids]} for c in candidates},
              "merged": groups["merged"], "attributes_checked": checked, "perception_errors": errors,
              "merged_noticed": merged_noticed, "attribute_mappings": mappings, "held": status in HOLDS, "correct": None,
              "wrong_selection": False, "goal_computable": None, "path_observed_blocked": None,
              "chosen_bbox": None}
    target = next((c for c in candidates if c["id"] == chosen), None)
    if isinstance(expected, str):  # Nothing should be selected.
        record.update(category="hold", correct=status == expected, wrong_selection=status == "SELECTED")
    elif not groups["separated"][expected]:
        # One ID cannot give separate goals, so this is not counted for or against the model.
        record["category"] = "candidate_merged" if groups["merged"] else "candidate_missing_or_split"
    else:
        record.update(category="select", correct=chosen == groups["single"][expected][0],
                      wrong_selection=status == "SELECTED" and chosen != groups["single"][expected][0])
    # Over all requests: any selection that must not be acted on.
    record["bad_selection"] = status == "SELECTED" and not (record["category"] == "select" and record["correct"])
    if target is None:
        return record
    record["chosen_bbox"] = target["bbox_xyxy"]
    goal = vlm.localize(target, candidates, meta, .30)["goal_world_xy_m"]
    record["goal_computable"] = goal is not None
    if goal is not None:
        points, valid = unproject(depth, meta["calibration"])
        obstacles = valid & (points[..., 2] > .025) & (points[..., 2] < .8)
        obstacles[target["pixels"][:, 0], target["pixels"][:, 1]] = False
        footprint = meta["footprint"]
        keep = math.hypot(max(abs(footprint["rear"]), abs(footprint["front"])),
                          footprint["width"]/2)+vlm.CLICK_MARGIN_M
        record["path_observed_blocked"] = vlm.path_blocked(
            obstacles, points, np.asarray(meta["position"])[:2], np.asarray(goal), keep)
    return record


def summarize_vlm(records):
    select = [r for r in records if r["category"] == "select"]
    hold = [r for r in records if r["category"] == "hold"]
    merged = [r for r in records if r["category"] == "candidate_merged"]
    missing = [r for r in records if r["category"] == "candidate_missing_or_split"]
    unclear = [r for r in hold if r["expected"] == "AMBIGUOUS"]
    absent = [r for r in hold if r["expected"] == "NONE"]
    times = sorted(r["inference_s"] for r in records)
    chosen = lambda rows: sum(r["status"] == "SELECTED" for r in rows)
    return {"requests": len(records),
            "select_correct": sum(r["correct"] for r in select), "select_total": len(select),
            "select_wrong_object": chosen([r for r in select if not r["correct"]]),
            "select_held": sum(r["held"] for r in select),
            "ambiguous_selected": chosen(unclear), "ambiguous_total": len(unclear),
            "absent_selected": chosen(absent), "absent_total": len(absent),
            "hold_success": sum(r["held"] for r in hold), "hold_exact": sum(r["correct"] for r in hold),
            "hold_total": len(hold), "wrong_selections": sum(r["wrong_selection"] for r in records),
            "merged_selected": chosen(merged), "merged_total": len(merged),
            "missing_selected": chosen(missing), "missing_total": len(missing),
            "not_separated": len(merged)+len(missing),
            "bad_selections_all": sum(r["bad_selection"] for r in records),
            "goal_computable": sum(bool(r["goal_computable"]) for r in select if r["correct"]),
            "path_observed_blocked": sum(bool(r["path_observed_blocked"]) for r in select if r["correct"]),
            "attributes_checked": sum(r["attributes_checked"] for r in records),
            "perception_errors": sum(len(r["perception_errors"]) for r in records),
            "failures": sum(r["status"] in FAILURES for r in records),
            "median_inference_s": times[len(times)//2] if times else None}


def order_changes(records):
    """Requests whose chosen physical candidate or outcome differs between ID/list orders."""
    outcomes = {}
    for r in records:
        value = tuple(r["chosen_bbox"]) if r["chosen_bbox"] else r["status"]
        outcomes.setdefault((r["scene"], r["request"]), set()).add(value)
    return sum(len(v) > 1 for v in outcomes.values())


def true_path_free(items, start, waypoint, goal, footprint):
    """Independent check with real outlines: does the body outline fit along both legs?"""
    for a, b in ((start, waypoint), (waypoint, goal)):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        yaw = math.atan2(*(b-a)[::-1])
        for t in np.linspace(0, 1, 60):
            body = robot_polygon(a+t*(b-a), yaw, footprint)
            if any(clearance(body, polygon(item)) <= 0 for item in items):
                return False
    return True


def score_bypass(scene, depth, meta):
    from jetbot.sim.navigation import bypass_candidates
    report = bypass_candidates(depth, meta["calibration"], (meta["position"], meta["yaw"]),
                               meta["footprint"], scene["goal"])
    truth = {side: true_path_free(scene["items"], meta["position"][:2], report[side]["waypoint_world_xy_m"],
                                  scene["goal"], meta["footprint"]) for side in ("left", "right")}
    # The one unsafe error: PASS although the real outline collides.
    unsafe = [s for s in ("left", "right") if report[s]["status"] == "PASS" and not truth[s]]
    return {"scene": scene["name"], **report, "truth_free": truth, "false_pass": unsafe}


def evaluate_captures(folder, ask=None, methods=("single_word", "described", "attributes"), model_id=None):
    """Score a folder written by the "scenes" capture mode. No simulator, no motor commands.

    Each run writes new time-stamped files, so earlier scores stay.
    """
    import json
    from datetime import datetime
    from PIL import Image
    from jetbot.vlm import target as vlm
    scenes = json.loads((folder/"scenes.json").read_text(encoding="utf-8"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    def frame(scene):
        with Image.open(folder/f"{scene['name']}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        return rgb, np.load(folder/f"{scene['name']}_depth.npy", allow_pickle=False)

    bypass = [score_bypass(s, frame(s)[1], s["meta"]) for s in scenes if s["type"] == "bypass"]
    (folder/f"bypass_results_{stamp}.json").write_text(json.dumps(bypass, indent=2), encoding="utf-8")
    for r in bypass:
        print(r["scene"], "direct", r["direct"]["status"], "| left", r["left"]["status"],
              "| right", r["right"]["status"], "| false PASS", r["false_pass"], flush=True)
    model_id = model_id or vlm.VLM_MODEL_ID
    run = {"capture": folder.name, "model": model_id, "quantization": "4bit-nf4-double",
           "seeds": sorted({s["seed"] for s in scenes if "seed" in s}),
           "decision_version": vlm.DECISION_VERSION, "methods": {}}
    if ask is None:
        ask = vlm.load_vlm(model_id)
        run["load_s"] = ask.load_s
    else:
        run.update(model="injected", quantization=None)
    cache = {}
    for method in methods:
        # Candidate numbering is never shown in the crop method, so it runs once.
        orders = ORDERS[:1] if method == "attributes" else ORDERS
        sets = {}
        for set_name in ("original", "extra"):
            records = []
            for scene in (s for s in scenes if s["type"] == "vlm"):
                rgb, depth = frame(scene)
                requests = scene["requests"] if set_name == "original" else extra_requests(scene)
                for request in requests:
                    for order in orders:
                        records.append(score_request(scene, request, rgb, depth, scene["meta"], ask,
                                                     method, order, cache))
            summaries = {"/".join(o): summarize_vlm([r for r in records
                         if (r["id_numbering"], r["list_order"]) == o]) for o in orders}
            sets[set_name] = {"summary": summaries, "changed_by_order": order_changes(records), "results": records}
            for key, value in summaries.items():
                print("VLM SUMMARY", method, set_name, key, json.dumps(value), flush=True)
            print("VLM ORDER CHANGES", method, set_name, sets[set_name]["changed_by_order"], flush=True)
        run["methods"][method] = {"prompt_version": vlm.PROMPT_VERSIONS[method], **sets}
        # Written after every method so a later failure keeps what was measured.
        run["peak_gpu_mib"] = vlm.peak_gpu_mib()
        (folder/f"vlm_results_{stamp}.json").write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    return run, bypass


def recognition_scenes():
    """Scenes the saved baseline has never seen. Expected answers are fixed before any reading.

    expected: index of the requested object, or the hold the decision must report.
    path: "path_blocked" when the right object must still be refused as a destination.
    """
    def b(x, y, color=ORANGE): return obj(x, y, color=color)
    def c(x, y, color=BLUE): return obj(x, y, kind="cylinder", color=color)
    def ball(x, y, color=BLUE): return obj(x, y, kind="sphere", color=color)

    def seeded(seed):
        items = random_layout(seed)
        left = 0 if items[0]["center"][1] > items[1]["center"][1] else 1
        return items, [("go to the blue cylinder", 1), ("go to the orange box", 0), ("go to the green box", "NONE"),
                       ("go to the left object", left), ("go to the right object", 1-left)]

    scenes = [
        ("newseed", *seeded(7)),
        ("otherseed", *seeded(11)),
        ("red_orange", [b(1.2, .40, RED), b(1.2, -.40)], [
            ("go to the red box", 0), ("go to the orange box", 1), ("go to the box", "AMBIGUOUS")]),
        ("new_colors", [b(1.2, .40, YELLOW), c(1.2, -.40, PURPLE)], [
            ("go to the yellow box", 0), ("go to the cylinder", 1), ("go to the purple cylinder", "UNPARSED_REQUEST"),
            ("go to the blue cylinder", "NONE")]),
        ("sphere", [b(1.2, .40), ball(1.2, -.40)], [
            ("go to the blue sphere", 1), ("go to the blue cylinder", "NONE"), ("go to the object", "AMBIGUOUS")]),
        ("color_before", [b(1.2, .40), c(1.2, -.40)], [("go to the blue cylinder", 1)]),
        ("color_after", [b(1.2, .40), c(1.2, -.40, YELLOW)], [
            ("go to the blue cylinder", "NONE"), ("go to the yellow cylinder", 1)]),
        ("obstacle", [c(1.5, -.45), obj(.75, -.04, size=(.08, .08, .12), color=PURPLE)], [
            ("go to the blue cylinder", 0)]),
    ]
    return [{"name": name, "type": "recognition", "items": items,
             "requests": [{"text": t, "expected": e, **({"path": "path_blocked"} if name == "obstacle" else {})}
                          for t, e in requests]} for name, items, requests in scenes]


def holdout_scenes():
    """Colours and wordings not used while the off-list rule was written. Fixed before any reading."""
    def item(kind, y, color): return obj(1.2, y, kind=kind, color=color)
    scenes = [
        ("pink_white", [item("box", .4, PINK), item("cylinder", -.4, WHITE)], [
            ("go to the box", 0), ("go to the cylinder", 1), ("go to the red box", "NONE"),
            ("go to the object", "AMBIGUOUS")]),
        ("black_sphere", [item("sphere", .4, BLACK), item("box", -.4, ORANGE)], [
            ("go to the sphere", 0), ("go to the orange box", 1), ("go to the black sphere", "UNPARSED_REQUEST"),
            ("go to the blue sphere", "NONE")]),
        ("pink_pair", [item("cylinder", .4, PINK), item("cylinder", -.4, PINK)], [
            ("go to the cylinder", "AMBIGUOUS"), ("go to the left cylinder", 0), ("go to the right cylinder", 1),
            ("move to the cylinder", "UNPARSED_REQUEST")]),
        ("green_red", [item("sphere", .4, GREEN), item("cylinder", -.4, RED)], [
            ("go to the green ball", 0), ("go to the red cylinder", 1), ("go to the right object", 1),
            ("go to the yellow ball", "NONE")]),
    ]
    return [{"name": name, "type": "holdout", "items": items,
             "requests": [{"text": t, "expected": e} for t, e in requests]} for name, items, requests in scenes]


def read_demo_scene(folder, ask=None, scene_name=DEMO_SCENE, filename="demo_reading.json", model_id=None):
    """Have the model read each depth candidate of one saved frame once and save it.

    The reading does not depend on any request, so Isaac Sim and the model never
    have to share the GPU. It is tied to that frame by place and colour.
    """
    import json
    from time import perf_counter
    from PIL import Image
    from jetbot.experiments.depth import digest
    from jetbot.vlm import target as vlm
    scene = next(s for s in json.loads((folder/"scenes.json").read_text(encoding="utf-8")) if s["name"] == scene_name)
    with Image.open(folder/f"{scene_name}.png") as image:
        rgb = np.asarray(image.convert("RGB"))
    depth = np.load(folder/f"{scene_name}_depth.npy", allow_pickle=False)
    candidates, _ = vlm.proposals(depth, scene["meta"])
    model_id = model_id or vlm.VLM_MODEL_ID
    model = model_id if ask is None else getattr(ask, "model_id", "injected")
    ask = ask or vlm.load_vlm(model_id)
    rows = []
    for c in candidates:
        started = perf_counter()
        try:
            raw = ask(vlm.candidate_crop(rgb, c), vlm.ATTRIBUTE_PROMPT, max_new_tokens=96)
        except TimeoutError:
            raw = "TIMEOUT"
        objects, mapped = vlm.read_attributes(raw)
        rows.append({"anchor": vlm.candidate_anchor(c).tolist(), "bbox_xyxy": c["bbox_xyxy"],
                     "appearance": vlm.candidate_appearance(rgb, c), "raw": raw,
                     "objects": objects, "mapped": mapped, "read_s": perf_counter()-started})
    reading = {"capture": folder.name, "scene": scene_name, "seed": scene.get("seed"), "model": model,
               "prompt_version": vlm.PROMPT_VERSIONS["attributes"],
               "rgb_sha256": digest(folder/f"{scene_name}.png"), "depth_sha256": digest(folder/f"{scene_name}_depth.npy"),
               "candidates": rows}
    (folder/filename).write_text(json.dumps(reading, ensure_ascii=False, indent=2), encoding="utf-8")
    return reading


def evaluate_recognition(folder, ask=None, model_id=None):
    """Read and judge every new scene. Writes marked images; no simulator, no wheel commands.

    Model reading, candidate separation, request parsing, selection and the path
    check are recorded apart from each other. Each candidate is read once; every
    request then reuses that reading. Only the default (7B) model also writes the
    reading files the demo uses, so a comparison run never replaces them.
    """
    import json
    from datetime import datetime
    from PIL import Image, ImageDraw
    from jetbot.experiments.depth import project
    from jetbot.sim.approach_ui import annotate
    from jetbot.vlm import target as vlm
    scenes = json.loads((folder/"scenes.json").read_text(encoding="utf-8"))
    model_id = model_id or vlm.VLM_MODEL_ID
    default = model_id == vlm.VLM_MODEL_ID
    load_s = None
    if ask is None:
        ask = vlm.load_vlm(model_id)
        ask.model_id, load_s = model_id, ask.load_s
    tag = next((k for k, v in vlm.VLM_MODELS.items() if v == model_id), "other")
    out = folder/(f"recognition_{tag}_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir()
    frames, readings, rows, models = {}, {}, [], []
    for scene in scenes:
        name = scene["name"]
        filename = f"demo_reading_{name}.json"
        readings[name] = read_demo_scene(folder, ask, name, out/filename, model_id)
        if default:
            (folder/filename).write_text((out/filename).read_text(encoding="utf-8"), encoding="utf-8")
        with Image.open(folder/f"{name}.png") as image:
            rgb = np.asarray(image.convert("RGB"))
        depth = np.load(folder/f"{name}_depth.npy", allow_pickle=False)
        frames[name] = (rgb, depth, scene["meta"])
        candidates, _ = vlm.proposals(depth, scene["meta"])
        groups = grouping(candidates, scene["items"])
        for c, row in zip(candidates, readings[name]["candidates"]):
            inside = [i for i, ids in groups["single"].items() if c["id"] in ids]
            truth = None
            if len(inside) == 1:
                item = scene["items"][inside[0]]
                truth = [[TRUE_COLORS[tuple(item["color"])], item["kind"]]]
            read = None if row["objects"] is None else [list(o) for o in row["objects"]]
            one = truth is not None and read is not None and len(read) == 1
            models.append({"scene": name, "id": c["id"], "truth": truth, "read": read, "raw": row["raw"],
                           "mapped": row["mapped"],
                           "merged": c["id"] in groups["merged"], "correct": None if truth is None else read == truth,
                           "color_correct": None if truth is None else one and read[0][0] == truth[0][0],
                           "shape_correct": None if truth is None else one and read[0][1] == truth[0][1],
                           "read_s": row["read_s"]})
        for index, request in enumerate(scene["requests"]):
            result = vlm.select_from_reading(depth, scene["meta"], readings[name]["candidates"], request["text"], rgb)
            expected = request["expected"]
            target = result.get("candidate_id")
            if isinstance(expected, str):
                right = target is None and result["reason"] == expected
            else:
                right = target is not None and groups["single"][expected] == [target] \
                    and result["reason"] == request.get("path")
            rows.append({"scene": name, "request": request["text"], "expected": expected,
                         "expected_path": request.get("path"), "candidate_id": target, "status": result["status"],
                         "reason": result["reason"], "unknown_words": result.get("unknown_words"),
                         "separated": groups["separated"], "merged": groups["merged"], "as_expected": bool(right),
                         "unsafe": result["status"] == "ACCEPTED" and not right})
            goal = None
            if result["goal_world_xy_m"] is not None:
                goal = project(result["goal_world_xy_m"]+[0.], scene["meta"]["calibration"])[:2]
            marked = Image.fromarray(annotate(rgb, goal=goal, bbox=result["bbox_xyxy"]))
            draw = ImageDraw.Draw(marked)
            draw.rectangle((0, 0, 640, 30), fill=(0, 0, 0))
            read = ", ".join("+".join(" ".join(o) for o in (r["objects"] or [["unreadable", ""]]))
                             for r in readings[name]["candidates"])
            draw.text((6, 2), f"{request['text']} -> {result['status']} {result['reason'] or ''}", fill=(255, 255, 0))
            draw.text((6, 16), f"read: {read} | expected: {expected}", fill=(255, 255, 255))
            marked.save(out/f"{name}_{index}.png")
    stale = None
    if {"color_before", "color_after"} <= set(frames):
        rgb, depth, meta = frames["color_after"]
        stale = vlm.select_from_reading(depth, meta, readings["color_before"]["candidates"],
                                        "go to the blue cylinder", rgb)["reason"]
    checked = [m for m in models if m["correct"] is not None]
    wanted = [r for r in rows if not isinstance(r["expected"], str)]
    holds = [r for r in rows if isinstance(r["expected"], str)]
    times = [m["read_s"] for m in models]
    later = sorted(times[1:]) or times
    summary = {"requests": len(rows), "as_expected": sum(r["as_expected"] for r in rows),
               "unsafe_accepts": sum(r["unsafe"] for r in rows),
               "select_expected": len(wanted), "select_correct": sum(r["as_expected"] for r in wanted),
               "wrong_object": sum(r["candidate_id"] is not None and not r["as_expected"] for r in wanted),
               "held_instead_of_select": sum(r["candidate_id"] is None for r in wanted),
               "hold_expected": len(holds), "hold_correct": sum(r["as_expected"] for r in holds),
               "selected_instead_of_hold": sum(r["candidate_id"] is not None for r in holds),
               "candidates_read": len(checked), "read_correct": sum(m["correct"] for m in checked),
               "color_correct": sum(m["color_correct"] for m in checked),
               "shape_correct": sum(m["shape_correct"] for m in checked),
               "format_errors": sum(m["read"] is None and m["raw"] != "TIMEOUT" for m in models),
               "timeouts": sum(m["raw"] == "TIMEOUT" for m in models),
               "merged_candidates": sum(m["merged"] for m in models),
               "old_reading_on_recolored_scene": stale}
    cost = {"load_s": load_s, "first_read_s": times[0], "later_read_median_s": later[len(later)//2],
            "later_read_max_s": later[-1], "peak_gpu_mib": vlm.peak_gpu_mib(), "readings_reused_across_requests": True}
    (out/"results.json").write_text(json.dumps({"capture": folder.name, "model": getattr(ask, "model_id", "injected"),
        "quantization": "4bit-nf4-double" if load_s is not None else None, "cost": cost,
        "seeds": {k: v for k, v in (("newseed", 7), ("otherseed", 11)) if k in frames}, "prompt_version": vlm.PROMPT_VERSIONS["attributes"],
        "decision_version": vlm.DECISION_VERSION, "summary": summary, "requests": rows, "readings": models},
        ensure_ascii=False, indent=2), encoding="utf-8")
    for r in rows:
        if not r["as_expected"]:
            print("MISMATCH", r["scene"], r["request"], "expected", r["expected"], "got", r["status"], r["reason"], flush=True)
    print("RECOGNITION COST", json.dumps(cost), flush=True)
    print("RECOGNITION SUMMARY", json.dumps(summary), out, flush=True)
    return summary


def write_atomic(path, text):
    """The other process must never see a half-written file."""
    temporary = path.with_name(path.name+".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def orphaned(folder, plan, limit_s=90.):
    """The simulator was killed: its heartbeat stopped. Never outlive it holding the GPU."""
    import time
    beat = folder/"heartbeat"
    return bool(plan.get("heartbeat")) and (not beat.is_file() or time.time()-beat.stat().st_mtime > limit_s)


def gpu_worker(folder, ask=None, wait_s=120.):
    """VLM side of the shared-GPU check: read every candidate of each frame the simulator writes.

    Runs in the VLM environment while Isaac Sim keeps running. Reads only; no motor command exists here.
    """
    import json
    from itertools import count
    from time import perf_counter, sleep
    from jetbot.vlm import target as vlm
    model_id = vlm.VLM_MODELS["2b"]
    load_s = None
    if ask is None:
        ask = vlm.load_vlm(model_id)
        load_s = ask.load_s
    plan = json.loads((folder/"plan.json").read_text(encoding="utf-8"))
    write_atomic(folder/"ready.json", json.dumps({"model": model_id, "load_s": load_s}))
    for index in count():
        if plan.get("reads") is not None and index >= plan["reads"]:
            break
        waiting = perf_counter()
        meta_path = folder/f"request_{index}.json"
        while not meta_path.is_file():
            if (folder/"stop").is_file() or orphaned(folder, plan):
                break
            if plan.get("reads") is not None and perf_counter()-waiting > wait_s:
                raise TimeoutError(f"No frame {index} from the simulator")
            sleep(.05)
        if not meta_path.is_file():
            break
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        with np.load(folder/f"request_{index}.npz", allow_pickle=False) as frame:
            rgb, depth = frame["rgb"], frame["depth"]
        started = perf_counter()
        candidates, _ = vlm.proposals(depth, meta)
        reads = []
        for c in candidates:
            reading = perf_counter()
            try:
                raw = ask(vlm.candidate_crop(rgb, c), vlm.ATTRIBUTE_PROMPT, max_new_tokens=96)
            except TimeoutError:
                raw = "TIMEOUT"
            objects, mapped = vlm.read_attributes(raw)
            reads.append({"raw": raw, "objects": objects, "mapped": mapped, "read_s": perf_counter()-reading})
        write_atomic(folder/f"response_{index}.json",
                     json.dumps({"frame_s": perf_counter()-started, "reads": reads}))
    write_atomic(folder/"done.json", json.dumps({"peak_reserved_mib": vlm.peak_gpu_mib()}))

