"""Predeclared layouts and privileged geometry scoring, separate from perception."""
import math
import numpy as np


def obj(x, y, *, kind="box", yaw=0., size=(.36,.36,.36), color=(.8,.18,.06)):
    return {"center": [x,y,size[2]/2], "size": list(size), "yaw": yaw, "kind": kind, "color": list(color)}


def static_cases():
    half = .18*(math.cos(math.radians(25))+math.sin(math.radians(25)))
    cases = [{"name":"open","objects":[]}]
    for gap in (.18,.34):
        cases.append({"name":f"rotated_{int(gap*100)}cm", "objects":[obj(1.,gap/2+half,yaw=25),obj(1.,-gap/2-half,yaw=-25)]})
    cases += [
        {"name":"stagger_clear","objects":[obj(.85,.35),obj(1.4,-.35)]},
        {"name":"stagger_block","objects":[obj(.85,.35),obj(1.4,-.20)]},
        {"name":"three_clear","objects":[obj(.85,.40),obj(1.25,-.40),obj(1.8,.40)]},
        {"name":"three_center_block","objects":[obj(.85,.40),obj(1.25,-.40),obj(1.8,0)]},
        {"name":"occluded_center","objects":[obj(.8,0),obj(1.4,0),obj(1.8,.35)]},
        {"name":"occluded_side","objects":[obj(.8,.40),obj(1.4,.40)]},
        {"name":"low_10mm","objects":[obj(.75,0,size=(.25,.25,.01))]},
        {"name":"thin_pole","objects":[obj(.85,0,kind="cylinder",size=(.04,.04,.4))]},
    ]
    for kind in ("box","cylinder","sphere"):
        for side, y in (("left",.4),("right",-.4)):
            cases.append({"name":f"semantic_{kind}_{side}", "objects":[obj(1.,y,kind=kind)], "semantic":kind.upper()})
    cases.append({"name":"targets", "objects":[obj(1.,.4),obj(1.,-.4,kind="cylinder",color=(.06,.35,.8))]})
    return cases


def motion_cases():
    return [
        {"name":"open","objects":[]},
        {"name":"front_stop","objects":[obj(.72,0)]},
        {"name":"narrow_gate","objects":[obj(.72,.27),obj(.72,-.27)]},
        {"name":"wide_gate","objects":[obj(.72,.35),obj(.72,-.35)]},
        {"name":"missing_depth","objects":[],"fault":"missing"},
        {"name":"stale_depth","objects":[],"fault":"stale"},
        {"name":"low_surface","objects":[obj(.75,0,size=(.25,.25,.015))]},
    ]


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
