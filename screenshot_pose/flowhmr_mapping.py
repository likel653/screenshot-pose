"""FlowHMR FBX bone names and character mappings."""

from dataclasses import dataclass

@dataclass
class Pair:
    source: str
    target: str
    channels: str = "ROT"
    axes: str = "XYZ"


def mapping_for(source, target, mapper, fingers, root_motion, mapping=None):
    mapping = mapper.auto_map(target) if mapping is None else mapping
    pairs = []
    used = set()
    slider = mapper.slider_fk_profile(target)

    def add(source_name, target_name, channels="ROT"):
        if (source_name in source.pose.bones and target_name in target.pose.bones
                and target_name not in used):
            pairs.append(Pair(source_name, target_name, channels))
            used.add(target_name)

    roles = {"hips": "Hips", "spine": "Spine", "chest": "Spine2",
             "neck": "Neck", "head": "Head"}
    for role, name in roles.items():
        add(name, mapping.get(role, ""), "LOC_ROT" if role == "hips" and root_motion else "ROT")
    add("Spine1", "c_spine_02.x")
    for side, prefix in (("L", "Left"), ("R", "Right")):
        suffix = side.lower()
        for role, name in {"upper_arm": "Arm", "forearm": "ForeArm", "hand": "Hand",
                           "thigh": "UpLeg", "shin": "Leg", "foot": "Foot"}.items():
            add(prefix + name, mapping.get(f"{role}.{side}", ""))
        add(prefix + "Shoulder", f"arm {prefix.lower()} shoulder 1" if slider else f"c_shoulder.{suffix}")
        add(prefix + "ToeBase", f"c_toes_fk.{suffix}")
        for finger in fingers.FINGERS:
            for index in (1, 2, 3):
                bone = fingers.control(target, finger, index, side)
                if bone:
                    add(f"{prefix}Hand{finger.title()}{index}", bone.name)
    return mapping, pairs
