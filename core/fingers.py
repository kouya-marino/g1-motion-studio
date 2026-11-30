"""Inspire DFQ fingers in the robot model (config.HANDS_MODEL): drawing, centre of mass and collision only.

The hand value of a block (0 = closed .. 1 = open) is never an arm joint: IK, timelines, sequence files,
exports and the player stay 7 joints per arm. This module turns the value into the URDF's finger angles:
- the six driven joints take the register values of the G1's driver (hands.angles_for, as humanoid-g1's
  hand_actions): 1000 = open, 0 = closed for little, ring, middle, index, thumb bend and thumb rotation;
  "closed" keeps the thumb rotation at config.INSPIRE_THUMB_ROTATE_CLOSED (across the palm);
- a register value r maps linearly onto that joint's URDF limits: r = 1000 -> lower limit (finger
  straight, thumb not rotated), r = 0 -> upper limit (finger curled, thumb across the palm);
- the six other finger joints follow by the URDF's <mimic> tags (q = multiplier * q_driver + offset, not
  clipped, as the URDF describes them). Pinocchio ignores <mimic>, so it is applied here; the editor's
  3D model (yourdfpy) applies the same tags.

load_model(): the URDF's hand links weigh 0.19 kg per hand, the real RH56DFQ about 0.54 kg; their masses
and inertias are scaled so each hand weighs config.HAND_MASS_KG.

With the hand-less URDF (MOTION_STUDIO_HANDS=0) there are no finger joints: everything here is a no-op.
"""
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import numpy as np
import pinocchio as pin

from core import config
from core import hands as hand_driver

# Driven joints in the register order of hands.angles_for: little, ring, middle, index, thumb bend, thumb rotation.
DRIVEN = ("pinky_proximal", "ring_proximal", "middle_proximal", "index_proximal",
          "thumb_proximal_pitch", "thumb_proximal_yaw")
PREFIX = {"left": "L_", "right": "R_"}
WRIST_LINK = "{side}_wrist_yaw_link"        # the hand hangs below this link


def joint_name(side: str, driven: str) -> str:
    return f"{PREFIX[side]}{driven}_joint"


def _children(root) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for j in root.findall("joint"):
        out.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    return out


def _subtree(children: Dict[str, List[str]], link: str) -> List[str]:
    """Every link below `link` (not `link` itself)."""
    out, todo = [], list(children.get(link, []))
    while todo:
        n = todo.pop()
        out.append(n)
        todo.extend(children.get(n, []))
    return out


def _has_fingers(root) -> bool:
    names = {j.get("name") for j in root.findall("joint")}
    return all(joint_name(s, d) in names for s in config.SIDES for d in DRIVEN)


class Fingers:
    """Finger joints of one URDF: limits of the driven joints, mimic followers, hand links per side."""

    def __init__(self, urdf: str = config.URDF_PATH):
        root = ET.parse(urdf).getroot()
        self.present = _has_fingers(root)
        self.limits: Dict[str, tuple] = {}             # driven joint -> (lower, upper), rad
        self.mimic: Dict[str, tuple] = {}              # follower -> (driver, multiplier, offset)
        self.links: Dict[str, List[str]] = {s: [] for s in config.SIDES}   # hand links (incl. the base)
        self._idx: Dict[int, Dict[str, int]] = {}      # id(model) -> joint name -> idx_q
        if not self.present:
            return
        joints = {j.get("name"): j for j in root.findall("joint")}
        for s in config.SIDES:
            for d in DRIVEN:
                lim = joints[joint_name(s, d)].find("limit")
                self.limits[joint_name(s, d)] = (float(lim.get("lower")), float(lim.get("upper")))
        for n, j in joints.items():
            m = j.find("mimic")
            if m is not None and m.get("joint") in self.limits:
                self.mimic[n] = (m.get("joint"), float(m.get("multiplier", 1.0)), float(m.get("offset", 0.0)))
        children = _children(root)
        for s in config.SIDES:
            self.links[s] = _subtree(children, WRIST_LINK.format(side=s))

    @property
    def names(self) -> List[str]:
        """Every finger joint: driven first, then the mimic followers."""
        return list(self.limits) + list(self.mimic)

    def driven(self, side: str, value: float) -> Dict[str, float]:
        """The six driven joint angles (rad) of one hand for an open fraction 0..1 (clipped)."""
        if not self.present:
            return {}
        out = {}
        for d, reg in zip(DRIVEN, hand_driver.angles_for(value)):
            n = joint_name(side, d)
            lo, hi = self.limits[n]
            out[n] = lo + (1.0 - reg / config.INSPIRE_OPEN_VALUE) * (hi - lo)
        return out

    def angles(self, side: str, value: float) -> Dict[str, float]:
        """All twelve finger joint angles (rad) of one hand: the driven ones and their mimic followers."""
        out = self.driven(side, value)
        for n, (drv, mul, off) in self.mimic.items():
            if drv in out:
                out[n] = mul * out[drv] + off
        return out

    def fill(self, model: pin.Model, q: np.ndarray, hands: Optional[Dict[str, float]] = None) -> np.ndarray:
        """Write the finger angles for `hands` ({side: 0..1}; a missing side or None = open) into the
        full configuration q of `model` (in place; returned for convenience)."""
        if not self.present:
            return q
        idx = self._idx.get(id(model))
        if idx is None:
            idx = self._idx[id(model)] = {n: model.joints[model.getJointId(n)].idx_q for n in self.names}
        hands = hands or {}
        for s in config.SIDES:
            for n, v in self.angles(s, hands.get(s, 1.0)).items():
                q[idx[n]] = v
        return q


def load_model(urdf: str = config.URDF_PATH, mass: Optional[float] = None) -> pin.Model:
    """Pinocchio model of `urdf`; with Inspire hands, each hand's links (base + fingers) scaled to weigh
    `mass` kg (default config.HAND_MASS_KG): masses and inertia tensors times one factor per hand, centres
    of mass kept. A URDF without finger joints loads unchanged."""
    tree = ET.parse(urdf)
    root = tree.getroot()
    if not _has_fingers(root):
        return pin.buildModelFromUrdf(urdf)
    mass = config.HAND_MASS_KG if mass is None else float(mass)
    links = {l.get("name"): l for l in root.findall("link")}
    children = _children(root)
    for s in config.SIDES:
        inertials = [links[n].find("inertial") for n in _subtree(children, WRIST_LINK.format(side=s))]
        inertials = [i for i in inertials if i is not None and i.find("mass") is not None]
        total = sum(float(i.find("mass").get("value")) for i in inertials)
        k = mass / total
        for i in inertials:
            m = i.find("mass")
            m.set("value", repr(float(m.get("value")) * k))
            it = i.find("inertia")
            if it is not None:
                for a in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz"):
                    if it.get(a) is not None:
                        it.set(a, repr(float(it.get(a)) * k))
    return pin.buildModelFromXML(ET.tostring(root, encoding="unicode"))
