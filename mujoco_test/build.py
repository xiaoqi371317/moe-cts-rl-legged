"""Build an independent, relocatable MuJoCo model from the 0bug URDF."""

import xml.etree.ElementTree as ET
from pathlib import Path

import fast_simplification as fs
import numpy as np

ROOT = Path(__file__).resolve().parent
ASSET = (ROOT if (ROOT / "assets").exists() else ROOT.parent) / "assets/0bug"
sub = ET.SubElement


def reduce_mesh(name):
    dest = ROOT / "meshes" / f"{name}.stl"
    dest.parent.mkdir(exist_ok=True)
    dtype = np.dtype("3f4,(3,3)f4,u2")
    tri = np.fromfile(ASSET / "meshes" / f"{name}.STL", dtype=dtype, offset=84)["f1"]
    vertices, indices = np.unique(tri.reshape(-1, 3), axis=0, return_inverse=True)
    v, f = fs.simplify(
        vertices.astype(float),
        indices.reshape(-1, 3).astype("int32"),
        target_count=72000 if name == "base_link" else 12000,
    )
    data = np.zeros(len(f), dtype=dtype)
    data["f1"] = v[f]
    with dest.open("wb") as stream:
        stream.write(bytes(80) + len(f).to_bytes(4, "little"))
        data.tofile(stream)
    print(name, len(f))
    return "meshes/" + dest.name


def build():
    robot = ET.parse(ASSET / "urdf/0bug.urdf")
    root = ET.fromstring("""<mujoco model="0bug">
    <compiler angle="radian" inertiafromgeom="false"/>
    <option timestep="0.005" integrator="implicitfast" cone="elliptic" iterations="50"/>
    <visual><global offwidth="960" offheight="640"/><headlight ambient=".48 .48 .48" diffuse=".55 .55 .55"/></visual>
    <asset>
    <texture name="floor" type="2d" builtin="checker" rgb1=".23 .32 .39" rgb2=".30 .40 .47" width="512" height="512"/>
    <material name="tiles" texture="floor" texrepeat="1 1" texuniform="true" reflectance=".05"/>
    </asset>
    <worldbody>
    <light pos="0 0 4" dir=".3 .3 -1"/>
    <geom type="plane" size="0 0 .1" material="tiles" contype="1" conaffinity="2" friction="0.9 .005 .0001"/>
    </worldbody>
    <actuator/></mujoco>""")

    def link(parent, name, j=None):
        pos = (
            {"pos": "0 0 .19"}
            if j is None
            else {
                "pos": j.find("origin").get("xyz"),
                "euler": j.find("origin").get("rpy"),
            }
        )
        body = sub(parent, "body", name=name, **pos)
        if j is None:
            sub(body, "freejoint")
        else:
            limits = j.find("limit")
            rng = (
                {}
                if "wheel" in name
                else {
                    "range": limits.get("lower") + " " + limits.get("upper"),
                    "limited": "true",
                }
            )
            sub(
                body, "joint", name=j.get("name"), axis=j.find("axis").get("xyz"), **rng
            )
            sub(
                root.find("actuator"),
                "motor",
                name=j.get("name"),
                joint=j.get("name"),
                ctrllimited="true",
                ctrlrange="-50 50",
            )
        inert = robot.find(f"link[@name='{name}']/inertial")
        tensor = inert.find("inertia")
        # Rounded CAD values violate the principal inertia triangle inequality.
        if "wheel" in name:
            tensor.set("izz", "0.000681")
        sub(
            body,
            "inertial",
            pos=inert.find("origin").get("xyz"),
            mass=inert.find("mass").get("value"),
            fullinertia=" ".join(
                tensor.get(k) for k in ["ixx", "iyy", "izz", "ixy", "ixz", "iyz"]
            ),
        )
        sub(
            root.find("asset"),
            "mesh",
            name=name,
            file=reduce_mesh(name),
            inertia="convex",
        )
        wheel = "wheel" in name
        color = (
            ".08 .10 .14 1"
            if wheel
            else ".98 .43 .09 1"
            if "f1" in name
            else ".62 .72 .82 1"
        )
        sub(
            body,
            "geom",
            type="mesh",
            mesh=name,
            rgba=color,
            contype="0" if wheel else "2",
            conaffinity="0" if wheel else "1",
        )
        if wheel:
            sub(
                body,
                "geom",
                type="cylinder",
                size=".06 .022",
                rgba="0 0 0 0",
                contype="2",
                conaffinity="1",
                friction="1 .005 .0001",
                solref=".01 1",
            )
        for child in sorted(robot.findall("joint"), key=lambda j: j.get("name")):
            if child.find("parent").get("link") == name:
                link(body, child.find("child").get("link"), child)

    link(root.find("worldbody"), "base_link")
    ET.indent(root)
    ET.ElementTree(root).write(ROOT / "robot.xml", encoding="utf-8")


if __name__ == "__main__":
    build()
