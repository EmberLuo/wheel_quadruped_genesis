"""One free-base model for the two engines, compiled from the Go2W URDF."""
import xml.etree.ElementTree as ET

import mujoco

from .paths import ROOT


WHEEL_RADIUS = .086
WHEEL_WIDTH = .052


def wheel_offset(name):
    return .0481 if name[1] == 'L' else -.0481


def robot_xml(cfg, *, ground=False, terrain=None, stairs=None):
    """Preserve URDF axes, joint limits, inertia and rigid attachments.

    The DAE wheel bounds in metres are x,z = +/-0.085964 and
    |y| = 0.02218..0.074. A cylinder avoids a faceted rolling surface
    (and MuJoCo cannot load DAE as a collision mesh).
    """
    urdf = ET.parse(ROOT / cfg["urdf"]).getroot()
    for link in urdf.findall("link"):
        for visual in link.findall("visual"):
            link.remove(visual)
        if link.get("name") in cfg["foot_link"]:
            y = wheel_offset(link.get("name"))
            collision = link.find("collision")
            collision.find("origin").attrib.update(xyz=f"0 {y} 0", rpy="1.57079632679 0 0")
            geometry = collision.find("geometry")
            geometry.clear()
            ET.SubElement(geometry, "cylinder", radius=str(WHEEL_RADIUS), length=str(WHEEL_WIDTH))
    urdf.find("joint[@name='floating_base']").set("type", "floating")
    ET.SubElement(ET.SubElement(urdf, "mujoco"), "compiler", fusestatic="true", inertiafromgeom="false")
    spec = mujoco.MjSpec.from_string(ET.tostring(urdf, encoding="unicode"))
    root = ET.fromstring(spec.to_xml())
    world = root.find("worldbody")
    base = world.find("body[@name='trunk']")
    base.set("name", "base")
    base.set("pos", " ".join(map(str, cfg["base_init_pos"]["urdf"])))
    for joint in world.iter("joint"):
        if joint.get("type") != "free":
            joint.set("armature", str(cfg["armature"]))
            joint.set("damping", str(cfg["damping"]))
    for body in world.iter("body"):
        for geom in body.findall("geom"):
            geom.set("friction", f"{cfg.get('friction', 0.8)} 0.005 0.0001")
            if body.get("name") in cfg["foot_link"]:
                geom.set("rgba", "0.12 0.14 0.18 1")
    if ground:
        ET.SubElement(world, "geom", name="ground", type="plane", size="0 0 0.1",
                      friction=f"{cfg.get('ground_friction', 0.1)} 0.005 0.0001", contype="2", conaffinity="1")
        if stairs is not None:
            for i, (x0, x1, h) in enumerate(stairs.boxes):
                ET.SubElement(world, "geom", name=f"step_{i}", type="box",
                              pos=f"{(x0+x1)/2} {stairs.width/2} {h/2}",
                              size=f"{(x1-x0)/2} {stairs.width/2} {h/2}",
                              friction=world.find("geom[@name='ground']").get("friction"),
                              contype="2", conaffinity="1")
        if terrain is not None:
            field, scale, dz = terrain
            rx, ry = ((n - 1) * scale / 2 for n in field.shape)
            asset = ET.SubElement(root, "asset")
            # Rotate the grid locally so MuJoCo and Genesis split each cell
            # along the same world-space diagonal. The world origin stays put.
            ET.SubElement(asset, "hfield", name="map", nrow=str(field.shape[0]), ncol=str(field.shape[1]),
                          size=f"{ry} {rx} {255 * dz} 0.1")
            ET.SubElement(world, "geom", name="terrain", type="hfield", hfield="map", pos=f"{rx} {ry} 0",
                          quat="1 0 0 1",
                          friction=world.find("geom[@name='ground']").get("friction"), contype="2", conaffinity="1")
        for geom in base.iter("geom"):
            geom.attrib.update(contype="1", conaffinity="2")
        # Match Genesis contact softness, including its two-substep safety
        # floor. Joint limit constraints retain their own solver parameters.
        timeconst = max(.01, 2 * cfg['control_dt'] / cfg['substeps'])
        for geom in world.iter('geom'):
            geom.set('solref', f'{timeconst} 1')
    return ET.tostring(root, encoding="unicode")
