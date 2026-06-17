import mujoco
import numpy as np
import cv2
import os

os.environ['MUJOCO_GL'] = 'egl'

OUTPUT_DIR = "demo_data/screwdriver"
os.makedirs(f"{OUTPUT_DIR}/rgb",   exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/depth", exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/masks", exist_ok=True)

XML = """
<mujoco model="screwdriver_scene">
  <compiler meshdir="demo_data/screwdriver/mesh"/>
  <asset>
    <mesh name="screwdriver" file="screwdriver_scaled.obj" scale="1 1 1"/>
    <texture name="table_tex" type="2d" builtin="checker"
             rgb1=".8 .7 .6" rgb2=".6 .5 .4" width="100" height="100"/>
    <material name="table_mat" texture="table_tex" texrepeat="4 4"/>
    <material name="obj_mat" rgba="0.6 0.3 0.1 1"/>
  </asset>
  <worldbody>
    <light pos="0 0 1.0" dir="0 0 -1" diffuse=".9 .9 .9"/>
    <light pos="0.5 0.5 0.8" dir="-0.3 -0.3 -1" diffuse=".5 .5 .5"/>
    <body name="table" pos="0 0 0">
      <geom type="box" size="0.4 0.4 0.02" pos="0 0 0.38" material="table_mat"/>
    </body>
    <body name="screwdriver" pos="0 0 0.42">
      <joint name="obj_spin" type="hinge" axis="0 0 1" pos="0 0 0"/>
      <geom type="mesh" mesh="screwdriver" material="obj_mat" name="screwdriver"/>
    </body>
    <camera name="cam" pos="0.0 -0.27 0.59" xyaxes="1 0 0 0 0.6 0.8"/>
  </worldbody>
</mujoco>
"""

W, H = 640, 480
model    = mujoco.MjModel.from_xml_string(XML)
data     = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=H, width=W)

fovy = model.cam_fovy[0]
fy   = (H / 2.0) / np.tan(np.deg2rad(fovy / 2.0))
fx   = fy
cx, cy = W / 2.0, H / 2.0

np.savetxt(f"{OUTPUT_DIR}/cam_K.txt",
           np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]), fmt="%.4f")
print(f"Camera intrinsics: fx={fx:.1f} fy={fy:.1f}")

joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "obj_spin")
n_frames = 200

for i in range(n_frames):
    angle = 2 * np.pi * i / n_frames
    data.qpos[joint_id] = angle
    mujoco.mj_forward(model, data)

    # RGB
    renderer.disable_depth_rendering()
    renderer.update_scene(data, camera="cam")
    rgb = renderer.render()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.imwrite(f"{OUTPUT_DIR}/rgb/{i:06d}.png", bgr)

    # Depth
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="cam")
    depth_m  = renderer.render()
    depth_mm = (depth_m * 1000).astype(np.uint16)
    cv2.imwrite(f"{OUTPUT_DIR}/depth/{i:06d}.png", depth_mm)

    # Mask frame 0
    if i == 0:
        print(f"Depth range: {depth_m.min():.3f} to {depth_m.max():.3f} m")
        # Object is closer than table background
        renderer.enable_segmentation_rendering()
        renderer.update_scene(data, camera="cam")
        seg = renderer.render()
        renderer.disable_segmentation_rendering()
        screwdriver_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "screwdriver")
        mask = (seg[:, :, 0] == screwdriver_geom_id).astype(np.uint8) * 255
        kernel = np.ones((5,5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        cv2.imwrite(f"{OUTPUT_DIR}/masks/{i:06d}.png", mask)
        print(f"Mask pixels: {(mask>0).sum()}")

    if i % 20 == 0:
        print(f"Frame {i}/{n_frames}")

print("Done!")
