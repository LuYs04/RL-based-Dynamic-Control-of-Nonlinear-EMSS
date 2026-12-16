import time
import numpy as np
import scipy.io as sio
from scipy.interpolate import RegularGridInterpolator
import pybullet as p
import pybullet_data

mat_data = sio.loadmat("../2D_look_up_tables/2D_look_up_tables.mat", squeeze_me=True)

delta_grid = mat_data["delta_grid"]          # 1D air-gap grid [m]
current_grid = mat_data["current_grid"]      # 1D coil current grid [A]
Fmag_table = mat_data["Fmag_table"]          # 2D magnetic force table F_mag(delta, i) [N]
psi_table = mat_data["psi_table"]            # 2D flux linkage table Psi(delta, i) [Wb-turns]

R_coil = float(mat_data["coil_resistance"])  # Coil resistance [Ohm]
I_max = float(mat_data["max_current"])       # Maximum coil current [A]
N_turns = 300                                # Number of coil turns

interp_Fmag = RegularGridInterpolator(
    (delta_grid, current_grid),
    Fmag_table,
    bounds_error=False,
    fill_value=None,
)

interp_Psi = RegularGridInterpolator(
    (delta_grid, current_grid),
    psi_table,
    bounds_error=False,
    fill_value=None,
)

r1, r2, r3 = 10.45e-3, 25.40e-3, 27.55e-3
b_ld, b_bs, l_cr = 6.30e-3, 7.30e-3, 29.50e-3
z_pole_face = 0.050

physics_client = p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.setGravity(0, 0, 0)

p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)

p.resetDebugVisualizerCamera(
    cameraDistance=0.11,
    cameraYaw=35,
    cameraPitch=-12,
    cameraTargetPosition=[0, 0, z_pole_face - 0.002],
)

vis_base = p.createVisualShape(p.GEOM_CYLINDER, radius=r3, length=b_bs, rgbaColor=[0.25, 0.28, 0.32, 1.0])
vis_core = p.createVisualShape(p.GEOM_CYLINDER, radius=r1, length=l_cr, rgbaColor=[0.35, 0.38, 0.42, 1.0])
vis_coil = p.createVisualShape(p.GEOM_CYLINDER, radius=r2 * 0.96, length=l_cr * 0.85, rgbaColor=[0.80, 0.45, 0.20, 0.85])
vis_shell = p.createVisualShape(p.GEOM_CYLINDER, radius=r3, length=l_cr, rgbaColor=[0.25, 0.28, 0.32, 0.30])

stator_id = p.createMultiBody(
    baseMass=0,
    baseVisualShapeIndex=vis_base,
    basePosition=[0, 0, z_pole_face + l_cr + b_bs / 2.0],
    linkMasses=[0, 0, 0],
    linkCollisionShapeIndices=[-1, -1, -1],
    linkVisualShapeIndices=[vis_core, vis_coil, vis_shell],
    linkPositions=[
        [0, 0, -(b_bs / 2.0 + l_cr / 2.0)],
        [0, 0, -(b_bs / 2.0 + l_cr / 2.0)],
        [0, 0, -(b_bs / 2.0 + l_cr / 2.0)],
    ],
    linkOrientations=[[0, 0, 0, 1]] * 3,
    linkInertialFramePositions=[[0, 0, 0]] * 3,
    linkInertialFrameOrientations=[[0, 0, 0, 1]] * 3,
    linkParentIndices=[0, 0, 0],
    linkJointTypes=[p.JOINT_FIXED] * 3,
    linkJointAxis=[[0, 0, 1]] * 3,
)

# ==============================================================================
# Manual Initial Values (Purely Static Operating Point)
# ==============================================================================
init_gap_mm = 0.60      # Fixed air gap [mm]
init_current_A = 2.00   # Fixed coil current [A]

vis_load = p.createVisualShape(p.GEOM_CYLINDER, radius=r3, length=b_ld, rgbaColor=[0.15, 0.55, 0.85, 0.95])
load_id = p.createMultiBody(
    baseMass=0,
    baseVisualShapeIndex=vis_load,
    basePosition=[0, 0, z_pole_face - init_gap_mm * 1e-3 - b_ld / 2.0],
)

slider_gap = p.addUserDebugParameter("Air Gap (mm)", 0.10, 2.00, init_gap_mm)
slider_current = p.addUserDebugParameter("Coil Current (A)", 0.0, float(I_max), init_current_A)

force_arrow_id = -1
text_id_1 = -1
text_id_2 = -1

try:
    while p.isConnected():
        delta = p.readUserDebugParameter(slider_gap) * 1e-3
        current = p.readUserDebugParameter(slider_current)

        # Interpolate static magnetic quantities at (delta, current)
        d_clamped = float(np.clip(delta, delta_grid[0], delta_grid[-1]))
        i_clamped = float(np.clip(current, current_grid[0], current_grid[-1]))

        f_mag = float(interp_Fmag([[d_clamped, i_clamped]])[0])
        psi = float(interp_Psi([[d_clamped, i_clamped]])[0])
        phi = psi / N_turns              # Mean magnetic flux [Wb]
        voltage = R_coil * current       # Steady-state DC voltage u = R * i [V]

        # Place the armature at the exact fixed air gap
        z_load_center = z_pole_face - delta - b_ld / 2.0
        p.resetBasePositionAndOrientation(load_id, [0, 0, z_load_center], [0, 0, 0, 1])
        p.stepSimulation()

        # Green arrow showing upward magnetic pulling force F_mag
        arrow_len = min(f_mag * 0.0025, 0.025)
        force_arrow_id = p.addUserDebugLine(
            lineFromXYZ=[0, 0, z_load_center - b_ld / 2.0 - arrow_len],
            lineToXYZ=[0, 0, z_load_center - b_ld / 2.0],
            lineColorRGB=[0.1, 0.8, 0.2],
            lineWidth=4,
            replaceItemUniqueId=force_arrow_id,
        )

        # Two-line HUD telemetry centered above the magnet
        text_id_1 = p.addUserDebugText(
            text=f"[STATIC MEC] Gap: {delta*1e3:.3f} mm | Current i: {current:.2f} A | Voltage u: {voltage:.2f} V",
            textPosition=[-0.036, 0, z_pole_face + l_cr + 0.017],
            textColorRGB=[0.0, 0.35, 0.75],
            textSize=1.05,
            replaceItemUniqueId=text_id_1,
        )
        text_id_2 = p.addUserDebugText(
            text=f"F_mag: {f_mag:.2f} N | Flux Phi: {phi*1e3:.3f} mWb (Psi: {psi:.4f} Wb)",
            textPosition=[-0.036, 0, z_pole_face + l_cr + 0.012],
            textColorRGB=[0.1, 0.1, 0.1],
            textSize=1.05,
            replaceItemUniqueId=text_id_2,
        )

        time.sleep(0.02)

except KeyboardInterrupt:
    pass
finally:
    if p.isConnected():
        p.disconnect()