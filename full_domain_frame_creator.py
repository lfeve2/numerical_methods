import os
import glob
from paraview.simple import *

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_FOLDER = "plots/frames_lvl3_full_domain/Ga50"
INPUT_FILE_PATTERN = "level3/output/Ga_50/bubble_*.vtu"
# =============================================================================

vtu_files = sorted(glob.glob(INPUT_FILE_PATTERN))
if not vtu_files:
    print(f"Error: No VTU files found matching {INPUT_FILE_PATTERN}")
    exit()

bubble_data = XMLUnstructuredGridReader(FileName=vtu_files)

renderView = GetActiveViewOrCreate("RenderView")
renderView.ViewSize = [800, 800]
renderView.Background = [1.0, 1.0, 1.0]
renderView.OrientationAxesVisibility = 0
renderView.InteractionMode = "2D"

bubble_display = Show(bubble_data, renderView)
bubble_display.Representation = "Surface"
ColorBy(bubble_display, ("CELLS", "f"))
f_LUT = GetColorTransferFunction("f")
f_LUT.ApplyPreset("Cool to Warm", True)
bubble_display.SetScalarBarVisibility(renderView, False)

# Fit the camera exactly to the complete simulation mesh and keep this framing.
renderView.Update()
renderView.ResetCamera()
camera = GetActiveCamera()
xmin, xmax, ymin, ymax, zmin, zmax = bubble_data.GetDataInformation().GetBounds()
domain_size = max(xmax - xmin, ymax - ymin)
if domain_size <= 0:
    raise RuntimeError("The simulation mesh has invalid bounds.")
camera.ParallelProjection = 1
camera.SetFocalPoint((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, 0.0)
camera.SetPosition((xmin + xmax) / 2.0, (ymin + ymax) / 2.0, 1.0)
camera.SetParallelScale(domain_size / 2.0)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
num_steps = len(bubble_data.TimestepValues)
print(f"Exporting {num_steps} full-domain frames to '{OUTPUT_FOLDER}'...")

for i, timestep in enumerate(bubble_data.TimestepValues):
    renderView.ViewTime = timestep
    renderView.Update()

    filename = os.path.join(OUTPUT_FOLDER, f"frame_{i:04d}.png")
    SaveScreenshot(filename, renderView, ImageResolution=[800, 800])

print("Batch export complete.")
