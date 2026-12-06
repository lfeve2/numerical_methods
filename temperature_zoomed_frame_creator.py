import os
import glob
from paraview.simple import *

# =============================================================================
# CONFIGURATION
# =============================================================================
OUTPUT_FOLDER = "plots/temperature_frames_lvl3"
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

# Display temperature while keeping the bubble tracker separate.
temperature_display = Show(bubble_data, renderView)
temperature_display.Representation = "Surface"
ColorBy(temperature_display, ("CELLS", "T"))
t_LUT = GetColorTransferFunction("T")
t_LUT.ApplyPreset("Cool to Warm", True)
temperature_display.SetScalarBarVisibility(renderView, False)

# In Basilisk, f is the liquid fraction, so the bubble is where f <= 0.5.
tracker = Threshold(Input=bubble_data)
tracker.Scalars = ["CELLS", "f"]
tracker.LowerThreshold = 0.0
tracker.UpperThreshold = 0.5
tracker.ThresholdMethod = "Between"
tracker_display = Show(tracker, renderView)
Hide(tracker_display, renderView)

renderView.Update()
camera = GetActiveCamera()
camera.SetParallelScale(3.0)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
num_steps = len(bubble_data.TimestepValues)
print(f"Exporting {num_steps} temperature frames to '{OUTPUT_FOLDER}'...")

for i, timestep in enumerate(bubble_data.TimestepValues):
    renderView.ViewTime = timestep
    renderView.Update()
    tracker.UpdatePipeline(time=timestep)

    xmin, xmax, ymin, ymax, zmin, zmax = tracker.GetDataInformation().GetBounds()
    if xmin <= xmax and ymin <= ymax:
        bubble_center_x = (xmin + xmax) / 2.0
        bubble_center_y = (ymin + ymax) / 2.0
        camera.SetFocalPoint(bubble_center_x, bubble_center_y, 0.0)
        camera.SetPosition(bubble_center_x, bubble_center_y, 10.0)

    filename = os.path.join(OUTPUT_FOLDER, f"frame_{i:04d}.png")
    SaveScreenshot(filename, renderView, ImageResolution=[800, 800])

print("Batch export complete.")
