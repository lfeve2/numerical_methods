import os
import glob
from paraview.simple import *

# =============================================================================
# CONFIGURATION
# =============================================================================
# Set your desired output directory for the generated frames
OUTPUT_FOLDER = "plots/frames_lvl3" 

# Set the path to where Basilisk saves your .vtu files
INPUT_FILE_PATTERN = "level3/output/Ga_50/bubble_*.vtu"
# =============================================================================
vtu_files = sorted(glob.glob(INPUT_FILE_PATTERN))
if not vtu_files:
    print(f"Error: No VTU files found matching {INPUT_FILE_PATTERN}")
    exit()

bubble_data = XMLUnstructuredGridReader(FileName=vtu_files)

renderView = GetActiveViewOrCreate('RenderView')
renderView.ViewSize = [800, 800]
renderView.Background = [1.0, 1.0, 1.0]

# 1. Disable the bottom-left XYZ orientation axis
renderView.OrientationAxesVisibility = 0

bubble_display = Show(bubble_data, renderView)
bubble_display.Representation = 'Surface'
ColorBy(bubble_display, ('CELLS', 'f'))
f_LUT = GetColorTransferFunction('f')
f_LUT.ApplyPreset('Cool to Warm', True)

# 2. Disable the color legend bar for a clean image
bubble_display.SetScalarBarVisibility(renderView, False)

# 3. Track only the cells occupied by the bubble. In the Basilisk output,
# `f` is the liquid fraction, so the bubble corresponds to the low values.
tracker = Threshold(Input=bubble_data)
tracker.Scalars = ['CELLS', 'f']
tracker.LowerThreshold = 0.0
tracker.UpperThreshold = 0.5
tracker.ThresholdMethod = 'Between'
tracker_display = Show(tracker, renderView)
Hide(tracker_display, renderView)

renderView.Update()
renderView.InteractionMode = '2D'
camera = GetActiveCamera()

# Keep the initial zoom and camera orientation, while allowing the focal
# point to move with the bubble.
camera.SetFocalPoint(0.0, 2.5, 0.0)
camera.SetPosition(0.0, 2.5, 10.0)

# SetParallelScale dictates the exact zoom window (smaller number = tighter zoom)
camera.SetParallelScale(3.0) 

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
num_steps = len(bubble_data.TimestepValues)
print(f"Exporting {num_steps} frames to '{OUTPUT_FOLDER}'...")

for i in range(num_steps):
    renderView.ViewTime = bubble_data.TimestepValues[i]
    renderView.Update()
    tracker.UpdatePipeline(time=bubble_data.TimestepValues[i])

    xmin, xmax, ymin, ymax, zmin, zmax = tracker.GetDataInformation().GetBounds()
    if xmin <= xmax and ymin <= ymax:
        bubble_center_x = (xmin + xmax) / 2.0
        bubble_center_y = (ymin + ymax) / 2.0
        camera.SetFocalPoint(bubble_center_x, bubble_center_y, 0.0)
        camera.SetPosition(bubble_center_x, bubble_center_y, 10.0)
    
    filename = os.path.join(OUTPUT_FOLDER, f"frame_{i:04d}.png")
    SaveScreenshot(filename, renderView, ImageResolution=[800, 800])
    
print("Batch export complete.")