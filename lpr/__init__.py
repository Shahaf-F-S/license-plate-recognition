# __init__.py

from ctypes import windll  # imports the system module

windll.user32.ShowWindow(windll.kernel32.GetConsoleWindow(), False)  # calls the function to hide the console window
windll.shcore.SetProcessDpiAwareness(True)  # improves the resolution

# imports the function to get the license plate
from .License_Plate_Recognition import (
    initialize_lpr_model, read_image_file, read_lp_from_image, read_lp_from_file, LPR, process_visualized_results,
    visualize_results, visualized_lpr_from_image, visualized_lpr_from_file, model, license_plate_recognition
)