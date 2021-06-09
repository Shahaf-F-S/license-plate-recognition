# __init__.py

# imports the function to get the license plate
from .lpr import (
    initialize_lpr_model, read_image_file, read_lp_from_image, read_lp_from_file, LPR,
    visualize_results, visualized_lpr_from_image, visualized_lpr_from_file, model, license_plate_recognition
)