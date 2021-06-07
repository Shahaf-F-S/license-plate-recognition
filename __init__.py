# __init__.py

from .test import main as lpr  # imports the function function to run the lpr
# imports the function to get the license plate
from .lpr import (
    initialize_lpr_model, read_image_file, read_lp_from_image, read_lp_from_file,
    visualize_results, visualized_lpr_from_image, visualized_lpr_from_file, model
)