# __init__.py

import os
from pathlib import Path

__all__ = [
    "initialized",
    "model",
    "initialize_lpr_model",
    "get_plates_from_image",
    "write_results_on_image",
    "non_thread_visualization",
    "visualize_results",
    "configure_image_file_data",
    "read_image_file",
    "read_license_plates",
    "visualized_plate_from_image",
    "save_image_file",
    "LicencePlate",
    "LicencePlates",
    "LPR"
]

from lpr.base import validate_requirement, dependencies

dependencies_path = dependencies()

if os.path.exists(dependencies_path):
    for source_file in os.listdir(dependencies_path):
        validate_requirement(
            source_file.replace("-", "_")[:source_file.rfind("-")],
            str(Path(dependencies_path) / Path(source_file)).replace(os.getcwd(), "")[1:]
        )
    # end for
# end if

from lpr.lpr import *