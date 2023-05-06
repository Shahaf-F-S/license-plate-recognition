# __init__.py

import os
from pathlib import Path

__all__ = [
    "find_possible_plates",
    "write_plate",
    "non_thread_visualization",
    "visualize_results",
    "read_image_file",
    "read_license_plates",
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
from lpr.process.image import save_image_file, read_image_file