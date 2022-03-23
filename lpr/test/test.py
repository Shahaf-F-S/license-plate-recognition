# test.py

import numpy as np  # imports the data module
# imports the program module
from lpr.License_Plate_Recognition import LPR  # imports the function to get the license plate

def main(
        image_file: str = None, image: np.ndarray = None, show: bool = True,
        delay_interval: int = 0, saving_file: str = False
) -> str:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param image_file: The file to read the image data from.
    :param delay_interval: The amount of seconds to keep the window on the screen.
    :param saving_file: The value to save the image ina file and the file path
    :param show: The vale to show the image results.

    :return: The image object.
    """

    # creates the lpr object to run the lpr
    lpr_record = LPR(
        image_file=image_file, delay_interval=delay_interval, saving_file=saving_file
    )

    # calls the method to read the license plate
    license_plate = lpr_record.read_lp_from_image()

    if show:  # if the value is to show the results:
        # calls the method to show the results
        lpr_record.visualize_results(saving_file=saving_file)

    elif save and not show:  # if the value is to save the results:
        lpr_record.save_visualize_results()  # calls the method to save the results
    # end if

    return license_plate  # returns the license plate
# end main