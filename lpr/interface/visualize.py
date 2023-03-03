# visualize.py

import os
import datetime as dt
from typing import Optional, Union, Tuple
import warnings

import numpy as np
import cv2

from lpr.definition import Colors
from lpr.plates import PossiblePlate

__all__ = [
    "write_lp_frame_on_image",
    "write_lp_chars_on_image",
    "create_image_window"
]

def get_scale_percent(scaler: float, origin_width: int) -> float:
    """
    Scales the image window dimensions to fit the screen.

    :param scaler: The value to scale.
    :param origin_width: The original value.

    :return: scale_percent: The scaling value to scale the window size with.
    """

    if origin_width <= 500:
        scaler += 150

    elif 500 < origin_width <= 1000:
        scaler += 70

    elif 1000 < origin_width <= 1800:
        scaler += 75

    elif origin_width > 1800:
        scaler += 50
    # end if

    return scaler
# end get_scale_percent

def create_image_window(
        image: np.array,
        delay: Optional[Union[int, float, dt.timedelta]] = 0,
        destination: Optional[Union[str, bool]] = False
) -> None:
    """
    Creates the image window.

    :param image: The original image object.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path
    """

    if isinstance(delay, dt.timedelta):
        delay = delay.total_seconds()
    # end if

    if destination and os.path.exists(destination):
        cv2.imwrite(destination, image)
    # end in

    orig_height = image.shape[1]
    orig_width = image.shape[0]

    width = int(orig_height * get_scale_percent(0, orig_width) / 100)
    height = int(orig_width * get_scale_percent(0, orig_width) / 100)

    resized = cv2.resize(
        image, (width, height), interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Resized image", resized)
    cv2.moveWindow("Resized image", 650, 75)
    cv2.waitKey(delay * 1000)
# end create_image_window

def write_lp_frame_on_image(
        image: np.array,
        plate: PossiblePlate,
        color: Optional[Tuple[int, int, int]] = Colors.GREEN
) -> np.ndarray:
    """
    Places the text of the found license plate and a rectangle around the detected plate on the image.

    :param image: The original image object.
    :param plate: The plate object to read the data from.
    :param color: The color to write the license plate in.

    :return: Returns the processed image.
    """

    warnings.filterwarnings("ignore")

    p2f_rect_points = cv2.boxPoints(plate.location).astype(int)

    cv2.line(image, tuple(p2f_rect_points[0]), tuple(p2f_rect_points[1]), color, 2)
    cv2.line(image, tuple(p2f_rect_points[1]), tuple(p2f_rect_points[2]), color, 2)
    cv2.line(image, tuple(p2f_rect_points[2]), tuple(p2f_rect_points[3]), color, 2)
    cv2.line(image, tuple(p2f_rect_points[3]), tuple(p2f_rect_points[0]), color, 2)

    return image
# end write_license_plate_result_on_image

def find_center_y_plate_coordinate(
        plate_y_center: int, scene_height: int, plate_height: int
) -> int:
    """
    Finds the coordinates to center the rectangle.

    :param plate_y_center: The dimension of the y plate.
    :param scene_height: The height of the image.
    :param plate_height: The height of the plate.

    :return: Returns the scaling value.
    """

    return (
        int(round(plate_y_center)) +
        (
            (- 1 if plate_y_center >= (scene_height * 0.75) else 1) *
            int(round(plate_height * 1.6))
        )
    )
# end find_center_y_plate_coordinate

def write_lp_chars_on_image(
        image: np.array,
        plate: PossiblePlate,
        color: Optional[Tuple[int, int, int]] = Colors.GREEN
) -> np.ndarray:
    """
    Places the text of the found license plate and a rectangle around the detected plate on the image.

    :param image: The original image object.
    :param plate: The plate object to read the data from.
    :param color: The color to write the license plate in.

    :return: Returns the processed image.
    """

    scene_height, scene_width, scene_num_channels = image.shape
    plate_height, plate_width, plate_num_channels = plate.plate.shape

    font_face = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = float(plate_height) / 30.0
    font_thickness = int(round(font_scale * 1.5))

    text_size_width, text_size_height = cv2.getTextSize(
        plate.chars, font_face, font_scale, font_thickness
    )[0]

    (
        (plate_center_x, plate_center_y),
        (plate_width, plate_height), flt_correction_angle_in_deg
    ) = plate.location

    plate_center_x = int(plate_center_x)
    plate_center_y = int(plate_center_y)
    pt_center_of_text_area_x = int(plate_center_x)

    pt_center_of_text_area_y = find_center_y_plate_coordinate(
        plate_center_y, scene_height, plate_height
    )

    pt_lower_left_text_origin_x = int(pt_center_of_text_area_x - (text_size_width / 2))
    pt_lower_left_text_origin_y = int(pt_center_of_text_area_y + (text_size_height / 2))

    cv2.putText(
        image, plate.chars,
        (pt_lower_left_text_origin_x, pt_lower_left_text_origin_y),
        font_face, font_scale, color, font_thickness
    )

    return image
# end write_license_plate_chars_on_image