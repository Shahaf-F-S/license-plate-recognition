# detection.py

import math
from typing import List

import numpy as np
import cv2

from lpr.preprocess import Preprocess
from lpr.chars import detection, PossibleChar
from lpr.plates import PossiblePlate

__all__ = [
    "detect_plates_in_scene"
]

def detect_plates_in_scene(image: np.array) -> List[PossiblePlate]:
    """
    Operates the preprocessing of the image before the search for the lp

    :param image: The original image object.
    """

    possible_plates = []

    cv2.destroyAllWindows()

    img_thresh_scene = Preprocess.preprocess(image)

    possible_chars = find_possible_chars_in_scene(img_thresh_scene)

    matching_chars_container = detection.matching_chars_lists_lst(
        possible_chars
    )

    for matching_chars in matching_chars_container:
        possible_plate = extract_plate(image, matching_chars)

        if possible_plate.plate is not None:
            possible_plates.append(possible_plate)
        # end if
    # end for

    return possible_plates
# end detect_plates_in_scene

def find_possible_chars_in_scene(image: np.array) -> List[PossibleChar]:
    """
    Operates the preprocessing of the image before the search for the lp

    :param image: The thresh image object.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    possible_chars = []

    possible_chars_count = 0

    contours, npa_hierarchy = cv2.findContours(
        image.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    for i in range(0, len(contours)):
        possible_char = PossibleChar(contours[i])

        if detection.check_possible_char(possible_char):
            possible_chars_count += 1

            possible_chars.append(possible_char)
        # end if
    # end for

    return possible_chars
# end find_possible_chars_in_scene

# noinspection PyShadowingNames
def extract_plate(image: np.array, matching_chars: List[PossibleChar]) -> PossiblePlate:
    """
    Operates the preprocessing of the image before the search for the lp

    :param image: The original image object.
    :param matching_chars: The chars list.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    matching_chars.sort(
        key=lambda matching_char: matching_char.center_x
    )

    plate_center_x = (
        matching_chars[0].center_x +
        matching_chars[len(matching_chars) - 1].center_x
    ) / 2.0
    plate_center_y = (
        matching_chars[0].center_y +
        matching_chars[len(matching_chars) - 1].center_y
    ) / 2.0

    pt_plate_center = (plate_center_x, plate_center_y)

    plate_width = int(
        (
            matching_chars[len(matching_chars) - 1].bounding_rect_x +
            matching_chars[len(matching_chars) - 1].bounding_rect_width -
            matching_chars[0].bounding_rect_x
        ) * 1.3
    )

    total_char_heights = 0

    for matching_char in matching_chars:
        total_char_heights = (
            total_char_heights + matching_char.bounding_rect_height
        )
    # end for

    average_char_height = total_char_heights / len(matching_chars)
    plate_height = int(average_char_height * 1.5)

    opposite = (
        matching_chars[len(matching_chars) - 1].center_y -
        matching_chars[0].center_y
    )
    hypotenuse = detection.distance_between_chars(
        matching_chars[0], matching_chars[len(matching_chars) - 1]
    )

    correction_angle_in_rad = math.asin(opposite / hypotenuse)
    correction_angle_in_deg = correction_angle_in_rad * (180.0 / math.pi)

    location = cv2.boxPoints(
        (
            tuple(pt_plate_center),
            (plate_width, plate_height),
            correction_angle_in_deg
        )
    ).astype(int)

    rotation_matrix = cv2.getRotationMatrix2D(
        tuple(pt_plate_center), correction_angle_in_deg, 1.0
    )
    height, width, num_channels = image.shape

    img_rotated = cv2.warpAffine(image, rotation_matrix, (width, height))
    img_cropped = cv2.getRectSubPix(
        img_rotated, (plate_width, plate_height), tuple(pt_plate_center)
    )

    return PossiblePlate(plate=img_cropped, location=location)
# end extract_plate