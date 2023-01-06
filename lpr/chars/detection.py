# detection.py

from typing import Optional, List, Tuple
import math
import os

import cv2
import numpy as np

from lpr.preprocess import Preprocess
from lpr.chars import PossibleChar
from lpr.definition import AreasDimensions, Colors
from lpr.plates import PossiblePlate
from lpr.base import dataset, root

k_nearest = cv2.ml.KNearest_create()

__all__ = [
    "load_model",
    "detect_chars_in_plates",
    "check_possible_char",
    "matching_chars_lists_lst",
    "distance_between_chars"
]

def load_model(
        flattened: Optional[str] = None, classifications: Optional[str] = None
) -> cv2.ml.KNearest:
    """
    Loads the training data.

    :param flattened: The file for the images' data.
    :param classifications: The file for the classifications' data.

    :return: The k nearest neighbour model.
    """

    location = dataset()

    location = location.replace(os.path.split(root())[0] + "\\", "")

    if (flattened is None) or (not os.path.exists(flattened)):
        flattened = f"{location}\\flattened_images.txt"
    # end if

    if (classifications is None) or (not os.path.exists(classifications)):
        classifications = f"{location}\\classifications.txt"
    # end if

    npa_classifications = Preprocess.load_file(file=classifications)
    npa_flattened_images = Preprocess.load_file(file=flattened)

    npa_classifications = npa_classifications.reshape(
        (npa_classifications.size, 1)
    )

    k_nearest.setDefaultK(1)
    k_nearest.train(
        npa_flattened_images, cv2.ml.ROW_SAMPLE,
        npa_classifications
    )

    return k_nearest
# end load_model

def detect_chars_in_plates(possible_plates: List[PossiblePlate]) -> List[PossiblePlate]:
    """
    operates the chars' detection on the found license plates

    :param possible_plates: The possible plates list.

    :return: possible_plates_lst: The possible plates list.
    """

    for possible_plate in possible_plates:
        possible_plate.thresh = Preprocess.preprocess(
            possible_plate.plate
        )

        possible_plate.thresh = cv2.resize(
            possible_plate.thresh, (0, 0), fx=1.6, fy=1.6
        )
        threshold_value, possible_plate.thresh = cv2.threshold(
            possible_plate.thresh, 0.0, 255.0,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )

        possible_chars_in_plate_lst = find_possible_chars_in_plate(
            possible_plate.thresh
        )
        matching_chars_in_plates_container = matching_chars_lists_lst(
            possible_chars_in_plate_lst
        )

        if len(matching_chars_in_plates_container) == 0:
            possible_plate.chars = ""

            continue
        # end if

        for i in range(0, len(matching_chars_in_plates_container)):
            matching_chars_in_plates_container[i].sort(
                key=lambda matching_char: matching_char.center_x
            )
            matching_chars_in_plates_container[i] = remove_inner_overlapping_chars(
                matching_chars_in_plates_container[i]
            )
        # end for

        longest_chars_list_len = 0
        i = 0

        for i in range(0, len(matching_chars_in_plates_container)):
            if len(matching_chars_in_plates_container[i]) > longest_chars_list_len:
                longest_chars_list_len = len(matching_chars_in_plates_container[i])
            # end if
        # end for

        longest_matching_chars_in_plates = matching_chars_in_plates_container[i]

        possible_plate.chars = recognize_chars_in_plate(
            possible_plate.thresh, longest_matching_chars_in_plates
        )
    # end for

    return possible_plates
# end detect_chars_in_plates

def find_possible_chars_in_plate(image: np.array) -> List[PossibleChar]:
    """
    Operates the preprocessing of the image before the search for the lp

    :param image: The thresh image object.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    possible_chars_lst = []

    contours, npa_hierarchy = cv2.findContours(
        image.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in contours:
        possible_char = PossibleChar(contour)

        if check_possible_char(possible_char):
            possible_chars_lst.append(possible_char)
        # end if
    # end if

    return possible_chars_lst
# end find_possible_chars_in_plate

def check_possible_char(possible_char: PossibleChar) -> bool:
    """
    Operates the preprocessing of the image before the search for the lp

    :param possible_char: The possible char.

    :returns: The value to set the char as valid.
    """

    return (
        possible_char.bounding_rect_area > AreasDimensions.MIN_PIXEL_AREA and
        possible_char.bounding_rect_width > AreasDimensions.MIN_PIXEL_WIDTH and
        possible_char.bounding_rect_height > AreasDimensions.MIN_PIXEL_HEIGHT and
        (
            AreasDimensions.MIN_ASPECT_RATIO <
            possible_char.aspect_ratio <
            AreasDimensions.MAX_ASPECT_RATIO
        )
    )
# end check_if_possible_char

def matching_chars_lists_lst(possible_chars: List[PossibleChar]) -> List[List[PossibleChar]]:
    """
    Natches the chars list in the list.

    :param possible_chars: The possible list of chars.

    :return: The processed list of chars.
    """

    matching_chars_container = []

    for possible_char in possible_chars:
        matching_chars = matching_possible_chars(
            possible_char, possible_chars
        )

        matching_chars.append(possible_char)

        if (
            len(matching_chars) <
            AreasDimensions.MIN_NUMBER_OF_MATCHING_CHARS
        ):
            continue
        # end if

        matching_chars_container.append(matching_chars)
        possible_chars_current_removed = list(
            set(possible_chars) - set(matching_chars)
        )
        recursive_matching_chars_container = matching_chars_lists_lst(
            possible_chars_current_removed
        )

        for recursive_matching_chars in recursive_matching_chars_container:
            matching_chars_container.append(recursive_matching_chars)
        # end for

        break
    # end for

    return matching_chars_container
# end find_list_of_lists_of_matching_chars

def matching_possible_chars(
        possible_char: PossibleChar, possible_chars: List[PossibleChar]
) -> List[PossibleChar]:
    """
    Operates the preprocessing of the image before the search for the lp

    :param possible_char: The possible char.
    :param possible_chars: The possible list of chars.

    :returns: The value to set the char as valid.
    """

    matching_chars = []

    for possible_matching_char in possible_chars:
        if possible_matching_char == possible_char:
            continue
        # end if

        chars_dis_flt = distance_between_chars(
            possible_char, possible_matching_char
        )
        chars_angle_flt = angle_between_chars(
            possible_char, possible_matching_char
        )

        area_change = float(
            abs(
                possible_matching_char.bounding_rect_area -
                possible_char.bounding_rect_area
            )
        ) / float(possible_char.bounding_rect_area)
        width_change = float(
            abs(
                possible_matching_char.bounding_rect_width -
                possible_char.bounding_rect_width
            )
        ) / float(possible_char.bounding_rect_width)
        height_change = float(
            abs(
                possible_matching_char.bounding_rect_height -
                possible_char.bounding_rect_height
            )
        ) / float(possible_char.bounding_rect_height)

        if (
            chars_dis_flt < (
                possible_char.diagonal_size *
                AreasDimensions.MAX_DIAG_SIZE_MULTIPLE_AWAY
            ) and
            chars_angle_flt < AreasDimensions.MAX_ANGLE_BETWEEN_CHARS and
            area_change < AreasDimensions.MAX_CHANGE_IN_AREA and
            width_change < AreasDimensions.MAX_CHANGE_IN_WIDTH and
            height_change < AreasDimensions.MAX_CHANGE_IN_HEIGHT
        ):

            matching_chars.append(possible_matching_char)
        # end if
    # end for

    return matching_chars  # return result
# end find_list_of_matching_chars

def distance_between_chars(first_char: PossibleChar, second_char: PossibleChar) -> float:
    """
    Uses Pythagorean theorem to calculate distance between two chars

    :param first_char: The fist char.
    :param second_char: The second Char.

    :return: The distance between the chars.
    """

    x = abs(first_char.center_x - second_char.center_x)
    y = abs(first_char.center_y - second_char.center_y)

    return math.sqrt((x ** 2) + (y ** 2))
# end distance_between_chars

def angle_between_chars(first_char: PossibleChar, second_char: PossibleChar) -> float:
    """
    Uses Pythagorean theorem to calculate distance between two chars

    :param first_char: The fist char.
    :param second_char: The second Char.

    :return: The distance between the chars.
    """

    adjustment = float(abs(first_char.center_x - second_char.center_x))

    if adjustment != 0.0:
        rad_angle = math.atan(
            float(abs(first_char.center_y - second_char.center_y)) / adjustment
        )

    else:
        rad_angle = 1.5708
    # end if

    return rad_angle * (180.0 / math.pi)
# end angle_between_chars

def remove_inner_overlapping_chars(matching_chars: List[PossibleChar]) -> List[PossibleChar]:
    """
    Removes the inner overlapping of the char.

    :param matching_chars: The list of matching chars.

    :return: The list of matching chars.
    """

    matching_chars_inner_removed = list(matching_chars)

    for current_char in matching_chars:
        for other_char in matching_chars:
            if current_char != other_char:
                if (
                    distance_between_chars(current_char, other_char) <
                    (
                        current_char.diagonal_size *
                        AreasDimensions.MIN_DIAG_SIZE_MULTIPLE_AWAY
                    )
                ):
                    if current_char.bounding_rect_area < other_char.bounding_rect_area:
                        if current_char in matching_chars_inner_removed:
                            matching_chars_inner_removed.remove(current_char)
                        # end if

                    else:
                        if other_char in matching_chars_inner_removed:
                            matching_chars_inner_removed.remove(other_char)
                        # end if
                    # end if
                # end if
            # end if
        # end for
    # end for

    return matching_chars_inner_removed
# end remove_inner_overlapping_chars

def recognize_chars_in_plate(
        image: np.array, matching_chars: List[PossibleChar],
        color: Optional[Tuple[int, int, int]] = Colors.GREEN
) -> str:
    """
    Recognizes the chars in the plate

    :param matching_chars: The list of matching chars.
    :param image: The thresh image object.
    :param color: The color to write the license plate in.

    :return: The list of matching chars.
    """

    chars = ""

    height, width = image.shape

    img_thresh_color = np.zeros((height, width, 3), np.uint8)

    matching_chars.sort(key=lambda matching_char: matching_char.center_x)

    cv2.cvtColor(image, cv2.COLOR_GRAY2BGR, img_thresh_color)

    for current_char in matching_chars:
        pt1 = (current_char.bounding_rect_x, current_char.bounding_rect_y)
        pt2 = (
            (current_char.bounding_rect_x + current_char.bounding_rect_width),
            (current_char.bounding_rect_y + current_char.bounding_rect_height)
        )

        cv2.rectangle(img_thresh_color, pt1, pt2, color, 2)

        img_roi = image[
            current_char.bounding_rect_y: (
                current_char.bounding_rect_y +
                current_char.bounding_rect_height
            ),
            current_char.bounding_rect_x: (
                current_char.bounding_rect_x +
                current_char.bounding_rect_width
            )
        ]

        img_roi_resized = cv2.resize(
            img_roi, (
                AreasDimensions.RESIZED_CHAR_IMAGE_WIDTH,
                AreasDimensions.RESIZED_CHAR_IMAGE_HEIGHT
            )
        )

        npa_roi_resized = img_roi_resized.reshape(
            (
                1, AreasDimensions.RESIZED_CHAR_IMAGE_WIDTH *
                AreasDimensions.RESIZED_CHAR_IMAGE_HEIGHT
            )
        )

        npa_roi_resized = np.float32(npa_roi_resized)

        _, npa_results, neigh_resp, dists = k_nearest.findNearest(
            npa_roi_resized, k=1
        )

        chars += str(chr(int(npa_results[0][0])))
    # end for

    return chars
# end recognize_chars_in_plate