# Plates_Detection.py

import math  # importing the LPR math
# imports the computer vision modules
import numpy as np  # importing the LPR numpy and uses its function by the name 'np'
import cv2  # importing the LPR cv2
# importing the python script in the project as modules
from ..preprocess import Preprocess  # importing the Preprocess python script in the project as a LPR
from ..chars import Chars_Detection, PossibleChar  # importing the DetectChars python script in the project as a LPR
from ..plates import PossiblePlate  # importing the PossiblePlate python script in the project as a LPR

def detect_plates_in_scene(origin_img: np.array) -> list:  # takes the original image
    """
    Operates the preprocessing of the image before the search for the lp

    :param origin_img: The original image object.
    """

    possible_plates_lst = []  # this will be the return value

    height, width, channels_num = origin_img.shape  # defines the shape parameters for the image

    img_thresh_scene = np.zeros((height, width, 1), np.uint8)  # defines the image thresh
    img_contours = np.zeros((height, width, 3), np.uint8)  # defines the image contours

    cv2.destroyAllWindows()  # destroys all windows

    # preprocess to get grayscale and threshold images
    img_thresh_scene = Preprocess.preprocess(origin_img)

    # find all possible chars in the scene, this function first finds all contours, then only includes contours
    possible_chars_in_scene_lst = find_possible_chars_in_scene(img_thresh_scene)

    # in the next steps each group of matching chars will attempt to be recognized as a plate
    matching_chars_in_scene_lists_lst = Chars_Detection.matching_chars_lists_lst(
        possible_chars_in_scene_lst
    )

    for matching_chars_lst in matching_chars_in_scene_lists_lst:  # for each group of matching chars
        possible_plate = extract_plate(origin_img, matching_chars_lst)  # attempt to extract plate

        if possible_plate.img_plate is not None:  # if plate was found
            possible_plates_lst.append(possible_plate)  # add to list of possible plates
        # end if
    # end for

    return possible_plates_lst  # returns the list of possible plates
# end detect_plates_in_scene

def find_possible_chars_in_scene(img_thresh: np.array) -> list:
    """
    Operates the preprocessing of the image before the search for the lp

    :param img_thresh: The thresh image object.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    possible_chars_lst = []  # this will be the return value

    possible_chars_num = 0  # defines a variable to count the possible chars

    img_thresh_copy = img_thresh.copy()  # defines a copy of the image as threshed

    # find all contours
    contours, npa_hierarchy = cv2.findContours(img_thresh_copy, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    height, width = img_thresh.shape  # defines the shape of the threshed image

    img_contours = np.zeros((height, width, 3), np.uint8)  # defines the image contours

    for i in range(0, len(contours)):  # for each contour:
        possible_char = PossibleChar(contours[i])  # gets the possible char

        if Chars_Detection.check_possible_char(possible_char):  # if contour is a possible char:
            possible_chars_num += 1  # increment count of possible chars

            possible_chars_lst.append(possible_char)  # and add to list of possible chars
        # end if
    # end for

    return possible_chars_lst  # returns the list of possible chars found on the possible found plate
# end find_possible_chars_in_scene

def extract_plate(origin_img: np.array, matching_chars_lst: list) -> list:
    """
    Operates the preprocessing of the image before the search for the lp

    :param origin_img: The original image object.
    :param matching_chars_lst: The chars list.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    possible_plate = PossiblePlate()  # this will be the return value

    # sort chars from left to right based on x position
    matching_chars_lst.sort(key=lambda matchingChar: matchingChar.center_x)

    # calculate the center point of the plate
    plate_center_x = (
        matching_chars_lst[0].center_x +
        matching_chars_lst[len(matching_chars_lst) - 1].center_x
    ) / 2.0
    # calculate the center point of the plate
    plate_center_y = (
        matching_chars_lst[0].center_y +
        matching_chars_lst[len(matching_chars_lst) - 1].center_y
    ) / 2.0

    pt_plate_center = (plate_center_x, plate_center_y)  # defines the dimensions

    # calculates the plate's width and height
    plate_width = int(
        (
            matching_chars_lst[len(matching_chars_lst) - 1].bounding_rect_x +
            matching_chars_lst[
                len(matching_chars_lst) - 1
            ].bounding_rect_width - matching_chars_lst[0].bounding_rect_x
        ) * 1.3
    )

    total_char_heights = 0  # defines a counter of the heights chars

    for matching_char in matching_chars_lst:  # for every matched char in the list:
        total_char_heights = total_char_heights + matching_char.bounding_rect_height
    # end for

    flt_average_char_height = total_char_heights / len(matching_chars_lst)  # defines the average height of the chars
    int_plate_height = int(flt_average_char_height * 1.5)  # defines the height of the plate

    # calculates correction angle of plate region
    flt_opposite = matching_chars_lst[len(matching_chars_lst) - 1].center_y - \
                   matching_chars_lst[0].center_y
    # calculates correction angle of plate region
    flt_hypotenuse = Chars_Detection.distance_between_chars(
        matching_chars_lst[0], matching_chars_lst[len(matching_chars_lst) - 1]
    )

    # calculates the angle correction for the plate in radians
    flt_correction_angle_in_rad = math.asin(flt_opposite / flt_hypotenuse)
    # calculates the plate angle correction in degrees
    flt_correction_angle_in_deg = flt_correction_angle_in_rad * (180.0 / math.pi)

    # pack plate region center point, width and height, and correction angle into rotated rect member variable of plate
    possible_plate.rr_location_of_plate_in_scene = (
        tuple(pt_plate_center), (plate_width, int_plate_height),
        flt_correction_angle_in_deg
    )

    # final steps are to perform the actual rotation get the rotation matrix for our calculated correction angle
    rotation_matrix = cv2.getRotationMatrix2D(
        tuple(pt_plate_center), flt_correction_angle_in_deg, 1.0
    )
    height, width, num_channels = origin_img.shape  # unpack original image width and height

    img_rotated = cv2.warpAffine(origin_img, rotation_matrix, (width, height))  # rotate the entire image
    img_cropped = cv2.getRectSubPix(
        img_rotated, (plate_width, int_plate_height), tuple(pt_plate_center)
    )

    possible_plate.img_plate = img_cropped  # defines the plate on the image for the plate object

    return possible_plate  # returns the possible plate
# end extract_plate