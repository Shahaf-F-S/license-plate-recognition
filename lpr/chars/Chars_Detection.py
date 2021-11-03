# Chars_Detection.py

import math  # importing the LPR math
import os  # imports the system module
# imports the computer vision modules
import cv2  # importing the cv module
import numpy as np  # importing the LPR numpy and uses its function by the name 'np'
# importing the python script in the project as modules
from ..preprocess import Preprocess   # imports the class to preprocess
from ..chars import PossibleChar  # imports the class to defines a possible char
from ..definition import AreasDimensions, Colors  # imports the module for the distance definitions

k_nearest = cv2.ml.KNearest_create()  # define a variable for a function from the cv2 LPR

def load_train_knn(flattened_imgs_file: str = None, classifications_file: str = None) -> bool:
    """
    Loads the training data.

    :param flattened_imgs_file: The file for the images data.
    :param classifications_file: The file for the classifications data.

    :return: The k nearest neighbour model.
    """

    # gets the full path to the directory
    dir_path = os.path.dirname(os.path.abspath(__file__))
    # gets the directory name
    dir_name = dir_path.split("\\")[-1]
    location = dir_path.replace(dir_name, '')  # gets the program location

    # if the file path was not given:
    if flattened_imgs_file is None or not os.path.exists(flattened_imgs_file):
        # redefines the path
        flattened_imgs_file = f"{location}\\dataset\\flattened_images.txt"
    # end if

    # if the file path was not given:
    if classifications_file is None or not os.path.exists(classifications_file):
        # redefines the path
        classifications_file = f"{location}\\dataset\\classifications.txt"
    # end if

    # checks the classification file
    npa_classifications = Preprocess.load_file(file=classifications_file)
    # checks the flattened images file
    npa_flattened_images = Preprocess.load_file(file=flattened_imgs_file)

    # reshapes numpy array to 1d, necessary to pass to call to train
    npa_classifications = npa_classifications.reshape((npa_classifications.size, 1))

    k_nearest.setDefaultK(1)  # sets default K to 1
    k_nearest.train(npa_flattened_images, cv2.ml.ROW_SAMPLE, npa_classifications)

    return k_nearest  # if we got here training was successful so return true
# end load_knn_data_and_train_knn

def detect_chars_in_plates(possible_plates_lst: list) -> list:
    """
    operates the chars detection on the found license plates

    :param possible_plates_lst: The possible plates list.

    :return: possible_plates_lst: The possible plates list.
    """

    # for each possible plate, this is a big for loop that takes up most of the function
    for possible_plate in possible_plates_lst:
        # calls the method to process the scales of the images
        possible_plate.img_thresh = Preprocess.preprocess(possible_plate.img_plate)

        # increase size of plate image for easier viewing and char detection
        possible_plate.img_thresh = cv2.resize(possible_plate.img_thresh, (0, 0), fx=1.6, fy=1.6)
        # threshold again to eliminate any gray areas
        threshold_value, possible_plate.img_thresh = cv2.threshold(
            possible_plate.img_thresh, 0.0, 255.0, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )

        # find all possible chars in the plate
        possible_chars_in_plate_lst = find_possible_chars_in_plate(possible_plate.img_thresh)
        # given a list of all possible chars, find groups of matching chars within the plate
        matching_chars_in_plate_lists_lst = matching_chars_lists_lst(possible_chars_in_plate_lst)

        # if no groups of matching chars were found in the plate
        if len(matching_chars_in_plate_lists_lst) == 0:
            possible_plate.str_chars = ""  # redefines the string

            continue  # go back to top of for loop
        # end if

        # within each list of matching chars
        for i in range(0, len(matching_chars_in_plate_lists_lst)):
            # sort chars from left to right
            matching_chars_in_plate_lists_lst[i].sort(
                key=lambda matching_char: matching_char.center_x
            )
            # and remove inner overlapping chars
            matching_chars_in_plate_lists_lst[i] = remove_inner_overlapping_chars(
                matching_chars_in_plate_lists_lst[i]
            )
        # end for

        longest_chars_list_len = 0  # defines the default value for the indexes of the chars

        # loop through all the vectors of matching chars, get the index of the one with the most chars
        for i in range(0, len(matching_chars_in_plate_lists_lst)):
            # if there is a new longest char:
            if len(matching_chars_in_plate_lists_lst[i]) > longest_chars_list_len:
                # redefines the longest length
                longest_chars_list_len = len(matching_chars_in_plate_lists_lst[i])
            # end if
        # end for

        # suppose that the longest list of matching chars within the plate is the actual list of chars
        longest_matching_chars_in_plate_lst = matching_chars_in_plate_lists_lst[i]

        # defines the license plate string form the returned value
        possible_plate.str_chars = recognize_chars_in_plate(
            possible_plate.img_thresh, longest_matching_chars_in_plate_lst
        )
    # end of big for loop that takes up most of the function

    return possible_plates_lst  # returns the list of possible plates
# end detect_chars_in_plates

def find_possible_chars_in_plate(img_thresh: np.array) -> list:  # the function takes arguments
    """
    Operates the preprocessing of the image before the search for the lp

    :param img_thresh: The thresh image object.

    :returns possible_chars_lst: The list of possible chars in the license plate.
    """

    possible_chars_lst = []  # defines the list of possible chars found on the detected plate
    contours = []  # defines the contours list

    img_thresh_copy = img_thresh.copy()  # creates  cope of the image and threshes it

    # find all contours in plate
    contours, npaHierarchy = cv2.findContours(img_thresh_copy, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    # a for loop to go through each letter or number in the found chars list for thr fond plate
    for contour in contours:  # for each contour
        possible_char = PossibleChar(contour)  # creates an instance of the possible chars class

        # if contour is a possible char, note this does not compare to other chars yet:
        if check_possible_char(possible_char):  # if the possible char is valid by size and place
            possible_chars_lst.append(possible_char)  # add to list of possible chars
        # end if
    # end if

    return possible_chars_lst  # returns the list of possible chars found in the possible plate
# end find_possible_chars_in_plate

def check_possible_char(possible_char: str) -> bool:  # the function takes the possible char as an argument
    """
    Operates the preprocessing of the image before the search for the lp

    :param possible_char: The possible char.

    :returns: The value to set the char as valid.
    """

    # if the car is valid:
    if (
            possible_char.bounding_rect_area > AreasDimensions.MIN_PIXEL_AREA and
            possible_char.bounding_rect_width > AreasDimensions.MIN_PIXEL_WIDTH and
            possible_char.bounding_rect_height > AreasDimensions.MIN_PIXEL_HEIGHT and
            AreasDimensions.MIN_ASPECT_RATIO < possible_char.aspect_ratio < AreasDimensions.MAX_ASPECT_RATIO
    ):

        return True  # returns the value 'True'

    else:  # if the checks shows that the char is not valid:
        return False  # returns the value 'False'
    # end if
# end check_if_possible_char

def matching_chars_lists_lst(possible_chars_lst: list) -> list:
    """
    Natches the chars list in the list.

    :param possible_chars_lst: The possible list of chars.

    :return: The processed list of chars.
    """

    matching_chars_list_lst = []  # this will be the return value

    # goes through the list of possible chars checks if the char is valid and exists
    for possible_char in possible_chars_lst:  # for each possible char in the one big list of chars
        # find all chars in the big list that match the current char
        matching_chars_lst = matching_chars_list(possible_char, possible_chars_lst)

        matching_chars_lst.append(possible_char)  # also add the current char to current possible list of matching chars

        # if current possible list of matching chars is not long enough to constitute a possible plate
        if len(matching_chars_lst) < AreasDimensions.MIN_NUMBER_OF_MATCHING_CHARS:
            continue  # jump back to the top of the for loop and try again with next char, note that it's not necessary
        # end if

        # if we get here, the current list passed test as a "group" or "cluster" of matching chars
        matching_chars_list_lst.append(matching_chars_lst)  # so add to our list of lists of matching chars

        # remove the current list of matching chars from the big list so we don't use those same chars twice,
        possible_chars_current_removed_lst = list(set(possible_chars_lst) - set(matching_chars_lst))
        # recursive call
        recursive_matching_chars_list_lst = matching_chars_lists_lst(possible_chars_current_removed_lst)

        # for each list of matching chars found by recursive call
        for recursive_list_of_matching_chars in recursive_matching_chars_list_lst:
            # add to our original list of lists of matching chars
            matching_chars_list_lst.append(recursive_list_of_matching_chars)
        # end for

        break  # breaks the for loop
    # end for

    return matching_chars_list_lst  # returns the chars list
# end find_list_of_lists_of_matching_chars

def matching_chars_list(possible_char: str, chars_lst: list) -> list:
    """
    Operates the preprocessing of the image before the search for the lp

    :param possible_char: The possible char.
    :param chars_lst: The possible list of chars.

    :returns: The value to set the char as valid.
    """

    matching_chars_lst = []  # this will be the return value

    for possible_matching_char in chars_lst:  # for each char in big list
        # if the char we attempting to find matches for is the exact same char as the
        if possible_matching_char == possible_char:
            continue  # continues
        # end if

        # calculates the distance of the chars
        chars_dis_flt = distance_between_chars(possible_char, possible_matching_char)
        # calculates the angle of the chars
        chars_angle_flt = angle_between_chars(possible_char, possible_matching_char)

        # calculates the change of dimension
        area_change_flt = float(
            abs(possible_matching_char.bounding_rect_area - possible_char.bounding_rect_area)
        ) / float(possible_char.bounding_rect_area)
        # calculates the change of dimension
        width_change_flt = float(
            abs(possible_matching_char.bounding_rect_width - possible_char.bounding_rect_width)
        ) / float(possible_char.bounding_rect_width)
        # calculates the change of dimension
        height_change_flt = float(
            abs(possible_matching_char.bounding_rect_height - possible_char.bounding_rect_height)
        ) / float(possible_char.bounding_rect_height)

        # check if chars match to each other and are valid for existing chars
        if (
            chars_dis_flt < (
                possible_char.diagonal_size * AreasDimensions.MAX_DIAG_SIZE_MULTIPLE_AWAY
            ) and chars_angle_flt < AreasDimensions.MAX_ANGLE_BETWEEN_CHARS and
            area_change_flt < AreasDimensions.MAX_CHANGE_IN_AREA and
            width_change_flt < AreasDimensions.MAX_CHANGE_IN_WIDTH and
            height_change_flt < AreasDimensions.MAX_CHANGE_IN_HEIGHT
        ):

            # if the chars are a match, add the current char to list of matching chars
            matching_chars_lst.append(possible_matching_char)
        # end if
    # end for

    return matching_chars_lst  # return result
# end find_list_of_matching_chars

def distance_between_chars(first_char: str, second_char: str) -> float:
    """
    Uses Pythagorean theorem to calculate distance between two chars

    :param first_char: The fist char.
    :param second_char: The second Char.

    :return: The distance between the chars.
    """

    x = abs(first_char.center_x - second_char.center_x)  # defines the x point
    y = abs(first_char.center_y - second_char.center_y)  # defines the y point

    return math.sqrt((x ** 2) + (y ** 2))  # returns the distance between the chars
# end distance_between_chars

def angle_between_chars(first_char: str, second_char: str) -> float:
    """
    Uses Pythagorean theorem to calculate distance between two chars

    :param first_char: The fist char.
    :param second_char: The second Char.

    :return: The distance between the chars.
    """

    # makes float values for x and y scales
    adj_flt = float(abs(first_char.center_x - second_char.center_x))
    # makes float values for x and y scales
    opp_flt = float(abs(first_char.center_y - second_char.center_y))

    if adj_flt != 0.0:  # if the distance is 0, to save the program from crushing:
        rad_angle_flt = math.atan(opp_flt / adj_flt)  # if adjacent is not zero, calculate angle

    else:  # if it is not:
        rad_angle_flt = 1.5708  # changes thw angle
    # end if

    deg_angle_flt = rad_angle_flt * (180.0 / math.pi)  # calculate angle in degrees

    return deg_angle_flt  # returns the angle of the chars license plate
# end angle_between_chars

def remove_inner_overlapping_chars(matching_chars_lst: list) -> list:
    """
    Removes the inner overlapping of the char.

    :param matching_chars_lst: The list of matching chars.

    :return: The list of matching chars.
    """

    matching_chars_inner_removed_lst = list(matching_chars_lst)  # this will be the return value

    for current_char in matching_chars_lst:  # checks for correct chars
        for other_char in matching_chars_lst:  # checks for other rel chars
            if current_char != other_char:  # if current char and other char are not the same char:
                # if current char and other char have center points at almost the same location:
                if distance_between_chars(current_char, other_char) < (
                    current_char.diagonal_size * AreasDimensions.MIN_DIAG_SIZE_MULTIPLE_AWAY
                ):
                    # if we get in here we have found overlapping chars
                    if current_char.bounding_rect_area < other_char.bounding_rect_area:
                        # if current char was not already removed on a previous pass:
                        if current_char in matching_chars_inner_removed_lst:
                            # then remove current char
                            matching_chars_inner_removed_lst.remove(current_char)
                        # end if

                    else:  # else if other char is smaller than current char
                        # if other char was not already removed on a previous pass:
                        if other_char in matching_chars_inner_removed_lst:
                            # then remove current char
                            matching_chars_inner_removed_lst.remove(other_char)
                        # end if
                    # end if
                # end if
            # end if
        # end for
    # end for

    return matching_chars_inner_removed_lst  # returns the duplicates removed list of matched chars
# end remove_inner_overlapping_chars

def recognize_chars_in_plate(img_thresh: np.array, matching_chars_lst: list, color=Colors.GREEN) -> str:
    """
    Recognizes the chars in the plate

    :param matching_chars_lst: The list of matching chars.
    :param img_thresh: The thresh image object.
    :param color: The color to write the license plate in.

    :return: The list of matching chars.
    """

    chars_str = ""  # this will be the return value, the chars in the lic plate

    # defines the shape for thresh height and width in the image
    height, width = img_thresh.shape

    # gets the colors of the image
    img_thresh_color = np.zeros((height, width, 3), np.uint8)

    # sort chars from left to right
    matching_chars_lst.sort(key=lambda matching_char: matching_char.center_x)

    # make color version of threshold image so we can draw contours in color on it
    cv2.cvtColor(img_thresh, cv2.COLOR_GRAY2BGR, img_thresh_color)

    # for every correct char in the list of matched chars:
    for current_char in matching_chars_lst:  # for each char in plate
        pt1 = (current_char.bounding_rect_x, current_char.bounding_rect_y)
        pt2 = (
            (current_char.bounding_rect_x + current_char.bounding_rect_width),
            (current_char.bounding_rect_y + current_char.bounding_rect_height)
        )

        # draw green box around the char
        cv2.rectangle(img_thresh_color, pt1, pt2, color, 2)

        # crop char out of threshold image
        img_roi = img_thresh[
            current_char.bounding_rect_y: current_char.bounding_rect_y +
                                          current_char.bounding_rect_height,
            current_char.bounding_rect_x: current_char.bounding_rect_x +
                                          current_char.bounding_rect_width
        ]

        # resize image, this is necessary for char recognition
        img_roi_resized = cv2.resize(
            img_roi, (
                AreasDimensions.RESIZED_CHAR_IMAGE_WIDTH,
                AreasDimensions.RESIZED_CHAR_IMAGE_HEIGHT
            )
        )

        # flatten image into 1d numpy array
        npa_roi_resized = img_roi_resized.reshape(
            (
                1, AreasDimensions.RESIZED_CHAR_IMAGE_WIDTH *
                AreasDimensions.RESIZED_CHAR_IMAGE_HEIGHT
            )
        )

        # convert from 1d numpy array of ints to 1d numpy array of floats
        npa_roi_resized = np.float32(npa_roi_resized)

        # calls the method to find the char
        _, npa_results, neigh_resp, dists = k_nearest.findNearest(npa_roi_resized, k=1)

        chars_str += str(chr(int(npa_results[0][0])))  # append current char to full string
    # end for

    return chars_str  # returns the string of chars found on the license plate
# end recognize_chars_in_plate