# Visualization.py

import os  # imports the system module
import warnings  # imports the LPR to control and disable warnings appearing
# imports the computer vision modules
import numpy as np  # imports the numpy module
import cv2  # importing the LPR cv2
# importing of exclusive modules, files writen specifically for this program
from ..definition import Colors  # imports the exclusive LPR to define colors

def get_scale_percent(scale_percent: float, origin_width: int) -> float:  # the function takes 2 arguments
    """
    Scales the image window dimensions to fit the screen.

    :param scale_percent: The value to scale.
    :param origin_width: The original value.

    :return: scale_percent: The scaling value to scale the window size with.
    """

    if origin_width <= 500:  # if the dimension of the image is less of equals to 500 pixels:
        scale_percent += 150  # adds the matched number to the scale

    elif 500 < origin_width <= 1000:  # if the dimension of the image is less of equals to 1000 pixels:
        scale_percent += 70  # adds the matched number to the scale

    elif 1000 < origin_width <= 1800:  # if the dimension of the image is less of equals to 1800 pixels:
        scale_percent += 75  # adds the matched number to the scale

    elif origin_width > 1800:  # if the dimension of the image is more than 1800 pixels:
        scale_percent += 50  # adds the matched number to the scale
    # end if

    return scale_percent  # returns the value of the scale
# end get_scale_percent

def create_image_window(origin_img: list, delay_interval: int, saving_file=False) -> None:
    """
    Creates the image window.

    :param origin_img: The original image object.
    :param delay_interval: The amount of seconds to keep the window on the screen.
    :param saving_file: The value to save the image ina file and the file path
    """

    if saving_file and os.path.exists(saving_file):  # if the bool value is 'True':
        cv2.imwrite(saving_file, origin_img)  # saves the processed_image
    # end in

    cv2.destroyWindow("Image Original Scene")  # destroys the unscaled window

    orig_height = origin_img.shape[1]  # defines the original dimension
    orig_width = origin_img.shape[0]  # defines the original dimension

    # resizes by the scale of y
    width = int(orig_height * get_scale_percent(0, orig_width) / 40)
    # resizes by the scale of x
    height = int(orig_width * get_scale_percent(0, orig_width) / 40)

    # does the resizing
    resized = cv2.resize(
        origin_img, (width, height), interpolation=cv2.INTER_AREA
    )

    cv2.imshow("Resized image", resized)  # shows the window
    cv2.moveWindow("Resized image", 650, 75)  # opens the window in this point on screen
    cv2.waitKey(delay_interval * 1000)  # hold windows open for 3 seconds and then ends the program
# end create_image_window

def write_lp_frame_on_image(origin_img: list, plate: list, color=Colors.GREEN) -> np.ndarray:
    """
    Places the text of the found license plate and a rectangle around the detected plate om the image.

    :param origin_img: The original image object.
    :param plate: The plate object to read the data from.
    :param color: The color to write the license plate in.

    :return: Returns the processed image.
    """

    warnings.filterwarnings("ignore")  # a statement to disable warnings appearing in the output

    p2f_rect_points = cv2.boxPoints(plate.rr_location_of_plate_in_scene)  # get 4 vertices of rotated rect
    # prints a rectangle on the detected plate
    cv2.line(origin_img, tuple(p2f_rect_points[0]), tuple(p2f_rect_points[1]), color, 2)
    cv2.line(origin_img, tuple(p2f_rect_points[1]), tuple(p2f_rect_points[2]), color, 2)
    cv2.line(origin_img, tuple(p2f_rect_points[2]), tuple(p2f_rect_points[3]), color, 2)
    cv2.line(origin_img, tuple(p2f_rect_points[3]), tuple(p2f_rect_points[0]), color, 2)

    return origin_img  # returns the image object
# end write_license_plate_result_on_image

def find_center_y_plate_coordinate(plate_y_center: int, scene_height: int, plate_height: int) -> int:
    """
    Finds the coordinates to center the rectangle.

    :param plate_y_center: The dimension of the y plate.
    :param scene_height: The height of the image.
    :param plate_height: The height of the plate.

    :return: Returns the scaling value.
    """
    if plate_y_center < (scene_height * 0.75):  # if the license plate is in the upper 3/4 of the image
        # write the chars in below the plate
        return int(round(plate_y_center)) + int(round(plate_height * 1.6))

    else:  # else if the license plate is in the lower 1/4 of the image
        # write the chars in above the plate
        return int(round(plate_y_center)) - int(round(plate_height * 1.6))
    # end if
# end find_center_y_plate_coordinate

def write_lp_chars_on_image(origin_img: list, plate: list, color=Colors.GREEN) -> np.ndarray:
    """
    Places the text of the found license plate and a rectangle around the detected plate om the image.

    :param origin_img: The original image object.
    :param plate: The plate object to read the data from.
    :param color: The color to write the license plate in.

    :return: Returns the processed image.
    """

    # configuration for the height and width of the license plate and numbers
    scene_height, scene_width, scene_num_channels = origin_img.shape
    plate_height, plate_width, plate_num_channels = plate.img_plate.shape

    int_font_face = cv2.FONT_HERSHEY_SIMPLEX  # choose a plain jane font

    flt_font_scale = float(plate_height) / 30.0  # base font scale on height of plate area
    int_font_thickness = int(round(flt_font_scale * 1.5))  # base font thickness on font scale

    # call getTextSize and defines the text data with it
    text_size_width, text_size_height = cv2.getTextSize(
        plate.str_chars, int_font_face, flt_font_scale, int_font_thickness
    )[0]

    # unpack rotated rect into center point, width and height, and angle
    (
        (int_plate_center_x, int_plate_center_y),
        (int_plate_width, int_plate_height), flt_correction_angle_in_deg
    ) = plate.rr_location_of_plate_in_scene

    int_plate_center_x = int(int_plate_center_x)  # defines the center x point
    int_plate_center_y = int(int_plate_center_y)  # defines the center x point
    # the horizontal location of the text area is the same as the plate
    pt_center_of_text_area_x = int(int_plate_center_x)

    # defines the returned result of the function find_center_y_plate_coordinate as the name of a variable
    pt_center_of_text_area_y = find_center_y_plate_coordinate(
        int_plate_center_y, scene_height, plate_height
    )

    # calculate the lower left origin of the text area
    pt_lower_left_text_origin_x = int(pt_center_of_text_area_x - (text_size_width / 2))
    pt_lower_left_text_origin_y = int(pt_center_of_text_area_y + (text_size_height / 2))

    # write the text on the image
    cv2.putText(
        origin_img, plate.str_chars, (pt_lower_left_text_origin_x, pt_lower_left_text_origin_y),
        int_font_face, flt_font_scale, color, int_font_thickness
    )

    return origin_img  # returns the image object
# end write_license_plate_chars_on_image