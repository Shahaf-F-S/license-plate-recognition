# Visualization.py

import cv2  # importing the LPR cv2
import warnings  # imports the LPR to control and disable warnings appearing
# importing of exclusive modules, files writen specifically for this program
from definition import SPACE  # imports the exclusive LPR for the bool values
from ..definition import Colors  # imports the exclusive LPR to define colors

def get_scale_percent(scale_percent: float, org_width: int) -> float:  # the function takes 2 arguments
    # this function returns the value of scale for the resizing of the image window by its size
    if org_width <= 500:  # if the dimension of the image is less of equals to 500 pixels:
        scale_percent += 150  # adds the matched number to the scale

    elif 500 < org_width <= 1000:  # if the dimension of the image is less of equals to 1000 pixels:
        scale_percent += 70  # adds the matched number to the scale

    elif 1000 < org_width <= 1800:  # if the dimension of the image is less of equals to 1800 pixels:
        scale_percent += 75  # adds the matched number to the scale

    elif org_width > 1800:  # if the dimension of the image is more than 1800 pixels:
        scale_percent += 50  # adds the matched number to the scale
    # end if

    return scale_percent  # returns the value of the scale
# end get_scale_percent

def create_image_window(img_original_scene: list, photo_name: str, save=True, path="") -> None:
    # this method shows the windows
    exit_program_delay_sec = 5  # defines a variable for the delay time after the program is done in seconds

    start_cut = photo_name.find("/")  # defines the starting point to cut from it
    end_cut = photo_name.find(".")  # defines the ending point to cut to
    photo_number = photo_name[start_cut + 1:end_cut]  # the number of the image

    if save:  # if the bool value is 'True':
        original_image_file = path  # defines the path to the image

        cv2.imwrite(original_image_file.replace("-", photo_number), img_original_scene)  # saves the processed_image
    # end in

    cv2.destroyWindow("Image Original Scene")  # destroys the unscaled window
    # resizes the window to fit in the screen
    orig_height = img_original_scene.shape[1]  # defines the original dimension
    orig_width = img_original_scene.shape[0]  # defines the original dimension

    scale_percent = 0  # defines the default variable for the scale change

    width = int(orig_height * get_scale_percent(scale_percent, orig_width) / 40)  # resizes by the scale of y
    height = int(orig_width * get_scale_percent(scale_percent, orig_width) / 40)  # resizes by the scale of x

    dim = (width, height)  # defines the tuple for the dimensions

    resized = cv2.resize(img_original_scene, dim, interpolation=cv2.INTER_AREA)  # does the resizing
    cv2.imshow("Resized image", resized)  # shows the window
    cv2.moveWindow("Resized image", 650, 75)  # opens the window in this point on screen
    cv2.waitKey(exit_program_delay_sec * 1000)  # hold windows open for 3 seconds and then ends the program
# end create_image_window

def write_license_plate_result_on_image(img_original_scene: list, plate_obj: list) -> None:  # the method takes 2 arguments
    # a method to place the text of the found license plate and a rectangle around the detected plate om the image

    warnings.filterwarnings("ignore")  # a statement to disable warnings appearing in the output

    color = Colors.SCALAR_GREEN  # defines the color of the text and rectangle of plate

    p2f_rect_points = cv2.boxPoints(plate_obj.rr_location_of_plate_in_scene)  # get 4 vertices of rotated rect
    # prints a rectangle on the detected plate
    cv2.line(img_original_scene, tuple(p2f_rect_points[0]), tuple(p2f_rect_points[1]), color, 2)
    cv2.line(img_original_scene, tuple(p2f_rect_points[1]), tuple(p2f_rect_points[2]), color, 2)
    cv2.line(img_original_scene, tuple(p2f_rect_points[2]), tuple(p2f_rect_points[3]), color, 2)
    cv2.line(img_original_scene, tuple(p2f_rect_points[3]), tuple(p2f_rect_points[0]), color, 2)
# end write_license_plate_result_on_image

def find_center_y_plate_coordinate(int_plate_center_y: int, scene_height: int, plate_height: int) -> None:  # takes 2 arguments
    # this function finds the coordinates to center the rectangle
    if int_plate_center_y < (scene_height * 0.75):  # if the license plate is in the upper 3/4 of the image
        # write the chars in below the plate
        return int(round(int_plate_center_y)) + int(round(plate_height * 1.6))

    else:  # else if the license plate is in the lower 1/4 of the image
        # write the chars in above the plate
        return int(round(int_plate_center_y)) - int(round(plate_height * 1.6))
    # end if
# end find_center_y_plate_coordinate

def write_license_plate_chars_on_image(img_original_scene: list, lic_plate: list, license_plate_text: str) -> None:
    # a method to plate and write the text of the detected license plate write under the detected plate

    pt_center_of_text_area_x = 0  # this will be the center of the area the text will be written to
    pt_lower_left_text_origin_x = 0  # this will be the bottom left of the area that the text will be written to

    # configuration for the height and width of the license plate and numbers
    scene_height, scene_width, scene_num_channels = img_original_scene.shape
    plate_height, plate_width, plate_num_channels = lic_plate.img_plate.shape

    int_font_face = cv2.FONT_HERSHEY_SIMPLEX  # choose a plain jane font

    flt_font_scale = float(plate_height) / 30.0  # base font scale on height of plate area
    int_font_thickness = int(round(flt_font_scale * 1.5))  # base font thickness on font scale
    # call getTextSize and defines the text data with it
    text_size, base_line = cv2.getTextSize(lic_plate.str_chars, int_font_face, flt_font_scale, int_font_thickness)
    text_size_width, text_size_height = text_size  # unpack text size width and height

    # unpack rotated rect into center point, width and height, and angle
    (
        (int_plate_center_x, int_plate_center_y), (int_plate_width, int_plate_height), flt_correction_angle_in_deg
    ) = lic_plate.rr_location_of_plate_in_scene

    int_plate_center_x = int(int_plate_center_x)  # defines the center x point
    int_plate_center_y = int(int_plate_center_y)  # defines the center x point
    pt_center_of_text_area_x = int(int_plate_center_x)  # the horizontal location of the text area is the same as the plate

    # defines the returned result of the function find_center_y_plate_coordinate as the name of a variable
    pt_center_of_text_area_y = find_center_y_plate_coordinate(int_plate_center_y, scene_height, plate_height)

    # calculate the lower left origin of the text area
    pt_lower_left_text_origin_x = int(pt_center_of_text_area_x - (text_size_width / 2))
    pt_lower_left_text_origin_y = int(pt_center_of_text_area_y + (text_size_height / 2))

    # write the text on the image
    cv2.putText(
        img_original_scene, license_plate_text, (pt_lower_left_text_origin_x, pt_lower_left_text_origin_y),
        int_font_face, flt_font_scale, Colors.SCALAR_GREEN, int_font_thickness
    )
# end write_license_plate_chars_on_image