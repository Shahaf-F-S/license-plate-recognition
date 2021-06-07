# test.py

import threading  # imports the threading module
import os  # imports the system module
# imports the computer vision module
import cv2  # imports the computer vision module
# imports the data science module
import numpy as np  # imports the data module
# imports the program modules
from . import interface  # imports the class to show the results
from .chars import detect_chars_in_plates, load_train_knn # imports the exclusive LPR DetectChars
from .plates import detect_plates_in_scene, PossiblePlate  # imports the exclusive LPR DetectPlates

initialized = False  # defines the default value of the classification model initialization

def initialize_lpr_model(flattened_imgs_file=None, classifications_file=None) -> cv2.ml.KNearest_create:
    # this function creates the classification model

    global initialized  # sets the value to global

    if not initialized:  # if the model was not initialized:
        # calls the method to train the classification model
        model = load_train_knn(flattened_imgs_file=flattened_imgs_file, classifications_file=classifications_file)

        initialized = True  # redefines the value to initialize the model
    # end if

    return model  # returns the model
# end initialize_lpr_model

def read_image_file(img_file: str) -> np.ndarray:
    # this function reads the image data and returns an array of the data
    return cv2.imread(img_file)  # returns the data
# end read_image_file

def read_lp_from_image(image: np.ndarray, sort=True) -> list:
    # this function is the main function of the license plate recognition module

    # creates an instance of a class and operates its methods
    possible_plates_lst = detect_chars_in_plates(detect_plates_in_scene(image))
    # sorts the list
    possible_plates_lst.sort(key=lambda plate: len(plate.str_chars), reverse=True)
    # takes the best result of the results list and defines it by name

    if len(possible_plates_lst) == 0:  # if no plates were detected:
        possible_plates_lst = [PossiblePlate()]  # returns a list with the empty plate
    # end if

    plate_obj = possible_plates_lst[0]  # define the plate

    if sort:  # if the value is to sort the list:
        return [plate.str_chars for plate in possible_plates_lst]  # returns the plate object

    else:  # if the value is not to sort the list:
        return possible_plates_lst  # returns the plate object
    # end if
# end get_license_plate

def read_lp_from_file(image_file: str, sort=True) -> list:
    # this function is the main function of the license plate recognition module
    return read_lp_from_image(read_image_file(image_file), sort=sort)  # returns the plate object
# end read_lp_from_file

def none_thread_visualization(image: np.ndarray, plate, license_plate: str, delay_interval: int, file: str, save: bool) -> None:
    # this function run the results visualization
    interface.write_license_plate_result_on_image(image, plate)  # calls the function
    # operate the function to center the chars on the image window
    interface.write_license_plate_chars_on_image(image, plate, license_plate)
    # calls the method show the window of the image
    interface.create_image_window(image, file, save=save, delay_interval=delay_interval)
# end none_thread_visualization

def visualize_results(image: np.ndarray, plate, license_plate: str, delay_interval=5, file="", save=False) -> None:
    # this function run the results visualization
    return threading.Thread(
        target=lambda: none_thread_visualization(
            image=image, plate=plate, license_plate=license_plate,
            delay_interval=delay_interval, file=file, save=save
        )
    ).start()
# end visualize_results

def visualized_lpr_from_image(image: np.ndarray, delay_interval=5, file="", save=False) -> list:
    # this function runs the lpr and shows the results

    possible_plates_lst = read_lp_from_image(image, sort=False)  # gets the lists of license plates
    # takes the best result of the results list and defines it by name
    plate_obj = possible_plates_lst[0]

    # calls the function to show the results
    visualize_results(
        image, plate_obj, plate_obj.str_chars, delay_interval=delay_interval, file=file, save=save
    )

    return [plate.str_chars for plate in possible_plates_lst]  # returns the plate object
# end visualized_lpr_from_image

def visualized_lpr_from_file(image_file: str, delay_interval=5, file="", save=False) -> list:
    # this function runs the lpr and shows the results
    return visualized_lpr_from_image(
        read_image_file(image_file), delay_interval=delay_interval, file=file, save=save
    )
# end visualized_lpr_from_file

model = initialize_lpr_model()  # runs the test of the program