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
        model = load_train_knn(
            flattened_imgs_file=flattened_imgs_file, classifications_file=classifications_file
        )

        initialized = True  # redefines the value to initialize the model
    # end if

    return model  # returns the model
# end initialize_lpr_model

def read_image_file(img_file: str) -> np.ndarray:
    # this function reads the image data and returns an array of the data
    return cv2.imread(img_file)  # returns the data
# end read_image_file

def configure_image_file_data(img_file: str, image: np.ndarray) -> np.ndarray:
    # this function reads the image data and returns an array of the data
    if isinstance(img_file, str) and not isinstance(image, np.ndarray) and os.path.exists(img_file):
        return read_image_file(img_file=img_file)  # reads the image data from the file

    else:  # if the value is to returns the image:
        return image  # returns the image
    # end if
# end configure_image_file_data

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

def process_visualized_results(image: np.ndarray, plate: PossiblePlate) -> np.ndarray:
    # this function run the results visualization
    image = interface.write_lp_frame_on_image(image, plate)  # calls the function
    # operate the function to center the chars on the image window
    return interface.write_lp_chars_on_image(image, plate, plate.str_chars)
# end process_visualized_results

def none_thread_visualization(image: np.ndarray, plate, license_plate: str, delay_interval: int, saving_file: str) -> None:
    # calls the method show the window of the image

    # reshapes the image
    image = process_visualized_results(image=image, plate=plate)

    # operate the function to center the chars on the image window
    interface.create_image_window(image, saving_file=saving_file, delay_interval=delay_interval)

    return image  # returns the image
# end none_thread_visualization

def visualize_results(image: np.ndarray, plate, license_plate: str, delay_interval=5, saving_file=False) -> None:
    # this function run the results visualization
    return threading.Thread(
        target=lambda: none_thread_visualization(
            image=image, delay_interval=delay_interval, license_plate=license_plate,
            plate=plate, saving_file=saving_file
        )
    ).start()
# end visualize_results

def visualized_lpr_from_image(image: np.ndarray, delay_interval=5, saving_file=False) -> list:
    # this function runs the lpr and shows the results

    possible_plates_lst = read_lp_from_image(image, sort=False)  # gets the lists of license plates
    # takes the best result of the results list and defines it by name
    plate_obj = possible_plates_lst[0]

    # calls the function to show the results
    visualize_results(
        image, plate_obj, plate_obj.str_chars, delay_interval=delay_interval,
        saving_file=saving_file
    )

    return [plate.str_chars for plate in possible_plates_lst]  # returns the plate object
# end visualized_lpr_from_image

def visualized_lpr_from_file(image_file: str, delay_interval=5, saving_file=False) -> list:
    # this function runs the lpr and shows the results
    return visualized_lpr_from_image(
        read_image_file(image_file), delay_interval=delay_interval, saving_file=saving_file
    )
# end visualized_lpr_from_file

def license_plate_recognition(image_file=None, image=None, show=True, delay_interval=5, saving_file=False) -> list:
    # this function runs the program for the image

    image = configure_image_file_data(img_file=image_file, image=image)  # calls the function to get the image data

    if show:  # if the value is to show the visualized results:
        # returns the license plate string and shows the image
        return visualized_lpr_from_image(
            image=image, delay_interval=delay_interval, saving_file=saving_file
        )[0]

    else:  # if the value is not to show the visualized results:
        return read_lp_from_image(image=image)[0]  # returns the license plate string
    # end if
# end license_plate_recognition

model = initialize_lpr_model()  # runs the test of the program

class LPR:
    # this class creates a license plate recognition record object

    # defines the __init__ method of the class
    def __init__(self, image_file=None, image=None, delay_interval=5, saving_file=None) -> None:
        # this method creates the object to start the license plate recognition

        self.image_file = image_file  # defines the image origin file
        self.saving_file = saving_file  # defines the path to save the processed image

        self.delay_interval = delay_interval  # defines the delay time

        self.image = image  # defines the default value of the image
        self.processed_image = None  # defines the default value of the image

        self.license_plate = None  # defines the default value of the license plate

        self.plate = None  # defines the default value of the plate

        self.possible_plates_lst = []  # defines an empty list for the plates

        self.image = self.read_image_file()  # calls the method to get the image data

        self.model = model  # defines the model
    # end __init__

    # defines a method to read the image data
    def read_image_file(self) -> np.ndarray:  # this method takes no arguments
        # this function reads the image data and returns an array of the data
        return configure_image_file_data(img_file=self.image_file, image=self.image)
        # end if
    # end read_image_file

    def read_lp_from_image(self) -> list:  # this method takes no arguments
        # this function is the main function of the license plate recognition module

        # gets the plate object
        self.possible_plates_lst = read_lp_from_image(image=self.image, sort=False)
        # defines the plate object by the list of plates
        self.plate = self.possible_plates_lst[0]
        # defines the license plate by the plate
        self.license_plate = self.plate.str_chars

        return self.license_plate  # returns the license plate
    # end read_lp_from_image

    # defines a method to read the license plate from the image file
    def read_lp_from_file(self, image_file: str) -> list:  # this method takes no arguments
        # this function is the main function of the license plate recognition module

        self.image_file = image_file  # redefines the image origin

        return self.read_lp_from_image()  # returns the plate object
    # end read_lp_from_file

    # defines a method to run the results visualization
    def process_visualized_results(self) -> None:  # this method takes no arguments
        # this function run the results visualization
        self.processed_image = process_visualized_results(image=self.image, plate=self.plate)
    # end process_visualized_results

    # defines a method to run the results visualization
    def none_thread_visualization(self) -> None:  # this method takes no arguments
        # this function run the results visualization

        self.process_visualized_results()  # reshapes the image

        # operate the function to center the chars on the image window
        interface.create_image_window(
            self.processed_image, saving_file=self.saving_file,
            delay_interval=self.delay_interval
        )

        return self.processed_image  # returns the image
    # end none_thread_visualization

    # defines a method to run the results visualization
    def visualize_results(self, saving_file=False) -> None:  # this method takes no arguments
        # this function run the results visualization
        return threading.Thread(target=self.none_thread_visualization).start()
    # end visualize_results

    # defines a method to save the results image
    def save_visualize_results(self, saving_file=None):  # this method takes no arguments
        # this method saves the processed image

        if saving_file is None and self.saving_file is not None:  # if the file path is valid:
            saving_file = self.saving_file  # redefines the file
        # end if

        if self.processed_image is None:  # if the processed image doesn't exist:
            self.process_visualized_results()  # reshapes the image
        # end if

        return cv2.imwrite(saving_file, self.processed_image)  # saves the image im a file
    # end save_visualize_results
# end LPR