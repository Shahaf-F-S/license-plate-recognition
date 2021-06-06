# main.py

from .chars import detect_chars_in_plates, load_train_knn # imports the exclusive LPR DetectChars
from .plates import detect_plates_in_scene  # imports the exclusive LPR DetectPlates

def main(image, flattened_imgs_file: str, classifications_file: str) -> list:
    # this function is the main function of the license plate recognition module

    # calls the method to train the classification model
    load_train_knn(flattened_imgs_file=flattened_imgs_file, classifications_file=classifications_file)

    # creates an instance of a class and operates its methods
    possible_plates_lst = detect_chars_in_plates(detect_plates_in_scene(image))
    # sorts the list
    possible_plates_lst.sort(key=lambda plate: len(plate.str_chars), reverse=True)
    # takes the best result of the results list and defines it by name
    plate_obj = possible_plates_lst[0]

    return possible_plates_lst  # returns the plate object
# end get_license_plate