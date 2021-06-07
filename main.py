# main.py

import cv2  # imports the computer vision module
# imports the program modules
from lpr import get_license_plate, visualize_results  # imports the function to get the license plate

def main(img_file) -> None:  # this function takes no arguments
    # this function runs the license plate recognition

    image = cv2.imread(img_file)  # reads the image from the file

    # runs the test of the program
    license_plates_lst = get_license_plate(
        image=image, flattened_imgs_file="lpr/dataset/flattened_images.txt",
        classifications_file="lpr/dataset/classifications.txt"
    )
    # defines the plate object form the possible license plates list
    plate = license_plates_lst[0]
    # defines the license plate from the best plate in the possible license plates list
    license_plate = plate.str_chars

    print(license_plate)  # prints the license plate

    visualize_results(image, plate, license_plate, delay_interval=3)  # calls the function to show the results
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main("license_plate_images/1.png")  # calls the function th operate the script
# end if