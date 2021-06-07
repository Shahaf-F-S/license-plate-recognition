# test.py

import os  # import the module to control the system
import cv2  # imports the computer vision module
# imports the program modules
from lpr import get_license_plate, visualize_results  # imports the function to get the license plate

def main() -> None:  # this function takes no arguments
    # this function runs the license plate recognition

    images_dir = 'license_plate_images'  # defines the directory of the images

    # for each image file in the directory:
    for photo_number in range(
            1, len(
                [
                    name for name in os.listdir(images_dir)
                    if os.path.isfile(os.path.join(images_dir, name))
                ]
            ) + 1
    ):

        image = cv2.imread(f"{images_dir}/{str(photo_number)}.png")  # reads the image from the file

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

        # calls the function to show the results
        visualize_results(image=image, plate=plate, license_plate=license_plate, delay_interval=3)
    # end for
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main()  # calls the function th operate the script
# end if