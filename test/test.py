# test.py

from lpr import visualize_results, read_lp_from_image, read_image_file  # imports the function to get the license plate

def main(image_file, show=False) -> None:  # this function takes no arguments
    # this function runs the license plate recognition

    image = read_image_file(img_file=image_file)  # gets the read data of the image

    # runs the test of the program
    license_plates_lst = read_lp_from_image(image=image, sort=False)
    # defines the plate object form the possible license plates list
    plate = license_plates_lst[0]
    # defines the license plate from the best plate in the possible license plates list
    license_plate = plate.str_chars

    print(license_plate)  # prints the license plate

    if show:  # if the value is to show the results:
        # calls the function to show the results
        visualize_results(image, plate, license_plate, delay_interval=0)
    # end if

    return license_plate  # returns the plate
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main(image_file="license_plate_images/1.png", show=True)  # calls the function th operate the script
# end if