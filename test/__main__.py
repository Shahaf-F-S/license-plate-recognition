# __main__.py

from test import main  # imports the test function

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed

    # calls the function th operate the script
    license_plate = main(
        image_file="test/license_plate_images/1.png", file="1.png", save=False
    )

    # prints the license plate
    print(license_plate)
# end if