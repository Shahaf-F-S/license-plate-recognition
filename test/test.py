# test.py

from lpr import license_plate_recognition, LPR  # imports the function to get the license plate

def oop_lpr_test(image_file: str, image: list, show: bool, delay_interval: int, file: str, save: bool) -> str:
    # this function runs a test of the module

    # creates the lpr object to run the lpr
    lpr_record = LPR(image_file=image_file, delay_interval=delay_interval, file=file)

    license_plate = lpr_record.read_lp_from_image()  # calls the method to read the license plate

    if show:  # if the value is to show the results:
        lpr_record.visualize_results(save=save)  # calls the method to show the results

    elif save and not show:  # if the value is to save the results:
        lpr_record.save_visualize_results()  # calls the method to save the results
    # end if

    return license_plate  # returns the license plate
# end oop_lpr_test

def main(mode="object", image_file=None, image=None, show=True, delay_interval=5, file="", save=False) -> str:
    # this function runs the license plate recognition

    # configures the type of test to run
    test_func = (license_plate_recognition if mode == "functional" else oop_lpr_test)

    # returns the value from the call to the function to run the test
    return test_func(
        image_file=image_file, image=image, show=show, file=file,
        delay_interval=delay_interval, save=save
    )
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed

    # calls the function th operate the script
    license_plate = main(
        image_file="license_plate_images/1.png", delay_interval=0, file="1.png", save=False
    )

    print(license_plate)  # prints the license plate
# end if