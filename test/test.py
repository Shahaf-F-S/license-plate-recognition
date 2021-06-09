# test.py

from lpr import license_plate_recognition, LPR  # imports the function to get the license plate

mode = "object"  # defines the type of usage in the module

def main(image_file=None, image=None, show=True, delay_interval=5, file="", save=False) -> None:
    # this function runs the license plate recognition

    if mode == "functional":  # fir the specific type of usage:
        return license_plate_recognition(
            image_file=image_file, image=image, show=show, file=file,
            delay_interval=delay_interval, save=save
        )

    elif mode == "object":  # fir the specific type of usage:
        lpr_record = LPR(image_file=image_file, delay_interval=delay_interval, file=file)  # creates the lpr object

        lpr_record.read_lp_from_image()  # calls the method to read the license plate
        lpr_record.save_visualize_results()  # calls the method to show the results

        return lpr_record.license_plate  # returns the license plate
    # end if
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed

    # calls the function th operate the script
    license_plate = main(
        image_file="license_plate_images/1.png", delay_interval=3, file="1.png", save=False
    )

    print(license_plate)  # prints the license plate
# end if