# test.py

from lpr.main import LPR  # imports the function to get the license plate

def main(image_file=None, image=None, show=True, delay_interval=0, file="", save=False) -> str:
    # this function runs the license plate recognition

    lpr_record = LPR(image_file=image_file, delay_interval=delay_interval, file=file)  # creates the lpr object to run the lpr

    license_plate = lpr_record.read_lp_from_image()  # calls the method to read the license plate

    if show:  # if the value is to show the results:
        lpr_record.visualize_results(save=save)  # calls the method to show the results

    elif save and not show:  # if the value is to save the results:
        lpr_record.save_visualize_results()  # calls the method to save the results
    # end if

    return license_plate  # returns the license plate
# end main