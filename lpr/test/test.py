# test.py

from lpr.main import LPR  # imports the function to get the license plate

def main(image_file=None, image=None, show=True, delay_interval=0, saving_file=False) -> str:
    # this function runs the license plate recognition

    # creates the lpr object to run the lpr
    lpr_record = LPR(
        image_file=image_file, delay_interval=delay_interval, saving_file=saving_file
    )

    # calls the method to read the license plate
    license_plate = lpr_record.read_lp_from_image()

    if show:  # if the value is to show the results:
        # calls the method to show the results
        lpr_record.visualize_results(saving_file=saving_file)

    elif save and not show:  # if the value is to save the results:
        lpr_record.save_visualize_results()  # calls the method to save the results
    # end if

    return license_plate  # returns the license plate
# end main