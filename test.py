# test.py

import os
import pickle

import cv2

from lpr import LPR

def main() -> None:
    """Tests the program."""

    source = "images"

    repeat = True

    for file_name in os.listdir(source):
        name, extension = file_name.split(".")

        if os.path.exists(f"processed/{name}") and (not repeat):
            continue
        # end if

        tesseract_lpr = LPR(source=f"{source}\\{file_name}")

        tesseract_lpr.read_lp_from_image(tesseract=True)

        for lp in tesseract_lpr.plates:
            print("license plate:", lp.chars)
        # end if

        cv2.imshow("detection", tesseract_lpr.processed_image)
        cv2.moveWindow("detection", 650, 75)

        tesseract_lpr.save_visualized_results(
            destination=f"processed/{name}/detected.{extension}"
        )

        with open(f"processed/{name}/plates.pkl", "wb") as file:
            pickle.dump(tesseract_lpr.plates, file)
        # end open

        cv2.waitKey(0)
    # end for
# end main

if __name__ == "__main__":
    main()
# end if