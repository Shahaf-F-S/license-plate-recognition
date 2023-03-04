# test.py

import os
import pickle

import cv2

from lpr import LPR

def main() -> None:
    """Tests the program."""

    source = "images\\1.jpg"

    tesseract_lpr = LPR(source=source)

    tesseract_lpr.read_lp_from_image(tesseract=True)

    for lp in tesseract_lpr.plates:
        print("license plate:", lp.chars)
    # end if

    cv2.imshow("detection", tesseract_lpr.processed_image)
    cv2.moveWindow("detection", 650, 75)

    file_name: str = os.path.split(source)[-1]
    name, extension = file_name.split(".")

    tesseract_lpr.save_visualized_results(
        destination=f"processed/{name}/detected.{extension}"
    )

    with open(f"processed/{name}/plates.pkl", "wb") as file:
        pickle.dump(tesseract_lpr.plates, file)
    # end open

    cv2.waitKey(0)
# end main

if __name__ == "__main__":
    main()
# end if