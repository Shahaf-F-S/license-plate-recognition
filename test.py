# test.py

import os
import pickle

import cv2

from lpr import LPR, save_image

def main() -> None:
    """Tests the program."""

    source = "images"
    destination = "processed"

    repeat = True

    for file_name in os.listdir(source):
        name, extension = file_name.split(".")

        if os.path.exists(f"{destination}/{name}") and (not repeat):
            continue
        # end if

        tesseract_lpr = LPR(source=f"{source}\\{file_name}")

        tesseract_lpr.read_license_plates()

        for lp in tesseract_lpr.plates:
            print(f"license plate ({tesseract_lpr.source}): {lp.plate.chars}")
        # end if

        tesseract_lpr.show(width=700)

        save_image(
            image=tesseract_lpr.plates.processed,
            path=f"{destination}/{name}/detected.{extension}"
        )

        with open(f"{destination}/{name}/plates.pkl", "wb") as file:
            pickle.dump(tesseract_lpr.plates, file)
        # end open

        cv2.waitKey(0)
    # end for
# end main

if __name__ == "__main__":
    main()
# end if