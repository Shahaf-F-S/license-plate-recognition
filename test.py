# test.py

import os
import pickle

import cv2

from lpr import LPR, save_image_file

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

        tesseract_lpr.read_license_plates(tesseract=True)

        for lp in tesseract_lpr.license_plates:
            print(f"license plate ({source}\\{file_name}): {lp.plate.chars}")
        # end if

        tesseract_lpr.non_thread_visualization(width=700)

        save_image_file(
            image=tesseract_lpr.license_plates.processed_image,
            path=f"processed/{name}/detected.{extension}"
        )

        with open(f"processed/{name}/plates.pkl", "wb") as file:
            pickle.dump(tesseract_lpr.license_plates, file)
        # end open

        cv2.waitKey(0)
    # end for
# end main

if __name__ == "__main__":
    main()
# end if