# test.py

import cv2

from lpr import LPR

def main() -> None:
    """Tests the program."""

    source = "images\\1.jpg"

    default_lpr = LPR(source=source)

    for lp in default_lpr.read_lp_from_image():
        print("default:", lp)
    # end if

    cv2.imshow("default detection", default_lpr.processed_image)
    cv2.moveWindow("default detection", 650, 75)

    cv2.waitKey(0)

    tesseract_lpr = LPR(source=source)

    for lp in tesseract_lpr.read_lp_from_image(tesseract=True):
        print("tesseract:", lp)
    # end if

    cv2.imshow("tesseract detection", tesseract_lpr.processed_image)
    cv2.moveWindow("tesseract detection", 650, 75)

    cv2.waitKey(0)
# end main

if __name__ == "__main__":
    main()
# end if