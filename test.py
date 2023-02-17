# test.py

import cv2

from lpr.tesseract import tesseract_lp_from_image
from lpr import LPR

def main() -> None:
    """Tests the program."""

    source = "images\\1.jpg"

    lpr = LPR(source=source)

    print("default:", lpr.read_lp_from_image())

    lpr.non_thread_visualization(delay=0)
    lpr.save_visualized_results(
        destination=f"detected_{source}"
    )

    image = cv2.imread(source)

    plates, detection = tesseract_lp_from_image(image=image)

    for lp in plates:
        print("tesseract:", lp)
    # end if

    cv2.imshow("detection", detection)
    cv2.moveWindow("detection", 650, 75)

    cv2.waitKey(0)
# end main

if __name__ == "__main__":
    main()
# end if