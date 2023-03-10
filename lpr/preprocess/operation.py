# operation.py

import cv2
import numpy as np

from lpr.definition import Dimensions

from represent import BaseModel

__all__ = [
    "Preprocess"
]

class Preprocess(BaseModel):
    """a class to run the preprocessing og the original image before running the function and."""

    @classmethod
    def preprocess(cls, image: np.array) -> (list, list):
        """
        Operates the preprocessing of the image before the search for the lp

        :param image: The original image object.
        """

        img_grayscale = cls.extract_value(image)
        img_max_contrast_grayscale = cls.maximize_contrast(img_grayscale)

        img_blurred = cv2.GaussianBlur(
            img_max_contrast_grayscale, Dimensions.GAUSSIAN_SMOOTH_FILTER_SIZE, 0
        )

        return cv2.adaptiveThreshold(
            img_blurred, 255.0, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, Dimensions.ADAPTIVE_THRESH_BLOCK_SIZE,
            Dimensions.ADAPTIVE_THRESH_WEIGHT
        )
    # end preprocess

    @staticmethod
    def extract_value(image: np.array) -> np.array:
        """
        Operates the preprocessing of the image before the search for the lp

        :param image: The original image object.
        """

        img_hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        _, _, img_value = cv2.split(img_hsv)

        return img_value
    # end extract_value

    @staticmethod
    def maximize_contrast(image: np.array) -> np.array:
        """
        Operates the preprocessing of the image before the search for the lp

        :param image: The black and white image.
        """

        structure = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        img_top_hat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, structure)
        img_black_hat = cv2.morphologyEx(image, cv2.MORPH_BLACKHAT, structure)

        img_grayscale_top_hat = cv2.add(image, img_top_hat)
        img_max_contrast = cv2.subtract(img_grayscale_top_hat, img_black_hat)

        return img_max_contrast
    # end maximize_contrast

    @staticmethod
    def load_file(file) -> np.float32:
        """
        Loads the content of the file.

        :param file: The file to load the text from

        :return: The value to return the text with
        """
        return np.loadtxt(file, np.float32)
    # end load_file
# end Preprocess