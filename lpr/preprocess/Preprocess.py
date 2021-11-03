# Preprocess.py

import cv2  # importing the LPR cv2
import numpy as np  # imports the numpy module
# imports the program modules
from ..definition import Dimensions  # imports the class for the dimensions

class Preprocess:
    # a class to run the preprocessing og the original image before running the function and

    # defines a class method to preprocess the image for chars and plate detection
    @classmethod
    def preprocess(self, origin_img: np.array) -> (list, list):
        """
        Operates the preprocessing of the image before the search for the lp

        :param origin_img: The original image object.
        """

        # defines the gray scale of the image as an action
        img_grayscale = self.extract_value(origin_img)
        # defines the contrast level for the actions on the image
        img_max_contrast_grayscale = self.maximize_contrast(img_grayscale)

        # defines the value for the blurred image with function and actions from the imported modules
        img_blurred = cv2.GaussianBlur(
            img_max_contrast_grayscale, Dimensions.GAUSSIAN_SMOOTH_FILTER_SIZE, 0
        )

        # defines the value for the thresh image with function and actions from the imported modules
        return cv2.adaptiveThreshold(
            img_blurred, 255.0, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            Dimensions.ADAPTIVE_THRESH_BLOCK_SIZE, Dimensions.ADAPTIVE_THRESH_WEIGHT
        )
    # end preprocess

    # defines a class method to extract tha values of the original image
    @staticmethod
    def extract_value(origin_img: np.array) -> np.array:
        """
        Operates the preprocessing of the image before the search for the lp

        :param origin_img: The original image object.
        """

        # defines the colors object of the image
        img_hsv = cv2.cvtColor(origin_img, cv2.COLOR_BGR2HSV)

        # splits the values of the image colors
        _, _, img_value = cv2.split(img_hsv)

        return img_value  # returns the value of the image
    # end extract_value

    # defines a class method to process the original image to max colors contrast
    @staticmethod
    def maximize_contrast(img_grayscale: np.array) -> np.array:
        """
        Operates the preprocessing of the image before the search for the lp

        :param img_grayscale: The black and white image.
        """

        # defines the structuring element of the image
        structure = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        # uses the values from before to activate functions from the LPR cv2
        img_top_hat = cv2.morphologyEx(img_grayscale, cv2.MORPH_TOPHAT, structure)
        img_black_hat = cv2.morphologyEx(img_grayscale, cv2.MORPH_BLACKHAT, structure)

        # uses the values from before to activate functions from the LPR cv2
        img_grayscale_top_hat = cv2.add(img_grayscale, img_top_hat)
        img_max_contrast = cv2.subtract(img_grayscale_top_hat, img_black_hat)

        return img_max_contrast  # returns the processed image
    # end maximize_contrast

    # defines a class method to check and operate the exception on classifications
    @staticmethod
    def load_file(file) -> np.float32:  # the method takes no arguments
        """
        Loads the content of the file.

        :param file: The file to load the text from

        :return: The value to return the text with
        """
        return np.loadtxt(file, np.float32)  # read in training classifications
    # end load_file
# end Preprocess