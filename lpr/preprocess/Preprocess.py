# Preprocess.py

import cv2  # importing the LPR cv2
import numpy as np  # imports the numpy module
# imports the program modules
from ..definition import Dimensions  # imports the class for the dimensions

class Preprocess:
    # a class to run the preprocessing og the original image before running the function and

    # defines a class method to preprocess the image for chars and plate detection
    @classmethod
    def preprocess(self, img_original: np.array) -> (list, list):  # defines a function to preprocess the picture
        # this function operates the preprocessing of the image before the search for the lp

        img_grayscale = self.extract_value(img_original)  # defines the gray scale of the image as an action
        img_max_contrast_grayscale = self.maximize_contrast(img_grayscale)  # defines the contrast level for the actions on the image

        # defines the value for the blurred image with function and actions from the imported modules
        img_blurred = cv2.GaussianBlur(img_max_contrast_grayscale, Dimensions.GAUSSIAN_SMOOTH_FILTER_SIZE, 0)

        # defines the value for the thresh image with function and actions from the imported modules
        img_thresh = cv2.adaptiveThreshold(
            img_blurred, 255.0, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
            Dimensions.ADAPTIVE_THRESH_BLOCK_SIZE, Dimensions.ADAPTIVE_THRESH_WEIGHT
        )

        return img_grayscale, img_thresh  # returns the values created
    # end preprocess

    # defines a class method to extract tha values of the original image
    @staticmethod
    def extract_value(img_original: np.array) -> np.array:  # defines a function to extract the values from the picture
        # this function extracts the value of the image

        # defines the value imgHSV for th numpy LPR imported functions on the picture
        img_hsv = cv2.cvtColor(img_original, cv2.COLOR_BGR2HSV)

        # uses function from the cv2 LPR on the values of the picture definitions
        img_hue, img_saturation, img_value = cv2.split(img_hsv)

        return img_value  # returns the value of the image
    # end extract_value

    # defines a class method to process the original image to max colors contrast
    @staticmethod
    def maximize_contrast(img_grayscale: np.array) -> np.array:  # defines the maximum size for the image
        # this function maximizes the contrast of the colors in the original picture

        # defines the structuring of the elements as structuring_element, using the cv2 LPR
        structuring_element = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

        # uses the values from before to activate functions from the LPR cv2
        img_top_hat = cv2.morphologyEx(img_grayscale, cv2.MORPH_TOPHAT, structuring_element)
        img_black_hat = cv2.morphologyEx(img_grayscale, cv2.MORPH_BLACKHAT, structuring_element)

        # uses the values from before to activate functions from the LPR cv2
        img_grayscale_plus_top_hat = cv2.add(img_grayscale, img_top_hat)
        img_grayscale_plus_top_hat_minus_black_hat = cv2.subtract(img_grayscale_plus_top_hat, img_black_hat)

        return img_grayscale_plus_top_hat_minus_black_hat  # returns the functions for the picture filtering as one value
    # end maximize_contrast

    # defines a class method to check and operate the exception on classifications
    @staticmethod
    def load_file(file) -> None:  # the method takes no arguments
        # this function operates the classifications
        return np.loadtxt(file, np.float32)  # read in training classifications
    # end load_file
# end Preprocess