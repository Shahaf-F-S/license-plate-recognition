# Char_Definition.py

import cv2  # importing the LPR cv2
import numpy as np  # importing the LPR numpy and uses its function by the name 'np'
import math  # imports the LPR os

class PossibleChar:  # makes a class to define a possible char/number on the LP
    # this class defines the possible chars

    # defines the initial settings for variables values
    def __init__(self, _contour: int) -> None:  # defines the rebooting of the class with init
        # this is the init method of the class

        self.contour = _contour  # defines the contours of the picture
        # calculates all of the moments up to the third order of a polygon
        self.bounding_rect = cv2.boundingRect(self.contour)
        [int_x, int_y, int_width, int_height] = self.bounding_rect

        self.bounding_rect_x = int_x  # effects the pints on X scale
        self.bounding_rect_y = int_y  # effects the pints on Y scale

        self.bounding_rect_width = int_width  # recognized the shapes of the letters and chars
        self.bounding_rect_height = int_height  # recognized the shapes of the letters and chars

        # defines the shape frames for the letters and chars for on picture
        self.bounding_rect_area = self.bounding_rect_width * self.bounding_rect_height

        # the calculation of the recognition of letters and numbers on the picture
        self.center_x = (self.bounding_rect_x + self.bounding_rect_x + self.bounding_rect_width) / 2
        self.center_y = (self.bounding_rect_y + self.bounding_rect_y + self.bounding_rect_height) / 2

        self.diagonal_size = math.sqrt((self.bounding_rect_width ** 2) + (self.bounding_rect_height ** 2))
        self.aspect_ratio = float(self.bounding_rect_width) / float(self.bounding_rect_height)
    # end constructor
# end PossibleChar