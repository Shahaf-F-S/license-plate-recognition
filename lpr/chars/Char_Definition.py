# Char_Definition.py

import cv2  # importing the LPR cv2
import math  # imports the LPR os

class PossibleChar:  # makes a class to define a possible char/number on the LP
    """A possible char class"""

    # defines the initial settings for variables values
    def __init__(self, _contour: int) -> "PossibleChar":  # defines the rebooting of the class with init
        """
        Defines the class attributes.

        :param _contour: The contour value.
        """

        self.contour = _contour  # defines the contours of the picture

        # calculates all of the moments up to the third order of a polygon
        self.bounding_rect = cv2.boundingRect(self.contour)
        # defines the points of the rectangle on the image
        self.bounding_rect_x, self.bounding_rect_y, \
        self.bounding_rect_width, self.bounding_rect_height = self.bounding_rect

        # defines the shape frames for the letters and chars for on picture
        self.bounding_rect_area = self.bounding_rect_width * self.bounding_rect_height

        # the calculation of the recognition of letters and numbers on the picture
        self.center_x = (self.bounding_rect_x + self.bounding_rect_x + self.bounding_rect_width) / 2
        # the calculation of the recognition of letters and numbers on the picture
        self.center_y = (self.bounding_rect_y + self.bounding_rect_y + self.bounding_rect_height) / 2

        # calculates the size of the rectangle
        self.diagonal_size = math.sqrt(
            (self.bounding_rect_width ** 2) + (self.bounding_rect_height ** 2)
        )
        # calculates the size of the rectangle
        self.aspect_ratio = float(self.bounding_rect_width) / float(self.bounding_rect_height)
    # end constructor
# end PossibleChar