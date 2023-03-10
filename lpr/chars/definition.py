# definition.py

import math

import numpy as np
import cv2

from represent import BaseModel, Modifiers

__all__ = [
    "PossibleChar"
]

class PossibleChar(BaseModel):
    """A possible char class"""

    modifiers = Modifiers(excluded=["contour"])

    def __init__(self, contour: np.ndarray) -> None:
        """
        Defines the class attributes.

        :param contour: The contour value.
        """

        self.contour = contour

        self.bounding_rect = cv2.boundingRect(self.contour)
        (
            self.bounding_rect_x, self.bounding_rect_y,
            self.bounding_rect_width, self.bounding_rect_height
        ) = self.bounding_rect

        self.bounding_rect_area = (
            self.bounding_rect_width * self.bounding_rect_height
        )

        self.center_x = (
            self.bounding_rect_x + self.bounding_rect_x +
            self.bounding_rect_width
        ) / 2
        self.center_y = (
            self.bounding_rect_y + self.bounding_rect_y +
            self.bounding_rect_height
        ) / 2

        self.diagonal_size = math.sqrt(
            (self.bounding_rect_width ** 2) + (self.bounding_rect_height ** 2)
        )
        self.aspect_ratio = (
            float(self.bounding_rect_width) / float(self.bounding_rect_height)
        )
    # end constructor
# end PossibleChar