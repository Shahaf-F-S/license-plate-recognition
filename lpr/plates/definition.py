# definition.py

from typing import Tuple, Optional

import numpy as np

__all__ = [
    "PossiblePlate"
]

class PossiblePlate:
    """The class to represent a possible plate"""

    def __init__(
            self,
            plate: Optional[np.ndarray] = None,
            thresh: Optional[np.ndarray] = None,
            location: Optional[Tuple[Tuple[int, int], Tuple[int, int], float]] = None,
            chars: Optional[str] = None
    ) -> None:
        """
        Creates the possible class attributes.

        :param plate: The plate image.
        :param thresh: The thresh-image.
        :param location: The location of the plate in the source image.
        :param chars: The characters on the plate.
        """

        self.plate = plate
        self.thresh = thresh
        self.location = location
        self.chars = chars
    # end constructor
# end PossiblePlate