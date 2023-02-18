# definition.py

__all__ = [
    "PossiblePlate"
]

class PossiblePlate:
    """The class to represent a possible plate"""

    def __init__(self) -> None:
        """Creates the possible class attributes"""

        self.plate = None
        self.thresh = None
        self.location = None
        self.chars = None
    # end constructor
# end PossiblePlate