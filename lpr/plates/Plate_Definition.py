# Plate_Definition.py

class PossiblePlate:  # defines the class for possible recognition of the LP
    """The class to represent a possible plate"""

    # defines the initial settings for variables values
    def __init__(self) -> "PossiblePlate":  # defines the rebooting of the class with init
        """Creates the possible class attributes"""

        self.img_plate = None  # defines the value of plate being as None
        self.img_thresh = None  # defines the value thresh of the image being as None
        self.rr_location_of_plate_in_scene = None  # defines the  value of location of the plate on the image being as None
        self.str_chars = None  # defines the string of the letters and numbers from the LP
    # end constructor
# end PossiblePlate