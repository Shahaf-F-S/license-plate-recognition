# Dimensions_Definition.py

class AreasDimensions:  # defines a class for the areas and dimension of the chars
    """Defines the dimensions"""

    # detection script this class is required for the program
    MIN_PIXEL_WIDTH = 2
    MIN_PIXEL_HEIGHT = 8
    # defines min and max aspect ratio
    MIN_ASPECT_RATIO = 0.25
    MAX_ASPECT_RATIO = 1.0
    # defines min pixel area
    MIN_PIXEL_AREA = 80
    # constants for comparing two chars
    MIN_DIAG_SIZE_MULTIPLE_AWAY = 0.3
    MAX_DIAG_SIZE_MULTIPLE_AWAY = 5.0

    # defines max change for area, width and height
    MAX_CHANGE_IN_AREA = 0.5
    MAX_CHANGE_IN_WIDTH = 0.8
    MAX_CHANGE_IN_HEIGHT = 0.2
    # defines max angle between any chars
    MAX_ANGLE_BETWEEN_CHARS = 12.0
    # defines the min number of chars for possible plate
    MIN_NUMBER_OF_MATCHING_CHARS = 3
    # defines the resizing of chars in the image dimensions
    RESIZED_CHAR_IMAGE_WIDTH = 20
    RESIZED_CHAR_IMAGE_HEIGHT = 30
    # defines the min area counter
    MIN_CONTOUR_AREA = 100
# end AreasDimensions

class Dimensions:  # a class to define the dimensions of the thresh for the image
    """Defines the dimensions"""

    # this class defines the settings of the image manipulation
    GAUSSIAN_SMOOTH_FILTER_SIZE = (5, 5)  # the levels of filtering for some variations
    ADAPTIVE_THRESH_BLOCK_SIZE = 19  # the levels of filtering for some variations
    ADAPTIVE_THRESH_WEIGHT = 9  # the levels of filtering for some variations
# end Dimensions