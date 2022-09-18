# __init__.py

from .definition import PossibleChar
from .detection import (
    load_train_knn, detect_chars_in_plates, check_possible_char,
    matching_chars_lists_lst, distance_between_chars
)