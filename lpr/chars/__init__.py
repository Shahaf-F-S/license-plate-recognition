# __init__.py

from .Char_Definition import PossibleChar  # imports the char class
# imports the functions to process chars
from .Chars_Detection import (
    load_train_knn, detect_chars_in_plates, check_possible_char, matching_chars_lists_lst, distance_between_chars
)