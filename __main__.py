# __main__.py

import os  # imports the system module
import sys  # imports the system module
# imports the program modules
from test import main as run_test  # imports the function to run the test

def main() -> None:
    # this function is the main function

    show = False  # defines the default value

    arg_keys = ["--show"]  # defines the list of keys

    for inx, key in enumerate(arg_keys):  # for every key in the list:
        if key in sys.argv:  # if the key argument is valid:
            if key == "--show":  # for the specific key:
                show = True  # redefines the value
            # end if

        else:  # if the key argument is invalid:
            # print an error
            raise NameError(
                f"Invalid key-argument. key-argument must be: {', or'.join(arg_keys)}, not {key}."
            )
        # end if
    # end for

    if not os.path.exists(sys.argv[-1]):  # if the file wasn't found
        # print an error
        raise FileNotFoundError(f"Invalid file path argument. Could not find the file: {sys.argv[-1]}")
    # end if

    return run_test(image_file=sys.argv[-1], show=show)  # returns a call to the function to run the program
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main()  # calls the function th operate the script
# end if