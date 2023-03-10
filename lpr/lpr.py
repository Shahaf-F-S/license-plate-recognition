# lpr.py

import threading
import datetime as dt
import os
from typing import Optional, Union, List

import cv2
import numpy as np

from represent import BaseModel

from lpr.interface import (
    write_lp_chars_on_image, write_lp_frame_on_image,
    create_image_window
)
from lpr.chars import detect_chars_in_plates, load_model
from lpr.plates import detect_plates_in_scene, PossiblePlate
from lpr.tesseract import tesseract_lp_from_image

initialized = False

__all__ = [
    "initialized",
    "model",
    "initialize_lpr_model",
    "license_plate_recognition",
    "visualized_lpr_from_file",
    "read_lp_from_file",
    "get_lp_from_image",
    "visualized_lpr_from_image",
    "write_results_on_image",
    "non_thread_visualization",
    "visualize_results",
    "configure_image_file_data",
    "read_image_file",
    "LPR"
]

def initialize_lpr_model(
        flattened: Optional[str] = None,
        classifications: Optional[str] = None
) -> cv2.ml.KNearest:
    """
    Creates the model with the data files.

    :param flattened: The file for the images' data.
    :param classifications: The file for the classifications' data.

    :return: The k nearest neighbour model.
    """

    global initialized, model

    if not initialized:
        model = load_model(
            flattened=flattened, classifications=classifications
        )

        initialized = True
    # end if

    return model
# end initialize_lpr_model

def read_image_file(path: str) -> np.ndarray:
    """
    Reads the image data from the given file path.

    :param path: The file to read the image data from.

    :return: The image object.
    """

    return cv2.imread(path)
# end read_image_file

def configure_image_file_data(source: str, image: np.ndarray) -> np.ndarray:
    """
    Reads the image data from the given file path.

    :param source: The file to read the image data from.
    :param image: The image object.

    :return: The image object.
    """

    if (
        isinstance(source, str) and
        not isinstance(image, np.ndarray) and
        os.path.exists(source)
    ):
        return read_image_file(path=source)

    else:
        return image
    # end if
# end configure_image_file_data

def get_lp_from_image(
        image: np.ndarray, tesseract: Optional[bool] = False
) -> List[PossiblePlate]:
    """
    Reads the license plate from the image data.

    :param image: The image object.
    :param tesseract: The value to run the process  with tesseract.

    :return: The image object.
    """

    if tesseract:
        possible_plates = tesseract_lp_from_image(image=image)

    else:
        possible_plates = detect_chars_in_plates(detect_plates_in_scene(image))

        possible_plates.sort(key=lambda plate: len(plate.chars), reverse=True)

        possible_plates = possible_plates[:1]
    # end if

    if len(possible_plates) == 0:
        return [PossiblePlate()]
    # end if

    return possible_plates
# end get_lp_from_image

def read_lp_from_file(source: str, tesseract: Optional[bool] = False) -> List[PossiblePlate]:
    """
    Reads the license plate from the image data.

    :param source: The file to read the image data from.
    :param tesseract: The value to run the process  with tesseract.

    :return: The image object.
    """

    return get_lp_from_image(read_image_file(source), tesseract=tesseract)
# end read_lp_from_file

def write_results_on_image(image: np.ndarray, plate: PossiblePlate) -> np.ndarray:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param plate: The plate object to read the data from.

    :return: The image object.
    """

    return write_lp_chars_on_image(
        write_lp_frame_on_image(image, plate), plate
    )
# end write_results_on_image

def non_thread_visualization(
        image: np.ndarray,
        plate: PossiblePlate,
        delay: Optional[Union[int, float, dt.timedelta]] = 0,
        destination: Optional[Union[str, bool]] = False
) -> np.ndarray:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param plate: The plate object to read the data from.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path

    :return: The image object.
    """

    image = write_results_on_image(image=image, plate=plate)

    create_image_window(
        image, destination=destination, delay=delay
    )

    return image
# end non_thread_visualization

def visualize_results(
        image: np.ndarray,
        plate: PossiblePlate,
        delay: Optional[Union[int, float, dt.timedelta]] = 5,
        destination: Optional[Union[str, bool]] = False
) -> None:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param plate: The plate object to read the data from.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path

    :return: The image object.
    """

    threading.Thread(
        target=lambda: non_thread_visualization(
            image=image, delay=delay,
            plate=plate, destination=destination
        )
    ).start()
# end visualize_results

def visualized_lpr_from_image(
        image: np.ndarray,
        delay: Optional[Union[int, float, dt.timedelta]] = 5,
        destination: Optional[Union[str, bool]] = False,
        tesseract: Optional[bool] = False
) -> List[PossiblePlate]:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path
    :param tesseract: The value to run the process  with tesseract.

    :return: The image object.
    """

    possible_plates = get_lp_from_image(image, tesseract=tesseract)
    plate = possible_plates[0]

    visualize_results(
        image=image, plate=plate, delay=delay,
        destination=destination
    )

    return possible_plates
# end visualized_lpr_from_image

def visualized_lpr_from_file(
        source: str,
        delay: Optional[Union[int, float, dt.timedelta]] = 5,
        destination: Optional[Union[str, bool]] = False
) -> List[PossiblePlate]:
    """
    Writes the license plate data on the image to visualize it.

    :param source: The file to read the image data from.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path

    :return: The image object.
    """

    return visualized_lpr_from_image(
        read_image_file(source), delay=delay,
        destination=destination
    )
# end visualized_lpr_from_file

def license_plate_recognition(
        source: Optional[str] = None,
        image: Optional[np.ndarray] = None,
        show: Optional[bool] = True,
        delay: Optional[Union[int, float, dt.timedelta]] = 5,
        destination: Optional[Union[str, bool]] = False
) -> List[PossiblePlate]:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param source: The file to read the image data from.
    :param delay: The amount of seconds to keep the window on the screen.
    :param destination: The value to save the image ina file and the file path
    :param show: The vale to show the image results.

    :return: The image object.
    """

    image = configure_image_file_data(source=source, image=image)

    if show:
        return visualized_lpr_from_image(
            image=image, delay=delay, destination=destination
        )

    else:
        return get_lp_from_image(image=image)
    # end if
# end license_plate_recognition

model = initialize_lpr_model()

class LPR(BaseModel):
    """
    A class to represent the process_thresh of license plate recognition.

    This class can be used to create a License-Plate-Recognition pipeline.
    This class cen be used for the detection of license plates in an image,
    as well as reading the characters on the license plate.

    The constractor parameters:

    - source:
        A path to a source image file with a license plate to detect and read.

    - image:
        A numpy array to contain the data of an image to process_thresh.

    - delay:
        The delay in seconds. to hold and display window before closing it.

    - destination:
        The destination path in which to save the processed license plate image.
    """

    DELAY = 0

    def __init__(
            self,
            source: Optional[str] = None,
            image: Optional[np.ndarray] = None,
            delay: Optional[int] = None,
            destination: Optional[Union[str, bool]] = None
    ) -> None:
        """
        Writes the license plate data on the image to visualize it.

        :param image: The image object.
        :param source: The file to read the image data from.
        :param delay: The amount of seconds to keep the window on the screen.
        :param destination: The value to save the image ina file and the file path

        :return: The image object.
        """

        if delay is None:
            delay = self.DELAY
        # end if

        self.source = source
        self.destination = destination

        self.delay = delay

        self.image = image

        self.processed_image = None

        self.plates = []

        self.image = self.read_image_file()

        self.model = model
    # end __init__

    def read_image_file(self) -> np.ndarray:
        """
        Reads the image data and returns an array of the data

        :returns: The image object.
        """

        return configure_image_file_data(
            source=self.source, image=self.image
        )
        # end if
    # end read_image_file

    def read_lp_from_image(self, tesseract: Optional[bool] = False) -> List[PossiblePlate]:
        """
        Main function of the license plate recognition module

        :param tesseract: The value to run the process  with tesseract.

        :return: The results license plate list.
        """

        self.plates = get_lp_from_image(
            image=self.image, tesseract=tesseract
        )

        if all([plate.location is None for plate in self.plates]):
            self.plates = get_lp_from_image(
                image=self.image, tesseract=not tesseract
            )
        # end if

        if all([plate.location is None for plate in self.plates]):
            self.plates.clear()
        # end if

        self.process_visualized_results()

        return self.plates
    # end read_lp_from_image

    def read_lp_from_file(self, source: str) -> List[PossiblePlate]:
        """
        Main function of the license plate recognition module

        :param source: The file to read the image data from.

        :return: The results license plate list.
        """

        self.source = source

        return self.read_lp_from_image()
    # end read_lp_from_file

    def process_visualized_results(self) -> None:
        """Visualizes the results"""

        if (self.image is None) and (self.processed_image is None):
            raise ValueError("No image found.")
        # end if

        for plate in self.plates:
            self.processed_image = write_results_on_image(
                image=(
                    self.image if (self.processed_image is None)
                    else self.processed_image
                ),
                plate=plate
            )
        # end for
    # end process_visualized_results

    def non_thread_visualization(
            self, delay: Optional[Union[int, float, dt.timedelta]] = None
    ) -> np.ndarray:
        """
        Visualizes the results.

        :param delay: The amount of seconds to keep the window on the screen.

        :returns: The image object.
        """

        if delay is None:
            delay = self.delay
        # end if

        self.process_visualized_results()

        create_image_window(
            self.processed_image, destination=self.destination,
            delay=delay
        )

        return self.processed_image
    # end none_thread_visualization

    def visualize_results(
            self, delay: Optional[Union[int, float, dt.timedelta]] = None
    ) -> np.ndarray:
        """
        Visualizes the results.

        :param delay: The amount of seconds to keep the window on the screen.
        """

        threading.Thread(
            target=self.non_thread_visualization, args=(delay,)
        ).start()

        while self.processed_image is not None:
            pass
        # end while

        return self.processed_image
    # end visualize_results

    def save_visualized_results(
            self, destination: Optional[Union[str, bool]] = None
    ) -> None:
        """
        Visualizes the results.

        :param destination: The file to read the image data from.
        """

        if (destination is None) and (self.destination is not None):
            destination = self.destination

        elif destination is None:
            raise ValueError(f"destination path is not defined.")
        # end if

        if self.processed_image is None:
            self.process_visualized_results()
        # end if

        os.makedirs(os.path.split(destination)[0], exist_ok=True)

        return cv2.imwrite(destination, self.processed_image)
    # end save_visualized_results
# end LPR