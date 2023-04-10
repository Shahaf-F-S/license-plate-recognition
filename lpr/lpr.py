# lpr.py

import threading
import datetime as dt
import os
from typing import Optional, Union, List, Iterable

import cv2
import numpy as np

from represent import BaseModel, Modifiers

from lpr.interface import (
    write_plate_chars, write_plate_frame,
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
    "get_plates_from_image",
    "write_results_on_image",
    "non_thread_visualization",
    "visualize_results",
    "configure_image_file_data",
    "read_image_file",
    "read_license_plates",
    "visualized_plate_from_image",
    "save_image_file",
    "LicencePlate",
    "LicencePlates",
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

def save_image_file(image: np.ndarray, path: str) -> None:
    """
    Saves the image file.

    :param image: The image to save.
    :param path: The saving path.
    """

    if not os.path.exists(location := os.path.split(path)[0]):
        os.makedirs(location)
    # end if

    cv2.imwrite(path, image)
# end save_image_file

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

    elif image is not None:
        return image

    else:
        raise ValueError(
            "At least one if source and image "
            "parameters must be defined."
        )
    # end if
# end configure_image_file_data

class LicencePlate(BaseModel):
    """
    A class to represent the response object from license plate processes.

    The constractor parameters:

    - source:
        A path to a source image file with a license plate to detect and read.

    - image:
        A numpy array to contain the data of an image to process_thresh.
    """

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    def __init__(
            self,
            image: np.ndarray,
            source: Optional[str] = None,
            processed_image: Optional[np.ndarray] = None,
            plate: Optional[PossiblePlate] = None,
            tesseract: Optional[bool] = False
    ) -> None:
        """
        Writes the license plate data on the image to visualize it.

        :param image: The image object.
        :param source: The file to read the image data from.
        :param plate: The license-plate.
        :param tesseract: The value to run the process  with tesseract.

        :return: The image object.
        """

        self.tesseract = tesseract

        self.source = source

        self.processed_image = processed_image
        self.image = image

        self.plate = plate
    # end __init__
# end LicencePlates

class LicencePlates(BaseModel):
    """
    A class to represent the response object from license plate processes.

    The constractor parameters:

    - source:
        A path to a source image file with a license plate to detect and read.

    - image:
        A numpy array to contain the data of an image to process_thresh.
    """

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    def __init__(
            self,
            image: np.ndarray,
            source: Optional[str] = None,
            processed_image: Optional[np.ndarray] = None,
            plates: Optional[List[LicencePlate]] = None,
            tesseract: Optional[bool] = False
    ) -> None:
        """
        Writes the license plate data on the image to visualize it.

        :param image: The image object.
        :param source: The file to read the image data from.
        :param plates: The license plates.
        :param tesseract: The value to run the process  with tesseract.

        :return: The image object.
        """

        if plates is None:
            plates = []
        # end if

        self.tesseract = tesseract

        self.source = source

        self.processed_image = processed_image
        self.image = image

        self.license_plates = plates
    # end __init__

    def __getitem__(self, item: Union[slice, int]) -> Union[Iterable[LicencePlate], LicencePlate]:
        """
        Returns the items.

        :param item: The slice item.

        :return: The items in the object to get with the slice.
        """

        data = self.license_plates[item]

        if isinstance(data, list):
            return type(self)(data)
        # end if

        return data
    # end __getitem__

    def __len__(self) -> int:
        """
        The length of the assets.

        :return: The length of the assets.
        """

        return len(self.license_plates)
    # end __len__

    def __iter__(self) -> Iterable[LicencePlate]:
        """
        Returns the object as an iterable.

        :return: The iterable object.
        """

        yield from self.license_plates
    # end __iter__
# end LicencePlates

def get_plates_from_image(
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
        possible_plates = detect_chars_in_plates(
            possible_plates=detect_plates_in_scene(image=image)
        )

        possible_plates.sort(
            key=lambda plate: len(plate.chars), reverse=True
        )

        possible_plates = possible_plates[:1]
    # end if

    if len(possible_plates) == 0:
        return [PossiblePlate()]
    # end if

    return possible_plates
# end get_lp_from_image

def write_results_on_image(image: np.ndarray, plate: PossiblePlate) -> np.ndarray:
    """
    Writes the license plate data on the image to visualize it.

    :param image: The image object.
    :param plate: The plate object to read the data from.

    :return: The image object.
    """

    return write_plate_chars(
        image=write_plate_frame(image, plate),
        plate=plate
    )
# end write_results_on_image

def read_license_plates(
        source: Optional[str] = None,
        image: Optional[str] = None,
        tesseract: Optional[bool] = False
) -> LicencePlates:
    """
    Main function of the license plate recognition module

    :param source: The file to read the image data from.
    :param image: The source-image.
    :param tesseract: The value to run the process  with tesseract.

    :return: The results license plate list.
    """

    image = configure_image_file_data(
        source=source, image=image
    )

    plates = get_plates_from_image(
        image=image, tesseract=tesseract
    )

    if all([plate.location is None for plate in plates]):
        plates = get_plates_from_image(
            image=image, tesseract=not tesseract
        )
    # end if

    plates = [
        LicencePlate(
            tesseract=tesseract, source=source,
            image=image, plate=plate
        )
        for plate in plates
    ]

    license_plates = LicencePlates(
        image=image, plates=plates,
        tesseract=tesseract, source=source
    )

    if all([lp.plate.location is None for lp in plates]):
        plates.clear()
    # end if

    for lp in plates:
        license_plates.processed_image = write_results_on_image(
            image=(
                image if (license_plates.processed_image is None)
                else license_plates.processed_image
            ),
            plate=lp.plate
        )
        lp.processed_image = write_results_on_image(
            image=image, plate=lp.plate
        )
    # end for

    return license_plates
# end read_lp_from_image

def non_thread_visualization(
        image: np.array,
        title: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        x: Optional[int] = None,
        y: Optional[int] = None,
        delay: Optional[Union[int, float, dt.timedelta]] = None,
) -> None:
    """
    Creates the image window.

    :param image: The original image object.
    :param title: The title of the window.
    :param delay: The amount of seconds to keep the window on the screen.
    :param width: The width of the window.
    :param height: The height of the window.
    :param x: The x position of the window.
    :param y: The y position of the window.
    """

    create_image_window(
        image=image, delay=delay, width=width,
        height=height, title=title, x=x, y=y
    )
# end non_thread_visualization

def visualize_results(
        image: np.array,
        title: Optional[str] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
        x: Optional[int] = None,
        y: Optional[int] = None,
        delay: Optional[Union[int, float, dt.timedelta]] = None,
) -> None:
    """
    Creates the image window.

    :param image: The original image object.
    :param title: The title of the window.
    :param delay: The amount of seconds to keep the window on the screen.
    :param width: The width of the window.
    :param height: The height of the window.
    :param x: The x position of the window.
    :param y: The y position of the window.
    """

    threading.Thread(
        target=non_thread_visualization,
        kwargs=dict(
            image=image, delay=delay, width=width,
            height=height, title=title, x=x, y=y
        )
    ).start()
# end visualize_results

def visualized_plate_from_image(
        license_plate: LicencePlate,
        delay: Optional[Union[int, float, dt.timedelta]] = None
) -> None:
    """
    Writes the license plate data on the image to visualize it.

    :param license_plate: The license plate object.
    :param delay: The amount of seconds to keep the window on the screen.

    :return: The image object.
    """

    visualize_results(
        image=license_plate.processed_image,
        delay=delay
    )
# end visualized_plate_from_image

model = initialize_lpr_model()

class LPR(BaseModel):
    """
    A class to represent the model of license plate recognition.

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

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    DELAY = 0

    def __init__(
            self,
            source: Optional[str] = None,
            image: Optional[np.ndarray] = None,
            delay: Optional[Union[int, float, dt.timedelta]] = None,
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

        self.image = configure_image_file_data(
            source=source, image=image
        )

        self.license_plates = None

        self.model = model
    # end __init__

    def read_image_file(self, source: Optional[str] = None) -> np.ndarray:
        """
        Reads the image data and returns an array of the data

        :param source: The file to read the image data from.

        :returns: The image object.
        """

        if source is None:
            source = self.source
        # end if

        return read_image_file(path=source)
        # end if
    # end read_image_file

    def read_license_plates(
            self,
            source: Optional[str] = None,
            image: Optional[str] = None,
            tesseract: Optional[bool] = False
    ) -> LicencePlates:
        """
        Main function of the license plate recognition module

        :param source: The file to read the image data from.
        :param image: The source-image.
        :param tesseract: The value to run the process  with tesseract.

        :return: The results license plate list.
        """

        image = configure_image_file_data(
            source=source or self.source,
            image=image or self.image
        )

        self.license_plates = read_license_plates(
            image=image,
            tesseract=tesseract,
            source=source or self.source
        )

        return self.license_plates
    # end read_license_plates

    def non_thread_visualization(
            self,
            title: Optional[str] = None,
            width: Optional[int] = None,
            height: Optional[int] = None,
            x: Optional[int] = None,
            y: Optional[int] = None,
            delay: Optional[Union[int, float, dt.timedelta]] = None
    ) -> None:
        """
        Creates the image window.

        :param title: The title of the window.
        :param delay: The amount of seconds to keep the window on the screen.
        :param width: The width of the window.
        :param height: The height of the window.
        :param x: The x position of the window.
        :param y: The y position of the window.
        """

        if self.license_plates is None:
            raise ValueError(
                f"license_plate object is not processed. "
                f"Use the '{self.read_license_plates}' "
                f"method before visualizing the results."
            )
        # end if

        non_thread_visualization(
            image=self.license_plates.processed_image,
            delay=delay, width=width,
            height=height, title=title, x=x, y=y
        )
    # end none_thread_visualization

    def visualize_results(
            self,
            title: Optional[str] = None,
            width: Optional[int] = None,
            height: Optional[int] = None,
            x: Optional[int] = None,
            y: Optional[int] = None,
            delay: Optional[Union[int, float, dt.timedelta]] = None
    ) -> None:
        """
        Creates the image window.

        :param title: The title of the window.
        :param delay: The amount of seconds to keep the window on the screen.
        :param width: The width of the window.
        :param height: The height of the window.
        :param x: The x position of the window.
        :param y: The y position of the window.
        """

        return self.non_thread_visualization(
            delay=delay, width=width,
            height=height, title=title, x=x, y=y
        )
    # end visualize_results
# end LPR