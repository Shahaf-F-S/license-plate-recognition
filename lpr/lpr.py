# lpr.py

import threading
import datetime as dt
from typing import Optional, Union, List, Iterable

import numpy as np

from represent import BaseModel, Modifiers

from lpr.interface import (
    write_plate_chars, write_plate_frame,
    create_image_window
)
from lpr.chars import detect_plate_chars
from lpr.plates import detect_possible_plate, PossiblePlate
from lpr.tesseract import tesseract_find_possible_plates
from lpr.image import read_image_file, configure_image_file_data

__all__ = [
    "find_possible_plates",
    "write_plate",
    "non_thread_visualization",
    "visualize_results",
    "read_license_plates",
    "LicencePlate",
    "LicencePlates",
    "LPR"
]

class LicencePlate(BaseModel):
    """
    A class to represent the response object from license plate processes.

    The constractor parameters:

    - source:
        A path to a source image file with a license plate to detect and read.

    - image:
        A numpy array to contain the data of an image to process_thresh.

    - processed_image:
        The image with the plate data written on the original image.

    - plate:
        The possible plate object detected in the image.

    - tesseract:
        The value to use tesseract for the license plate recognition.
    """

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    def __init__(
            self,
            image: np.ndarray,
            processed_image: np.ndarray,
            plate: PossiblePlate,
            source: Optional[str] = None,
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

    - processed_image:
        The image with the plate data written on the original image.

    - plates:
        All possible plate objects detected in the image.

    - tesseract:
        The value to use tesseract for the license plate recognition.
    """

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    def __init__(
            self,
            image: np.ndarray,
            processed_image: np.ndarray,
            plates: Iterable[LicencePlate],
            source: Optional[str] = None,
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
            # noinspection PyTypeChecker
            return type(self)(
                image=self.image, source=self.source,
                processed_image=self.processed_image,
                plates=data, tesseract=self.tesseract
            )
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

def find_possible_plates(
        source: Optional[str] = None,
        image: Optional[str] = None,
        tesseract: Optional[bool] = False
) -> List[PossiblePlate]:
    """
    Reads the license plate from the image data.

    :param source: The file to read the image data from.
    :param image: The source-image.
    :param tesseract: The value to run the process  with tesseract.

    :return: The image object.
    """

    image = configure_image_file_data(source=source, image=image)

    if tesseract:
        possible_plates = tesseract_find_possible_plates(image=image)

    else:
        possible_plates = detect_plate_chars(
            possible_plates=detect_possible_plate(image=image)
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
# end find_possible_plates

def write_plate(image: np.ndarray, plate: PossiblePlate) -> np.ndarray:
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
# end write_plate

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

    image = configure_image_file_data(source=source, image=image)

    possible_plates = find_possible_plates(
        image=image, tesseract=tesseract
    )

    if not possible_plates:
        possible_plates = find_possible_plates(
            image=image, tesseract=not tesseract
        )
    # end if

    total_processed_image = None

    processed_images = {}

    for possible_plate in possible_plates:
        total_processed_image = write_plate(
            image=(
                image if (total_processed_image is None)
                else total_processed_image
            ), plate=possible_plate
        )

        processed_images[possible_plate] = (
            write_plate(image=image, plate=possible_plate)
        )
    # end for

    plates = [
        LicencePlate(
            tesseract=tesseract, source=source,
            image=image, plate=possible_plate,
            processed_image=total_processed_image
        ) for possible_plate, processed_image in
        processed_images.items()
    ]

    return LicencePlates(
        image=image, plates=plates,
        processed_image=total_processed_image,
        tesseract=tesseract, source=source
    )
# end read_license_plates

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
    """

    modifiers = Modifiers(**BaseModel.modifiers)
    modifiers.excluded.extend(["image", "processed_image"])

    DELAY = 0
    WIDTH = 700
    X = 650
    Y = 70

    TITLE = "detected"

    TESSERACT = True

    def __init__(
            self,
            source: Optional[str] = None,
            image: Optional[np.ndarray] = None,
            tesseract: Optional[bool] = None,
            title: Optional[str] = None,
            width: Optional[int] = None,
            height: Optional[int] = None,
            x: Optional[int] = None,
            y: Optional[int] = None,
            delay: Optional[Union[int, float, dt.timedelta]] = None
    ) -> None:
        """
        Writes the license plate data on the image to visualize it.

        :param image: The image object.
        :param source: The file to read the image data from.
        :param tesseract: The value to run the process  with tesseract.
        :param title: The title of the window.
        :param delay: The amount of seconds to keep the window on the screen.
        :param width: The width of the window.
        :param height: The height of the window.
        :param x: The x position of the window.
        :param y: The y position of the window.
        :param delay: The amount of seconds to keep the window on the screen.

        :return: The image object.
        """

        if tesseract is None:
            tesseract = self.TESSERACT
        # end if

        self.source = source
        self.title = title or self.TITLE

        self.delay = delay or self.DELAY
        self.x = x or self.X
        self.y = y or self.Y
        self.width = width or self.WIDTH
        self.height = height

        self.tesseract = tesseract

        self.image = configure_image_file_data(
            source=source, image=image
        )

        self.license_plates = None
    # end __init__

    def read_image_file(self, source: Optional[str] = None) -> np.ndarray:
        """
        Reads the image data and returns an array of the data

        :param source: The file to read the image data from.

        :returns: The image object.
        """

        return read_image_file(path=source or self.source)
        # end if
    # end read_image_file

    def read_license_plates(
            self,
            source: Optional[str] = None,
            image: Optional[str] = None,
            tesseract: Optional[bool] = None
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
            image=image, tesseract=tesseract or self.tesseract,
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
            delay=delay or self.delay, width=width or self.width,
            height=height or self.height, title=title or self.title,
            x=x or self.x, y=y or self.y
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
    ) -> threading.Thread:
        """
        Creates the image window.

        :param title: The title of the window.
        :param delay: The amount of seconds to keep the window on the screen.
        :param width: The width of the window.
        :param height: The height of the window.
        :param x: The x position of the window.
        :param y: The y position of the window.
        """

        process = threading.Thread(
            target=self.non_thread_visualization,
            kwargs=dict(
                delay=delay or self.delay, width=width or self.width,
                height=height or self.height, title=title or self.title,
                x=x or self.x, y=y or self.y
            )
        )

        process.start()

        return process
    # end visualize_results
# end LPR