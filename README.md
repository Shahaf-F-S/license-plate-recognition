# license-plate-recognition

> A module powered by Machine-Learning algorithms designed to find_image_plates_locations, recognize and read license plates from car pictures.
> The module is flexible and equipped with objects and functions to make the process_thresh of LPR easy and fast.
> The program creates an artificial k nearest neighbour model that detects and reads licensee plate from a car image.


example
------------

We can run a program to scan all images within a directory.
For each image file, we will load it into an LPR object.
using the object, we will detect all license plates from the image,
and store them in a collection of Plate objects.

We can then print and show each detected plate, and save them all.
```python
import os
import pickle

from lpr import LPR, save_image

SOURCE = "images"
DESTINATION = "processed"

WIDTH = 700

for file_name in os.listdir(SOURCE):
    name, extension = file_name.split(".")

    lpr = LPR(source=os.path.join(SOURCE, file_name))

    lpr.read_license_plates(tesseract=False)

    for lp in lpr.plates:
        print(f"license plate ({lpr.source}): {lp.plate.chars}")

    lpr.show(width=WIDTH)

    save_image(
        image=lpr.plates.processed,
        path=os.path.join(DESTINATION, name, f'detected.{extension}')
    )

    with open(os.path.join(DESTINATION, name, 'plates.pkl'), "wb") as file:
        pickle.dump(lpr.plates, file)

    lpr.wait_key()
```

The output will look like this:
```
license plate (images\1.jpg): 56ZFDL
...
...
...
license plate (images\7.jpg): 17TXT4
license plate (images\8.jpg): 32TRK3
license plate (images\9.jpg): 94FDTJ
```

The results will look like this:
![plot](./detected/detected.jpg)