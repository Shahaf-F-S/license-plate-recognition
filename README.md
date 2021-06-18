# license-plate-recognition
> A module powered by Machine-Learning algorithms designed to detect, recognize and read license plates from car pictures.
> The module is flexible and equipped with objects and functions to make the process of LPR easy and fast.
> The program creates an artificial k nearest neighbour model that detects and reads licensee plate from a car image.

![Functions](https://github.com/Shahaf-F-S/vehicle-detection-lpr-gate-control/blob/main/program_images/app/control.png)
![Functions](https://github.com/Shahaf-F-S/vehicle-detection-lpr-gate-control/blob/main/program_images/app/result.png)

first of all
------------

#### Hi there, I'm Shahaf Frank-Shapir

Just a bit about me...

- I just launched my complete python application for stock prediction, sentiment analysis and trading advisor!
- I’m currently learning biology, software engineering and systems engineering.
- I’m looking to collaborate with other content topics.
- 2021 Goals: Contribute more to privet projects.
- Fun fact: I love to draw and paint, sculpt, program (of course) play the piano and make origami.

#### credits:

- writen and owned by:
  Shahaf Frank-Shapir

- all the rights are saved for:
  Shahaf Frank-Shapir

- program version:
  1.2.7

- programming language:
  python 3.8.6 (100%)

before we start
---------------

#### description:

- The program uses ai models to detect, process and read license plates of car images.

- you can either provide an image object creates as a numpy array, or supply the path to the car image file.

- The functions and objects may return at will the result of the process in a form of the text of the license
  plate, or the processes image with the results on it.

#### dependencies:

- opening:
  As for this is a really complex program, which uses a lot of modules, there are required dependencies needed
  in order to run the program. keep in mined the program was writen in python 3.8.6, so any python version lower
  than 3.6.1 might not work properly. Moreover, built-in python modules are being used, so keep that in mind.

- the modules are:
  > - opencv-python==4.3.0.36
>
- to install manually the required none-built-in python modules in command line:
  write in the project command line:
- install the dependencies manually by writing the following list to the command line in the project directory:
````
pip install opencv-python==4.3.0.36
````
- install app dependencies by writing the "-r" option to install the requirements
  writen in a file, and write the following line in the project directory:
````
pip install -r data/file/requirements.txt
````

run the app
-----------

#### run from windows command line (inside the project directory)
- run with python (3.6.0 or higher) by writing to the command line in the project directory:
````
python lpr/test.py
````


use the module
--------------

#### import the module parts and objects to create your own LPR system
- import the LPR  functions and classes to implement in a program:

> - use the module with none Object-Oriented way:
````python
from lpr import license_plate_recognition  # imports the function to get the license plate

def main(image_file=None, image=None, show=True, delay_interval=0, file="", save=False) -> None:
    # this function is the main function to test the program.
    return license_plate_recognition(image_file=image_file,
                                     image=image, show=show,
                                     delay_interval=delay_interval,
                                     file=file,
                                     save=save)
# end main

if __name__ == "__main__":  # if there is a main function in the program:
  # calls the function th operate the script.
  license_plate = main(image_file="<CAR IMAGE FILE PATH>")

  print(license_plate)  # prints the license plate.
# end if
````

> - use the module with Object-Oriented way:
````python
from lpr import LPR  # imports the function to get the license plate

def main(image_file=None, image=None, show=True, delay_interval=0, file="", save=False) -> str:
  # this function runs the license plate recognition.

  lpr_record = LPR(image_file=image_file, delay_interval=delay_interval, file=file)  # creates the lpr object to run the lpr.

  license_plate = lpr_record.read_lp_from_image()  # calls the method to read the license plate.

  if show:  # if the value is to show the results:
    lpr_record.visualize_results(save=save)  # calls the method to show the results.

  elif save and not show:  # if the value is to save the results:
    lpr_record.save_visualize_results()  # calls the method to save the results.
  # end if

  return license_plate  # returns the license plate.
# end main

if __name__ == "__main__":  # if there is a main function in the program:
  # calls the function th operate the script.
  license_plate = main(image_file="<CAR IMAGE FILE PATH>")

  print(license_plate)  # prints the license plate.
# end if
````