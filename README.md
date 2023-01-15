# license-plate-recognition
> A module powered by Machine-Learning algorithms designed to detect, recognize and read license plates from car pictures.
> The module is flexible and equipped with objects and functions to make the process_thresh of LPR easy and fast.
> The program creates an artificial k nearest neighbour model that detects and reads licensee plate from a car image.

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
  1.3.1

- programming language:
  python 3.8.6 (100%)

before we start
---------------

#### description:

- The program uses AI models to detect, process_thresh and read license plates of car images.

- you can either provide an image object creates as a numpy array, or supply the path to the car image file.

- The functions and objects may return at will the result of the process_thresh in a form of the text of the license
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
pip install -r requirements.txt
````

run the app
-----------

#### run from windows command line (inside the project directory)
- run with python (3.6.0 or higher) by writing to the command line in the project directory:
````
python lpr/test.py
````