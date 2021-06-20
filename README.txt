license-plate-recognition

credits:
- writen and owned by:
  Shahaf Frank-Shapir

- all the rights are saved for:
  Shahaf Frank-Shapir

- program version:
  1.3.1

- programming language:
  python 3.8.6 (100%)

description:
- The program uses ai models to detect, process and read license plates of car images.
- you can either provide an image object creates as a numpy array, or supply the path to the car image file.
- The functions and objects may return at will the result of the process in a form of the text of the license
  plate, or the processes image with the results on it.

dependencies:
- opening:
  As for this is a really complex program, which uses a lot of modules, there are required dependencies needed
  in order to run the program. keep in mined the program was writen in python 3.8.6, so any python version lower
  than 3.6.1 might not work properly. Moreover, built-in python modules are being used, so keep that in mind.

- the modules are:
  > opencv-python==4.3.0.36

- to install manually the required none-built-in python modules in command line:
  write in the project command line:

  > pip install opencv-python==4.3.0.36

- install app dependencies by writing the "-r" option to install the requirements
  writen in a file, and write the following line in the project directory:

  > pip install -r requirements.txt