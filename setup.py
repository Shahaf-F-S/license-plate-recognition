# setup.py

from setuptools import setup

def main() -> None:
    """Runs the function to distribute the module."""

    name = 'lpr'
    version = '1.3.1'
    license = 'MIT'
    author = "Shahaf Frank-Shapir"
    author_email = 'shahaffrs@gmail.com'
    description = "A module powered by Machine-Learning algorithms designed to detect,\n" \
                  "recognize and read license plates from car pictures. The module is\n" \
                  "flexible and equipped with objects and functions to make the process\n" \
                  "of LPR easy and fast. The program creates an artificial k nearest\n" \
                  "neighbour model that detects and reads licensee plate from a car image."
    long_description = open('README.txt', "r").read()
    url = 'https://github.com/Shahaf-F-S/license-plate-recognition'

    packages = [
        'lpr', 'lpr.chars', 'lpr.definition',
        'lpr.interface', 'lpr.plates', 'lpr.preprocess'
    ]
    install_requires = ["opencv-python==4.3.0.36"]

    package_data = {"lpr": ['dataset/*.txt']}

    setup(
        name=name, version=version, description=description,
        license=license, packages=packages, author=author,
        author_email=author_email, package_data=package_data, url=url,
        install_requires=install_requires, long_description=long_description
    )
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main()  # calls the main function to run the setup
# end if