# setup.py

from setuptools import setup  # imports the setup function

def main() -> None:
    # this function is the main function to run the setup of the package

    name = 'license-plate-recognition'  # defines the package name
    version = '1.3.1'  # defines the package version
    license = 'MIT'  # defines the license type
    author = "Shahaf Frank-Shapir"  # defines the author name
    author_email = 'shahaffrs@gmail.com'  # defines the author email
    # defines the package description
    description = "A module powered by Machine-Learning algorithms designed to detect,\n" \
                  "recognize and read license plates from car pictures. The module is\n" \
                  "flexible and equipped with objects and functions to make the process\n" \
                  "of LPR easy and fast. The program creates an artificial k nearest\n" \
                  "neighbour model that detects and reads licensee plate from a car image."
    long_description = open('README.txt', "r").read()  # defines the package long description
    url = 'https://github.com/Shahaf-F-S/license-plate-recognition'  # defines the creator url

    # defines the modules list for the package
    packages = ['lpr', 'lpr.chars', 'lpr.definition', 'lpr.interface', 'lpr.plates', 'lpr.preprocess', 'lpr.test']
    # defines the required packages list to install for the package
    install_requires = [line.replace("\n", "") for line in open("requirements.txt", "r").readlines()]

    package_data = {"lpr": ['dataset/*.txt']}  # defines the additional files to include in the package

    # calls the function to create the package from the project
    setup(
        name=name, version=version, description=description, license=license, packages=packages,
        author=author, author_email=author_email, package_data=package_data, url=url,
        install_requires=install_requires, long_description=long_description
    )
# end main

if __name__ == "__main__":  # if the file is executed:
    # runs the section when the file is executed
    main()  # calls the main function to run the setup
# end if