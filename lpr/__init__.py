# __init__.py

from ctypes import windll  # imports the system module

windll.user32.ShowWindow(windll.kernel32.GetConsoleWindow(), False)  # calls the function to hide the console window
windll.shcore.SetProcessDpiAwareness(True)  # improves the resolution

from .main import main as get_license_plate, show as visualize_results  # imports the function to get the license plate