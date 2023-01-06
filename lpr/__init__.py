# __init__.py

from ctypes import windll

windll.user32.ShowWindow(windll.kernel32.GetConsoleWindow(), False)
windll.shcore.SetProcessDpiAwareness(True)

from lpr.lpr import *