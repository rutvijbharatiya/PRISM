import importlib.util
import sys
from tkinter import messagebox

from integration.desktop_app import PrismApp


def main():
    app = PrismApp()

    app.mainloop()


if __name__ == "__main__":
    main()
