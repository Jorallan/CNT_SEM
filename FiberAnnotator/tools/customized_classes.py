import tkinter as tk
import utilities


class CustomTkCanvas(tk.Canvas):
    """tk.Canvas with helpers for drawing circles and splines."""
    def create_circle(self, x, y, r, **kwargs):
        """Draw a circle of radius `r` centred at (x, y); returns the canvas item id."""
        return self.create_oval(x - r, y - r, x + r, y + r, **kwargs)

    def create_spline(self, coordinates, **kwargs):
        """Draw the spline through `coordinates` as a canvas line; returns the item id."""
        coordinates = utilities.spline_interpolation(coordinates)
        return self.create_line(coordinates, **kwargs)
