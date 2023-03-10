# colors.py

from represent import BaseModel

__all__ = [
    "Colors"
]

class Colors(BaseModel):
    """Independents class the does not require an init method"""

    BLACK = (0.0, 0.0, 0.0)
    WHITE = (255.0, 255.0, 255.0)
    YELLOW = (0.0, 255.0, 255.0)
    GREEN = (0.0, 255.0, 0.0)
    RED = (0.0, 0.0, 255.0)
# end ColorsDefinition