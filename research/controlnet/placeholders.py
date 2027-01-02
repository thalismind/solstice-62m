"""Simple drawings that maps.py had no part in: the test of the rough net.

Every drawing is a few rectangles, ovals and polygons on the 32x32 grid, typed in by hand, in one flat colour each and without
an outline, as a programmer's placeholder would be. Each has two sets of colours: the usual one, and one that nobody would
guess from the name.
"""
import numpy as np
from PIL import Image, ImageDraw

# name, view: [usual colours, unusual colours], then shapes: (kind, colour number, corners). Corners count pixels, both included
ROUGH = {
    "treasure chest, front view": (["8a5a2b", "5f3a18", "e8b83a"], ["3f8f8a", "27605f", "e05a8a"],
        [("box", 0, 5, 14, 26, 26), ("box", 1, 5, 8, 26, 13), ("box", 2, 14, 12, 17, 17)]),
    "mushroom, front view": (["d8352a", "f2e6c8", "ffffff"], ["3a62d8", "e0c0f0", "ffe04a"],
        [("box", 1, 12, 16, 19, 27), ("oval", 0, 4, 5, 27, 19), ("box", 2, 9, 9, 12, 12), ("box", 2, 19, 10, 22, 13)]),
    "potion bottle, front view": (["3f7fe0", "bcd8ee", "8a5a2b"], ["f08a2a", "f2e6a0", "2a2a3a"],
        [("box", 1, 13, 7, 18, 14), ("oval", 0, 7, 11, 24, 28), ("box", 2, 13, 3, 18, 6)]),
    "sword, side view": (["c4ccd6", "e0b040", "7a4a24"], ["e0503a", "3a3a4a", "e8e0d0"],
        [("poly", 0, 14, 20, 14, 5, 16, 2, 18, 5, 18, 20), ("box", 1, 9, 20, 23, 22), ("box", 2, 14, 23, 17, 29)]),
    "shield, front view": (["2f5fb8", "e8c04a"], ["8a3aa0", "9adf7a"],
        [("poly", 0, 5, 4, 26, 4, 26, 17, 16, 29, 15, 29, 5, 17), ("box", 1, 14, 7, 17, 22), ("box", 1, 9, 11, 22, 14)]),
    "house, front view": (["e6d2a8", "b0402e", "6a4020"], ["9ab0e6", "3a8a4a", "e8e04a"],
        [("box", 0, 6, 14, 25, 28), ("poly", 1, 3, 14, 15, 3, 16, 3, 28, 14), ("box", 2, 13, 20, 18, 28)]),
    "tree, front view": (["3f9a3a", "7a4e28"], ["e07ab0", "4a4a5a"],
        [("box", 1, 13, 18, 18, 29), ("oval", 0, 4, 2, 27, 21)]),
    "car, side view": (["d83a3a", "a8d8f0", "2a2a30"], ["e8d03a", "5a3a80", "7a7a7a"],
        [("box", 0, 2, 14, 29, 22), ("box", 0, 8, 8, 22, 14), ("box", 1, 10, 10, 20, 13), ("oval", 2, 5, 19, 11, 25), ("oval", 2, 20, 19, 26, 25)]),
    "fish, side view": (["f08a2a", "ffffff", "1a1a20"], ["6a4ad0", "a0e8d0", "f0f040"],
        [("poly", 0, 21, 16, 29, 8, 29, 24), ("oval", 0, 3, 8, 23, 24), ("box", 1, 12, 9, 14, 23), ("box", 2, 6, 13, 7, 14)]),
    "knight, front view": (["a8b0bc", "3a62b8", "5a6270"], ["d8a83a", "a03a3a", "3a2a20"],
        [("box", 0, 12, 3, 19, 10), ("box", 2, 13, 6, 18, 7), ("box", 1, 10, 11, 21, 20), ("box", 0, 7, 11, 9, 20), ("box", 0, 22, 11, 24, 20), ("box", 2, 11, 21, 14, 28), ("box", 2, 17, 21, 20, 28)]),
    "wizard, front view": (["4a3aa8", "f0c8a0", "f0f0f0"], ["3a8a3a", "a0c8a0", "d87a2a"],
        [("poly", 0, 15, 1, 16, 1, 22, 10, 9, 10), ("box", 1, 12, 11, 19, 14), ("poly", 0, 11, 15, 20, 15, 24, 29, 7, 29), ("poly", 2, 12, 15, 19, 15, 16, 22, 15, 22)]),
    "slime, front view": (["5ac84a", "1a2a1a"], ["e86ab0", "f8f8f8"],
        [("oval", 0, 4, 9, 27, 29), ("box", 0, 4, 20, 27, 28), ("box", 1, 10, 17, 12, 20), ("box", 1, 19, 17, 21, 20)]),
    "robot, front view": (["9aa4b0", "4ae0f0", "5a626e"], ["e89a3a", "d83a5a", "4a5a3a"],
        [("box", 0, 10, 4, 21, 12), ("box", 1, 12, 7, 19, 9), ("box", 0, 8, 14, 23, 23), ("box", 2, 4, 14, 6, 22), ("box", 2, 25, 14, 27, 22), ("box", 2, 10, 24, 13, 29), ("box", 2, 18, 24, 21, 29)]),
    "bird, side view": (["4a8ae0", "f0a030", "f0f0f0"], ["a03a3a", "3a3a3a", "e8e060"],
        [("oval", 0, 8, 9, 25, 23), ("oval", 0, 5, 5, 15, 15), ("poly", 1, 5, 9, 1, 11, 5, 12), ("oval", 2, 11, 15, 20, 22), ("poly", 0, 23, 13, 30, 9, 30, 15), ("box", 1, 15, 23, 16, 27)]),
    "rocket, side view": (["e8e8ee", "d8352a", "4aa0e0"], ["4a4a6a", "b0e03a", "f0a0d0"],
        [("box", 0, 11, 9, 20, 24), ("poly", 1, 11, 9, 15, 1, 16, 1, 20, 9), ("oval", 2, 13, 12, 18, 17), ("poly", 1, 11, 18, 6, 27, 11, 25), ("poly", 1, 20, 18, 25, 27, 20, 25)]),
    "birthday cake, front view": (["f4d8a8", "f08ab0", "4a8ae0"], ["5a8a5a", "e0e0e0", "e05a2a"],
        [("box", 0, 5, 16, 26, 27), ("box", 1, 5, 13, 26, 17), ("box", 2, 9, 7, 10, 12), ("box", 2, 15, 7, 16, 12), ("box", 2, 21, 7, 22, 12)]),
    "key, side view": (["e8b83a"], ["3ab0a0"],
        [("ring", 0, 2, 9, 14, 21), ("box", 0, 14, 14, 29, 16), ("box", 0, 23, 17, 25, 21), ("box", 0, 27, 17, 29, 20)]),
    "lantern, front view": (["5a4a3a", "f8d84a"], ["3a5ab0", "f07070"],
        [("ring", 0, 11, 2, 20, 11), ("box", 0, 9, 9, 22, 12), ("box", 1, 10, 13, 21, 23), ("box", 0, 9, 24, 22, 27)]),
    "cactus, front view": (["3f8f3a", "b86a3a"], ["8a5ac0", "e8e0c0"],
        [("box", 0, 13, 4, 18, 22), ("box", 0, 6, 10, 8, 16), ("box", 0, 6, 15, 13, 17), ("box", 0, 23, 7, 25, 13), ("box", 0, 18, 12, 25, 14), ("box", 1, 9, 22, 22, 29)]),
    "snowman, front view": (["f4f6fa", "2a2a30", "f08a2a"], ["f0d060", "7a3a8a", "3ab060"],
        [("oval", 0, 7, 15, 24, 30), ("oval", 0, 10, 6, 21, 17), ("box", 1, 11, 1, 20, 6), ("box", 2, 15, 11, 18, 12)]),
    "sailing boat, side view": (["8a5a2b", "f4f4ec", "5a3a1c"], ["3a3a4a", "e0503a", "c0c0c0"],
        [("poly", 0, 3, 21, 28, 21, 23, 28, 8, 28), ("box", 2, 15, 3, 16, 21), ("poly", 1, 17, 4, 27, 18, 17, 18), ("poly", 1, 14, 7, 14, 18, 6, 18)]),
    "crown, front view": (["f0c030", "d8352a"], ["b0b8c8", "3ac050"],
        [("poly", 0, 4, 25, 4, 8, 10, 16, 15, 5, 16, 5, 21, 16, 27, 8, 27, 25), ("box", 1, 14, 19, 17, 22), ("box", 1, 7, 19, 9, 22), ("box", 1, 22, 19, 24, 22)]),
    "cat, side view": (["e89a4a", "f8ecd8"], ["4a90a0", "e8e84a"],
        [("oval", 0, 9, 13, 25, 24), ("oval", 0, 4, 6, 14, 16), ("poly", 0, 5, 9, 5, 3, 9, 7), ("poly", 0, 10, 7, 13, 3, 14, 9), ("box", 0, 10, 21, 12, 28), ("box", 0, 21, 21, 23, 28), ("box", 0, 25, 7, 27, 18), ("box", 1, 5, 12, 8, 14)]),
    "barrel, front view": (["a06a34", "5a5a62"], ["c04a6a", "e8d060"],
        [("oval", 0, 6, 1, 25, 30), ("box", 0, 7, 4, 24, 27), ("box", 1, 6, 8, 25, 10), ("box", 1, 6, 21, 25, 23)]),
}
TUNING_ROUGH = {
    "apple, front view": (["d8302a", "6a4020", "4aa03a"], ["5a7ae0", "d0d0d0", "e0a03a"],
        [("oval", 0, 5, 8, 26, 28), ("box", 1, 15, 3, 16, 9), ("oval", 2, 17, 3, 24, 8)]),
    "bomb, front view": (["2e2e3a", "8a8a92", "f0a030"], ["d06aa0", "f0f0f0", "4ac0e0"],
        [("oval", 0, 5, 10, 24, 29), ("box", 1, 15, 7, 20, 11), ("box", 2, 21, 2, 24, 6)]),
    "castle tower, front view": (["9a9aa2", "4a4a54", "6a4020"], ["d8a070", "7a3a3a", "3a7ab0"],
        [("box", 0, 9, 8, 22, 29), ("box", 0, 7, 4, 10, 9), ("box", 0, 14, 4, 17, 9), ("box", 0, 21, 4, 24, 9), ("box", 1, 14, 12, 17, 16), ("box", 2, 13, 22, 18, 29)]),
    "frog, front view": (["4ab04a", "f4f4f4", "e8e0a0"], ["d8483a", "f0e04a", "f0b0a0"],
        [("oval", 0, 5, 11, 26, 28), ("oval", 0, 6, 6, 13, 13), ("oval", 0, 18, 6, 25, 13), ("box", 1, 8, 8, 10, 10), ("box", 1, 21, 8, 23, 10), ("oval", 2, 10, 18, 21, 27)]),
    "axe, side view": (["8a5a2b", "b8c0cc"], ["d0d0e0", "b03a8a"],
        [("box", 0, 14, 3, 16, 29), ("poly", 1, 17, 5, 26, 3, 26, 17, 17, 13)]),
    "tent, front view": (["d8783a", "5a3018"], ["4a9ac8", "f0e8c8"],
        [("poly", 0, 15, 4, 16, 4, 29, 27, 2, 27), ("poly", 1, 15, 13, 16, 13, 21, 27, 10, 27)]),
    "spider, front view": (["2e2a34", "d82a2a"], ["c8c04a", "2a3a8a"],
        [("oval", 0, 9, 10, 22, 24), ("box", 0, 2, 12, 29, 13), ("box", 0, 3, 17, 28, 18), ("box", 0, 4, 22, 27, 23), ("box", 1, 12, 14, 13, 15), ("box", 1, 18, 14, 19, 15)]),
    "book, front view": (["8a2a3a", "f0e8d0", "e0b040"], ["4a8a7a", "3a3a3a", "e0a0e0"],
        [("box", 0, 7, 4, 24, 27), ("box", 1, 9, 25, 24, 27), ("box", 2, 12, 9, 19, 15)]),
    "pumpkin, front view": (["f0842a", "4a8a3a"], ["6a8ab0", "d04a4a"],
        [("oval", 0, 3, 9, 28, 28), ("box", 1, 14, 4, 17, 10)]),
    "hammer, side view": (["8a5a2b", "8a929e"], ["4a4ac0", "e8b080"],
        [("box", 0, 14, 10, 17, 29), ("box", 1, 6, 4, 25, 12)]),
}
# The same subjects with the placeholder's colours named: usual, then unusual. Written from the palettes and parts above,
# before anything was drawn with them.
NAMED = {
    "treasure chest, front view": ("brown treasure chest with a dark brown lid and a gold lock, front view",
                                   "teal treasure chest with a dark teal lid and a pink lock, front view"),
    "mushroom, front view": ("red mushroom with white spots and a cream stem, front view",
                             "blue mushroom with yellow spots and a lavender stem, front view"),
    "potion bottle, front view": ("round bottle of blue potion with a light blue neck and a brown cork, front view",
                                  "round bottle of orange potion with a pale yellow neck and a black cork, front view"),
    "sword, side view": ("sword with a silver blade, a gold guard and a brown handle, side view",
                         "sword with a red blade, a dark grey guard and a cream handle, side view"),
    "shield, front view": ("blue shield with a gold cross, front view", "purple shield with a light green cross, front view"),
    "house, front view": ("house with beige walls, a red roof and a brown door, front view",
                          "house with light blue walls, a green roof and a yellow door, front view"),
    "tree, front view": ("tree with round green leaves and a brown trunk, front view", "tree with round pink leaves and a dark grey trunk, front view"),
    "car, side view": ("red car with light blue windows and black wheels, side view", "yellow car with purple windows and grey wheels, side view"),
    "fish, side view": ("orange fish with a white stripe and a black eye, side view", "purple fish with a mint green stripe and a yellow eye, side view"),
    "knight, front view": ("knight in grey armour with a blue tunic and dark grey legs, front view",
                           "knight in gold armour with a dark red tunic and dark brown legs, front view"),
    "wizard, front view": ("wizard with a purple hat, a purple robe and a white beard, front view",
                           "wizard with a green hat, a green robe, pale green skin and an orange beard, front view"),
    "slime, front view": ("green slime with black eyes, front view", "pink slime with white eyes, front view"),
    "robot, front view": ("grey robot with a cyan visor and dark grey arms and legs, front view",
                          "orange robot with a red visor and dark green arms and legs, front view"),
    "bird, side view": ("blue bird with a white belly and an orange beak, side view", "dark red bird with a yellow belly and a dark grey beak, side view"),
    "rocket, side view": ("white rocket with a red nose, red fins and a blue window, side view",
                          "dark blue-grey rocket with a lime green nose, lime green fins and a pink window, side view"),
    "birthday cake, front view": ("cream birthday cake with pink icing and blue candles, front view",
                                  "green birthday cake with light grey icing and orange candles, front view"),
    "key, side view": ("gold key, side view", "teal key, side view"),
    "lantern, front view": ("dark brown lantern with a yellow light, front view", "blue lantern with a coral pink light, front view"),
    "cactus, front view": ("green cactus in an orange-brown pot, front view", "purple cactus in a cream pot, front view"),
    "snowman, front view": ("white snowman with a black hat and an orange nose, front view", "yellow snowman with a purple hat and a green nose, front view"),
    "sailing boat, side view": ("sailing boat with a brown hull, white sails and a dark brown mast, side view",
                                "sailing boat with a dark grey hull, red sails and a light grey mast, side view"),
    "crown, front view": ("gold crown with red gems, front view", "silver crown with green gems, front view"),
    "cat, side view": ("orange cat with a cream muzzle, side view", "teal cat with a yellow muzzle, side view"),
    "barrel, front view": ("brown barrel with dark grey bands, front view", "dark pink barrel with yellow bands, front view"),
    "apple, front view": ("red apple with a brown stem and a green leaf, front view", "blue apple with a light grey stem and an orange leaf, front view"),
    "bomb, front view": ("black bomb with a grey cap and an orange spark, front view", "pink bomb with a white cap and a light blue spark, front view"),
    "castle tower, front view": ("grey castle tower with a dark grey window and a brown door, front view",
                                 "light orange castle tower with a dark red window and a blue door, front view"),
    "frog, front view": ("green frog with white eyes and a cream belly, front view", "red frog with yellow eyes and a light pink belly, front view"),
    "axe, side view": ("axe with a brown handle and a light grey blade, side view", "axe with a pale grey handle and a magenta blade, side view"),
    "tent, front view": ("orange tent with a dark brown opening, front view", "blue tent with a cream opening, front view"),
    "spider, front view": ("black spider with red eyes, front view", "yellow spider with dark blue eyes, front view"),
    "book, front view": ("dark red book with cream pages and a gold emblem, front view", "teal book with dark grey pages and a light pink emblem, front view"),
    "pumpkin, front view": ("orange pumpkin with a green stem, front view", "blue-grey pumpkin with a red stem, front view"),
    "hammer, side view": ("hammer with a brown handle and a grey head, side view", "hammer with a blue handle and a light orange head, side view"),
}


def paint(shapes, colours, stretch=(1.0, 1.0)):
    """uint8 [32, 32, 4]. stretch: of the width and the height, around the middle of the canvas."""
    page = Image.new("RGBA", (32, 32))
    d = ImageDraw.Draw(page)
    for kind, number, *at in shapes:
        fill = tuple(bytes.fromhex(colours[number])) + (255,)
        at = [int(round(min(max(15.5 + (v - 15.5) * stretch[i % 2], 0), 31))) for i, v in enumerate(at)]
        if kind == "poly":
            d.polygon(at, fill=fill)
        elif kind == "ring":
            d.ellipse(at, outline=fill, width=3)
        else:
            {"box": d.rectangle, "oval": d.ellipse}[kind](at, fill=fill)
    return np.asarray(page)
