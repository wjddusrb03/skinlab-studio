"""Pixel-art trousers, skirts and shoes on the six faces of each leg."""

import numpy as np

from src.inference.details import block


def _ramp(rgb):
    """Steps -4 through +4, retaining highlights even on very dark cloth."""
    base = np.asarray(rgb, dtype=float)
    steps = {}
    for i in range(-4, 5):
        if i < 0:
            color = base * (1 + i * np.array([0.117, 0.112, 0.095]))
        else:
            color = base + i * (0.055 * base + 6)
        steps[i] = (*np.clip(color.round(), 0, 255).astype(int), 255)
    return steps


def _pleats(base, layer, fabric, skin, face, left):
    # Keep the folds in phase across both thighs, even along the centre seam.
    reverse = left if face == "front" else not left
    folds = (-2, 1, -1, 2) if face in ("front", "back") else (-3, 0, -2, 1)
    if reverse:
        folds = folds[::-1]
    for x, level in enumerate(folds):
        base[:8, x] = fabric[level - 1]
        layer[0, x] = fabric[level - 1]
        layer[1:7, x] = fabric[level]
        layer[7, x] = fabric[level - 1 if level < 0 else level + 1]
    sock = _ramp((249, 244, 235))
    for x, level in enumerate((-1, 0, 0, -1)):
        base[8, x] = skin[level]
        base[9, x] = sock[level]


def _trousers(base, fabric, face, left):
    # Front and rear are drawn from the outer seam inwards. Side views
    # progress from the heel to the toe.
    front = face == "front"
    side = face in ("inside", "outside")
    for x, level in enumerate((-2, 0, 1, -1) if side else (-1, 1, 0, -2)):
        base[:, x] = fabric[level - (face == "inside")]
    base[0] = [fabric[i] for i in (-2, -1, -1, -3)]
    if front:
        base[1, 2:] = fabric[-2]
        base[2, 2] = fabric[-1]
        base[1, 0] = fabric[-3]
    elif face == "back":
        base[1, :3] = fabric[-2]
        base[2, 1] = fabric[-1]
    knee = 5 + int(left and front)
    base[knee - 1, 1:3] = fabric[1 if front else -1]
    base[knee, 2:] = fabric[-2 if front else -3]
    base[knee + 1, 1] = fabric[-1]
    base[-1] = [fabric[i] for i in (-2, -1, 0, -3)]


def _cargo(base, layer, fabric, face, left):
    _trousers(base, fabric, face, left)
    base[-2, :2] = fabric[-2]
    base[-3, 0] = fabric[1]
    layer[-1] = [fabric[i] for i in (-1, 1, 0, -2)]
    # The flap continues around the corner from the thigh to the side.
    if face in ("front", "outside"):
        columns = (0, 1) if face == "front" else (1, 2, 3)
        for x in columns:
            edge = x == 1
            layer[2, x] = fabric[0 if edge else 2]
            layer[3, x] = fabric[-3 if edge else -2]
            layer[4:6, x] = fabric[-1 if edge else 1]
            base[6, x] = fabric[-3]
        if face == "outside":
            layer[3, 3] = fabric[3]


def _jeans(base, layer, fabric, face, left):
    _trousers(base, fabric, face, left)
    if face == "outside":
        base[:, 2] = fabric[-2]
        base[1:-1, 3] = fabric[0]
    elif face == "back":
        layer[1:3, 1:3] = fabric[0]
        layer[3, 1:3] = fabric[-2]
    elif face == "front":
        base[3:5, 1] = fabric[2]
        base[-2, 2:] = fabric[-2]
    layer[-1] = [fabric[i] for i in (-1, 1, 1, -1)]


def _wide(base, layer, fabric, face, left):
    for x, level in enumerate((-2, 1, 0, -2)):
        base[:, x] = fabric[level]
        layer[3:-3, x] = fabric[level + (x == 0)]
    base[0] = fabric[-1]
    base[1:3, 1] = fabric[-1]
    if face == "front":
        layer[2, 2] = fabric[1 if left else 2]
        layer[4:-3, 2] = fabric[-1]
    base[-3] = fabric[-3]
    layer[-2] = [fabric[i] for i in (0, 2, 2, 0)]
    layer[-1] = [fabric[i] for i in (-1, 1, 1, -2)]


def _foot(base, layer, leather, tread, face, footwear):
    front = face == "front"
    # A warm rubber welt and a darker tread separate the uppers from the floor.
    if footwear == "sneakers":
        base[-1] = tread[-2]
        layer[-1] = [tread[i] for i in (-2, -1, -1, -2)]
        if len(base) == 3:
            base[0] = [leather[i] for i in (-2, -3, -2, -1)]
            if front:
                layer[0, 1:3] = tread[1]
            elif face == "outside":
                layer[0, 2] = tread[-1]
        base[-2] = [leather[i] for i in (-1, 1, 1, -1)]
        if front:
            layer[-2, 1:3] = leather[2]
        elif face in ("outside", "inside"):
            base[-2, 1] = leather[-2]
            layer[-2, 2:] = tread[-1]
        return

    base[-1] = leather[-4]
    base[-2] = [leather[i] for i in (-1, 1, 0, -2)]
    if front:
        layer[-2] = [leather[i] for i in (0, 3, 2, -1)]
    if footwear == "boots" and len(base) == 4:
        base[0] = leather[-2]
        base[1] = leather[0]
        if front:
            # Dark boot rim above a horizontal lace and a brighter toe.
            layer[0] = [leather[i] for i in (-4, -2, -2, -4)]
            layer[1] = [leather[i] for i in (-2, 2, 2, -2)]
        elif face == "back":
            layer[:2, 1:3] = leather[-1]
        else:
            layer[0] = leather[0]
            layer[1, 3] = leather[2]
            base[1:3, 0] = leather[-2]
    elif face == "outside":
        layer[-2, 2] = leather[2]


def draw_legs(arr, parts, style, cloth, footwear, shoe, skin):
    """Replace leg and pants UVs in place. All colour inputs are RGB tuples."""
    height = {"boots": 4, "sneakers": 3, "loafers": 2}[footwear]
    if style == "pleats":
        height = 2
    else:
        cut = {"cargo": _cargo, "jeans": _jeans, "wide": _wide}[style]
    fabric, leather, tone = map(_ramp, (cloth, shoe, skin))
    tread = _ramp((246, 242, 235)) if footwear == "sneakers" else leather
    for leg in ("right", "left"):
        left = leg == "left"
        for side in parts[f"{leg}_leg"].faces():
            base = block(arr, parts, f"{leg}_leg", side)
            layer = block(arr, parts, f"{leg}_pants", side)
            layer[:] = 0
            if side == "top":
                base[:] = fabric[-2]
                continue
            if side == "bottom":
                base[:] = tread[-4]
                base[::2, 1:3] = tread[-3]
                continue
            face = side
            if side in ("left", "right"):
                face = "outside" if leg == side else "inside"
            if (side == "front" and left) or (side == "back" and not left) or side == "left":
                base, layer = base[:, ::-1], layer[:, ::-1]
            if style == "pleats":
                _pleats(base, layer, fabric, tone, face, left)
            else:
                cut(base[:-height], layer[:-height], fabric, face, left)
            _foot(base[-height:], layer[-height:], leather, tread, face, footwear)
