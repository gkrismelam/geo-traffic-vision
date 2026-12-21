
def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:

    x_left = max(a[0], b[0])
    y_top = max(a[1], b[1])
    x_right = min(a[2], b[2])
    y_bottom = min(a[3], b[3])

    width = max(0, x_right - x_left)
    height = max(0, y_bottom - y_top)
    overlap_area = width * height

    rect_a_area = (a[2] - a[0]) * (a[3] - a[1])
    rect_b_area = (b[2] - b[0]) * (b[3] - b[1])

    union_area = float(rect_a_area + rect_b_area - overlap_area)
    return overlap_area / union_area

if __name__ == "__main__":
    print(iou((0, 0, 10, 10), (0, 0, 10, 10)))    # 1.0   identical
    print(iou((0, 0, 10, 10), (5, 0, 15, 10)))    # 0.333 half shifted
    print(iou((0, 0, 10, 10), (20, 20, 30, 30)))  # 0.0   apart
    print(iou((0, 0, 10, 10), (2, 2, 4, 4)))      # 0.04  small box inside big one
