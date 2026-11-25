import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (80, 220, 80)
RED = (60, 60, 230)
ORANGE = (0, 140, 255)
YELLOW = (0, 220, 255)
CYAN = (255, 220, 0)
GREY = (170, 170, 170)


def put_text(img, text, org, scale=0.7, color=WHITE, thickness=2, center=False):
    org = (int(org[0]), int(org[1]))
    if center:
        (tw, th), _ = cv2.getTextSize(text, FONT, scale, thickness)
        org = (org[0] - tw // 2, org[1] + th // 2)
    cv2.putText(img, text, org, FONT, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def panel(img, p1, p2, alpha=0.55, color=(20, 20, 20)):
    x1, y1 = max(int(p1[0]), 0), max(int(p1[1]), 0)
    x2, y2 = min(int(p2[0]), img.shape[1]), min(int(p2[1]), img.shape[0])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, dst=roi)


def draw_hoop(img, hoop, scale):
    d = hoop.direction
    bx = int(hoop.board_x)
    top = int(hoop.y - hoop.board_height)
    bottom = int(hoop.y + 15)
    thick = max(4, int(6 * scale))
    cv2.rectangle(img, (bx, top), (bx + d * thick, bottom), WHITE, -1)
    cv2.rectangle(img, (bx, top), (bx + d * thick, bottom), BLACK, 1)

    front = hoop.front_rim.astype(int)
    back = hoop.back_rim.astype(int)
    net_depth = int(hoop.half_width * 1.1)
    n_strings = 5
    for i in range(n_strings + 1):
        f = i / n_strings
        top_x = int(front[0] + (back[0] - front[0]) * f)
        bot_x = int(hoop.x + (top_x - hoop.x) * 0.55)
        cv2.line(img, (top_x, int(hoop.y)), (bot_x, int(hoop.y) + net_depth), WHITE, 1, cv2.LINE_AA)
    cv2.line(img, (int(hoop.x - hoop.half_width * 0.55), int(hoop.y) + net_depth),
             (int(hoop.x + hoop.half_width * 0.55), int(hoop.y) + net_depth), WHITE, 1, cv2.LINE_AA)
    cv2.line(img, tuple(back), (bx, int(hoop.y)), ORANGE, max(2, int(3 * scale)), cv2.LINE_AA)
    cv2.line(img, tuple(front), tuple(back), ORANGE, max(3, int(4 * scale)), cv2.LINE_AA)


def draw_ball(img, ball):
    for i, p in enumerate(ball.trail[:-1]):
        r = max(1, int(ball.radius * 0.35 * (i + 1) / len(ball.trail)))
        cv2.circle(img, (int(p[0]), int(p[1])), r, (0, 100, 200), -1, cv2.LINE_AA)
    c = (int(ball.pos[0]), int(ball.pos[1]))
    r = int(ball.radius)
    cv2.circle(img, c, r, (0, 120, 240), -1, cv2.LINE_AA)
    cv2.circle(img, c, r, BLACK, 1, cv2.LINE_AA)
    cv2.line(img, (c[0] - r, c[1]), (c[0] + r, c[1]), BLACK, 1, cv2.LINE_AA)
    cv2.ellipse(img, c, (r // 2, r), 0, 0, 360, BLACK, 1, cv2.LINE_AA)


def draw_power_meter(img, x, y, w, h, power, target, dead_zone, max_ratio=2.0):
    """Vertical meter; the green band marks the no-penalty power range."""
    panel(img, (x - 4, y - 4), (x + w + 4, y + h + 4), alpha=0.6)
    def ypos(ratio):
        return int(y + h - h * min(max(ratio / max_ratio, 0.0), 1.0))
    lo, hi = ypos(1 + dead_zone), ypos(1 - dead_zone)
    cv2.rectangle(img, (x, lo), (x + w, hi), (40, 120, 40), -1)
    ratio = power / max(target, 1e-6)
    fill_y = ypos(ratio)
    color = GREEN if abs(ratio - 1) <= dead_zone else (YELLOW if abs(ratio - 1) <= 2 * dead_zone else RED)
    cv2.rectangle(img, (x + w // 4, fill_y), (x + 3 * w // 4, y + h), color, -1)
    cv2.rectangle(img, (x, y), (x + w, y + h), WHITE, 1)
    put_text(img, "PWR", (x + w // 2, y + h + 18), 0.45, WHITE, 1, center=True)
