"""Camera presets shared by the Alpamayo 1.5 inference and evaluation commands."""

CAMERA_NAMES = (
    "camera_cross_left_120fov",
    "camera_front_wide_120fov",
    "camera_cross_right_120fov",
    "camera_rear_left_70fov",
    "camera_rear_tele_30fov",
    "camera_rear_right_70fov",
    "camera_front_tele_30fov",
)
FRONT = CAMERA_NAMES[:3]
FOUR = FRONT + (CAMERA_NAMES[6],)

CAMERA_PRESETS = {
    "1_cam": (CAMERA_NAMES[1],),
    "3_cam": FRONT,
    "4_cam": FOUR,
    "cross_front_rl": FRONT + (CAMERA_NAMES[3],),
    "cross_front_rt": FRONT + (CAMERA_NAMES[4],),
    "cross_front_rr": FRONT + (CAMERA_NAMES[5],),
    "4_cam_plus_rl": FOUR + (CAMERA_NAMES[3],),
    "4_cam_plus_rt": FOUR + (CAMERA_NAMES[4],),
    "4_cam_plus_rr": FOUR + (CAMERA_NAMES[5],),
    "7_cam": CAMERA_NAMES,
}
