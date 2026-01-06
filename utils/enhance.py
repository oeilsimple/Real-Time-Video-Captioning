import cv2
import numpy as np

def enhance_frame(frame: np.ndarray) -> np.ndarray:
    # Convert to YCrCb to apply histogram equalization on the luminance channel
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    y_eq = cv2.equalizeHist(y)
    ycrcb_eq = cv2.merge((y_eq, cr, cb))
    frame_eq = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)

    # Apply bilateral filtering for denoising while keeping edges sharp
    frame_denoised = cv2.bilateralFilter(frame_eq, d=9, sigmaColor=75, sigmaSpace=75)

    # Gamma correction (brightens dark areas)
    gamma = 1.2
    look_up_table = np.array([((i / 255.0) ** (1.0 / gamma)) * 255
                              for i in np.arange(0, 256)]).astype("uint8")
    frame_gamma = cv2.LUT(frame_denoised, look_up_table)

    return frame_gamma
