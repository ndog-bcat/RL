import cv2

dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

for i in range(4):
    marker = cv2.aruco.generateImageMarker(dictionary, i, 400)

    marker = cv2.copyMakeBorder(
        marker, 50, 50, 50, 50,
        cv2.BORDER_CONSTANT, value=255
    )

    cv2.imwrite(f"pivot_{i}.png", marker)