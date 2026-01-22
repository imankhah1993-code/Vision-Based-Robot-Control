import cv2
import numpy as np

from utils import get_limits


yellow = [0, 255, 255]  # Yellow in BGR

cap = cv2.VideoCapture(0)


while True:
    ret, frame = cap.read()

    if not ret:
        break

    hsvImage = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Get yellow HSV range
    lowerLimit, upperLimit = get_limits(color=yellow)

    # Create mask
    mask = cv2.inRange(hsvImage, lowerLimit, upperLimit)

    # Remove noise
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    # Find contours
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )


    robot_command = "STOP"


    if len(contours) > 0:

        # Find biggest yellow object
        biggest_contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(biggest_contour)

        if area > 500:  # Ignore small noise

            x, y, w, h = cv2.boundingRect(biggest_contour)

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x+w, y+h),
                (0,255,0),
                3
            )


            # Object center
            center_x = x + w//2
            center_y = y + h//2


            cv2.circle(
                frame,
                (center_x, center_y),
                10,
                (0,0,255),
                -1
            )


            # Camera center
            frame_center = frame.shape[1]//2


            # Robot logic
            if center_x < frame_center - 100:
                robot_command = "TURN LEFT"

            elif center_x > frame_center + 100:
                robot_command = "TURN RIGHT"

            else:
                robot_command = "MOVE FORWARD"



            # Display object information
            cv2.putText(
                frame,
                "Yellow Object",
                (x,y-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,0),
                2
            )


    # Display robot action
    cv2.putText(
        frame,
        "Robot: " + robot_command,
        (20,50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (255,0,0),
        3
    )


    # Draw camera center line
    cv2.line(
        frame,
        (frame.shape[1]//2,0),
        (frame.shape[1]//2,frame.shape[0]),
        (255,255,255),
        2
    )


    cv2.imshow("Color Following Robot", frame)

    cv2.imshow("Mask", mask)


    if cv2.waitKey(1) & 0xFF == ord('q'):
        break



cap.release()
cv2.destroyAllWindows()