import cv2
import os
import numpy as np

from cvzone.HandTrackingModule import HandDetector
from matplotlib.backend_bases import button_press_handler

width = 1920
height = 1080

cap = cv2.VideoCapture(0)
cap.set(3, width)
cap.set(4, height)

pathImages = sorted(os.listdir("Prez"), key = len)
#print(pathImages)

imgnum = 0
hs = int(120)
ws = int(213)
gestureThreshold = 600
button_pressed = False
button_counter = 0
delay = 20
annotations = []

annotationNum = -1
annotationStart = False
frameR = 400



detector = HandDetector(detectionCon=0.8, maxHands=1) #80% sure it is a hand


cv2.namedWindow("Slides", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Slides", 1000, 600)

prev_x, prev_y = 0, 0
smoothening = 7

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    cv2.rectangle(img, (frameR, frameR),
                  (width - frameR, height - frameR),
                  (255, 0, 255), 15)

    if not success:
        print("Camera not working")
        continue

    pathFullImage = os.path.join("Prez", pathImages[imgnum])
    imgCurrent = cv2.imread(pathFullImage)
    h, w, _ = imgCurrent.shape

    hands, img = detector.findHands(img=img)
    cv2.line(img, (0, gestureThreshold), (width, gestureThreshold), (0, 0, 255), 10)


    if hands and button_pressed is False:
        hand = hands[0]
        fingers = detector.fingersUp(hand)
        cx, cy = hand['center']

        lmList = hand['lmList']
        xVal = np.interp(lmList[8][0],
                         [frameR, width - frameR],
                         [0, w])

        yVal = np.interp(lmList[8][1],
                         [frameR, height - frameR],
                         [0, h])
        cx, cy = xVal, yVal

        curr_x = prev_x + (cx - prev_x) / smoothening
        curr_y = prev_y + (cy - prev_y) / smoothening

        indexFinger = int(curr_x), int(curr_y)

        prev_x, prev_y = curr_x, curr_y
        #print(fingers)

        if cy <= gestureThreshold:
            annotationStart = False
            #left
            if fingers == [1, 0, 0, 0, 0]:
                annotationStart = False
                print("Left")
                if imgnum > 0:
                    button_pressed = True
                    imgnum -= 1
                    annotations = []
                    annotationNum = -1

            #right
            if fingers == [0, 0, 0, 0, 1]:
                annotationStart = False
                print("Right")

                if imgnum < len(pathImages) - 1:
                    button_pressed = True
                    imgnum += 1
                    annotations = []
                    annotationNum = -1


        if fingers == [0, 1, 1, 0, 0]:
            cv2.circle(imgCurrent, indexFinger, 12, (0, 255, 0), cv2.FILLED)
            annotationStart = False

        if fingers == [0, 1, 0, 0, 0]:
            if annotationStart is False:
                annotationStart = True
                annotationNum += 1
                annotations.append([])
            cv2.circle(imgCurrent, indexFinger, 12, (0, 255, 0), cv2.FILLED)
            if len(annotations[annotationNum]) > 0:
                px, py = annotations[annotationNum][-1]
                if abs(px - indexFinger[0]) > 5 or abs(py - indexFinger[1]) > 5:
                    annotations[annotationNum].append(indexFinger)
            else:
                annotations[annotationNum].append(indexFinger)
        else:
            annotationStart = False

        if fingers == [0, 1, 1, 1, 0]:
            if annotations:
                annotations.pop(-1)
                annotationNum -= 1
                button_pressed = True
    else:
        annotationsStart = False

    if button_pressed is True:
        button_counter += 1
        if button_counter > delay:
            button_counter = 0
            button_pressed = False

    for i in range(len(annotations)):
        for j in range(1, len(annotations[i])):
            cv2.line(imgCurrent, annotations[i][j - 1], annotations[i][j], (0, 0, 200), 5)

    if imgCurrent is None:
        print("Image not found:", pathFullImage)
        continue

    hs = min(300, h)
    ws = min(500, w)

    imgSmall = cv2.resize(img, (ws, hs))

    imgCurrent[0:hs, w-ws:w] = imgSmall

    cv2.imshow("Slides", imgCurrent)

    key = cv2.waitKey(1)
    if key == ord('q'):
        break