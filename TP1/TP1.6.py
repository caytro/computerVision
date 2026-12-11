#! /home/sylvain/anaconda3/envs/opencv-env/bin/python

# GaussianBlur, Otsu threshold,adaptative threshold

import cv2 as cv
import sys


if (len(sys.argv) != 2):
    print("Error, missing argument. Usage : ", sys.argv[0], " image_name")
    sys.exit(1)

image_name = sys.argv[1]

print("Reading ", image_name)
img = cv.imread(image_name, 1)


if (img is None) : 
    print("Error while importing ", image_name)
    sys.exit(1)


gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# retval,binary = cv.threshold(gray,128, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
# seuil = int(retval)
# block_size = 11

for noyau in {11}:
    blur_image_name = "blur_" + str(noyau) + "_" + image_name
    blur = cv.GaussianBlur(gray, (noyau,noyau),0)
    cv.imwrite(blur_image_name, blur)
    for block_size in {31}:
        for c in {2, 5, 10, 15}:
            print(" ** -- ** block_size : ", block_size, " - c : ", c, " - Noyau : ", noyau)
            cur_image_name = blur_image_name[:-4] + "_" + str(block_size) + "_" + str(c) +".jpg"
            binary = cv.adaptiveThreshold(blur,255,cv.ADAPTIVE_THRESH_GAUSSIAN_C,\
                        cv.THRESH_BINARY_INV,block_size,c)
            cv.imwrite("binary_adaptative" + "_" + cur_image_name, binary)
            

            contours, hierarchy = cv.findContours(binary, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            binary_bgr = cv.cvtColor(binary, cv.COLOR_GRAY2BGR)
            cv.drawContours(binary_bgr, contours, -1, (0, 255, 0), 2)
            cv.imwrite("contour_" + cur_image_name, binary_bgr)

            print("Nbre de contours : ", len(contours))

            
            min_area = 1000
            height, width, channels = img.shape
            print("Choix : min_area = ", min_area)
            objects = []
            for contour in contours:
                contourArea = cv.contourArea(contour)
                if (contourArea > min_area):
                    rectangle = cv.boundingRect(contour)
                    x,y,w,h = rectangle
                    if ((w/width < 0.9) or (h/height < 0.9 )): # Ne pas prendre l'objet 'image'
                        x_center = int(x + w/2)
                        y_center = int(y + h/2)
                        obj={}
                        obj["contour"] = contour
                        obj["area"] = contourArea
                        obj["box"] = rectangle
                        obj["center"] = {"x":x_center, "y":y_center}
                        objects.append(obj)
                        
            print("Nbre d'objets : ", len(objects))
            objects.sort(key=lambda o: o["center"]["x"])
            index = 0
            font = cv.FONT_HERSHEY_SIMPLEX
            font_scale = 2.0
            thickness = 2
            boxes = img.copy()
            for obj in objects:
                index += 1
                obj["index"] = index
                cv.rectangle(boxes, obj["box"], (255, 0, 0), 3)
                center_x,center_y = (obj["center"]["x"], obj["center"]["y"])
                center_point = (center_x, center_y)
                cv.circle(boxes, center_point, 50, (0,255,0), 2)
                text = str(obj["index"])
                (text_width, text_height), baseline = cv.getTextSize(
                    text, font, font_scale, thickness)
                text_x = center_x - text_width // 2
                text_y = center_y + text_height // 2
                cv.putText(
                    boxes,
                    text,
                    (text_x, text_y),
                    font,
                    font_scale,
                    (255, 255, 255),
                    thickness
            )

            cv.imwrite("boxes_" + cur_image_name, boxes)    


