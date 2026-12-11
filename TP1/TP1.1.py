#! /home/sylvain/anaconda3/envs/opencv-env/bin/python
# charge l'image avec cv2.imread() ;
# affiche sa shape et son dtype ;
# affiche les valeurs B, G et R du pixel situé approximativement au centre ;
# sépare les trois canaux avec cv2.split() ;
# sauvegarde chacun des trois canaux sous forme d'image : blue.jpg, green.jpg, red.jpg.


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


print("Image size : ", img.shape)
print("Image type : ", img.dtype)


height, width, channels = img.shape

print("Height : ", height, " - Width : ", width, " - Channels : ", channels )

# Center point

x_center = int(width / 2)
y_center = int(height / 2)

print("Center point values : ", img[y_center][x_center])

# Splitting channels

b,g,r = cv.split(img)
# Attention ! si image_name est de la forme data/monImage.jpg, ça va merder. Ps grave pour le moment
cv.imwrite("blue_" + image_name , b)
cv.imwrite("green_" + image_name , g)
cv.imwrite("red_" + image_name , r)



