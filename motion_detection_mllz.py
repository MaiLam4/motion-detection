import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)
_, background = cap.read() # premiere image : référence pour la soustraction de fond (détection de mouvement)
background = cv.cvtColor(background, cv.COLOR_BGR2GRAY) # fond gris : simplifie la détection de mouvement.

# Plages de couleur pour le vert
lower = np.array([30, 80, 80])
upper = np.array([55, 255, 255])

kernel = np.ones((7, 7), np.uint8)

while(1):
    _, frame = cap.read() # Lecture de chaque trame
   
    # DÉTECTION DE MOUVEMENT (Soustraction de fond)
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) # pour limage actuelle -> fond gris 
    diff = cv.absdiff(background, gray) # différence absolue pixel par pixel entre background et limage actuelle. Les pixels qui ont beaucoup changé auront une valeur élevée
    _, fgmask = cv.threshold(diff, 30, 255, cv.THRESH_BINARY) # Les pixels dont la diff>30 sont mis à blanc (255) ce qui signifie quil y a eu un mouvement
   
    # DETECTER OBJET EN MOUVEMENT (Segmentation par couleur)
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV) #passe du format BGR au format HSV (plus efficace pour la segmentation par couleur) 
    mask_color = cv.inRange(hsv, lower, upper) 
   
    # COMBINER MOUVEMENT ET COULEUR
    mask_combined = cv.bitwise_and(fgmask, mask_color) # pixel blanc que que si cest à la fois mouvement et pixel vert
   
    # NETTOYAGE DU MASQUE VIA MORPHOLOGIE
    mask_clean = cv.morphologyEx(mask_combined, cv.MORPH_OPEN, kernel) # pour supprimer le bruit
   
    # TROUVER LES CONTOURS DE LOBJET
    cnts, _ = cv.findContours(mask_clean.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
   
    if len(cnts) > 0:
        c = max(cnts, key=cv.contourArea) #prend le plus grand contour -> celui de lobjet en question
       
        M = cv.moments(c)  # pour avoir le centre de lobjet 
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
           
            cv.circle(frame, (cX, cY), 7, (255, 0, 255), -1) # point au centre 
   
    cv.imshow('frame', frame)
    cv.imshow('masque', mask_clean)
   
    k = cv.waitKey(5) & 0xFF
    if k == 27:
        break

cv.destroyAllWindows()
cap.release()