import cv2
import mediapipe as mp
import math

# --- Camera setup ---
cap = cv2.VideoCapture(0)
cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height

mpHands = mp.solutions.hands
hands = mpHands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)
mpDraw = mp.solutions.drawing_utils

pTime = 0
cTime = 0

# --- Button class ---
class Button:
    def __init__(self, pos, width, height, value):
        self.pos = pos
        self.width = width
        self.height = height
        self.value = value
        self.clicked = False

    def draw(self, img):
        color_fill = (230, 230, 230) if not self.clicked else (255, 255, 255)
        color_border = (50, 50, 50)
        cv2.rectangle(img, self.pos, (self.pos[0] + self.width, self.pos[1] + self.height),
                      color_fill, cv2.FILLED)
        cv2.rectangle(img, self.pos, (self.pos[0] + self.width, self.pos[1] + self.height),
                      color_border, 3)
        cv2.putText(img, self.value, (self.pos[0] + 25, self.pos[1] + 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.8, color_border, 3)

    def checkClick(self, x, y):
        if self.pos[0] < x < self.pos[0] + self.width and \
           self.pos[1] < y < self.pos[1] + self.height:
            self.clicked = True
            return True
        return False


# --- Calculator setup ---
myEquation = ""
delayCounter = 0

buttonValues = [['7', '8', '9', '*'],
                ['4', '5', '6', '-'],
                ['1', '2', '3', '+'],
                ['0', '/', '.', '=']]

buttonList = []
btn_w, btn_h = 90, 90  # bigger buttons
start_x, start_y = 450, 180

for y in range(4):
    for x in range(4):
        xpos = start_x + x * (btn_w + 10)
        ypos = start_y + y * (btn_h + 10)
        buttonList.append(Button((xpos, ypos), btn_w, btn_h, buttonValues[y][x]))

eraseButton = Button((start_x, start_y + 4 * (btn_h + 10)), 4 * btn_w + 30, btn_h, 'Erase')
buttonList.append(eraseButton)

# --- Main loop ---
while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    h, w, c = img.shape
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(imgRGB)

    # Draw calculator display background
    cv2.rectangle(img, (start_x, start_y - 100), (start_x + 4 * btn_w + 30, start_y - 20),
                  (255, 255, 255), cv2.FILLED)
    cv2.rectangle(img, (start_x, start_y - 100), (start_x + 4 * btn_w + 30, start_y - 20),
                  (50, 50, 50), 3)

    for button in buttonList:
        button.draw(img)

    # Display equation/result
    cv2.putText(img, myEquation, (start_x + 20, start_y - 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (50, 50, 50), 3)

    # --- Hand Tracking ---
    if results.multi_hand_landmarks:
        for idx, handLms in enumerate(results.multi_hand_landmarks):
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)

            thumb_tip = handLms.landmark[4]
            index_tip = handLms.landmark[8]
            thumb_x, thumb_y = int(thumb_tip.x * w), int(thumb_tip.y * h)
            index_x, index_y = int(index_tip.x * w), int(index_tip.y * h)
            distance = math.hypot(index_x - thumb_x, index_y - thumb_y)

            # Visual cues
            cv2.circle(img, (thumb_x, thumb_y), 12, (255, 0, 0), cv2.FILLED)
            cv2.circle(img, (index_x, index_y), 12, (0, 255, 0), cv2.FILLED)
            cv2.line(img, (thumb_x, thumb_y), (index_x, index_y), (255, 0, 255), 4)

            # --- Improved click detection ---
            if distance < 40 and delayCounter == 0:  # larger threshold for Mac webcam distance
                for button in buttonList:
                    if button.checkClick(index_x, index_y):
                        myValue = button.value
                        if myValue == "=":
                            try:
                                myEquation = str(eval(myEquation))
                            except:
                                myEquation = "Error"
                        elif myValue == "Erase":
                            myEquation = myEquation[:-1]
                        else:
                            myEquation += myValue
                        delayCounter = 1

    # Button press delay handler
    if delayCounter != 0:
        delayCounter += 1
        if delayCounter > 10:
            delayCounter = 0
            for button in buttonList:
                button.clicked = False

    cv2.imshow("Hand Calculator", img)
    if cv2.waitKey(1) & 0xFF == ord('c'):
        break

cap.release()
cv2.destroyAllWindows()
