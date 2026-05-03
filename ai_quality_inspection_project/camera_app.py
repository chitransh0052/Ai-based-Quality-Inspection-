import cv2
import pytesseract
import os
from datetime import datetime

# Set Tesseract path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Check if Tesseract is installed
try:
    pytesseract.get_tesseract_version()
    TESSERACT_AVAILABLE = True
except pytesseract.TesseractNotFoundError:
    print("  WARNING: Tesseract-OCR is not installed!")
    print(" To install, download from: https://github.com/UB-Mannheim/tesseract/wiki")
    print(" After installation, restart and run this script again.")
    TESSERACT_AVAILABLE = False

# Create result folder
if not os.path.exists("result"):
    os.makedirs("result")

cap = cv2.VideoCapture(0)

print("Camera started... Press 'q' to exit")

def check_expiry(text):
    try:
        # Example format: 12/2025 or 2025
        for word in text.split():
            if "/" in word or word.isdigit():
                try:
                    expiry = datetime.strptime(word, "%m/%Y")
                    if expiry < datetime.now():
                        return True
                except:
                    pass
    except:
        pass
    return False


while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # OCR (if Tesseract is available)
    if TESSERACT_AVAILABLE:
        text = pytesseract.image_to_string(gray)
    else:
        text = ""

    is_expired = check_expiry(text)

    # Draw box
    h, w, _ = frame.shape
    color = (0, 0, 255) if is_expired else (0, 255, 0)

    cv2.rectangle(frame, (50, 50), (w-50, h-50), color, 3)

    label = "EXPIRED " if is_expired else "VALID "

    cv2.putText(frame, label, (50, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # Save result
    if is_expired:
        filename = f"result/expired_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        cv2.imwrite(filename, frame)

    cv2.imshow("Medicine Expiry Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()