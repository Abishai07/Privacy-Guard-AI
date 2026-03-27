from flask import Flask, render_template, request
from utils.risk_engine import calculate_risk_score, get_risk_level, generate_explanation
import os
import pytesseract
from PIL import Image
import re
import pickle
import cv2
from ultralytics import YOLO
from reportlab.pdfgen import canvas


app = Flask(__name__, template_folder="app/templates", static_folder="app/static")

UPLOAD_FOLDER = "app/static/uploads"
VIDEO_FOLDER = "app/static/videos"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["VIDEO_FOLDER"] = VIDEO_FOLDER


# OCR Path
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# Load ML Model
model = pickle.load(open("model/privacy_model.pkl","rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl","rb"))


# Load YOLO
yolo_model = YOLO("yolo_models/yolov8n.pt")


# License Plate Cascade
plate_cascade = cv2.CascadeClassifier(
    "model/haarcascade_russian_plate_number.xml"
)


result_data = {}


# -----------------------
# TEXT DETECTION
# -----------------------

def detect_privacy_risk(text):

    text_flags = {
        "phone": False,
        "email": False,
        "address": False,
        "password": False
    }

    if re.findall(r'\S+@\S+', text):
        text_flags["email"] = True

    if re.findall(r'\b\d{10}\b', text):
        text_flags["phone"] = True

    if re.findall(r'\b(?:\d[ -]*?){13,16}\b', text):
        text_flags["password"] = True

    return text_flags


# -----------------------
# ML MODEL
# -----------------------

def ml_prediction(text):

    text_vector = vectorizer.transform([text])

    probability = model.predict_proba(text_vector)[0][1]

    prediction = model.predict(text_vector)[0]

    return prediction.upper(), probability


# -----------------------
# IMAGE PROTECTION
# -----------------------

def protect_image(image_path):

    image = cv2.imread(image_path)

    image_flags = {
        "person": False,
        "id_card": False,
        "license_plate": False
    }

    results = yolo_model(image)

    for r in results:

        boxes = r.boxes

        for box in boxes:

            cls = int(box.cls[0])
            label = yolo_model.names[cls]

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            if label == "person":
                image_flags["person"] = True

            if label == "credit card":
                image_flags["id_card"] = True
                cv2.rectangle(image,(x1,y1),(x2,y2),(0,0,0),-1)

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    plates = plate_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(30,30)
    )

    for (x,y,w,h) in plates:

        image_flags["license_plate"] = True

        plate = image[y:y+h, x:x+w]

        blur = cv2.GaussianBlur(plate,(51,51),30)

        image[y:y+h, x:x+w] = blur


    output_path = "app/static/uploads/protected_image.jpg"

    cv2.imwrite(output_path,image)

    return image_flags, output_path


# -----------------------
# VIDEO ANALYSIS
# -----------------------

def analyze_video(video_path):

    cap = cv2.VideoCapture(video_path)

    frame_count = 0

    video_flags = {
        "id_card": False,
        "license_plate": False
    }

    video_reasons = []

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame_count += 1

        if frame_count % 20 != 0:
            continue

        results = yolo_model(frame)

        for r in results:

            for box in r.boxes:

                cls = int(box.cls[0])
                label = yolo_model.names[cls]

                if label == "person":
                    video_flags["id_card"] = True
                    video_reasons.append("Face detected in video")

                if label == "credit card":
                    video_flags["id_card"] = True
                    video_reasons.append("Credit card detected in video")

    cap.release()

    return video_flags, video_reasons


# -----------------------
# PDF REPORT
# -----------------------

def generate_pdf(score, level, reasons, ml_level):

    pdf_path = "app/static/privacy_report.pdf"

    c = canvas.Canvas(pdf_path)

    c.setFont("Helvetica-Bold",16)
    c.drawString(200,800,"PrivacyGuard AI Report")

    c.setFont("Helvetica",12)

    c.drawString(100,760,f"Risk Score: {score}")
    c.drawString(100,740,f"Risk Level: {level}")
    c.drawString(100,720,f"AI Prediction: {ml_level}")

    y = 680
    c.drawString(100,y,"Detected Privacy Risks:")

    for r in reasons:
        y -= 20
        c.drawString(120,y,r)

    c.save()

    return pdf_path


# -----------------------
# ROUTES
# -----------------------

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/processing")
def processing():
    return render_template("processing.html")


@app.route("/result")
def result():
    global result_data
    return render_template("result.html", **result_data)


@app.route("/analyze", methods=["POST"])
def analyze():

    global result_data

    text_input = request.form.get("text_input") or ""

    uploaded_file = request.files.get("image")
    video_file = request.files.get("video")

    extracted_text = ""
    protected_image = None

    image_flags = {
        "id_card": False,
        "license_plate": False
    }

    video_flags = {
        "id_card": False,
        "license_plate": False
    }

    video_reasons = []


    # IMAGE ANALYSIS
    if uploaded_file and uploaded_file.filename != "":

        file_path = os.path.join(app.config["UPLOAD_FOLDER"], uploaded_file.filename)

        uploaded_file.save(file_path)

        image = Image.open(file_path)

        extracted_text = pytesseract.image_to_string(image)

        image_flags, protected_image = protect_image(file_path)


    # VIDEO ANALYSIS
    if video_file and video_file.filename != "":

        video_path = os.path.join(app.config["VIDEO_FOLDER"], video_file.filename)

        video_file.save(video_path)

        video_flags, video_reasons = analyze_video(video_path)


    combined_text = text_input + " " + extracted_text


    text_flags = detect_privacy_risk(combined_text)


    ml_level, ml_probability = ml_prediction(combined_text)


    combined_flags = {
        "id_card": image_flags["id_card"] or video_flags["id_card"],
        "license_plate": image_flags["license_plate"] or video_flags["license_plate"]
    }


    score = calculate_risk_score(text_flags, combined_flags, ml_probability)

    level = get_risk_level(score)

    explanations = generate_explanation(text_flags, combined_flags)

    explanations.extend(video_reasons)


    pdf_path = generate_pdf(score, level, explanations, ml_level)


    result_data = {

        "score": score,
        "level": level,
        "reasons": explanations,
        "text": combined_text,
        "ml_level": ml_level,
        "pdf_path": pdf_path,
        "detected_image": "uploads/protected_image.jpg"

    }

    return render_template("processing.html")


if __name__ == "__main__":
    app.run(debug=True)