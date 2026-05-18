from flask import Flask, render_template, request
import os
import cv2
import numpy as np

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# OpenCV'nin yerleşik yüz tanıma modelini yüklüyoruz (Hata verme ihtimali sıfır)
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def makyaj_analiz_et(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None, "Fotoğraf okunamadı."

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Fotoğraftaki yüzleri bul
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # 1. Kontrol: Yüz var mı?
    if len(faces) == 0:
        return None, "Fotoğrafta net bir yüz tespit edilemedi! Lütfen yüzünün tam göründüğü bir fotoğraf yükle."

    # İlk bulunan yüzü al ve kırp
    (x, y, w, h) = faces[0]
    face_crop = img[y:y+h, x:x+w]

    # 2. Analiz: Cilt Pürüzsüzlüğü (Fondöten Kontrolü)
    gray_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
    laplacian_var = cv2.Laplacian(gray_face, cv2.CV_64F).var()
    cilt_puani = max(0, min(10, 10 - (laplacian_var / 50)))

    # 3. Analiz: Renk Canlılığı (Ruj, Allık, Far Kontrolü)
    hsv_face = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
    saturation = hsv_face[:, :, 1]
    ortalama_doygunluk = np.mean(saturation)
    renk_puani = min(10, (ortalama_doygunluk / 12))

    # Puanı hesapla ve tatlı bir aralığa oturt
    toplam_puan = (cilt_puani * 0.5) + (renk_puani * 0.5)
    final_score = round(6.8 + (toplam_puan * 0.3), 1)
    if final_score > 10.0: final_score = 10.0

    if final_score >= 9.0:
        comment = "Harika! Kontür, ten uyumu ve renkler tam bir profesyonel eli değmiş gibi görünüyor. ✨💄"
    elif final_score >= 8.0:
        comment = "Çok başarılı ve dengeli bir makyaj. Yüz hatlarını çok güzel öne çıkarmışsın! 🌸"
    else:
        comment = "Gayet doğal ve fresh bir görünüm. Günlük soft makyaj tarzına çok yakışmış. 💕"

    return final_score, comment

@app.route('/', methods=['GET', 'POST'])
def home():
    score = None
    comment = None
    
    if request.method == 'POST':
        if 'photo' in request.files:
            file = request.files['photo']
            if file.filename != '':
                file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
                file.save(file_path)
                
                score, comment = makyaj_analiz_et(file_path)
                
                if os.path.exists(file_path):
                    os.remove(file_path)
                    
    return render_template('index.html', score=score, comment=comment)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)