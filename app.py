
from flask import Flask, request, jsonify
import numpy as np
from PIL import Image
import tensorflow as tf

app = Flask(__name__)

model = tf.keras.models.load_model('best_model.h5')

grades = {
    0: "لا يوجد خشونة",
    1: "خشونة خفيفة جداً",
    2: "خشونة خفيفة",
    3: "خشونة متوسطة",
    4: "خشونة شديدة"
}

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['image']
        img = Image.open(file).convert('RGB')
        img = img.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        prediction = model.predict(img_array)
        predicted_class = int(np.argmax(prediction))
        confidence = float(prediction[0][predicted_class] * 100)
        return jsonify({
            'grade': predicted_class,
            'description': grades[predicted_class],
            'confidence': round(confidence, 2)
        })
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run()
