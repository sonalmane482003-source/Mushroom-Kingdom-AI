from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

model = load_model('mushroom_model.h5')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    file = request.files['file']
    path = "static/test.jpg"
    file.save(path)

    img = image.load_img(path, target_size=(224,224))
    img = image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img = img / 255.0

    prediction = model.predict(img)

    if prediction[0][0] > 0.5:
        result = "Poisonous Mushroom"
    else:
        result = "Edible Mushroom"

    return result

if __name__ == '__main__':
    app.run(debug=True)