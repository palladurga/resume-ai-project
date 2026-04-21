from flask import Flask, render_template, request
import pandas as pd
import nltk
import string
import PyPDF2

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

nltk.download('stopwords')
from nltk.corpus import stopwords

app = Flask(__name__)

# Load dataset
data = pd.read_csv("resume_data.csv")

# Clean text
def clean_text(text):
    text = text.lower()
    text = "".join([c for c in text if c not in string.punctuation])
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return " ".join(words)

data['Resume'] = data['Resume'].apply(clean_text)

# Train model
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(data['Resume'])
y = data['Category']

model = MultinomialNB()
model.fit(X, y)

# Extract PDF text
def extract_pdf_text(file):
    pdf_reader = PyPDF2.PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        if page.extract_text():
            text += page.extract_text()
    return text

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    confidence = None
    user_input = ""

    if request.method == 'POST':

        if 'file' in request.files and request.files['file'].filename != "":
            file = request.files['file']
            text = extract_pdf_text(file)
            user_input = text
        else:
            user_input = request.form['resume']
            text = user_input

        if text.strip() != "":
            cleaned = clean_text(text)
            vector = vectorizer.transform([cleaned])

            prediction = model.predict(vector)[0]

            probs = model.predict_proba(vector)
            confidence = round(max(probs[0]) * 100, 2)

    return render_template(
        'index.html',
        prediction=prediction,
        confidence=confidence,
        user_input=user_input
    )

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000)