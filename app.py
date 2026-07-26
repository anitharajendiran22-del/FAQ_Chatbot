from flask import Flask, render_template, request
from faq import faqs

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

questions = [faq["question"] for faq in faqs]

vectorizer = TfidfVectorizer()

question_vectors = vectorizer.fit_transform(questions)

@app.route("/", methods=["GET", "POST"])

def home():

    answer = ""

    if request.method == "POST":

        user_question = request.form["question"]

        user_vector = vectorizer.transform([user_question])

        similarity = cosine_similarity(user_vector, question_vectors)

        index = similarity.argmax()

        answer = faqs[index]["answer"]

    return render_template("index.html", answer=answer)

if __name__ == "__main__":
    app.run(debug=True)