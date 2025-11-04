from flask import Flask, render_template, request
import pandas as pd
import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag


nltk.download("punkt")
nltk.download("punkt_tab")
nltk.download("stopwords")
nltk.download("wordnet")
nltk.download("averaged_perceptron_tagger")
nltk.download("averaged_perceptron_tagger_eng")


df = pd.read_csv("health_dataset.csv")

app = Flask(__name__)


class HealthChatbot:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def get_pos_wordnet(self, word):
        tag = pos_tag([word])[0][1][0].upper()
        tags_dict = {"N": wordnet.NOUN, "V": wordnet.VERB, "J": wordnet.ADJ, "R": wordnet.ADV}
        return tags_dict.get(tag, wordnet.NOUN)

    def preprocess(self, text):
        text = text.lower()
        text = re.sub(r"[^a-zA-Z\s]", "", text)
        tokens = word_tokenize(text)
        clean_tokens = []
        for token in tokens:
            if token not in self.stop_words and len(token) > 2:
                pos = self.get_pos_wordnet(token)
                lemma = self.lemmatizer.lemmatize(token, pos=pos)
                clean_tokens.append(lemma)
        return clean_tokens

    def similarity(self, query, document):
        q_terms = set(self.preprocess(query))
        d_terms = set(self.preprocess(document))
        if not q_terms:
            return 0
        return len(q_terms.intersection(d_terms)) / len(q_terms.union(d_terms))

    def search(self, query):
        best_match = None
        highest_score = 0
        for _, row in df.iterrows():
            document = f"{row['Disease']} {row['Symptoms']} {row['Description']}"
            score = self.similarity(query, document)
            if score > highest_score:
                highest_score = score
                best_match = row
        return best_match if highest_score > 0 else None


chatbot = HealthChatbot()


@app.route("/", methods=["GET", "POST"])
def home():
    response = None
    if request.method == "POST":
        query = request.form["query"]
        result = chatbot.search(query)

        if result is not None:
            response = {
                "disease": str(result["Disease"]),
                "description": str(result["Description"]),
                "precautions": str(result["Precautions"]),
                "treatment": str(result["Treatment"])
            }
        else:
            response = {"error": "Sorry, I couldn't find any matching condition."}

    return render_template("index.html", response=response)

if __name__ == "__main__":
    print(" Smart Healthcare Chatbot running on http://127.0.0.1:5000/")
    app.run(debug=True)
