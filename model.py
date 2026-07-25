import pickle
import re



with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

with open("sentiment_model.pkl", "rb") as f:
    model = pickle.load(f)


def quick_preprocess(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)

    return text




def predict_text(text):
    clean = quick_preprocess(text)
    vec = vectorizer.transform([clean])
    pred = model.predict(vec)[0]
    return pred
