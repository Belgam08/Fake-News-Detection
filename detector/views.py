from django.shortcuts import render
import joblib

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")


def home(request):
    result = ""

    if request.method == "POST":
        news = request.POST.get("news")

        news_tfidf = vectorizer.transform([news])
        prediction = model.predict(news_tfidf)

        if prediction[0] == 0:
            result = "FAKE NEWS"
        else:
            result = "REAL NEWS"

    return render(request, "index.html", {"result": result})