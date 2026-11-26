# Fake News Detection Using Machine Learning

## Project Overview
Fake News Detection is a web-based machine learning application that classifies news articles as **Fake** or **Real** using Natural Language Processing (NLP) and machine learning techniques.

The application uses TF-IDF vectorization to convert news text into numerical features and a Logistic Regression model to predict the authenticity of news articles.

## Technologies Used
- Python
- Django
- Machine Learning
- Natural Language Processing (NLP)
- TF-IDF Vectorization
- Logistic Regression
- HTML and CSS
- Pandas and Scikit-learn

## Dataset
The project uses two datasets:
- Fake.csv – Fake news articles
- True.csv – Real news articles

*Note: The datasets are not included in this repository because of their large file size.*

## Features
- User-friendly web interface
- News article classification
- Fake and real news prediction
- Machine learning model integration
- TF-IDF text vectorization

## Model Performance
The Logistic Regression model achieved approximately **98.74% accuracy** during evaluation.

## Project Structure
```text
Fake-News-Detection/
│
├── detector/
│   ├── migrations/
│   ├── templates/
│   ├── admin.py
│   ├── models.py
│   └── views.py
│
├── fake_news_project/
├── explore_dataset.py
├── fake_news_model.pkl
├── tfidf_vectorizer.pkl
├── manage.py
├── .gitignore
└── README.md
```

## How to Run the Project

1. Clone the repository:
   ```bash
   git clone https://github.com/Belgam08/Fake-News-Detection.git
   ```

2. Navigate to the project folder:
   ```bash
   cd Fake-News-Detection
   ```

3. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   ```

4. Install the required dependencies:
   ```bash
   pip install django pandas scikit-learn
   ```

5. Run database migrations:
   ```bash
   python manage.py migrate
   ```

6. Start the Django development server:
   ```bash
   python manage.py runserver
   ```

7. Open the application at:
   `http://127.0.0.1:8000/`

## Author
Ayesha Belgam

GitHub: https://github.com/Belgam08