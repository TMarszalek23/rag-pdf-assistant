# RAG PDF Assistant (Ollama + FAISS)

Chatbot oparty na technice **Retrieval Augmented Generation (RAG)**,
który odpowiada na pytania użytkownika na podstawie dokumentów PDF.

Projekt wykorzystuje: - FAISS jako bazę wektorową - SentenceTransformers
do embeddingów - lokalne modele LLM przez Ollama - Streamlit jako
interfejs użytkownika

Projekt przygotowany jako zadanie zaliczeniowe z zakresu systemów AI.

------------------------------------------------------------------------

## Funkcjonalności

-   Upload dokumentów PDF
-   Automatyczne dzielenie na fragmenty (chunking)
-   Wektoryzacja i zapis w bazie FAISS
-   Wyszukiwanie kontekstu:
    -   Similarity (top-k)
    -   MMR (Maximal Marginal Relevance)
-   Generowanie odpowiedzi przez LLM
-   Cytowanie źródeł (plik, strona, chunk)
-   Testy jakości odpowiedzi
-   Eksperymenty porównawcze modeli i promptów
-   Wykresy i analiza wyników

------------------------------------------------------------------------

## Architektura (RAG Pipeline)

1.  Wczytanie PDF\
2.  Ekstrakcja tekstu (PyMuPDF)\
3.  Podział tekstu na fragmenty (chunking)\
4.  Embedding fragmentów (SentenceTransformers)\
5.  Zapis embeddingów w FAISS\
6.  Retrieval kontekstu (Similarity/MMR)\
7.  Generacja odpowiedzi przez LLM (Ollama)\
8.  Zwrócenie odpowiedzi ze źródłami

------------------------------------------------------------------------

## Instalacja

### 1. Uruchom Ollama w Dockerze

    docker run -d --name ollama -p 11434:11434 -v ollama:/root/.ollama ollama/ollama

Sprawdź czy działa:

    docker ps

### 2. Pobierz modele

    docker exec -it ollama ollama pull llama3
    docker exec -it ollama ollama pull mistral

### 3. Instalacja zależności

    pip install -r requirements.txt

------------------------------------------------------------------------

## Uruchomienie aplikacji

    streamlit run src/app/streamlit_app.py

Otwórz w przeglądarce:

    http://localhost:8501

------------------------------------------------------------------------

## Analiza danych i testy

Analiza korpusu:

    python src/analysis/analyze_corpus.py

Testy jakości odpowiedzi:

    python -m src.eval.evaluator

Eksperymenty porównawcze:

    python -m src.experiments.run_experiments

Wykresy i podsumowanie:

    python -m src.analysis.plot_results

