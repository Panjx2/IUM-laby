# Lab. 8 - obraz agenta Jenkinsa: obraz bazowy z lab. 4/5 i narzedzia, ktorych uzywa pipeline
FROM python:3.11-slim

# git - etap Checkout wykonuje sie w kontenerze agenta
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

# uv z oficjalnego obrazu; w lab. 5 byl tylko na czas budowania, tutaj zostaje w obrazie,
# bo uzywaja go etapy Build, Lint, Test i Train
COPY --from=ghcr.io/astral-sh/uv:0.11.2 /uv /usr/local/bin/uv

# Jenkins uruchamia kontener agenta ze swoim UID (1000), a nie jako root. Uzytkownik o tym
# UID ma katalog domowy, w ktorym uv trzyma cache pobranych pakietow
RUN useradd --uid 1000 --create-home ci
USER ci

# cache uv i .venv w katalogu roboczym joba leza na roznych systemach plikow, wiec pakiety
# sa kopiowane (bez twardych dowiazan); uv ma uzyc Pythona z obrazu, a nie pobierac wlasnego
ENV UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1
