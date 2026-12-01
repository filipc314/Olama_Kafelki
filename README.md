# Kafelki

Lokalne wykrywanie pojazdów w filmach MP4 przez Mayaku Medium
(`mayaku-m-det-street`, Core ML FP16) na Macu z Apple Silicon.

## Pojazdy ratunkowe z migającymi lampami

```sh
.venv-coreml/bin/python detect.py "/ścieżka/do/filmu.mp4" --emergency
```

Wynik `wyniki/film_emergency.mp4` zawiera sam obraz. Pomarańczowa ramka
oznacza przedział, w którym wykryto co najmniej dwie zmiany stanu lampy
ostrzegawczej, na przykład włączona, zgaszona, ponownie włączona.

Mayaku wykrywa pojazdy i łączy ramki tego samego pojazdu w kolejnych klatkach.
Skrypt wyrównuje kolejne wycinki i szuka powtarzających się jasnych
błysków czerwonych lub niebieskich w tym samym miejscu. Gdy widać
miganie, a klasyfikacja Mayaku jest niejednoznaczna, lokalny Qwen3-VL
dostaje jeden wycinek i ocenia, czy widać na nim pojazd ratunkowy.
Detekcje ciężarówki lub autobusu z możliwymi błyskami też trafiają do oceny,
ponieważ Mayaku potrafi w ten sposób sklasyfikować wóz strażacki lub ambulans.
Pewne detekcje zwykłych aut są domyślnie pomijane. Dodaj `--review-all`,
aby je również ocenić kosztem dodatkowego czasu.

Dokładność zależy od widoczności lamp, ruchu pojazdu i tempa migania.
Pojedynczy błysk lub zasłonięta lampa mogą nie wystarczyć do oznaczenia.
Wycinki są przekazywane lokalnie na `127.0.0.1:11437`. Skrypt uruchamia
Ollamę, gdy potrzebuje dodatkowej klasyfikacji, i zamyka ją po analizie.

### Instalacja Ollama na innym Macu

Zainstaluj Ollamę, a następnie w pierwszym terminalu uruchom:

```sh
brew install ollama
OLLAMA_HOST=127.0.0.1:11437 OLLAMA_MODELS="$PWD/models/ollama" OLLAMA_NO_CLOUD=1 ollama serve
```

W drugim terminalu pobierz model, a po pobraniu zatrzymaj serwer w pierwszym
terminalu przez Ctrl+C. Analiza uruchomi własny proces na tym porcie.

```sh
OLLAMA_HOST=127.0.0.1:11437 ollama pull qwen3-vl:2b-instruct
```

[Qwen3-VL 2B Instruct w Ollama](https://ollama.com/library/qwen3-vl:2b-instruct)

## Użycie

W katalogu projektu uruchom:

```sh
.venv-coreml/bin/python detect.py "/ścieżka/do/filmu.mp4"
```

W katalogu `wyniki` pojawi się plik `film_pojazdy.mp4` z ramkami,
typem pojazdu i procentową pewnością detekcji. Skrypt zachowuje pierwszą
ścieżkę dźwiękową, jeśli istnieje. Podsumowanie w terminalu podaje liczbę
klatek zawierających co najmniej jeden pojazd.

```sh
.venv-coreml/bin/python detect.py film.mp4 --conf 0.3 -o wynik.mp4
```

Domyślny próg detekcji wynosi 0,4. Niższa wartość może wychwycić więcej
pojazdów kosztem dodatkowych fałszywych detekcji. Plik wynikowy używa
stałej liczby klatek na sekundę. W nagraniach ze zmiennym FPS może to
wpłynąć na synchronizację obrazu z dźwiękiem.

## Odtworzenie instalacji

Wymagane są FFmpeg i Python 3.13. Poniższe polecenia tworzą środowisko
projektu za pomocą `uv` i pobierają konkretną wersję modelu.

```sh
brew install uv ffmpeg
export UV_PYTHON_INSTALL_DIR="$PWD/.python"
uv venv --python 3.13 .venv-coreml
uv pip install --python .venv-coreml/bin/python --only-binary coremltools -r requirements.txt

model_dir='models/mayaku-m-det-street-fp16.mlpackage'
model_url='https://huggingface.co/enazif/mayaku-m-det-street/resolve/735857563f708beaa0c5c9a73b2a3daad4137218/coreml/mayaku-m-det-street-fp16.mlpackage'
mkdir -p "$model_dir/Data/com.apple.CoreML/weights"
for asset in Manifest.json Data/com.apple.CoreML/model.mlmodel Data/com.apple.CoreML/weights/weight.bin; do
  curl -fsSL --retry 2 "$model_url/$asset" -o "$model_dir/$asset.part" &&
    mv "$model_dir/$asset.part" "$model_dir/$asset" || break
done
```

[Karta modelu Mayaku Medium](https://huggingface.co/enazif/mayaku-m-det-street)
